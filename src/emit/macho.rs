//! Apple Silicon (Darwin ARM64) Mach-O 64 emitter with `LC_MAIN` CLI startup and ad-hoc signing.
//!
//! Boundary invariant: depends strictly on `crate::core` (reusing SSOT `crate::core::hash::sha256`)
//! and `crate::link::LinkedImage`, maintaining zero cross-coupling with sibling `emit` backends.

use crate::core::hash::sha256;
use crate::core::TargetTriple;
use crate::link::LinkedImage;

use super::{ContainerBreakdown, EmittedBinary};

// Mach-O 64 header constants (Little-Endian)
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0x0000_0000;
const MH_EXECUTE: u32 = 2;
const MH_NOUNDEFS: u32 = 0x0000_0001;
const MH_DYLDLINK: u32 = 0x0000_0004;
const MH_TWOLEVEL: u32 = 0x0000_0080;
const MH_PIE: u32 = 0x0020_0000;

// Load command constants
const LC_SYMTAB: u32 = 0x0000_0002;
const LC_DYSYMTAB: u32 = 0x0000_000B;
const LC_LOAD_DYLIB: u32 = 0x0000_000C;
const LC_LOAD_DYLINKER: u32 = 0x0000_000E;
const LC_SEGMENT_64: u32 = 0x0000_0019;
const LC_CODE_SIGNATURE: u32 = 0x0000_001D;
const LC_MAIN: u32 = 0x8000_0028;

const VM_PROT_NONE: u32 = 0x00;
const VM_PROT_READ: u32 = 0x01;
const VM_PROT_EXECUTE: u32 = 0x04;

const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

// Virtual address and alignment layout constants
const PAGEZERO_VMSIZE: u64 = 0x0000_0001_0000_0000;
const TEXT_VMADDR: u64 = 0x0000_0001_0000_0000;
const MACHO_SEG_ALIGN: usize = 0x4000; // Apple Silicon 16KB segment alignment
const CODESIG_PAGE_SIZE: usize = 0x1000; // 4096B CodeDirectory hash page granularity
const TEXT_SECT_OFFSET: usize = 0x0400; // 1024B file offset for `__TEXT,__text`

// Apple Code Signing constants (Big-Endian)
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CD_VERSION_EXECSEG: u32 = 0x0002_0400;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_EXECSEG_MAIN_BINARY: u64 = 0x0000_0000_0000_0001;
const CS_HASHTYPE_SHA256: u8 = 2;
const SHA256_HASH_SIZE: u8 = 32;
const CS_PAGE_SIZE_LOG2: u8 = 12; // 2^12 = 4096 Bytes

// 15-byte identifier + NUL + 4B padding = 20B (keeps SuperBlob 16-byte aligned)
const IDENT_PADDED: &[u8; 20] = b"rux-macho-arm64\0\0\0\0\0";

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[inline]
fn pad_segname(name: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    let n = name.len().min(16);
    out[..n].copy_from_slice(&name[..n]);
    out
}

pub struct MachOEmitter;

impl MachOEmitter {
    /// Returns the exact Mach-O 64 container byte breakdown for `image`.
    pub fn breakdown(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
        if image.target != TargetTriple::AArch64MacOS {
            return Err(format!(
                "MachOEmitter requires target `aarch64-macos`, got `{}`",
                image.target.as_str()
            ));
        }
        if !image.code.is_empty() && image.entry_offset >= image.code.len() {
            return Err(format!(
                "Entry offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }
        if image.entry_offset % 4 != 0 {
            return Err(format!(
                "Mach-O ARM64 entry_offset ({}) must be 4-byte aligned",
                image.entry_offset
            ));
        }

        let stub = Self::build_darwin_arm64_stub(image.entry_offset, 0, 0)?;
        let startup_stub_bytes = stub.len();
        let text_sect_size = startup_stub_bytes + image.code.len();
        let text_seg_size = align_up(TEXT_SECT_OFFSET + text_sect_size, MACHO_SEG_ALIGN);
        let n_code_slots = text_seg_size.div_ceil(CODESIG_PAGE_SIZE);
        let cd_total_len = 88 + IDENT_PADDED.len() + n_code_slots * (SHA256_HASH_SIZE as usize);
        let superblob_total_len = 20 + cd_total_len;

        Ok(ContainerBreakdown {
            target: TargetTriple::AArch64MacOS,
            header_bytes: TEXT_SECT_OFFSET,
            startup_stub_bytes,
            text_section_raw: text_seg_size - TEXT_SECT_OFFSET,
            idata_section_raw: 0,
            idata_payload_bytes: 0,
            rodata_bytes: image.sections.rodata_bytes,
            linkedit_bytes: superblob_total_len,
            total_bytes: text_seg_size + superblob_total_len,
            active_imports: Vec::new(),
        })
    }

    /// Packages a relocated `LinkedImage` into an ad-hoc signed 64-bit ARM64 Mach-O executable.
    ///
    /// - Uses `LC_MAIN` (`x0 = argc, x1 = argv`) to parse signed decimal CLI arguments `argv[1]`
    ///   and `argv[2]`, falling back to compile-time defaults `(arg0, arg1)`.
    /// - Computes 4096-byte page SHA-256 digests via `crate::core::hash::sha256` for `LC_CODE_SIGNATURE`.
    pub fn emit(image: &LinkedImage, arg0: i32, arg1: i32) -> Result<EmittedBinary, String> {
        if image.target != TargetTriple::AArch64MacOS {
            return Err(format!(
                "MachOEmitter requires target `aarch64-macos`, got `{}`",
                image.target.as_str()
            ));
        }
        if !image.code.is_empty() && image.entry_offset >= image.code.len() {
            return Err(format!(
                "Entry offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }
        if image.entry_offset % 4 != 0 {
            return Err(format!(
                "Mach-O ARM64 entry_offset ({}) must be 4-byte aligned",
                image.entry_offset
            ));
        }

        // 1. Synthesize Darwin ARM64 `LC_MAIN` startup stub.
        let stub = Self::build_darwin_arm64_stub(image.entry_offset, arg0, arg1)?;
        let text_sect_size = stub.len() + image.code.len();
        let text_seg_size = align_up(TEXT_SECT_OFFSET + text_sect_size, MACHO_SEG_ALIGN);
        let entry_vaddr = TEXT_VMADDR + (TEXT_SECT_OFFSET as u64);

        // 2. Precompute `__LINKEDIT` and `LC_CODE_SIGNATURE` dimensions.
        let code_limit = text_seg_size;
        let n_code_slots = code_limit.div_ceil(CODESIG_PAGE_SIZE);
        let cd_header_len = 88usize;
        let cd_hash_offset = cd_header_len + IDENT_PADDED.len(); // 108
        let cd_total_len = cd_hash_offset + n_code_slots * (SHA256_HASH_SIZE as usize);
        let superblob_total_len = 20 + cd_total_len;

        let linkedit_vmaddr = TEXT_VMADDR + (text_seg_size as u64);
        let linkedit_fileoff = text_seg_size as u64;
        let linkedit_filesize = superblob_total_len as u64;
        let linkedit_vmsize = align_up(superblob_total_len.max(1), MACHO_SEG_ALIGN) as u64;

        // 9 Load Commands: 72 + 152 + 72 + 24 + 80 + 32 + 24 + 56 + 16 = 528 Bytes
        let sizeofcmds: u32 = 72 + 152 + 72 + 24 + 80 + 32 + 24 + 56 + 16;

        let mut out = Vec::with_capacity(text_seg_size + superblob_total_len);

        // mach_header_64 (32 Bytes)
        push_le_u32(&mut out, MH_MAGIC_64);
        push_le_u32(&mut out, CPU_TYPE_ARM64);
        push_le_u32(&mut out, CPU_SUBTYPE_ARM64_ALL);
        push_le_u32(&mut out, MH_EXECUTE);
        push_le_u32(&mut out, 9); // ncmds = 9
        push_le_u32(&mut out, sizeofcmds);
        push_le_u32(&mut out, MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE);
        push_le_u32(&mut out, 0); // reserved
        debug_assert_eq!(out.len(), 32);

        // Command 1: LC_SEGMENT_64 (__PAGEZERO, 72 Bytes)
        push_segment_64(
            &mut out,
            72,
            b"__PAGEZERO",
            0,
            PAGEZERO_VMSIZE,
            0,
            0,
            VM_PROT_NONE,
            VM_PROT_NONE,
            0,
            0,
        );

        // Command 2: LC_SEGMENT_64 (__TEXT + __text section, 152 Bytes)
        push_segment_64(
            &mut out,
            152,
            b"__TEXT",
            TEXT_VMADDR,
            text_seg_size as u64,
            0,
            text_seg_size as u64,
            VM_PROT_READ | VM_PROT_EXECUTE,
            VM_PROT_READ | VM_PROT_EXECUTE,
            1,
            0,
        );
        out.extend_from_slice(&pad_segname(b"__text"));
        out.extend_from_slice(&pad_segname(b"__TEXT"));
        push_le_u64(&mut out, entry_vaddr);
        push_le_u64(&mut out, text_sect_size as u64);
        push_le_u32(&mut out, TEXT_SECT_OFFSET as u32);
        push_le_u32(&mut out, 2); // 2^2 = 4-byte instruction alignment
        push_le_u32(&mut out, 0);
        push_le_u32(&mut out, 0);
        push_le_u32(&mut out, S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS);
        push_le_u32(&mut out, 0);
        push_le_u32(&mut out, 0);
        push_le_u32(&mut out, 0);

        // Command 3: LC_SEGMENT_64 (__LINKEDIT, 72 Bytes)
        push_segment_64(
            &mut out,
            72,
            b"__LINKEDIT",
            linkedit_vmaddr,
            linkedit_vmsize,
            linkedit_fileoff,
            linkedit_filesize,
            VM_PROT_READ,
            VM_PROT_READ,
            0,
            0,
        );

        // Command 4: LC_SYMTAB (24 Bytes)
        push_le_u32(&mut out, LC_SYMTAB);
        push_le_u32(&mut out, 24);
        out.extend_from_slice(&[0u8; 16]);

        // Command 5: LC_DYSYMTAB (80 Bytes)
        push_le_u32(&mut out, LC_DYSYMTAB);
        push_le_u32(&mut out, 80);
        out.extend_from_slice(&[0u8; 72]);

        // Command 6: LC_LOAD_DYLINKER (32 Bytes: 12B header + "/usr/lib/dyld\0" padded to 20B)
        push_le_u32(&mut out, LC_LOAD_DYLINKER);
        push_le_u32(&mut out, 32);
        push_le_u32(&mut out, 12); // name offset
        let mut dylinker_path = [0u8; 20];
        let dyld_bytes = b"/usr/lib/dyld\0";
        dylinker_path[..dyld_bytes.len()].copy_from_slice(dyld_bytes);
        out.extend_from_slice(&dylinker_path);

        // Command 7: LC_MAIN (24 Bytes)
        push_le_u32(&mut out, LC_MAIN);
        push_le_u32(&mut out, 24);
        push_le_u64(&mut out, TEXT_SECT_OFFSET as u64); // entryoff
        push_le_u64(&mut out, 0); // stacksize

        // Command 8: LC_LOAD_DYLIB (56 Bytes: 24B header + "/usr/lib/libSystem.B.dylib\0" padded to 32B)
        push_le_u32(&mut out, LC_LOAD_DYLIB);
        push_le_u32(&mut out, 56);
        push_le_u32(&mut out, 24); // name offset
        push_le_u32(&mut out, 2); // timestamp
        push_le_u32(&mut out, 0x0548_0000); // current_version
        push_le_u32(&mut out, 0x0001_0000); // compatibility_version
        let mut libsys_path = [0u8; 32];
        let libsys_bytes = b"/usr/lib/libSystem.B.dylib\0";
        libsys_path[..libsys_bytes.len()].copy_from_slice(libsys_bytes);
        out.extend_from_slice(&libsys_path);

        // Command 9: LC_CODE_SIGNATURE (16 Bytes)
        push_le_u32(&mut out, LC_CODE_SIGNATURE);
        push_le_u32(&mut out, 16);
        push_le_u32(&mut out, linkedit_fileoff as u32);
        push_le_u32(&mut out, superblob_total_len as u32);

        debug_assert_eq!(out.len(), 32 + (sizeofcmds as usize));
        debug_assert!(out.len() <= TEXT_SECT_OFFSET);

        // Pad header region to `__text` section start (0x400), then emit stub + relocated code.
        out.resize(TEXT_SECT_OFFSET, 0);
        out.extend_from_slice(&stub);
        out.extend_from_slice(&image.code);
        out.resize(text_seg_size, 0);

        // 3. Compute 4096-byte page SHA-256 CodeDirectory signature and append to `__LINKEDIT`.
        let codesig = Self::build_adhoc_signature(
            &out[..code_limit],
            text_seg_size as u64,
            n_code_slots,
            cd_header_len,
            cd_hash_offset,
            cd_total_len,
            superblob_total_len,
        );
        out.extend_from_slice(&codesig);
        debug_assert_eq!(out.len(), text_seg_size + superblob_total_len);

        Ok(EmittedBinary {
            target: TargetTriple::AArch64MacOS,
            bytes: out,
            entry_vaddr,
        })
    }

    /// Synthesizes the Darwin ARM64 `LC_MAIN` startup stub (`x0 = argc, x1 = argv`).
    fn build_darwin_arm64_stub(
        entry_offset: usize,
        arg0: i32,
        arg1: i32,
    ) -> Result<Vec<u8>, String> {
        const L_ARG_LOOP: u8 = 0;
        const L_TRY_ARG2: u8 = 1;
        const L_PARSE_PTR: u8 = 2;
        const L_SKIP_WS: u8 = 3;
        const L_CHECK_SIGN: u8 = 4;
        const L_CHECK_PLUS: u8 = 5;
        const L_DIGITS_INIT: u8 = 6;
        const L_DIGIT_LOOP: u8 = 7;
        const L_COMMIT_ARG: u8 = 8;
        const L_STORE_ARG: u8 = 9;
        const L_STORE_ARG1: u8 = 10;
        const L_NEXT_ARG: u8 = 11;
        const L_RUN_ENTRY: u8 = 12;

        let a0 = arg0 as u32;
        let a1 = arg1 as u32;
        let mut s = A64MachOStub::new();

        // Preserve 16-byte stack alignment and incoming (x0=argc, x1=argv)
        s.emit(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
        s.emit(a64_mov_x(19, 0)); // x19 = argc
        s.emit(a64_mov_x(23, 1)); // x23 = argv

        // Load compile-time defaults into w20 (arg0) and w21 (arg1)
        s.emit(0x5280_0000 | ((a0 & 0xFFFF) << 5) | 20);
        s.emit(0x72A0_0000 | (((a0 >> 16) & 0xFFFF) << 5) | 20);
        s.emit(0x5280_0000 | ((a1 & 0xFFFF) << 5) | 21);
        s.emit(0x72A0_0000 | (((a1 >> 16) & 0xFFFF) << 5) | 21);

        // Guard against null argv pointer
        s.cbz_x(23, L_RUN_ENTRY);
        s.emit(a64_movz_x(22, 0)); // x22 = arg_idx = 0

        s.bind(L_ARG_LOOP);
        s.cbnz_x(22, L_TRY_ARG2);
        s.emit(a64_cmp_imm_x(19, 2));
        s.b_cond(0xB, L_RUN_ENTRY); // b.lt L_RUN_ENTRY
        s.emit(a64_ldr_x_uoff(9, 23, 8)); // x9 = argv[1] = [x23 + 8]
        s.b(L_PARSE_PTR);

        s.bind(L_TRY_ARG2);
        s.emit(a64_cmp_imm_x(22, 1));
        s.b_cond(0x1, L_RUN_ENTRY); // b.ne L_RUN_ENTRY
        s.emit(a64_cmp_imm_x(19, 3));
        s.b_cond(0xB, L_RUN_ENTRY); // b.lt L_RUN_ENTRY
        s.emit(a64_ldr_x_uoff(9, 23, 16)); // x9 = argv[2] = [x23 + 16]

        s.bind(L_PARSE_PTR);
        s.cbz_x(9, L_NEXT_ARG);

        s.bind(L_SKIP_WS);
        s.emit(a64_ldrb_0(10, 9));
        s.cbz_w(10, L_NEXT_ARG);
        s.emit(a64_cmp_imm_w(10, 0x20));
        s.b_cond(0x8, L_CHECK_SIGN); // b.hi L_CHECK_SIGN
        s.emit(a64_add_imm_x(9, 9, 1));
        s.b(L_SKIP_WS);

        s.bind(L_CHECK_SIGN);
        s.emit(a64_movz_x(11, 0)); // neg_flag = 0
        s.emit(a64_cmp_imm_w(10, b'-' as u32));
        s.b_cond(0x1, L_CHECK_PLUS);
        s.emit(a64_movz_x(11, 1));
        s.emit(a64_add_imm_x(9, 9, 1));
        s.b(L_DIGITS_INIT);

        s.bind(L_CHECK_PLUS);
        s.emit(a64_cmp_imm_w(10, b'+' as u32));
        s.b_cond(0x1, L_DIGITS_INIT);
        s.emit(a64_add_imm_x(9, 9, 1));

        s.bind(L_DIGITS_INIT);
        s.emit(a64_movz_w(12, 0)); // acc = 0
        s.emit(a64_movz_x(13, 0)); // digit_count = 0
        s.emit(a64_movz_w(14, 10)); // radix = 10

        s.bind(L_DIGIT_LOOP);
        s.emit(a64_ldrb_0(10, 9));
        s.emit(a64_sub_imm_w(10, 10, b'0' as u32));
        s.emit(a64_cmp_imm_w(10, 9));
        s.b_cond(0x8, L_COMMIT_ARG); // b.hi L_COMMIT_ARG
        s.emit(a64_madd_w(12, 12, 14, 10));
        s.emit(a64_add_imm_x(13, 13, 1));
        s.emit(a64_add_imm_x(9, 9, 1));
        s.b(L_DIGIT_LOOP);

        s.bind(L_COMMIT_ARG);
        s.cbz_x(13, L_NEXT_ARG);
        s.cbz_x(11, L_STORE_ARG);
        s.emit(a64_neg_w(12, 12));

        s.bind(L_STORE_ARG);
        s.cbnz_x(22, L_STORE_ARG1);
        s.emit(a64_mov_w(20, 12));
        s.b(L_NEXT_ARG);

        s.bind(L_STORE_ARG1);
        s.emit(a64_mov_w(21, 12));

        s.bind(L_NEXT_ARG);
        s.emit(a64_add_imm_x(22, 22, 1));
        s.b(L_ARG_LOOP);

        s.bind(L_RUN_ENTRY);
        s.emit(a64_mov_w(0, 20));
        s.emit(a64_mov_w(1, 21));
        let bl_pos = s.pos();
        s.emit(0); // placeholder: bl entry
        s.emit(a64_movz_x(16, 1)); // Darwin SYS_exit = 1
        s.emit(0xD400_1001); // svc #0x80

        let mut stub = s.finish();
        let branch_delta = (stub.len() + entry_offset) as i64 - (bl_pos as i64);
        if !(-(1 << 27)..(1 << 27)).contains(&branch_delta) {
            return Err("Mach-O ARM64 BL entry displacement out of +-128MB range".to_string());
        }
        let imm26 = ((branch_delta >> 2) as u32) & 0x03FF_FFFF;
        let bl_inst = 0x9400_0000 | imm26;
        stub[bl_pos..bl_pos + 4].copy_from_slice(&bl_inst.to_le_bytes());
        Ok(stub)
    }

    /// Builds Big-Endian `CS_SuperBlob (0xFADE0CC0)` + `CS_CodeDirectory (0xFADE0C02)`
    /// using `crate::core::hash::sha256` over each 4096B page.
    fn build_adhoc_signature(
        signed_bytes: &[u8],
        exec_seg_limit: u64,
        n_code_slots: usize,
        cd_header_len: usize,
        cd_hash_offset: usize,
        cd_total_len: usize,
        superblob_total_len: usize,
    ) -> Vec<u8> {
        let mut sig = Vec::with_capacity(superblob_total_len);

        // CS_SuperBlob Header (20 Bytes, Big-Endian)
        push_be_u32(&mut sig, CSMAGIC_EMBEDDED_SIGNATURE);
        push_be_u32(&mut sig, superblob_total_len as u32);
        push_be_u32(&mut sig, 1);
        push_be_u32(&mut sig, CSSLOT_CODEDIRECTORY);
        push_be_u32(&mut sig, 20);
        debug_assert_eq!(sig.len(), 20);

        // CS_CodeDirectory Header (88 Bytes, version 0x20400, Big-Endian)
        let cd_start = sig.len();
        push_be_u32(&mut sig, CSMAGIC_CODEDIRECTORY);
        push_be_u32(&mut sig, cd_total_len as u32);
        push_be_u32(&mut sig, CD_VERSION_EXECSEG);
        push_be_u32(&mut sig, CS_ADHOC | CS_LINKER_SIGNED);
        push_be_u32(&mut sig, cd_hash_offset as u32);
        push_be_u32(&mut sig, cd_header_len as u32);
        push_be_u32(&mut sig, 0);
        push_be_u32(&mut sig, n_code_slots as u32);
        push_be_u32(&mut sig, signed_bytes.len() as u32);
        sig.push(SHA256_HASH_SIZE);
        sig.push(CS_HASHTYPE_SHA256);
        sig.push(0);
        sig.push(CS_PAGE_SIZE_LOG2);
        push_be_u32(&mut sig, 0);
        push_be_u32(&mut sig, 0);
        push_be_u32(&mut sig, 0);
        push_be_u32(&mut sig, 0);
        push_be_u64(&mut sig, 0);
        push_be_u64(&mut sig, 0);
        push_be_u64(&mut sig, exec_seg_limit);
        push_be_u64(&mut sig, CS_EXECSEG_MAIN_BINARY);
        debug_assert_eq!(sig.len() - cd_start, cd_header_len);

        sig.extend_from_slice(IDENT_PADDED);
        debug_assert_eq!(sig.len() - cd_start, cd_hash_offset);

        for page in signed_bytes.chunks(CODESIG_PAGE_SIZE) {
            let digest = sha256(page);
            sig.extend_from_slice(&digest);
        }

        debug_assert_eq!(sig.len() - cd_start, cd_total_len);
        debug_assert_eq!(sig.len(), superblob_total_len);
        sig
    }
}

#[derive(Clone, Copy)]
enum A64MachOFix {
    B,
    BCond(u8),
    CbzX(u32),
    CbnzX(u32),
    CbzW(u32),
}

struct A64MachOStub {
    buf: Vec<u8>,
    labels: [Option<usize>; 16],
    fixups: Vec<(usize, u8, A64MachOFix)>,
}

impl A64MachOStub {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(240),
            labels: [None; 16],
            fixups: Vec::new(),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn emit(&mut self, inst: u32) {
        self.buf.extend_from_slice(&inst.to_le_bytes());
    }

    #[inline]
    fn bind(&mut self, label: u8) {
        self.labels[label as usize] = Some(self.buf.len());
    }

    #[inline]
    fn b(&mut self, label: u8) {
        self.fixups.push((self.buf.len(), label, A64MachOFix::B));
        self.emit(0);
    }

    #[inline]
    fn b_cond(&mut self, cond: u8, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64MachOFix::BCond(cond)));
        self.emit(0);
    }

    #[inline]
    fn cbz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64MachOFix::CbzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn cbnz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64MachOFix::CbnzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn cbz_w(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64MachOFix::CbzW(rt)));
        self.emit(0);
    }

    fn finish(mut self) -> Vec<u8> {
        for (pos, label, kind) in self.fixups {
            let target = self.labels[label as usize].expect("unbound Mach-O AArch64 label");
            let words = (((target as isize) - (pos as isize)) / 4) as i32;
            let inst = match kind {
                A64MachOFix::B => 0x1400_0000 | ((words as u32) & 0x03FF_FFFF),
                A64MachOFix::BCond(c) => {
                    0x5400_0000 | (((words as u32) & 0x7FFFF) << 5) | ((c as u32) & 0xF)
                }
                A64MachOFix::CbzX(rt) => {
                    0xB400_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
                A64MachOFix::CbnzX(rt) => {
                    0xB500_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
                A64MachOFix::CbzW(rt) => {
                    0x3400_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
            };
            self.buf[pos..pos + 4].copy_from_slice(&inst.to_le_bytes());
        }
        self.buf
    }
}

#[inline]
const fn a64_ldr_x_uoff(rt: u32, rn: u32, uimm_bytes: u32) -> u32 {
    0xF940_0000 | (((uimm_bytes / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_ldrb_0(rt: u32, rn: u32) -> u32 {
    0x3940_0000 | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_movz_x(rd: u32, imm16: u16) -> u32 {
    0xD280_0000 | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
const fn a64_movz_w(rd: u32, imm16: u16) -> u32 {
    0x5280_0000 | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
const fn a64_mov_x(rd: u32, rm: u32) -> u32 {
    0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31)
}

#[inline]
const fn a64_mov_w(rd: u32, rm: u32) -> u32 {
    0x2A00_03E0 | ((rm & 31) << 16) | (rd & 31)
}

#[inline]
const fn a64_add_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_sub_imm_w(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x5100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_cmp_imm_x(rn: u32, imm12: u32) -> u32 {
    0xF100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
}

#[inline]
const fn a64_cmp_imm_w(rn: u32, imm12: u32) -> u32 {
    0x7100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
}

#[inline]
const fn a64_madd_w(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x1B00_0000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_neg_w(rd: u32, rm: u32) -> u32 {
    0x4B00_03E0 | ((rm & 31) << 16) | (rd & 31)
}

#[allow(clippy::too_many_arguments)]
fn push_segment_64(
    out: &mut Vec<u8>,
    cmdsize: u32,
    segname: &[u8],
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
    flags: u32,
) {
    push_le_u32(out, LC_SEGMENT_64);
    push_le_u32(out, cmdsize);
    out.extend_from_slice(&pad_segname(segname));
    push_le_u64(out, vmaddr);
    push_le_u64(out, vmsize);
    push_le_u64(out, fileoff);
    push_le_u64(out, filesize);
    push_le_u32(out, maxprot);
    push_le_u32(out, initprot);
    push_le_u32(out, nsects);
    push_le_u32(out, flags);
}

#[inline]
fn push_le_u32(out: &mut Vec<u8>, val: u32) {
    out.extend_from_slice(&val.to_le_bytes());
}

#[inline]
fn push_le_u64(out: &mut Vec<u8>, val: u64) {
    out.extend_from_slice(&val.to_le_bytes());
}

#[inline]
fn push_be_u32(out: &mut Vec<u8>, val: u32) {
    out.extend_from_slice(&val.to_be_bytes());
}

#[inline]
fn push_be_u64(out: &mut Vec<u8>, val: u64) {
    out.extend_from_slice(&val.to_be_bytes());
}
