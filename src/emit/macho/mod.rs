//! Apple Silicon (Darwin ARM64) Mach-O 64 emitter with `LC_MAIN` CLI startup and ad-hoc signing.
//!
//! Preserves the compact zero-bloat 9-command executable when `ext_dyn_imports`, `rw_data`,
//! `bss_size`, and `exports` are empty, and emits full `LC_LOAD_DYLIB`, `__DATA`, `__stubs`,
//! `__stub_helper`, `LC_DYLD_INFO_ONLY` bind/lazy-bind opcodes, and ad-hoc SHA-256
//! `LC_CODE_SIGNATURE` when dynamic imports, RW data, BSS, or exports exist.
//!
//! Boundary invariant: depends strictly on `crate::core` (reusing SSOT `crate::core::hash::sha256`)
//! and `crate::link::LinkedImage`, maintaining zero cross-coupling with sibling `emit` backends.

pub mod dwarf_dsym;
mod dyld_bind;
mod dylib;
mod stubs;

#[cfg(test)]
mod tests;

use crate::core::TargetTriple;
use crate::link::LinkedImage;

use super::{ContainerBreakdown, EmittedBinary};
use stubs::{
    align_up, build_adhoc_signature, codesig_dimensions, push_le_u32, push_le_u64,
    push_load_dylib, push_load_dylinker, push_section_64, push_segment_64, CODESIG_PAGE_SIZE,
    CPU_SUBTYPE_ARM64_ALL, CPU_TYPE_ARM64, IDENT_PADDED, LC_CODE_SIGNATURE, LC_DYSYMTAB, LC_MAIN,
    LC_SYMTAB, MACHO_SEG_ALIGN, MH_DYLDLINK, MH_EXECUTE, MH_MAGIC_64, MH_NOUNDEFS, MH_PIE,
    MH_TWOLEVEL, PAGEZERO_VMSIZE, SHA256_HASH_SIZE, S_ATTR_PURE_INSTRUCTIONS,
    S_ATTR_SOME_INSTRUCTIONS, TEXT_SECT_OFFSET, TEXT_VMADDR, VM_PROT_EXECUTE, VM_PROT_NONE,
    VM_PROT_READ,
};

pub struct MachOEmitter;

impl MachOEmitter {
    /// Returns true when `image` needs zero dynamic imports, RW `.data`/`.bss`, exports, or debug metadata.
    #[inline]
    fn is_static_fast_path(image: &LinkedImage) -> bool {
        image.ext_dyn_imports.is_empty()
            && image.rw_data.is_empty()
            && image.bss_size == 0
            && image.exports.is_empty()
            && image.debug_info.is_none()
    }

    fn validate_and_build_stub(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<Vec<u8>, String> {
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
        Self::build_darwin_arm64_stub(image.entry_offset, arg0, arg1)
    }

    /// Returns the exact Mach-O 64 container byte breakdown for `image`.
    pub fn breakdown(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
        let stub = Self::validate_and_build_stub(image, 0, 0)?;
        if image.debug_info.is_some() {
            return dwarf_dsym::debug_breakdown(image, &stub);
        }
        if !Self::is_static_fast_path(image) {
            return dyld_bind::dynamic_breakdown(image, &stub);
        }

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
    pub fn emit(image: &LinkedImage, arg0: i32, arg1: i32) -> Result<EmittedBinary, String> {
        let (bin, _) = Self::emit_with_dsym(image, arg0, arg1)?;
        Ok(bin)
    }

    /// Packages a relocated `LinkedImage` into a Mach-O executable and optional companion `MH_DSYM`.
    pub fn emit_with_dsym(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<(EmittedBinary, Option<Vec<u8>>), String> {
        // 1. Synthesize Darwin ARM64 `LC_MAIN` startup stub.
        let stub = Self::validate_and_build_stub(image, arg0, arg1)?;
        if image.debug_info.is_some() {
            return dwarf_dsym::emit_debug_with_dsym(image, &stub);
        }
        if !Self::is_static_fast_path(image) {
            return dyld_bind::emit_dynamic(image, &stub).map(|bin| (bin, None));
        }
        let text_sect_size = stub.len() + image.code.len();
        let text_seg_size = align_up(TEXT_SECT_OFFSET + text_sect_size, MACHO_SEG_ALIGN);
        let entry_vaddr = TEXT_VMADDR + (TEXT_SECT_OFFSET as u64);

        // 2. Precompute `__LINKEDIT` and `LC_CODE_SIGNATURE` dimensions.
        let code_limit = text_seg_size;
        let (cd_header_len, cd_hash_offset, cd_total_len, superblob_total_len, n_code_slots) =
            codesig_dimensions(code_limit);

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
        push_section_64(
            &mut out,
            b"__text",
            b"__TEXT",
            entry_vaddr,
            text_sect_size as u64,
            TEXT_SECT_OFFSET as u32,
            2,
            0,
            0,
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            0,
            0,
        );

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

        push_le_u32(&mut out, LC_SYMTAB);
        push_le_u32(&mut out, 24);
        out.extend_from_slice(&[0u8; 16]);

        push_le_u32(&mut out, LC_DYSYMTAB);
        push_le_u32(&mut out, 80);
        out.extend_from_slice(&[0u8; 72]);

        push_load_dylinker(&mut out);

        push_le_u32(&mut out, LC_MAIN);
        push_le_u32(&mut out, 24);
        push_le_u64(&mut out, TEXT_SECT_OFFSET as u64);
        push_le_u64(&mut out, 0);

        push_load_dylib(&mut out, b"/usr/lib/libSystem.B.dylib", 0x0548_0000);

        push_le_u32(&mut out, LC_CODE_SIGNATURE);
        push_le_u32(&mut out, 16);
        push_le_u32(&mut out, linkedit_fileoff as u32);
        push_le_u32(&mut out, superblob_total_len as u32);

        debug_assert_eq!(out.len(), 32 + (sizeofcmds as usize));
        debug_assert!(out.len() <= TEXT_SECT_OFFSET);

        out.resize(TEXT_SECT_OFFSET, 0);
        out.extend_from_slice(&stub);
        out.extend_from_slice(&image.code);
        out.resize(text_seg_size, 0);

        let codesig = build_adhoc_signature(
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

        Ok((
            EmittedBinary {
                target: TargetTriple::AArch64MacOS,
                bytes: out,
                entry_vaddr,
            },
            None,
        ))
    }

    /// Packages a relocated `LinkedImage` into an ad-hoc signed ARM64 Mach-O dynamic library (`.dylib`).
    pub fn emit_dylib(
        image: &LinkedImage,
        install_name: Option<&str>,
    ) -> Result<EmittedBinary, String> {
        dylib::emit_dylib(image, install_name)
    }

    /// Synthesizes the Darwin ARM64 `LC_MAIN` startup stub (`x0 = argc, x1 = argv`).
    pub(super) fn build_darwin_arm64_stub(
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

        s.emit(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
        s.emit(a64_mov_x(19, 0));
        s.emit(a64_mov_x(23, 1));

        s.emit(0x5280_0000 | ((a0 & 0xFFFF) << 5) | 20);
        s.emit(0x72A0_0000 | (((a0 >> 16) & 0xFFFF) << 5) | 20);
        s.emit(0x5280_0000 | ((a1 & 0xFFFF) << 5) | 21);
        s.emit(0x72A0_0000 | (((a1 >> 16) & 0xFFFF) << 5) | 21);

        s.cbz_x(23, L_RUN_ENTRY);
        s.emit(a64_movz_x(22, 0));

        s.bind(L_ARG_LOOP);
        s.cbnz_x(22, L_TRY_ARG2);
        s.emit(a64_cmp_imm_x(19, 2));
        s.b_cond(0xB, L_RUN_ENTRY);
        s.emit(a64_ldr_x_uoff(9, 23, 8));
        s.b(L_PARSE_PTR);

        s.bind(L_TRY_ARG2);
        s.emit(a64_cmp_imm_x(22, 1));
        s.b_cond(0x1, L_RUN_ENTRY);
        s.emit(a64_cmp_imm_x(19, 3));
        s.b_cond(0xB, L_RUN_ENTRY);
        s.emit(a64_ldr_x_uoff(9, 23, 16));

        s.bind(L_PARSE_PTR);
        s.cbz_x(9, L_NEXT_ARG);

        s.bind(L_SKIP_WS);
        s.emit(a64_ldrb_0(10, 9));
        s.cbz_w(10, L_NEXT_ARG);
        s.emit(a64_cmp_imm_w(10, 0x20));
        s.b_cond(0x8, L_CHECK_SIGN);
        s.emit(a64_add_imm_x(9, 9, 1));
        s.b(L_SKIP_WS);

        s.bind(L_CHECK_SIGN);
        s.emit(a64_movz_x(11, 0));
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
        s.emit(a64_movz_w(12, 0));
        s.emit(a64_movz_x(13, 0));
        s.emit(a64_movz_w(14, 10));

        s.bind(L_DIGIT_LOOP);
        s.emit(a64_ldrb_0(10, 9));
        s.emit(a64_sub_imm_w(10, 10, b'0' as u32));
        s.emit(a64_cmp_imm_w(10, 9));
        s.b_cond(0x8, L_COMMIT_ARG);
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
        s.emit(0);
        s.emit(a64_movz_x(16, 1));
        s.emit(0xD400_1001);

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
