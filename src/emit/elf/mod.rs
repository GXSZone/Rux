//! Linux x86_64 and AArch64 ELF64 executable emitter.
//!
//! Preserves a zero-bloat 120-byte header single-`PT_LOAD` static `ET_EXEC` fast path
//! when `ext_dyn_imports`, `rw_data`, `bss_size`, and `exports` are empty, and emits
//! full dynamic `PT_INTERP` / `PT_DYNAMIC` / `.rela.plt` / `.plt` / `.got.plt` images
//! when dynamic linking or RW data is required.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::link::LinkedImage`
//! (plus parent `EmittedBinary`), maintaining zero cross-coupling with sibling `emit` backends.

pub mod dwarf;
mod dyn_elf;
mod dyn_so;
mod tables;

#[cfg(test)]
mod tests;

use crate::core::TargetTriple;
use crate::link::LinkedImage;

use super::{ContainerBreakdown, EmittedBinary};
use tables::{
    write_ehdr, write_phdr, BASE_VADDR, EM_AARCH64, EM_X86_64, HEADER_TOTAL_SIZE, PF_R, PF_X,
    PT_LOAD,
};

pub struct ElfEmitter;

impl ElfEmitter {
    /// Returns true when `image` needs zero dynamic tables, RW `.data`/`.bss`, or exports.
    #[inline]
    fn has_static_layout(image: &LinkedImage) -> bool {
        image.ext_dyn_imports.is_empty()
            && image.rw_data.is_empty()
            && image.bss_size == 0
            && image.exports.is_empty()
    }

    /// Returns true when `image` needs zero dynamic tables, RW `.data`/`.bss`, exports, or DWARF sections.
    #[inline]
    fn is_static_fast_path(image: &LinkedImage) -> bool {
        Self::has_static_layout(image) && image.debug_info.is_none()
    }

    /// Returns the exact ELF64 container byte breakdown for `image`.
    pub fn breakdown(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
        if !image.code.is_empty() && image.entry_offset >= image.code.len() {
            return Err(format!(
                "Entry offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }
        let stub = match image.target {
            TargetTriple::X86_64Linux => Self::build_x86_64_start_stub(image.entry_offset, 0, 0)?,
            TargetTriple::AArch64Linux => Self::build_aarch64_start_stub(image.entry_offset, 0, 0)?,
            other => {
                return Err(format!(
                    "ElfEmitter requires `x86_64-linux` or `aarch64-linux`, got `{}`",
                    other.as_str()
                ));
            }
        };
        if image.debug_info.is_some() {
            let bin = Self::emit(image, 0, 0)?;
            let header_bytes = if Self::has_static_layout(image) {
                HEADER_TOTAL_SIZE
            } else {
                let has_dyn = !image.ext_dyn_imports.is_empty() || !image.exports.is_empty();
                let phnum = if has_dyn { 5 } else { 2 };
                tables::EHDR_SIZE + phnum * tables::PHDR_SIZE
            };
            return Ok(ContainerBreakdown {
                target: image.target,
                header_bytes,
                startup_stub_bytes: stub.len(),
                text_section_raw: stub.len() + image.code.len(),
                idata_section_raw: 0,
                idata_payload_bytes: 0,
                rodata_bytes: image.sections.rodata_bytes,
                linkedit_bytes: 0,
                total_bytes: bin.bytes.len(),
                active_imports: Vec::new(),
            });
        }
        if !Self::is_static_fast_path(image) {
            return dyn_elf::dynamic_breakdown(image, &stub);
        }
        let startup_stub_bytes = stub.len();
        let text_section_raw = startup_stub_bytes + image.code.len();
        let total_bytes = HEADER_TOTAL_SIZE + text_section_raw;
        Ok(ContainerBreakdown {
            target: image.target,
            header_bytes: HEADER_TOTAL_SIZE,
            startup_stub_bytes,
            text_section_raw,
            idata_section_raw: 0,
            idata_payload_bytes: 0,
            rodata_bytes: image.sections.rodata_bytes,
            linkedit_bytes: 0,
            total_bytes,
            active_imports: Vec::new(),
        })
    }

    /// Packages a relocated `LinkedImage` into a Linux ELF64 executable.
    ///
    /// - Fast path (zero dynamic imports, RW data, BSS, or exports): emits a zero-libc
    ///   120-byte header single-`PT_LOAD` static `ET_EXEC` at `0x400078`.
    /// - Dynamic/RW path: delegates to `dyn_elf::emit_dynamic`.
    pub fn emit(image: &LinkedImage, arg0: i32, arg1: i32) -> Result<EmittedBinary, String> {
        if !image.code.is_empty() && image.entry_offset >= image.code.len() {
            return Err(format!(
                "Entry offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }

        let (e_machine, p_align, stub) = match image.target {
            TargetTriple::X86_64Linux => {
                let stub = Self::build_x86_64_start_stub(image.entry_offset, arg0, arg1)?;
                (EM_X86_64, 0x1000u64, stub)
            }
            TargetTriple::AArch64Linux => {
                let stub = Self::build_aarch64_start_stub(image.entry_offset, arg0, arg1)?;
                // 64KB segment alignment supports 4KB, 16KB, and 64KB ARM64 Linux kernel page sizes.
                (EM_AARCH64, 0x1_0000u64, stub)
            }
            other => {
                return Err(format!(
                    "ElfEmitter requires `x86_64-linux` or `aarch64-linux`, got `{}`",
                    other.as_str()
                ));
            }
        };
        if let Some(debug_info) = image.debug_info.as_ref() {
            return if Self::has_static_layout(image) {
                dwarf::emit_static_debug_elf(image, debug_info, e_machine, p_align, &stub)
            } else {
                let base_bin = dyn_elf::emit_dynamic(image, &stub)?;
                dwarf::append_debug_sections_to_elf(image, debug_info, base_bin, stub.len())
            };
        }
        if !Self::is_static_fast_path(image) {
            return dyn_elf::emit_dynamic(image, &stub);
        }

        let entry_vaddr = BASE_VADDR + (HEADER_TOTAL_SIZE as u64);
        let total_size = HEADER_TOTAL_SIZE + stub.len() + image.code.len();

        let mut out = Vec::with_capacity(total_size);
        write_ehdr(&mut out, e_machine, entry_vaddr, 1);
        write_phdr(
            &mut out,
            PT_LOAD,
            PF_R | PF_X,
            0,
            BASE_VADDR,
            total_size as u64,
            total_size as u64,
            p_align,
        );
        debug_assert_eq!(out.len(), HEADER_TOTAL_SIZE);

        out.extend_from_slice(&stub);
        out.extend_from_slice(&image.code);
        debug_assert_eq!(out.len(), total_size);

        Ok(EmittedBinary {
            target: image.target,
            bytes: out,
            entry_vaddr,
        })
    }

    /// Packages a relocated `LinkedImage` into a PIC Linux ELF64 shared object (`.so`).
    pub fn emit_shared(image: &LinkedImage) -> Result<EmittedBinary, String> {
        dyn_so::emit_shared(image)
    }

    /// Synthesizes the Linux x86_64 SysV `_start` stub with `argc`/`argv[1..=2]` integer parsing.
    pub(super) fn build_x86_64_start_stub(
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

        let mut a = X64ElfStub::new();

        // Preserve initial kernel stack pointer in rbp before 16-byte stack alignment
        a.emit(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
        a.emit(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16

        // Load compile-time default (arg0, arg1) into r12d, r13d
        a.emit(&[0x41, 0xBC]);
        a.emit(&arg0.to_le_bytes());
        a.emit(&[0x41, 0xBD]);
        a.emit(&arg1.to_le_bytes());

        // rbx = argc = [rbp], edi = arg_idx = 0
        a.emit(&[0x48, 0x8B, 0x5D, 0x00]); // mov rbx, [rbp]
        a.emit(&[0x31, 0xFF]); // xor edi, edi

        a.bind(L_ARG_LOOP);
        a.emit(&[0x85, 0xFF]); // test edi, edi
        a.jcc8(0x75, L_TRY_ARG2);
        a.emit(&[0x48, 0x83, 0xFB, 0x02]); // cmp rbx, 2
        a.jcc32(0x2, L_RUN_ENTRY); // jb L_RUN_ENTRY
        a.emit(&[0x48, 0x8B, 0x75, 0x10]); // mov rsi, [rbp + 16] (argv[1])
        a.jcc8(0xEB, L_PARSE_PTR);

        a.bind(L_TRY_ARG2);
        a.emit(&[0x83, 0xFF, 0x01]); // cmp edi, 1
        a.jcc32(0x5, L_RUN_ENTRY); // jne L_RUN_ENTRY
        a.emit(&[0x48, 0x83, 0xFB, 0x03]); // cmp rbx, 3
        a.jcc32(0x2, L_RUN_ENTRY); // jb L_RUN_ENTRY
        a.emit(&[0x48, 0x8B, 0x75, 0x18]); // mov rsi, [rbp + 24] (argv[2])

        a.bind(L_PARSE_PTR);
        a.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
        a.jcc8(0x74, L_NEXT_ARG);

        a.bind(L_SKIP_WS);
        a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
        a.emit(&[0x84, 0xC0]); // test al, al
        a.jcc8(0x74, L_NEXT_ARG);
        a.emit(&[0x3C, 0x20]); // cmp al, ' '
        a.jcc8(0x77, L_CHECK_SIGN); // ja L_CHECK_SIGN
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        a.jcc8(0xEB, L_SKIP_WS);

        a.bind(L_CHECK_SIGN);
        a.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (neg_flag)
        a.emit(&[0x3C, b'-']);
        a.jcc8(0x75, L_CHECK_PLUS);
        a.emit(&[0x41, 0xB8, 1, 0, 0, 0]); // mov r8d, 1
        a.emit(&[0x48, 0xFF, 0xC6]);
        a.jcc8(0xEB, L_DIGITS_INIT);

        a.bind(L_CHECK_PLUS);
        a.emit(&[0x3C, b'+']);
        a.jcc8(0x75, L_DIGITS_INIT);
        a.emit(&[0x48, 0xFF, 0xC6]);

        a.bind(L_DIGITS_INIT);
        a.emit(&[0x31, 0xC9]); // xor ecx, ecx (acc)
        a.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (digit_count)

        a.bind(L_DIGIT_LOOP);
        a.emit(&[0x0F, 0xB6, 0x06]);
        a.emit(&[0x83, 0xE8, b'0']);
        a.emit(&[0x83, 0xF8, 0x09]);
        a.jcc8(0x77, L_COMMIT_ARG);
        a.emit(&[0x6B, 0xC9, 0x0A]); // imul ecx, ecx, 10
        a.emit(&[0x01, 0xC1]); // add ecx, eax
        a.emit(&[0x41, 0xFF, 0xC1]); // inc r9d
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        a.jcc8(0xEB, L_DIGIT_LOOP);

        a.bind(L_COMMIT_ARG);
        a.emit(&[0x45, 0x85, 0xC9]); // test r9d, r9d
        a.jcc8(0x74, L_NEXT_ARG);
        a.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
        a.jcc8(0x74, L_STORE_ARG);
        a.emit(&[0xF7, 0xD9]); // neg ecx

        a.bind(L_STORE_ARG);
        a.emit(&[0x85, 0xFF]); // test edi, edi
        a.jcc8(0x75, L_STORE_ARG1);
        a.emit(&[0x41, 0x89, 0xCC]); // mov r12d, ecx
        a.jcc8(0xEB, L_NEXT_ARG);

        a.bind(L_STORE_ARG1);
        a.emit(&[0x41, 0x89, 0xCD]); // mov r13d, ecx

        a.bind(L_NEXT_ARG);
        a.emit(&[0xFF, 0xC7]); // inc edi
        a.jmp32(L_ARG_LOOP);

        a.bind(L_RUN_ENTRY);
        a.emit(&[0x44, 0x89, 0xE7]); // mov edi, r12d
        a.emit(&[0x44, 0x89, 0xEE]); // mov esi, r13d
        a.emit(&[0xE8]);
        let call_rel_pos = a.pos();
        a.emit(&[0, 0, 0, 0]);
        a.emit(&[0x89, 0xC7]); // mov edi, eax
        a.emit(&[0xB8, 60, 0, 0, 0]); // mov eax, 60 (SYS_exit)
        a.emit(&[0x0F, 0x05]); // syscall

        let mut stub = a.finish();
        let stub_len = stub.len();
        let rel = i32::try_from((stub_len + entry_offset) as i64 - (call_rel_pos + 4) as i64)
            .map_err(|_| "ELF64 x86_64 entry call rel32 overflow".to_string())?;
        stub[call_rel_pos..call_rel_pos + 4].copy_from_slice(&rel.to_le_bytes());
        Ok(stub)
    }

    /// Synthesizes the Linux AArch64 AAPCS64 `_start` stub with `argc`/`argv[1..=2]` integer parsing.
    pub(super) fn build_aarch64_start_stub(
        entry_offset: usize,
        arg0: i32,
        arg1: i32,
    ) -> Result<Vec<u8>, String> {
        if entry_offset % 4 != 0 {
            return Err(format!(
                "AArch64 entry_offset ({}) must be 4-byte aligned",
                entry_offset
            ));
        }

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
        let mut s = A64ElfStub::new();

        // Load compile-time defaults into w20 (arg0) and w21 (arg1)
        s.emit(0x5280_0000 | ((a0 & 0xFFFF) << 5) | 20);
        s.emit(0x72A0_0000 | (((a0 >> 16) & 0xFFFF) << 5) | 20);
        s.emit(0x5280_0000 | ((a1 & 0xFFFF) << 5) | 21);
        s.emit(0x72A0_0000 | (((a1 >> 16) & 0xFFFF) << 5) | 21);

        // x19 = argc = [sp, #0], x22 = arg_idx = 0
        s.emit(a64_ldr_x_uoff(19, 31, 0));
        s.emit(a64_movz_x(22, 0));

        s.bind(L_ARG_LOOP);
        s.cbnz_x(22, L_TRY_ARG2);
        s.emit(a64_cmp_imm_x(19, 2));
        s.b_cond(0xB, L_RUN_ENTRY); // b.lt L_RUN_ENTRY
        s.emit(a64_ldr_x_uoff(9, 31, 16)); // x9 = argv[1]
        s.b(L_PARSE_PTR);

        s.bind(L_TRY_ARG2);
        s.emit(a64_cmp_imm_x(22, 1));
        s.b_cond(0x1, L_RUN_ENTRY); // b.ne L_RUN_ENTRY
        s.emit(a64_cmp_imm_x(19, 3));
        s.b_cond(0xB, L_RUN_ENTRY); // b.lt L_RUN_ENTRY
        s.emit(a64_ldr_x_uoff(9, 31, 24)); // x9 = argv[2]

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
        s.b_cond(0x1, L_CHECK_PLUS); // b.ne L_CHECK_PLUS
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
        s.emit(a64_madd_w(12, 12, 14, 10)); // w12 = w10 + w12 * 10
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
        s.emit(a64_movz_x(8, 93)); // SYS_exit = 93
        s.emit(0xD400_0001); // svc #0

        let mut stub = s.finish();
        let branch_delta = (stub.len() + entry_offset) as i64 - (bl_pos as i64);
        if !(-(1 << 27)..(1 << 27)).contains(&branch_delta) {
            return Err("ELF64 AArch64 BL entry displacement out of +-128MB range".to_string());
        }
        let imm26 = ((branch_delta >> 2) as u32) & 0x03FF_FFFF;
        let bl_inst = 0x9400_0000 | imm26;
        stub[bl_pos..bl_pos + 4].copy_from_slice(&bl_inst.to_le_bytes());
        Ok(stub)
    }
}

struct X64ElfStub {
    buf: Vec<u8>,
    labels: [Option<usize>; 16],
    fix8: Vec<(usize, u8)>,
    fix32: Vec<(usize, u8)>,
}

impl X64ElfStub {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(192),
            labels: [None; 16],
            fix8: Vec::new(),
            fix32: Vec::new(),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    fn bind(&mut self, label: u8) {
        self.labels[label as usize] = Some(self.buf.len());
    }

    #[inline]
    fn jcc8(&mut self, opcode: u8, label: u8) {
        self.buf.push(opcode);
        self.fix8.push((self.buf.len(), label));
        self.buf.push(0);
    }

    #[inline]
    fn jcc32(&mut self, cc: u8, label: u8) {
        self.buf.push(0x0F);
        self.buf.push(0x80 | (cc & 0x0F));
        self.fix32.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    #[inline]
    fn jmp32(&mut self, label: u8) {
        self.buf.push(0xE9);
        self.fix32.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    fn finish(mut self) -> Vec<u8> {
        for (disp_pos, label) in self.fix8 {
            let target = self.labels[label as usize].expect("unbound ELF x64 rel8 label");
            let delta = (target as isize) - ((disp_pos + 1) as isize);
            debug_assert!((-128..=127).contains(&delta), "ELF x64 rel8 overflow");
            self.buf[disp_pos] = delta as i8 as u8;
        }
        for (disp_pos, label) in self.fix32 {
            let target = self.labels[label as usize].expect("unbound ELF x64 rel32 label");
            let delta = (target as isize) - ((disp_pos + 4) as isize);
            self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
        }
        self.buf
    }
}

#[derive(Clone, Copy)]
enum A64ElfFix {
    B,
    BCond(u8),
    CbzX(u32),
    CbnzX(u32),
    CbzW(u32),
}

struct A64ElfStub {
    buf: Vec<u8>,
    labels: [Option<usize>; 16],
    fixups: Vec<(usize, u8, A64ElfFix)>,
}

impl A64ElfStub {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(224),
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
        self.fixups.push((self.buf.len(), label, A64ElfFix::B));
        self.emit(0);
    }

    #[inline]
    fn b_cond(&mut self, cond: u8, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64ElfFix::BCond(cond)));
        self.emit(0);
    }

    #[inline]
    fn cbz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64ElfFix::CbzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn cbnz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64ElfFix::CbnzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn cbz_w(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64ElfFix::CbzW(rt)));
        self.emit(0);
    }

    fn finish(mut self) -> Vec<u8> {
        for (pos, label, kind) in self.fixups {
            let target = self.labels[label as usize].expect("unbound ELF AArch64 label");
            let words = (((target as isize) - (pos as isize)) / 4) as i32;
            let inst = match kind {
                A64ElfFix::B => 0x1400_0000 | ((words as u32) & 0x03FF_FFFF),
                A64ElfFix::BCond(c) => {
                    0x5400_0000 | (((words as u32) & 0x7FFFF) << 5) | ((c as u32) & 0xF)
                }
                A64ElfFix::CbzX(rt) => {
                    0xB400_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
                A64ElfFix::CbnzX(rt) => {
                    0xB500_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
                A64ElfFix::CbzW(rt) => {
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
