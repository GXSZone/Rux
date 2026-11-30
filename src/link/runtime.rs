//! Zero-CRT native runtime machine-code synthesizer for console and OS primitives.
//!
//! Synthesizes position-independent / IAT-patched native subroutines on demand for:
//! - `X86_64Windows` (Win64 ABI via `KERNEL32.dll` IAT slots)
//! - `X86_64Linux` (SysV AMD64 ABI via direct `syscall`)
//! - `AArch64Linux` (AAPCS64 ABI via direct `svc #0`)
//! - `AArch64MacOS` (Darwin ARM64 ABI via direct `svc #0x80`)
//! - `HostJit` (in-memory trampolines targeting `HostRuntimeCallbacks`)
//!
//! Strictly enforces W^X invariants: all temporary buffers and output pointers
//! (`bytes_written`, `bytes_read`, single-byte read slots, integer formatting buffers)
//! reside exclusively in stack frames (`rsp` / `sp`), never mutating `.text`.

use crate::core::{AbiKind, IsaKind, TargetTriple};
use crate::link::{HostRuntimeCallbacks, IatPatch, Win64Import};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RuntimeNeeds {
    console_io: bool,
    fs_write: bool,
    fs_size: bool,
    fs_read_byte: bool,
    os_alloc_page: bool,
    vec_grow: bool,
    vec_free: bool,
}

impl RuntimeNeeds {
    #[inline]
    pub(super) const fn new(
        console_io: bool,
        fs_write: bool,
        fs_size: bool,
        fs_read_byte: bool,
        os_alloc_page: bool,
        vec_grow: bool,
        vec_free: bool,
    ) -> Self {
        Self {
            console_io,
            fs_write,
            fs_size,
            fs_read_byte,
            os_alloc_page,
            vec_grow,
            vec_free,
        }
    }

    #[inline]
    pub(super) const fn has_console_io(self) -> bool {
        self.console_io
    }

    #[inline]
    pub(super) const fn has_sys_io(self) -> bool {
        self.fs_write
            || self.fs_size
            || self.fs_read_byte
            || self.os_alloc_page
            || self.vec_grow
            || self.vec_free
    }
}

#[derive(Clone, Copy)]
pub(super) enum RuntimeKind {
    Standalone,
    HostJit(HostRuntimeCallbacks),
}

#[derive(Default)]
pub(super) struct SynthesizedRuntime {
    print_str: Option<usize>,
    print_i32: Option<usize>,
    print_i32_ln: Option<usize>,
    fs_write: Option<usize>,
    fs_size: Option<usize>,
    fs_read_byte: Option<usize>,
    os_alloc_page: Option<usize>,
    vec_grow: Option<usize>,
    vec_free: Option<usize>,
}

impl SynthesizedRuntime {
    pub(super) fn synthesize(
        code: &mut Vec<u8>,
        target: TargetTriple,
        kind: RuntimeKind,
        needs: RuntimeNeeds,
        win64_iat_patches: &mut Vec<IatPatch>,
        symbol_offsets: &mut HashMap<String, usize>,
    ) -> Result<Self, String> {
        let mut rt = Self::default();
        let fn_align = match target.isa() {
            IsaKind::X86_64 => 1,
            IsaKind::AArch64 => 4,
        };

        if needs.console_io {
            align_buf(code, fn_align);
            let (p_str, p_i32, p_ln) = match kind {
                RuntimeKind::Standalone => {
                    synthesize_standalone_console(code, target, win64_iat_patches)
                }
                RuntimeKind::HostJit(cb) => {
                    if cb.print_str_fn == 0 || cb.print_i32_fn == 0 {
                        return Err(
                            "HostRuntimeCallbacks missing console print callback pointers"
                                .to_string(),
                        );
                    }
                    synthesize_jit_console(code, target, cb)
                }
            };
            symbol_offsets.insert("__zg_rt_print_str".to_string(), p_str);
            symbol_offsets.insert("__zg_rt_print_i32".to_string(), p_i32);
            symbol_offsets.insert("__zg_rt_print_i32_ln".to_string(), p_ln);
            rt.print_str = Some(p_str);
            rt.print_i32 = Some(p_i32);
            rt.print_i32_ln = Some(p_ln);
        }

        if needs.fs_write {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => emit_win64_fs_write(code, win64_iat_patches),
                    TargetTriple::X86_64Linux => emit_linux_x64_fs_write(code),
                    TargetTriple::AArch64Linux => emit_aarch64_fs_write(code, false),
                    TargetTriple::AArch64MacOS => emit_aarch64_fs_write(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.fs_write_fn, "fs_write_fn")?;
                    emit_jit_direct_bridge(code, target, cb.fs_write_fn as u64)
                }
            };
            symbol_offsets.insert("__zg_rt_fs_write".to_string(), off);
            rt.fs_write = Some(off);
        }

        if needs.fs_size {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => emit_win64_fs_size(code, win64_iat_patches),
                    TargetTriple::X86_64Linux => emit_linux_x64_fs_size(code),
                    TargetTriple::AArch64Linux => emit_aarch64_fs_size(code, false),
                    TargetTriple::AArch64MacOS => emit_aarch64_fs_size(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.fs_size_fn, "fs_size_fn")?;
                    emit_jit_direct_bridge(code, target, cb.fs_size_fn as u64)
                }
            };
            symbol_offsets.insert("__zg_rt_fs_size".to_string(), off);
            rt.fs_size = Some(off);
        }

        if needs.fs_read_byte {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => emit_win64_fs_read_byte(code, win64_iat_patches),
                    TargetTriple::X86_64Linux => emit_linux_x64_fs_read_byte(code),
                    TargetTriple::AArch64Linux => emit_aarch64_fs_read_byte(code, false),
                    TargetTriple::AArch64MacOS => emit_aarch64_fs_read_byte(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.fs_read_byte_fn, "fs_read_byte_fn")?;
                    emit_jit_direct_bridge(code, target, cb.fs_read_byte_fn as u64)
                }
            };
            symbol_offsets.insert("__zg_rt_fs_read_byte".to_string(), off);
            rt.fs_read_byte = Some(off);
        }

        if needs.os_alloc_page {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => {
                        emit_win64_os_alloc_page(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => emit_linux_x64_os_alloc_page(code),
                    TargetTriple::AArch64Linux => emit_aarch64_os_alloc_page(code, false),
                    TargetTriple::AArch64MacOS => emit_aarch64_os_alloc_page(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.os_alloc_page_fn, "os_alloc_page_fn")?;
                    emit_jit_direct_bridge(code, target, cb.os_alloc_page_fn as u64)
                }
            };
            symbol_offsets.insert("__zg_rt_os_alloc_page".to_string(), off);
            rt.os_alloc_page = Some(off);
        }

        if needs.vec_grow {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => emit_win64_vec_grow(code, win64_iat_patches),
                    TargetTriple::X86_64Linux => emit_linux_x64_vec_grow(code),
                    TargetTriple::AArch64Linux => emit_aarch64_vec_grow(code, false),
                    TargetTriple::AArch64MacOS => emit_aarch64_vec_grow(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.vec_grow_fn, "vec_grow_fn")?;
                    emit_jit_direct_bridge(code, target, cb.vec_grow_fn as u64)
                }
            };
            symbol_offsets.insert("__rux_rt_vec_grow".to_string(), off);
            rt.vec_grow = Some(off);
        }

        if needs.vec_free {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => emit_win64_vec_free(code, win64_iat_patches),
                    TargetTriple::X86_64Linux => emit_linux_x64_vec_free(code),
                    TargetTriple::AArch64Linux => emit_aarch64_vec_free(code, false),
                    TargetTriple::AArch64MacOS => emit_aarch64_vec_free(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.vec_free_fn, "vec_free_fn")?;
                    emit_jit_direct_bridge(code, target, cb.vec_free_fn as u64)
                }
            };
            symbol_offsets.insert("__rux_rt_vec_free".to_string(), off);
            rt.vec_free = Some(off);
        }

        Ok(rt)
    }

    pub(super) fn print_str(&self) -> Result<usize, String> {
        self.print_str
            .ok_or_else(|| "Missing runtime print_str stub".to_string())
    }

    pub(super) fn print_i32(&self) -> Result<usize, String> {
        self.print_i32
            .ok_or_else(|| "Missing runtime print_i32 stub".to_string())
    }

    pub(super) fn print_i32_ln(&self) -> Result<usize, String> {
        self.print_i32_ln
            .ok_or_else(|| "Missing runtime print_i32_ln stub".to_string())
    }

    pub(super) fn fs_write(&self) -> Result<usize, String> {
        self.fs_write
            .ok_or_else(|| "Missing runtime fs_write stub".to_string())
    }

    pub(super) fn fs_size(&self) -> Result<usize, String> {
        self.fs_size
            .ok_or_else(|| "Missing runtime fs_size stub".to_string())
    }

    pub(super) fn fs_read_byte(&self) -> Result<usize, String> {
        self.fs_read_byte
            .ok_or_else(|| "Missing runtime fs_read_byte stub".to_string())
    }

    pub(super) fn os_alloc_page(&self) -> Result<usize, String> {
        self.os_alloc_page
            .ok_or_else(|| "Missing runtime os_alloc_page stub".to_string())
    }

    pub(super) fn vec_grow(&self) -> Result<usize, String> {
        self.vec_grow
            .ok_or_else(|| "Missing runtime vec_grow stub".to_string())
    }

    pub(super) fn vec_free(&self) -> Result<usize, String> {
        self.vec_free
            .ok_or_else(|| "Missing runtime vec_free stub".to_string())
    }
}

#[inline]
fn require_jit_fn(addr: usize, name: &str) -> Result<(), String> {
    if addr == 0 {
        Err(format!(
            "HostRuntimeCallbacks::{} is null (use StaticLinker::link_host_jit with JitExecutor::host_callbacks())",
            name
        ))
    } else {
        Ok(())
    }
}

#[inline]
fn align_buf(code: &mut Vec<u8>, align: usize) {
    let step = align.max(1);
    if !code.is_empty() {
        let rem = code.len() % step;
        if rem != 0 {
            code.resize(code.len() + (step - rem), 0);
        }
    }
}

// ============================================================================
// Local Label Fixup Assemblers (eliminating manual branch-offset arithmetic)
// ============================================================================

struct X64Stub {
    buf: Vec<u8>,
    labels: [Option<usize>; 8],
    fixups: Vec<(usize, u8)>,
    iat_relocs: Vec<(usize, Win64Import)>,
}

impl X64Stub {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
            labels: [None; 8],
            fixups: Vec::new(),
            iat_relocs: Vec::new(),
        }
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
        if opcode == 0xEB {
            self.buf.push(0xE9);
        } else {
            debug_assert!((0x70..=0x7F).contains(&opcode), "unexpected x86 jcc opcode");
            self.buf.push(0x0F);
            self.buf.push(opcode + 0x10);
        }
        self.fixups.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    #[inline]
    fn call_rel32_to_image(&mut self, current_code_base: usize, target_offset_in_code: usize) {
        let next_ip_in_code = (current_code_base + self.buf.len() + 5) as i64;
        let rel32 = (target_offset_in_code as i64 - next_ip_in_code) as i32;
        self.buf.push(0xE8);
        self.buf.extend_from_slice(&rel32.to_le_bytes());
    }

    #[inline]
    fn call_iat(&mut self, import: Win64Import) {
        self.buf.extend_from_slice(&[0xFF, 0x15]);
        self.iat_relocs.push((self.buf.len(), import));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    fn append_to(mut self, code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
        for (disp_pos, label) in self.fixups {
            let target = self.labels[label as usize].expect("unbound x86_64 label");
            let delta = (target as isize) - ((disp_pos + 4) as isize);
            self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
        }
        let base = code.len();
        for (disp_rel, import) in self.iat_relocs {
            iat_patches.push(IatPatch {
                disp32_offset_in_code: base + disp_rel,
                import,
            });
        }
        code.extend_from_slice(&self.buf);
        base
    }
}

#[derive(Clone, Copy)]
enum A64FixKind {
    B,
    BCond(u8),
    CbzX(u32),
    CbnzX(u32),
}

struct A64Stub {
    buf: Vec<u8>,
    labels: [Option<usize>; 8],
    fixups: Vec<(usize, u8, A64FixKind)>,
}

impl A64Stub {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
            labels: [None; 8],
            fixups: Vec::new(),
        }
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
        self.fixups.push((self.buf.len(), label, A64FixKind::B));
        self.emit(0);
    }

    #[inline]
    fn b_cond(&mut self, cond: u8, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64FixKind::BCond(cond)));
        self.emit(0);
    }

    #[inline]
    fn cbz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64FixKind::CbzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn cbnz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64FixKind::CbnzX(rt)));
        self.emit(0);
    }

    fn append_to(mut self, code: &mut Vec<u8>) -> usize {
        align_buf(code, 4);
        for (pos, label, kind) in self.fixups {
            let target = self.labels[label as usize].expect("unbound AArch64 label");
            let words = (((target as isize) - (pos as isize)) / 4) as i32;
            let inst = match kind {
                A64FixKind::B => 0x1400_0000 | ((words as u32) & 0x03FF_FFFF),
                A64FixKind::BCond(c) => {
                    0x5400_0000 | (((words as u32) & 0x7FFFF) << 5) | ((c as u32) & 0xF)
                }
                A64FixKind::CbzX(rt) => {
                    0xB400_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
                A64FixKind::CbnzX(rt) => {
                    0xB500_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
                }
            };
            self.buf[pos..pos + 4].copy_from_slice(&inst.to_le_bytes());
        }
        let base = code.len();
        code.extend_from_slice(&self.buf);
        base
    }
}

// ============================================================================
// Console Subroutines (`print_str`, `print_i32`, `print_i32_ln`)
// ============================================================================

fn synthesize_standalone_console(
    code: &mut Vec<u8>,
    target: TargetTriple,
    win64_iat_patches: &mut Vec<IatPatch>,
) -> (usize, usize, usize) {
    match target {
        TargetTriple::X86_64Windows => {
            let p_str = emit_win64_print_str(code, win64_iat_patches);
            let p_i32 = emit_x86_64_print_i32(code, AbiKind::Win64, false, p_str);
            let p_ln = emit_x86_64_print_i32(code, AbiKind::Win64, true, p_str);
            (p_str, p_i32, p_ln)
        }
        TargetTriple::X86_64Linux => {
            let p_str = emit_linux_x64_print_str(code);
            let p_i32 = emit_x86_64_print_i32(code, AbiKind::SysV64, false, p_str);
            let p_ln = emit_x86_64_print_i32(code, AbiKind::SysV64, true, p_str);
            (p_str, p_i32, p_ln)
        }
        TargetTriple::AArch64Linux => {
            let p_str = emit_aarch64_print_str(code, false);
            let p_i32 = emit_aarch64_print_i32(code, false, false);
            let p_ln = emit_aarch64_print_i32(code, true, false);
            (p_str, p_i32, p_ln)
        }
        TargetTriple::AArch64MacOS => {
            let p_str = emit_aarch64_print_str(code, true);
            let p_i32 = emit_aarch64_print_i32(code, false, true);
            let p_ln = emit_aarch64_print_i32(code, true, true);
            (p_str, p_i32, p_ln)
        }
    }
}

fn emit_win64_print_str(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    let mut s = X64Stub::new();
    // push rsi; push rdi; sub rsp, 0x38 (16B aligned: 8 + 16 + 56 = 80)
    s.emit(&[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38]);
    // test edx, edx; jz .done
    s.emit(&[0x85, 0xD2]);
    s.jcc8(0x74, 0);

    // mov rsi, rcx; mov rdi, rdx
    s.emit(&[0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7]);
    // push -11; pop rcx (STD_OUTPUT_HANDLE)
    s.emit(&[0x6A, 0xF5, 0x59]);
    s.call_iat(Win64Import::GetStdHandle);

    // mov rcx, rax; mov rdx, rsi; mov r8d, edi; lea r9, [rsp + 0x28]
    s.emit(&[
        0x48, 0x89, 0xC1, 0x48, 0x89, 0xF2, 0x41, 0x89, 0xF8, 0x4C, 0x8D, 0x4C, 0x24, 0x28,
    ]);
    // xor eax, eax; mov [rsp+0x20], rax
    s.emit(&[0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x20]);
    s.call_iat(Win64Import::WriteFile);

    s.bind(0);
    // add rsp, 0x38; pop rdi; pop rsi; ret
    s.emit(&[0x48, 0x83, 0xC4, 0x38, 0x5F, 0x5E, 0xC3]);
    s.append_to(code, iat_patches)
}

fn emit_linux_x64_print_str(code: &mut Vec<u8>) -> usize {
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // test rsi, rsi; jz .done
    s.emit(&[0x48, 0x85, 0xF6]);
    s.jcc8(0x74, 0);
    s.emit(&[
        0x48, 0x89, 0xF2, // mov rdx, rsi
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (SYS_write)
        0x0F, 0x05, // syscall
    ]);
    s.bind(0);
    s.emit(&[0xC3]);
    s.append_to(code, &mut dummy)
}

fn emit_x86_64_print_i32(
    code: &mut Vec<u8>,
    abi: AbiKind,
    newline: bool,
    print_str_offset: usize,
) -> usize {
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // sub rsp, 0x48 (stack buffer at [rsp + 0x20..0x40])
    s.emit(&[0x48, 0x83, 0xEC, 0x48]);
    match abi {
        AbiKind::Win64 => s.emit(&[0x48, 0x63, 0xC1]), // movsxd rax, ecx
        _ => s.emit(&[0x48, 0x63, 0xC7]),              // movsxd rax, edi
    }
    // lea r8, [rsp + 0x40]
    s.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x40]);
    if newline {
        s.emit(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'\n']);
    }
    // xor r9d, r9d; test rax, rax; jns .non_neg
    s.emit(&[0x45, 0x31, 0xC9, 0x48, 0x85, 0xC0]);
    s.jcc8(0x79, 0);
    // neg rax; inc r9d
    s.emit(&[0x48, 0xF7, 0xD8, 0x41, 0xFF, 0xC1]);
    s.bind(0);

    // push 10; pop rcx
    s.emit(&[0x6A, 0x0A, 0x59]);
    s.bind(1);
    s.emit(&[
        0x31, 0xD2, // xor edx, edx
        0x48, 0xF7, 0xF1, // div rcx
        0x80, 0xC2, b'0', // add dl, '0'
        0x49, 0xFF, 0xC8, // dec r8
        0x41, 0x88, 0x10, // mov [r8], dl
        0x48, 0x85, 0xC0, // test rax, rax
    ]);
    s.jcc8(0x75, 1);

    // test r9d, r9d; jz .after_sign
    s.emit(&[0x45, 0x85, 0xC9]);
    s.jcc8(0x74, 2);
    s.emit(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'-']);
    s.bind(2);

    // lea rax, [rsp + 0x40]; sub rax, r8
    s.emit(&[0x48, 0x8D, 0x44, 0x24, 0x40, 0x4C, 0x29, 0xC0]);
    match abi {
        AbiKind::Win64 => {
            s.emit(&[0x4C, 0x89, 0xC1, 0x48, 0x89, 0xC2]); // mov rcx, r8; mov rdx, rax
            s.call_rel32_to_image(code.len(), print_str_offset);
        }
        _ => {
            s.emit(&[
                0x48, 0x89, 0xC2, // mov rdx, rax
                0x4C, 0x89, 0xC6, // mov rsi, r8
                0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
                0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                0x0F, 0x05, // syscall
            ]);
        }
    }
    s.emit(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);
    s.append_to(code, &mut dummy)
}

fn emit_aarch64_print_str(code: &mut Vec<u8>, is_macos: bool) -> usize {
    let mut s = A64Stub::new();
    s.cbz_x(1, 0);
    s.emit(a64_mov_x(2, 1));
    s.emit(a64_mov_x(1, 0));
    s.emit(a64_movz_x(0, 1));
    emit_a64_syscall(&mut s, is_macos, 64, 4);
    s.bind(0);
    s.emit(a64_ret());
    s.append_to(code)
}

fn emit_aarch64_print_i32(code: &mut Vec<u8>, newline: bool, is_macos: bool) -> usize {
    let mut s = A64Stub::new();
    s.emit(a64_sub_imm_x(31, 31, 32));
    s.emit(a64_sxtw(9, 0));
    s.emit(a64_add_imm_x(12, 31, 32));
    s.emit(a64_mov_x(11, 12));
    if newline {
        s.emit(a64_sub_imm_x(11, 11, 1));
        s.emit(a64_movz_x(14, b'\n' as u16));
        s.emit(a64_strb_uoff(14, 11, 0));
    }
    s.emit(a64_movz_x(15, 0));
    s.emit(a64_cmp_imm_x(9, 0));
    s.b_cond(A64_COND_GE, 0);
    s.emit(a64_sub_reg_x(9, 31, 9));
    s.emit(a64_movz_x(15, 1));
    s.bind(0);

    s.emit(a64_movz_x(10, 10));
    s.bind(1);
    s.emit(a64_udiv_x(13, 9, 10));
    s.emit(a64_msub_x(14, 13, 10, 9));
    s.emit(a64_add_imm_x(14, 14, b'0' as u32));
    s.emit(a64_sub_imm_x(11, 11, 1));
    s.emit(a64_strb_uoff(14, 11, 0));
    s.emit(a64_mov_x(9, 13));
    s.cbnz_x(9, 1);

    s.cbz_x(15, 2);
    s.emit(a64_sub_imm_x(11, 11, 1));
    s.emit(a64_movz_x(14, b'-' as u16));
    s.emit(a64_strb_uoff(14, 11, 0));
    s.bind(2);

    s.emit(a64_movz_x(0, 1));
    s.emit(a64_mov_x(1, 11));
    s.emit(a64_sub_reg_x(2, 12, 11));
    emit_a64_syscall(&mut s, is_macos, 64, 4);
    s.emit(a64_add_imm_x(31, 31, 32));
    s.emit(a64_ret());
    s.append_to(code)
}

// ============================================================================
// Win64 Standalone OS Primitives (`KERNEL32.dll` IAT)
// ============================================================================

/// Win64 `fs_write(rcx=path_ptr, rdx=content_ptr, r8d=content_len) -> eax`
fn emit_win64_fs_write(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; push rsi; push rdi; push r12; sub rsp, 0x48 (8 + 32 + 72 = 112, 16B aligned)
    s.emit(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x48]);
    // test r8d, r8d; js .fail
    s.emit(&[0x45, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    // mov rsi, rdx (content_ptr); mov edi, r8d (content_len)
    s.emit(&[0x48, 0x89, 0xD6, 0x44, 0x89, 0xC7]);

    // CreateFileA(path_ptr, GENERIC_WRITE=0x40000000, 0, NULL, CREATE_ALWAYS=2, NORMAL=0x80, NULL)
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x40]); // mov edx, 0x40000000
    s.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // xor r8d, r8d; xor r9d, r9d
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x02, 0x00, 0x00, 0x00]); // [rsp+0x20] = 2
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]); // [rsp+0x28] = 0x80
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x30] = 0
    s.call_iat(Win64Import::CreateFileA);
    // cmp rax, -1; je .fail
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]);
    s.jcc8(0x74, L_FAIL);
    // mov rbx, rax (hFile)
    s.emit(&[0x48, 0x89, 0xC3]);

    // WriteFile(hFile, content_ptr, content_len, &mut [rsp+0x38], NULL)
    s.emit(&[0xC7, 0x44, 0x24, 0x38, 0x00, 0x00, 0x00, 0x00]); // written = 0 on stack
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // lpOverlapped = NULL
    s.emit(&[
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0x48, 0x89, 0xF2, // mov rdx, rsi
        0x41, 0x89, 0xF8, // mov r8d, edi
        0x4C, 0x8D, 0x4C, 0x24, 0x38, // lea r9, [rsp + 0x38]
    ]);
    s.call_iat(Win64Import::WriteFile);
    // mov r12d, eax (ok); mov edi, [rsp + 0x38] (written)
    s.emit(&[0x41, 0x89, 0xC4, 0x8B, 0x7C, 0x24, 0x38]);

    // CloseHandle(hFile)
    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);

    // test r12d, r12d; jz .fail
    s.emit(&[0x45, 0x85, 0xE4]);
    s.jcc8(0x74, L_FAIL);
    // mov eax, edi; jmp .epilogue
    s.emit(&[0x89, 0xF8]);
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]); // mov eax, -1

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x48, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

/// Win64 `fs_size(rcx=path_ptr) -> eax`
fn emit_win64_fs_size(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; push rsi; sub rsp, 0x38 (8 + 16 + 56 = 80, 16B aligned)
    s.emit(&[0x53, 0x56, 0x48, 0x83, 0xEC, 0x38]);

    // CreateFileA(path_ptr, GENERIC_READ=0x80000000, FILE_SHARE_READ=1, NULL, OPEN_EXISTING=3, 0x80, NULL)
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000
    s.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1
    s.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]); // [rsp+0x20] = 3
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]); // [rsp+0x28] = 0x80
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x30] = 0
    s.call_iat(Win64Import::CreateFileA);
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]);
    s.jcc8(0x74, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // GetFileSize(hFile, NULL)
    s.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2]); // mov rcx, rbx; xor edx, edx
    s.call_iat(Win64Import::GetFileSize);
    s.emit(&[0x89, 0xC6]); // mov esi, eax

    // CloseHandle(hFile)
    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);
    s.emit(&[0x89, 0xF0]); // mov eax, esi
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x38, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

/// Win64 `fs_read_byte(rcx=path_ptr, edx=index_i32) -> eax`
fn emit_win64_fs_read_byte(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_CLOSE_FAIL: u8 = 0;
    const L_FAIL: u8 = 1;
    const L_EPILOGUE: u8 = 2;
    let mut s = X64Stub::new();
    // push rbx; push rsi; push rdi; sub rsp, 0x40 (8 + 24 + 64 = 96, 16B aligned)
    s.emit(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x40]);
    // test edx, edx; js .fail
    s.emit(&[0x85, 0xD2]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x89, 0xD6]); // mov esi, edx (index_i32)

    // CreateFileA read-only
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]);
    s.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]);
    s.emit(&[0x45, 0x31, 0xC9]);
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]);
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]);
    s.call_iat(Win64Import::CreateFileA);
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]);
    s.jcc8(0x74, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // SetFilePointer(hFile, index_i32, NULL, FILE_BEGIN=0)
    s.emit(&[
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0x89, 0xF2, // mov edx, esi
        0x45, 0x31, 0xC0, // xor r8d, r8d
        0x45, 0x31, 0xC9, // xor r9d, r9d
    ]);
    s.call_iat(Win64Import::SetFilePointer);
    s.emit(&[0x83, 0xF8, 0xFF]); // cmp eax, -1 (INVALID_SET_FILE_POINTER)
    s.jcc8(0x74, L_CLOSE_FAIL);

    // ReadFile(hFile, &[rsp+0x38], 1, &[rsp+0x3C], NULL)
    s.emit(&[0xC7, 0x44, 0x24, 0x38, 0x00, 0x00, 0x00, 0x00]); // byte_on_stack = 0
    s.emit(&[0xC7, 0x44, 0x24, 0x3C, 0x00, 0x00, 0x00, 0x00]); // read_cnt_on_stack = 0
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // lpOverlapped = NULL
    s.emit(&[
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0x48, 0x8D, 0x54, 0x24, 0x38, // lea rdx, [rsp + 0x38]
        0x41, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov r8d, 1
        0x4C, 0x8D, 0x4C, 0x24, 0x3C, // lea r9, [rsp + 0x3C]
    ]);
    s.call_iat(Win64Import::ReadFile);
    s.emit(&[0x85, 0xC0]); // test eax, eax
    s.jcc8(0x74, L_CLOSE_FAIL);
    s.emit(&[0x83, 0x7C, 0x24, 0x3C, 0x01]); // cmp dword ptr [rsp + 0x3C], 1
    s.jcc8(0x75, L_CLOSE_FAIL);
    s.emit(&[0x0F, 0xB6, 0x7C, 0x24, 0x38]); // movzx edi, byte ptr [rsp + 0x38]

    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);
    s.emit(&[0x89, 0xF8]); // mov eax, edi
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_CLOSE_FAIL);
    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x40, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

/// Win64 `os_alloc_page(ecx=size_i32) -> eax`
fn emit_win64_os_alloc_page(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; sub rsp, 0x20 (8 + 8 + 32 = 48, 16B aligned)
    s.emit(&[0x53, 0x48, 0x83, 0xEC, 0x20]);
    s.emit(&[0x48, 0x63, 0xC1]); // movsxd rax, ecx
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x7E, L_FAIL); // jle .fail

    // aligned = (size + 4095) & !4095
    s.emit(&[0x48, 0x05, 0xFF, 0x0F, 0x00, 0x00]); // add rax, 4095
    s.emit(&[0x48, 0x25, 0x00, 0xF0, 0xFF, 0xFF]); // and rax, -4096
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // VirtualAlloc(NULL, aligned, MEM_COMMIT|MEM_RESERVE=0x3000, PAGE_READWRITE=0x04)
    s.emit(&[
        0x31, 0xC9, // xor ecx, ecx
        0x48, 0x89, 0xDA, // mov rdx, rbx
        0x41, 0xB8, 0x00, 0x30, 0x00, 0x00, // mov r8d, 0x3000
        0x41, 0xB9, 0x04, 0x00, 0x00, 0x00, // mov r9d, 0x04
    ]);
    s.call_iat(Win64Import::VirtualAlloc);
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x74, L_FAIL); // jz .fail

    // Touch physical commit page and release
    s.emit(&[0xC7, 0x00, 0x47, 0x50, 0x47, 0x5A]); // mov dword ptr [rax], 0x5A475047
    s.emit(&[
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x31, 0xD2, // xor edx, edx
        0x41, 0xB8, 0x00, 0x80, 0x00, 0x00, // mov r8d, 0x8000 (MEM_RELEASE)
    ]);
    s.call_iat(Win64Import::VirtualFree);
    s.emit(&[0x89, 0xD8]); // mov eax, ebx
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

// ============================================================================
// Linux x86_64 Standalone OS Primitives (SysV64 Direct Syscalls)
// ============================================================================

/// Linux x86_64 `fs_write(rdi=path, rsi=content, edx=len) -> eax`
fn emit_linux_x64_fs_write(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x41, 0x55]); // push rbx; push r12; push r13
    s.emit(&[0x85, 0xD2]); // test edx, edx
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x49, 0x89, 0xF4, 0x41, 0x89, 0xD5]); // mov r12, rsi; mov r13d, edx

    // openat(AT_FDCWD=-100, path, O_WRONLY|O_CREAT|O_TRUNC=0x241, 0o644) -> rax=257
    s.emit(&[
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF, // mov rdi, -100
        0xBA, 0x41, 0x02, 0x00, 0x00, // mov edx, 0x241
        0x41, 0xBA, 0xA4, 0x01, 0x00, 0x00, // mov r10d, 0o644
        0xB8, 0x01, 0x01, 0x00, 0x00, // mov eax, 257
        0x0F, 0x05, // syscall
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // write(fd, content, len) -> rax=1
    s.emit(&[
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0x4C, 0x89, 0xE6, // mov rsi, r12
        0x44, 0x89, 0xEA, // mov edx, r13d
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x0F, 0x05, // syscall
        0x49, 0x89, 0xC4, // mov r12, rax
    ]);

    // close(fd) -> rax=3
    s.emit(&[
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0xB8, 0x03, 0x00, 0x00, 0x00, // mov eax, 3
        0x0F, 0x05, // syscall
    ]);

    s.emit(&[0x4D, 0x85, 0xE4]); // test r12, r12
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x44, 0x89, 0xE0]); // mov eax, r12d
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

/// Linux x86_64 `fs_size(rdi=path) -> eax`
fn emit_linux_x64_fs_size(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x08]); // push rbx; push r12; sub rsp, 8

    // openat(-100, path, O_RDONLY=0, 0) -> rax=257
    s.emit(&[
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF, // mov rdi, -100
        0x31, 0xD2, // xor edx, edx
        0x45, 0x31, 0xD2, // xor r10d, r10d
        0xB8, 0x01, 0x01, 0x00, 0x00, // mov eax, 257
        0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // lseek(fd, 0, SEEK_END=2) -> rax=8
    s.emit(&[
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0x31, 0xF6, // xor esi, esi
        0xBA, 0x02, 0x00, 0x00, 0x00, // mov edx, 2
        0xB8, 0x08, 0x00, 0x00, 0x00, // mov eax, 8
        0x0F, 0x05,
        0x49, 0x89, 0xC4, // mov r12, rax
    ]);

    // close(fd) -> rax=3
    s.emit(&[
        0x48, 0x89, 0xDF, 0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05,
    ]);
    s.emit(&[0x4D, 0x85, 0xE4]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x44, 0x89, 0xE0]);
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x08, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

/// Linux x86_64 `fs_read_byte(rdi=path, esi=index) -> eax`
fn emit_linux_x64_fs_read_byte(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x18]); // push rbx; push r12; sub rsp, 0x18
    s.emit(&[0x85, 0xF6]); // test esi, esi
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x41, 0x89, 0xF4]); // mov r12d, esi (zero-extended offset)

    // openat(-100, path, 0, 0)
    s.emit(&[
        0x48, 0x89, 0xFE, 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF, 0x31, 0xD2, 0x45, 0x31, 0xD2,
        0xB8, 0x01, 0x01, 0x00, 0x00, 0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // pread64(fd, &[rsp+8], 1, offset) -> rax=17
    s.emit(&[
        0xC6, 0x44, 0x24, 0x08, 0x00, // mov byte ptr [rsp + 8], 0
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0x48, 0x8D, 0x74, 0x24, 0x08, // lea rsi, [rsp + 8]
        0xBA, 0x01, 0x00, 0x00, 0x00, // mov edx, 1
        0x4D, 0x89, 0xE2, // mov r10, r12
        0xB8, 0x11, 0x00, 0x00, 0x00, // mov eax, 17
        0x0F, 0x05,
        0x49, 0x89, 0xC4, // mov r12, rax
    ]);

    // close(fd) -> rax=3
    s.emit(&[
        0x48, 0x89, 0xDF, 0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05,
    ]);
    s.emit(&[0x49, 0x83, 0xFC, 0x01]); // cmp r12, 1
    s.jcc8(0x75, L_FAIL);
    s.emit(&[0x0F, 0xB6, 0x44, 0x24, 0x08]); // movzx eax, byte ptr [rsp + 8]
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x18, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

/// Linux x86_64 `os_alloc_page(edi=size_i32) -> eax`
fn emit_linux_x64_os_alloc_page(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53]); // push rbx
    s.emit(&[0x48, 0x63, 0xC7]); // movsxd rax, edi
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x7E, L_FAIL); // jle .fail

    s.emit(&[0x48, 0x05, 0xFF, 0x0F, 0x00, 0x00]); // add rax, 4095
    s.emit(&[0x48, 0x25, 0x00, 0xF0, 0xFF, 0xFF]); // and rax, -4096
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // mmap(NULL, aligned, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANONYMOUS=0x22, -1, 0) -> rax=9
    s.emit(&[
        0x31, 0xFF, // xor edi, edi
        0x48, 0x89, 0xDE, // mov rsi, rbx
        0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, 3
        0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, 0x22
        0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
        0x45, 0x31, 0xC9, // xor r9d, r9d
        0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9
        0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x3D, 0x00, 0xF0, 0xFF, 0xFF]); // cmp rax, -4096
    s.jcc8(0x73, L_FAIL); // jae .fail (unsigned error range [-4095, -1])

    // Touch mapped page and munmap(addr, aligned) -> rax=11
    s.emit(&[0xC7, 0x00, 0x47, 0x50, 0x47, 0x5A]); // mov dword ptr [rax], 0x5A475047
    s.emit(&[
        0x48, 0x89, 0xC7, // mov rdi, rax
        0x48, 0x89, 0xDE, // mov rsi, rbx
        0xB8, 0x0B, 0x00, 0x00, 0x00, // mov eax, 11
        0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x89, 0xD8]); // mov eax, ebx
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

// ============================================================================
// AArch64 Standalone OS Primitives (Linux `svc #0` & Darwin `svc #0x80`)
// ============================================================================

const A64_COND_NE: u8 = 0x1;
const A64_COND_CS: u8 = 0x2;
const A64_COND_GE: u8 = 0xA;
const A64_COND_LT: u8 = 0xB;
const A64_COND_LE: u8 = 0xD;

fn emit_a64_open_file(s: &mut A64Stub, is_macos: bool, write_create: bool, fail_lbl: u8) {
    if is_macos {
        // open(x0=path, x1=flags, x2=mode), SYS_open = 5
        let flags = if write_create { 0x0601u16 } else { 0u16 };
        let mode = if write_create { 0o644u16 } else { 0u16 };
        s.emit(a64_movz_x(1, flags));
        s.emit(a64_movz_x(2, mode));
        emit_a64_syscall(s, true, 0, 5);
        s.b_cond(A64_COND_CS, fail_lbl);
        s.emit(a64_cmp_imm_x(0, 0));
        s.b_cond(A64_COND_LT, fail_lbl);
    } else {
        // openat(x0=-100, x1=path, x2=flags, x3=mode), __NR_openat = 56
        let flags = if write_create { 0x0241u16 } else { 0u16 };
        let mode = if write_create { 0o644u16 } else { 0u16 };
        s.emit(a64_mov_x(1, 0));
        s.emit(a64_movz_x(9, 100));
        s.emit(a64_sub_reg_x(0, 31, 9)); // x0 = -100 (AT_FDCWD)
        s.emit(a64_movz_x(2, flags));
        s.emit(a64_movz_x(3, mode));
        emit_a64_syscall(s, false, 56, 0);
        s.emit(a64_cmp_imm_x(0, 0));
        s.b_cond(A64_COND_LT, fail_lbl);
    }
}

/// AArch64 `fs_write(x0=path, x1=content, w2=len) -> w0`
fn emit_aarch64_fs_write(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_WRITE_ERR: u8 = 0;
    const L_CLOSE: u8 = 1;
    const L_FAIL: u8 = 2;
    let mut s = A64Stub::new();
    s.emit(a64_sxtw(13, 2)); // x13 = len
    s.emit(a64_cmp_imm_x(13, 0));
    s.b_cond(A64_COND_LT, L_FAIL);
    s.emit(a64_mov_x(12, 1)); // x12 = content_ptr

    emit_a64_open_file(&mut s, is_macos, true, L_FAIL);
    s.emit(a64_mov_x(14, 0)); // x14 = fd

    // write(fd=x14, buf=x12, count=x13)
    s.emit(a64_mov_x(0, 14));
    s.emit(a64_mov_x(1, 12));
    s.emit(a64_mov_x(2, 13));
    emit_a64_syscall(&mut s, is_macos, 64, 4);
    if is_macos {
        s.b_cond(A64_COND_CS, L_WRITE_ERR);
    }
    s.emit(a64_cmp_imm_x(0, 0));
    s.b_cond(A64_COND_LT, L_WRITE_ERR);
    s.emit(a64_mov_x(15, 0)); // x15 = written
    s.b(L_CLOSE);

    s.bind(L_WRITE_ERR);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(15, 31, 9)); // x15 = -1

    s.bind(L_CLOSE);
    s.emit(a64_mov_x(0, 14));
    emit_a64_syscall(&mut s, is_macos, 57, 6);
    s.emit(a64_mov_x(0, 15));
    s.emit(a64_ret());

    s.bind(L_FAIL);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(0, 31, 9));
    s.emit(a64_ret());
    s.append_to(code)
}

/// AArch64 `fs_size(x0=path) -> w0`
fn emit_aarch64_fs_size(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_SEEK_ERR: u8 = 0;
    const L_CLOSE: u8 = 1;
    const L_FAIL: u8 = 2;
    let mut s = A64Stub::new();
    emit_a64_open_file(&mut s, is_macos, false, L_FAIL);
    s.emit(a64_mov_x(14, 0)); // x14 = fd

    // lseek(fd=x14, offset=0, SEEK_END=2) -> Linux 62, Darwin 199
    s.emit(a64_mov_x(0, 14));
    s.emit(a64_movz_x(1, 0));
    s.emit(a64_movz_x(2, 2));
    emit_a64_syscall(&mut s, is_macos, 62, 199);
    if is_macos {
        s.b_cond(A64_COND_CS, L_SEEK_ERR);
    }
    s.emit(a64_cmp_imm_x(0, 0));
    s.b_cond(A64_COND_LT, L_SEEK_ERR);
    s.emit(a64_mov_x(15, 0));
    s.b(L_CLOSE);

    s.bind(L_SEEK_ERR);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(15, 31, 9));

    s.bind(L_CLOSE);
    s.emit(a64_mov_x(0, 14));
    emit_a64_syscall(&mut s, is_macos, 57, 6);
    s.emit(a64_mov_x(0, 15));
    s.emit(a64_ret());

    s.bind(L_FAIL);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(0, 31, 9));
    s.emit(a64_ret());
    s.append_to(code)
}

/// AArch64 `fs_read_byte(x0=path, w1=index) -> w0`
fn emit_aarch64_fs_read_byte(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_READ_ERR: u8 = 0;
    const L_CLOSE: u8 = 1;
    const L_FAIL: u8 = 2;
    let mut s = A64Stub::new();
    s.emit(a64_sub_imm_x(31, 31, 32)); // 32B 16-byte aligned stack frame
    s.emit(a64_sxtw(12, 1)); // x12 = index
    s.emit(a64_cmp_imm_x(12, 0));
    s.b_cond(A64_COND_LT, L_FAIL);

    emit_a64_open_file(&mut s, is_macos, false, L_FAIL);
    s.emit(a64_mov_x(14, 0)); // x14 = fd

    // Clear stack slot [sp + 16] and invoke pread(fd=x14, buf=sp+16, count=1, offset=x12)
    s.emit(a64_strb_uoff(31, 31, 16));
    s.emit(a64_mov_x(0, 14));
    s.emit(a64_add_imm_x(1, 31, 16));
    s.emit(a64_movz_x(2, 1));
    s.emit(a64_mov_x(3, 12));
    emit_a64_syscall(&mut s, is_macos, 67, 153);
    if is_macos {
        s.b_cond(A64_COND_CS, L_READ_ERR);
    }
    s.emit(a64_cmp_imm_x(0, 1));
    s.b_cond(A64_COND_NE, L_READ_ERR);
    s.emit(a64_ldrb_uoff(15, 31, 16)); // zero-extended u8 at [sp + 16]
    s.b(L_CLOSE);

    s.bind(L_READ_ERR);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(15, 31, 9));

    s.bind(L_CLOSE);
    s.emit(a64_mov_x(0, 14));
    emit_a64_syscall(&mut s, is_macos, 57, 6);
    s.emit(a64_mov_x(0, 15));
    s.emit(a64_add_imm_x(31, 31, 32));
    s.emit(a64_ret());

    s.bind(L_FAIL);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(0, 31, 9));
    s.emit(a64_add_imm_x(31, 31, 32));
    s.emit(a64_ret());
    s.append_to(code)
}

/// AArch64 `os_alloc_page(w0=size_i32) -> w0`
fn emit_aarch64_os_alloc_page(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_FAIL: u8 = 0;
    let mut s = A64Stub::new();
    s.emit(a64_sxtw(9, 0));
    s.emit(a64_cmp_imm_x(9, 0));
    s.b_cond(A64_COND_LE, L_FAIL);

    // aligned = ((size + 4095) / 4096) * 4096 using pure arithmetic instructions
    s.emit(a64_add_imm_x(9, 9, 4095));
    s.emit(a64_movz_x(10, 4096));
    s.emit(a64_udiv_x(11, 9, 10));
    s.emit(a64_msub_x(13, 11, 10, 9));
    s.emit(a64_sub_reg_x(12, 9, 13)); // x12 = aligned

    // mmap(addr=0, len=x12, prot=3, flags=0x22|0x1002, fd=-1, off=0)
    let flags = if is_macos { 0x1002u16 } else { 0x0022u16 };
    s.emit(a64_movz_x(0, 0));
    s.emit(a64_mov_x(1, 12));
    s.emit(a64_movz_x(2, 3));
    s.emit(a64_movz_x(3, flags));
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(4, 31, 9)); // x4 = -1
    s.emit(a64_movz_x(5, 0));
    emit_a64_syscall(&mut s, is_macos, 222, 197);
    if is_macos {
        s.b_cond(A64_COND_CS, L_FAIL);
    }
    s.emit(a64_cmp_imm_x(0, 0));
    s.b_cond(A64_COND_LT, L_FAIL);

    // munmap(addr=x0, len=x12) -> Linux 215, Darwin 73
    s.emit(a64_mov_x(1, 12));
    emit_a64_syscall(&mut s, is_macos, 215, 73);
    if is_macos {
        s.b_cond(A64_COND_CS, L_FAIL);
    }
    s.emit(a64_cmp_imm_x(0, 0));
    s.b_cond(A64_COND_LT, L_FAIL);

    s.emit(a64_mov_x(0, 12));
    s.emit(a64_ret());

    s.bind(L_FAIL);
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(0, 31, 9));
    s.emit(a64_ret());
    s.append_to(code)
}

/// Win64 `__rux_rt_vec_grow(rcx = desc_ptr, rdx = elem_bytes)`: doubles anonymous OS page capacity via `VirtualAlloc` / `VirtualFree`.
fn emit_win64_vec_grow(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_ALLOC: u8 = 0;
    const L_UPDATE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; push rbp; push rsi; push rdi; push r12; push r13; sub rsp, 0x28 (96B total, 16B aligned + 32B shadow)
    s.emit(&[
        0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x28,
    ]);
    s.emit(&[0x48, 0x89, 0xCB]); // mov rbx, rcx (desc_ptr)
    s.emit(&[0x89, 0xD5]); // mov ebp, edx (elem_bytes, zero-extended)
    s.emit(&[0x48, 0x8B, 0x33]); // mov rsi, [rbx] (old_ptr)
    s.emit(&[0x44, 0x8B, 0x63, 0x0C]); // mov r12d, [rbx + 12] (old_cap)

    s.emit(&[0x41, 0xBD, 0x00, 0x04, 0x00, 0x00]); // mov r13d, 1024
    s.emit(&[0x45, 0x39, 0xEC]); // cmp r12d, r13d
    s.jcc8(0x72, L_ALLOC); // jb .alloc
    s.emit(&[0x45, 0x89, 0xE5, 0x41, 0xD1, 0xE5]); // mov r13d, r12d; shl r13d, 1

    s.bind(L_ALLOC);
    s.emit(&[
        0x31, 0xC9, // xor ecx, ecx (NULL)
        0x44, 0x89, 0xEA, // mov edx, r13d (new_cap)
        0x48, 0x0F, 0xAF, 0xD5, // imul rdx, rbp (new_cap * elem_bytes)
        0x41, 0xB8, 0x00, 0x30, 0x00, 0x00, // mov r8d, MEM_COMMIT | MEM_RESERVE (0x3000)
        0x41, 0xB9, 0x04, 0x00, 0x00, 0x00, // mov r9d, PAGE_READWRITE (0x04)
    ]);
    s.call_iat(Win64Import::VirtualAlloc);
    s.emit(&[0x48, 0x89, 0xC7]); // mov rdi, rax (new_ptr)

    s.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    s.jcc8(0x74, L_UPDATE); // jz .update
    s.emit(&[
        0x48, 0x89, 0xF2, // mov rdx, rsi (save old_ptr)
        0x48, 0x89, 0xF8, // mov rax, rdi (save new_ptr)
        0x8B, 0x4B, 0x08, // mov ecx, [rbx + 8] (len)
        0x48, 0x0F, 0xAF, 0xCD, // imul rcx, rbp (len * elem_bytes)
        0xFC, // cld
        0xF3, 0xA4, // rep movsb
        0x48, 0x89, 0xC7, // mov rdi, rax (restore new_ptr in callee-saved rdi)
        0x48, 0x89, 0xD1, // mov rcx, rdx (lpAddress = old_ptr)
        0x31, 0xD2, // xor edx, edx (dwSize = 0)
        0x41, 0xB8, 0x00, 0x80, 0x00, 0x00, // mov r8d, MEM_RELEASE (0x8000)
    ]);
    s.call_iat(Win64Import::VirtualFree);

    s.bind(L_UPDATE);
    s.emit(&[
        0x48, 0x89, 0x3B, // mov [rbx], rdi
        0x44, 0x89, 0x6B, 0x0C, // mov [rbx + 12], r13d
        0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28
        0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B, 0xC3, // pop r13..rbx; ret
    ]);
    s.append_to(code, iat_patches)
}

/// Linux x86_64 `__rux_rt_vec_grow(rdi = desc_ptr, rsi = elem_bytes)`: doubles anonymous OS page capacity via `mmap` / `munmap`.
fn emit_linux_x64_vec_grow(code: &mut Vec<u8>) -> usize {
    const L_ALLOC: u8 = 0;
    const L_UPDATE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // push rbp; push rbx; push r12; push r13; push r14; push r15 (48B + 8B ret = 56B)
    s.emit(&[0x55, 0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    s.emit(&[0x48, 0x89, 0xFB]); // mov rbx, rdi (desc_ptr)
    s.emit(&[0x89, 0xF5]); // mov ebp, esi (elem_bytes zero-extended to rbp)
    s.emit(&[0x4C, 0x8B, 0x33]); // mov r14, [rbx] (old_ptr)
    s.emit(&[0x44, 0x8B, 0x63, 0x0C]); // mov r12d, [rbx + 12] (old_cap)

    s.emit(&[0x41, 0xBD, 0x00, 0x04, 0x00, 0x00]); // mov r13d, 1024
    s.emit(&[0x41, 0x81, 0xFC, 0x00, 0x04, 0x00, 0x00]); // cmp r12d, 1024
    s.jcc8(0x72, L_ALLOC); // jb .alloc
    s.emit(&[0x45, 0x89, 0xE5, 0x41, 0xD1, 0xE5]); // mov r13d, r12d; shl r13d, 1

    s.bind(L_ALLOC);
    s.emit(&[
        0x31, 0xFF, // xor edi, edi
        0x44, 0x89, 0xEE, // mov esi, r13d
        0x48, 0x0F, 0xAF, 0xF5, // imul rsi, rbp (new_cap * elem_bytes)
        0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, PROT_READ | PROT_WRITE
        0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, MAP_PRIVATE | MAP_ANONYMOUS
        0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
        0x45, 0x31, 0xC9, // xor r9d, r9d
        0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9 (SYS_mmap)
        0x0F, 0x05, // syscall
        0x49, 0x89, 0xC7, // mov r15, rax (new_ptr)
    ]);

    s.emit(&[0x4D, 0x85, 0xF6]); // test r14, r14
    s.jcc8(0x74, L_UPDATE); // jz .update
    s.emit(&[
        0x4C, 0x89, 0xF6, // mov rsi, r14
        0x4C, 0x89, 0xFF, // mov rdi, r15
        0x8B, 0x4B, 0x08, // mov ecx, [rbx + 8] (len)
        0x48, 0x0F, 0xAF, 0xCD, // imul rcx, rbp (len * elem_bytes)
        0xFC, // cld
        0xF3, 0xA4, // rep movsb
        0x4C, 0x89, 0xF7, // mov rdi, r14 (old_ptr)
        0x44, 0x89, 0xE6, // mov esi, r12d (old_cap)
        0x48, 0x0F, 0xAF, 0xF5, // imul rsi, rbp (old_cap * elem_bytes)
        0xB8, 0x0B, 0x00, 0x00, 0x00, // mov eax, 11 (SYS_munmap)
        0x0F, 0x05, // syscall
    ]);

    s.bind(L_UPDATE);
    s.emit(&[
        0x4C, 0x89, 0x3B, // mov [rbx], r15
        0x44, 0x89, 0x6B, 0x0C, // mov [rbx + 12], r13d
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0x5D, 0xC3, // pop r15..rbp; ret
    ]);
    s.append_to(code, &mut dummy)
}

/// AArch64 `__rux_rt_vec_grow(x0 = desc_ptr, x1 = elem_bytes)`: doubles anonymous OS page capacity via `mmap` / `munmap`.
fn emit_aarch64_vec_grow(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_ALLOC: u8 = 0;
    const L_COPY_LOOP: u8 = 1;
    const L_COPY_DONE: u8 = 2;
    const L_UPDATE: u8 = 3;
    let mut s = A64Stub::new();
    s.emit(a64_sub_imm_x(31, 31, 64));
    s.emit(a64_str_x_sp(19, 0));
    s.emit(a64_str_x_sp(20, 1));
    s.emit(a64_str_x_sp(21, 2));
    s.emit(a64_str_x_sp(22, 3));
    s.emit(a64_str_x_sp(23, 4));
    s.emit(a64_str_x_sp(24, 5));
    s.emit(a64_str_x_sp(30, 6));

    s.emit(a64_mov_x(19, 0)); // x19 = desc_ptr
    s.emit(a64_mov_x(24, 1)); // x24 = elem_bytes
    s.emit(a64_ldr_w_uoff(9, 19, 0)); // w9 = ptr_lo
    s.emit(a64_ldr_w_uoff(10, 19, 1)); // w10 = ptr_hi
    s.emit(a64_orr_x_lsl32(20, 9, 10)); // x20 = old_ptr
    s.emit(a64_ldr_w_uoff(21, 19, 3)); // w21 = old_cap

    s.emit(a64_movz_x(22, 1024));
    s.emit(a64_cmp_imm_x(21, 1024));
    s.b_cond(0x3, L_ALLOC); // b.lo .alloc
    s.emit(a64_add_reg_x(22, 21, 21)); // x22 = old_cap * 2

    s.bind(L_ALLOC);
    let flags = if is_macos { 0x1002u16 } else { 0x0022u16 };
    s.emit(a64_movz_x(0, 0));
    s.emit(a64_mul_x(1, 22, 24)); // x1 = new_cap * elem_bytes
    s.emit(a64_movz_x(2, 3));
    s.emit(a64_movz_x(3, flags));
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_sub_reg_x(4, 31, 9)); // x4 = -1
    s.emit(a64_movz_x(5, 0));
    emit_a64_syscall(&mut s, is_macos, 222, 197);
    s.emit(a64_mov_x(23, 0)); // x23 = new_ptr

    s.cbz_x(20, L_UPDATE);
    s.emit(a64_ldr_w_uoff(9, 19, 2)); // w9 = len
    s.emit(a64_mul_x(9, 9, 24)); // x9 = len * elem_bytes
    s.emit(a64_movz_x(10, 0)); // x10 = byte_off = 0

    s.bind(L_COPY_LOOP);
    s.emit(a64_cmp_reg_x(10, 9));
    s.b_cond(A64_COND_CS, L_COPY_DONE);
    s.emit(a64_add_reg_x(11, 20, 10));
    s.emit(a64_ldrb_uoff(12, 11, 0));
    s.emit(a64_add_reg_x(11, 23, 10));
    s.emit(a64_strb_uoff(12, 11, 0));
    s.emit(a64_add_imm_x(10, 10, 1));
    s.b(L_COPY_LOOP);

    s.bind(L_COPY_DONE);
    s.emit(a64_mov_x(0, 20));
    s.emit(a64_mul_x(1, 21, 24)); // x1 = old_cap * elem_bytes
    emit_a64_syscall(&mut s, is_macos, 215, 73);

    s.bind(L_UPDATE);
    s.emit(a64_str_w_uoff(23, 19, 0)); // ptr_lo
    s.emit(a64_lsr_x_32(9, 23));
    s.emit(a64_str_w_uoff(9, 19, 1)); // ptr_hi
    s.emit(a64_str_w_uoff(22, 19, 3)); // new_cap

    s.emit(a64_ldr_x_sp(19, 0));
    s.emit(a64_ldr_x_sp(20, 1));
    s.emit(a64_ldr_x_sp(21, 2));
    s.emit(a64_ldr_x_sp(22, 3));
    s.emit(a64_ldr_x_sp(23, 4));
    s.emit(a64_ldr_x_sp(24, 5));
    s.emit(a64_ldr_x_sp(30, 6));
    s.emit(a64_add_imm_x(31, 31, 64));
    s.emit(a64_ret());
    s.append_to(code)
}

/// Win64 `__rux_rt_vec_free(rcx = desc_ptr, rdx = elem_bytes)`: releases anonymous page via `VirtualFree` and clears descriptor.
fn emit_win64_vec_free(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_DONE: u8 = 0;
    let mut s = X64Stub::new();
    s.emit(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x74, L_DONE); // jz .done
    s.emit(&[
        0x31, 0xD2, // xor edx, edx (also serves as VirtualFree dwSize = 0)
        0x48, 0x89, 0x11, // mov [rcx], rdx
        0x48, 0x89, 0x51, 0x08, // mov [rcx + 8], rdx
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x41, 0xB8, 0x00, 0x80, 0x00, 0x00, // mov r8d, MEM_RELEASE
    ]);
    s.call_iat(Win64Import::VirtualFree);
    s.emit(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    s.bind(L_DONE);
    s.emit(&[0xC3]); // ret
    s.append_to(code, iat_patches)
}

/// Linux x86_64 `__rux_rt_vec_free(rdi = desc_ptr, rsi = elem_bytes)`: releases anonymous page via `SYS_munmap` and clears descriptor.
fn emit_linux_x64_vec_free(code: &mut Vec<u8>) -> usize {
    const L_DONE: u8 = 0;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[
        0x48, 0x8B, 0x0F, // mov rcx, [rdi] (old_ptr)
        0x44, 0x8B, 0x47, 0x0C, // mov r8d, [rdi + 12] (old_cap, zero-ext)
        0x45, 0x31, 0xC9, // xor r9d, r9d
        0x4C, 0x89, 0x0F, // mov [rdi], r9
        0x4C, 0x89, 0x4F, 0x08, // mov [rdi + 8], r9
        0x48, 0x85, 0xC9, // test rcx, rcx
    ]);
    s.jcc8(0x74, L_DONE);
    s.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
    s.jcc8(0x74, L_DONE);
    s.emit(&[
        0x48, 0x89, 0xCF, // mov rdi, rcx (addr)
        0x89, 0xF6, // mov esi, esi (zero-extend elem_bytes)
        0x49, 0x0F, 0xAF, 0xF0, // imul rsi, r8 (cap * elem_bytes)
        0xB8, 0x0B, 0x00, 0x00, 0x00, // mov eax, 11 (SYS_munmap)
        0x0F, 0x05, // syscall
    ]);
    s.bind(L_DONE);
    s.emit(&[0xC3]); // ret
    s.append_to(code, &mut dummy)
}

/// AArch64 `__rux_rt_vec_free(x0 = desc_ptr, x1 = elem_bytes)`: releases anonymous page via `munmap` and clears descriptor.
fn emit_aarch64_vec_free(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_DONE: u8 = 0;
    let mut s = A64Stub::new();
    s.emit(a64_ldr_w_uoff(9, 0, 0));
    s.emit(a64_ldr_w_uoff(10, 0, 1));
    s.emit(a64_orr_x_lsl32(9, 9, 10)); // x9 = old_ptr
    s.emit(a64_ldr_w_uoff(11, 0, 3)); // x11 = old_cap
    s.emit(a64_str_w_uoff(31, 0, 0));
    s.emit(a64_str_w_uoff(31, 0, 1));
    s.emit(a64_str_w_uoff(31, 0, 2));
    s.emit(a64_str_w_uoff(31, 0, 3));
    s.cbz_x(9, L_DONE);
    s.cbz_x(11, L_DONE);
    s.emit(a64_mov_x(0, 9));
    s.emit(a64_mul_x(1, 1, 11));
    emit_a64_syscall(&mut s, is_macos, 215, 73);
    s.bind(L_DONE);
    s.emit(a64_ret());
    s.append_to(code)
}

// ============================================================================
// Host JIT Trampolines (Win64 / SysV64 / AAPCS64)
// ============================================================================

fn synthesize_jit_console(
    code: &mut Vec<u8>,
    target: TargetTriple,
    cb: HostRuntimeCallbacks,
) -> (usize, usize, usize) {
    let p_str = emit_jit_direct_bridge(code, target, cb.print_str_fn as u64);
    let p_i32 = emit_jit_print_i32_bridge(code, target, false, cb.print_i32_fn as u64);
    let p_ln = emit_jit_print_i32_bridge(code, target, true, cb.print_i32_fn as u64);
    (p_str, p_i32, p_ln)
}

fn emit_jit_direct_bridge(code: &mut Vec<u8>, target: TargetTriple, fn_addr: u64) -> usize {
    match target.isa() {
        IsaKind::X86_64 => {
            let start = code.len();
            // sub rsp, 0x28 (16B stack alignment + 32B Win64 shadow space)
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8]);
            code.extend_from_slice(&fn_addr.to_le_bytes());
            code.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
            start
        }
        IsaKind::AArch64 => emit_aarch64_jit_bridge(code, None, fn_addr),
    }
}

fn emit_jit_print_i32_bridge(
    code: &mut Vec<u8>,
    target: TargetTriple,
    newline: bool,
    fn_addr: u64,
) -> usize {
    match target.isa() {
        IsaKind::X86_64 => {
            let start = code.len();
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            match (target.abi(), newline) {
                (AbiKind::Win64, false) => code.extend_from_slice(&[0x31, 0xD2]),
                (AbiKind::Win64, true) => code.extend_from_slice(&[0xBA, 1, 0, 0, 0]),
                (_, false) => code.extend_from_slice(&[0x31, 0xF6]),
                (_, true) => code.extend_from_slice(&[0xBE, 1, 0, 0, 0]),
            }
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&fn_addr.to_le_bytes());
            code.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
            start
        }
        IsaKind::AArch64 => emit_aarch64_jit_bridge(code, Some(newline), fn_addr),
    }
}

fn emit_aarch64_jit_bridge(
    code: &mut Vec<u8>,
    newline_arg: Option<bool>,
    fn_addr: u64,
) -> usize {
    let mut s = A64Stub::new();
    s.emit(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    if let Some(nl) = newline_arg {
        s.emit(0x5280_0001 | (u32::from(nl) << 5)); // movz w1, #0|#1
    }
    s.emit(a64_movz_x(16, (fn_addr & 0xFFFF) as u16));
    s.emit(a64_movk_x(16, ((fn_addr >> 16) & 0xFFFF) as u16, 1));
    s.emit(a64_movk_x(16, ((fn_addr >> 32) & 0xFFFF) as u16, 2));
    s.emit(a64_movk_x(16, ((fn_addr >> 48) & 0xFFFF) as u16, 3));
    s.emit(0xD63F_0200); // blr x16
    s.emit(0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    s.emit(a64_ret());
    s.append_to(code)
}

// ============================================================================
// Pure Bitwise AArch64 Instruction Encoders
// ============================================================================

#[inline]
fn emit_a64_syscall(s: &mut A64Stub, is_macos: bool, linux_nr: u16, macos_nr: u16) {
    if is_macos {
        s.emit(a64_movz_x(16, macos_nr));
        s.emit(0xD400_1001); // svc #0x80
    } else {
        s.emit(a64_movz_x(8, linux_nr));
        s.emit(0xD400_0001); // svc #0
    }
}

#[inline]
const fn a64_ret() -> u32 {
    0xD65F_03C0
}

#[inline]
const fn a64_movz_x(rd: u32, imm16: u16) -> u32 {
    0xD280_0000 | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
const fn a64_movk_x(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xF280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
const fn a64_mov_x(rd: u32, rm: u32) -> u32 {
    0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31)
}

#[inline]
const fn a64_add_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_sub_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xD100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_sub_reg_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_cmp_imm_x(rn: u32, imm12: u32) -> u32 {
    0xF100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
}

#[inline]
const fn a64_sxtw(rd: u32, rn: u32) -> u32 {
    0x9340_7C00 | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_udiv_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_msub_x(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x9B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_mul_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_strb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x3900_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_ldrb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x3940_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_str_x_sp(rt: u32, slot8: u32) -> u32 {
    0xF900_03E0 | ((slot8 & 0xFFF) << 10) | (rt & 31)
}

#[inline]
const fn a64_ldr_x_sp(rt: u32, slot8: u32) -> u32 {
    0xF940_03E0 | ((slot8 & 0xFFF) << 10) | (rt & 31)
}

#[inline]
const fn a64_str_w_uoff(rt: u32, rn: u32, slot4: u32) -> u32 {
    0xB900_0000 | ((slot4 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_ldr_w_uoff(rt: u32, rn: u32, slot4: u32) -> u32 {
    0xB940_0000 | ((slot4 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_add_reg_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_cmp_reg_x(rn: u32, rm: u32) -> u32 {
    0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
}

#[inline]
const fn a64_orr_x_lsl32(rd: u32, rn: u32, rm: u32) -> u32 {
    0xAA00_8000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
const fn a64_lsr_x_32(rd: u32, rn: u32) -> u32 {
    0xD360_FC00 | ((rn & 31) << 5) | (rd & 31)
}
