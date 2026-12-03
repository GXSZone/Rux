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

pub(in crate::link) mod aarch64;
mod float_a64;
mod float_x64;
mod sys_a64;
mod sys_x64;
pub(in crate::link) mod x86_64;

use crate::core::{AbiKind, IsaKind, TargetTriple};
use crate::link::rt_std::{synthesize_std_rt, StdRtNeeds};
use crate::link::{DynImportGroup, HostRuntimeCallbacks, IatPatch};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct RuntimeNeeds {
    console_io: bool,
    print_f32: bool,
    print_f32_ln: bool,
    print_f64: bool,
    print_f64_ln: bool,
    print_i64: bool,
    print_i64_ln: bool,
    print_u64: bool,
    print_u64_ln: bool,
    fs_write: bool,
    fs_size: bool,
    fs_read_byte: bool,
    os_alloc_page: bool,
    vec_grow: bool,
    vec_free: bool,
    fs_read_all: bool,
    cli_args: bool,
    assert_fail: bool,
    std_rt: StdRtNeeds,
}

impl RuntimeNeeds {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) const fn new(
        console_io: bool,
        fs_write: bool,
        fs_size: bool,
        fs_read_byte: bool,
        os_alloc_page: bool,
        vec_grow: bool,
        vec_free: bool,
        fs_read_all: bool,
        cli_args: bool,
        assert_fail: bool,
    ) -> Self {
        Self {
            console_io,
            print_f32: false,
            print_f32_ln: false,
            print_f64: false,
            print_f64_ln: false,
            print_i64: false,
            print_i64_ln: false,
            print_u64: false,
            print_u64_ln: false,
            fs_write,
            fs_size,
            fs_read_byte,
            os_alloc_page,
            vec_grow,
            vec_free,
            fs_read_all,
            cli_args,
            assert_fail,
            std_rt: StdRtNeeds::default(),
        }
    }

    #[inline]
    pub(super) const fn with_std_rt(mut self, std_rt: StdRtNeeds) -> Self {
        self.std_rt = std_rt;
        self
    }

    #[inline]
    pub(super) const fn std_rt_mask(self) -> u8 {
        self.std_rt.std_rt_mask()
    }

    #[inline]
    pub(super) const fn with_float_prints(
        mut self,
        print_f32: bool,
        print_f32_ln: bool,
        print_f64: bool,
        print_f64_ln: bool,
    ) -> Self {
        self.print_f32 = print_f32;
        self.print_f32_ln = print_f32_ln;
        self.print_f64 = print_f64;
        self.print_f64_ln = print_f64_ln;
        self
    }

    #[inline]
    pub(super) const fn with_int64_prints(
        mut self,
        print_i64: bool,
        print_i64_ln: bool,
        print_u64: bool,
        print_u64_ln: bool,
    ) -> Self {
        self.print_i64 = print_i64;
        self.print_i64_ln = print_i64_ln;
        self.print_u64 = print_u64;
        self.print_u64_ln = print_u64_ln;
        self
    }

    #[inline]
    pub(super) const fn has_float_print(self) -> bool {
        self.print_f32 || self.print_f32_ln || self.print_f64 || self.print_f64_ln
    }

    #[inline]
    pub(super) const fn has_int64_print(self) -> bool {
        self.print_i64 || self.print_i64_ln || self.print_u64 || self.print_u64_ln
    }

    #[inline]
    pub(super) const fn has_console_io(self) -> bool {
        self.console_io || self.has_float_print() || self.has_int64_print()
    }

    #[inline]
    pub(super) const fn has_sys_io(self) -> bool {
        self.fs_write
            || self.fs_size
            || self.fs_read_byte
            || self.os_alloc_page
            || self.vec_grow
            || self.vec_free
            || self.fs_read_all
            || self.cli_args
            || self.assert_fail
    }
}

#[derive(Clone, Copy)]
pub(in crate::link) enum RuntimeKind {
    Standalone,
    HostJit(HostRuntimeCallbacks),
}

#[derive(Default)]
pub(super) struct SynthesizedRuntime {
    print_str: Option<usize>,
    print_i32: Option<usize>,
    print_i32_ln: Option<usize>,
    print_f32: Option<usize>,
    print_f32_ln: Option<usize>,
    print_f64: Option<usize>,
    print_f64_ln: Option<usize>,
    print_i64: Option<usize>,
    print_i64_ln: Option<usize>,
    print_u64: Option<usize>,
    print_u64_ln: Option<usize>,
    fs_write: Option<usize>,
    fs_size: Option<usize>,
    fs_read_byte: Option<usize>,
    os_alloc_page: Option<usize>,
    vec_grow: Option<usize>,
    vec_free: Option<usize>,
    fs_read_all: Option<usize>,
    cli_args: Option<usize>,
    assert_fail: Option<usize>,
    pub(in crate::link) std_dyn_imports: Vec<DynImportGroup>,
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

        if needs.has_float_print() {
            align_buf(code, fn_align);
            match kind {
                RuntimeKind::Standalone => match target.isa() {
                    IsaKind::X86_64 => {
                        let print_str_off = if target == TargetTriple::X86_64Windows {
                            match rt.print_str {
                                Some(off) => off,
                                None => {
                                    let p_str =
                                        x86_64::emit_win64_print_str(code, win64_iat_patches);
                                    symbol_offsets.insert("__zg_rt_print_str".to_string(), p_str);
                                    rt.print_str = Some(p_str);
                                    p_str
                                }
                            }
                        } else {
                            0
                        };
                        let stubs = float_x64::emit_x86_64_float_prints(
                            code,
                            target.abi(),
                            print_str_off,
                            needs.print_f32,
                            needs.print_f32_ln,
                            needs.print_f64,
                            needs.print_f64_ln,
                        );
                        rt.print_f32 = stubs.print_f32;
                        rt.print_f32_ln = stubs.print_f32_ln;
                        rt.print_f64 = stubs.print_f64;
                        rt.print_f64_ln = stubs.print_f64_ln;
                    }
                    IsaKind::AArch64 => {
                        let is_macos = target == TargetTriple::AArch64MacOS;
                        let stubs = float_a64::emit_aarch64_float_prints(
                            code,
                            is_macos,
                            needs.print_f32,
                            needs.print_f32_ln,
                            needs.print_f64,
                            needs.print_f64_ln,
                        );
                        rt.print_f32 = stubs.print_f32;
                        rt.print_f32_ln = stubs.print_f32_ln;
                        rt.print_f64 = stubs.print_f64;
                        rt.print_f64_ln = stubs.print_f64_ln;
                    }
                },
                RuntimeKind::HostJit(cb) => {
                    if needs.print_f32 || needs.print_f32_ln {
                        require_jit_fn(cb.print_f32_fn, "print_f32_fn")?;
                    }
                    if needs.print_f64 || needs.print_f64_ln {
                        require_jit_fn(cb.print_f64_fn, "print_f64_fn")?;
                    }
                    if needs.print_f32 {
                        rt.print_f32 = Some(emit_jit_print_float_bridge(
                            code,
                            target,
                            false,
                            cb.print_f32_fn as u64,
                        ));
                    }
                    if needs.print_f32_ln {
                        rt.print_f32_ln = Some(emit_jit_print_float_bridge(
                            code,
                            target,
                            true,
                            cb.print_f32_fn as u64,
                        ));
                    }
                    if needs.print_f64 {
                        rt.print_f64 = Some(emit_jit_print_float_bridge(
                            code,
                            target,
                            false,
                            cb.print_f64_fn as u64,
                        ));
                    }
                    if needs.print_f64_ln {
                        rt.print_f64_ln = Some(emit_jit_print_float_bridge(
                            code,
                            target,
                            true,
                            cb.print_f64_fn as u64,
                        ));
                    }
                }
            }
            if let Some(off) = rt.print_f32 {
                symbol_offsets.insert("__rux_rt_print_f32".to_string(), off);
            }
            if let Some(off) = rt.print_f32_ln {
                symbol_offsets.insert("__rux_rt_print_f32_ln".to_string(), off);
            }
            if let Some(off) = rt.print_f64 {
                symbol_offsets.insert("__rux_rt_print_f64".to_string(), off);
            }
            if let Some(off) = rt.print_f64_ln {
                symbol_offsets.insert("__rux_rt_print_f64_ln".to_string(), off);
            }
        }

        if needs.has_int64_print() {
            align_buf(code, fn_align);
            match kind {
                RuntimeKind::Standalone => match target.isa() {
                    IsaKind::X86_64 => {
                        let print_str_off = if target == TargetTriple::X86_64Windows {
                            match rt.print_str {
                                Some(off) => off,
                                None => {
                                    let p_str =
                                        x86_64::emit_win64_print_str(code, win64_iat_patches);
                                    symbol_offsets.insert("__zg_rt_print_str".to_string(), p_str);
                                    rt.print_str = Some(p_str);
                                    p_str
                                }
                            }
                        } else {
                            0
                        };
                        let stubs = x86_64::emit_x86_64_int64_prints(
                            code,
                            target.abi(),
                            print_str_off,
                            needs.print_i64,
                            needs.print_i64_ln,
                            needs.print_u64,
                            needs.print_u64_ln,
                        );
                        rt.print_i64 = stubs.print_i64;
                        rt.print_i64_ln = stubs.print_i64_ln;
                        rt.print_u64 = stubs.print_u64;
                        rt.print_u64_ln = stubs.print_u64_ln;
                    }
                    IsaKind::AArch64 => {
                        let is_macos = target == TargetTriple::AArch64MacOS;
                        let stubs = aarch64::emit_aarch64_int64_prints(
                            code,
                            is_macos,
                            needs.print_i64,
                            needs.print_i64_ln,
                            needs.print_u64,
                            needs.print_u64_ln,
                        );
                        rt.print_i64 = stubs.print_i64;
                        rt.print_i64_ln = stubs.print_i64_ln;
                        rt.print_u64 = stubs.print_u64;
                        rt.print_u64_ln = stubs.print_u64_ln;
                    }
                },
                RuntimeKind::HostJit(cb) => {
                    if needs.print_i64 || needs.print_i64_ln {
                        require_jit_fn(cb.print_i64_fn, "print_i64_fn")?;
                    }
                    if needs.print_u64 || needs.print_u64_ln {
                        require_jit_fn(cb.print_u64_fn, "print_u64_fn")?;
                    }
                    if needs.print_i64 {
                        rt.print_i64 = Some(emit_jit_print_i32_bridge(
                            code,
                            target,
                            false,
                            cb.print_i64_fn as u64,
                        ));
                    }
                    if needs.print_i64_ln {
                        rt.print_i64_ln = Some(emit_jit_print_i32_bridge(
                            code,
                            target,
                            true,
                            cb.print_i64_fn as u64,
                        ));
                    }
                    if needs.print_u64 {
                        rt.print_u64 = Some(emit_jit_print_i32_bridge(
                            code,
                            target,
                            false,
                            cb.print_u64_fn as u64,
                        ));
                    }
                    if needs.print_u64_ln {
                        rt.print_u64_ln = Some(emit_jit_print_i32_bridge(
                            code,
                            target,
                            true,
                            cb.print_u64_fn as u64,
                        ));
                    }
                }
            }
            if let Some(off) = rt.print_i64 {
                symbol_offsets.insert("__rux_rt_print_i64".to_string(), off);
            }
            if let Some(off) = rt.print_i64_ln {
                symbol_offsets.insert("__rux_rt_print_i64_ln".to_string(), off);
            }
            if let Some(off) = rt.print_u64 {
                symbol_offsets.insert("__rux_rt_print_u64".to_string(), off);
            }
            if let Some(off) = rt.print_u64_ln {
                symbol_offsets.insert("__rux_rt_print_u64_ln".to_string(), off);
            }
        }

        if needs.fs_write {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => {
                        x86_64::emit_win64_fs_write(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => x86_64::emit_linux_x64_fs_write(code),
                    TargetTriple::AArch64Linux => aarch64::emit_aarch64_fs_write(code, false),
                    TargetTriple::AArch64MacOS => aarch64::emit_aarch64_fs_write(code, true),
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
                    TargetTriple::X86_64Windows => {
                        x86_64::emit_win64_fs_size(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => x86_64::emit_linux_x64_fs_size(code),
                    TargetTriple::AArch64Linux => aarch64::emit_aarch64_fs_size(code, false),
                    TargetTriple::AArch64MacOS => aarch64::emit_aarch64_fs_size(code, true),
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
                    TargetTriple::X86_64Windows => {
                        x86_64::emit_win64_fs_read_byte(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => x86_64::emit_linux_x64_fs_read_byte(code),
                    TargetTriple::AArch64Linux => aarch64::emit_aarch64_fs_read_byte(code, false),
                    TargetTriple::AArch64MacOS => aarch64::emit_aarch64_fs_read_byte(code, true),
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
                        x86_64::emit_win64_os_alloc_page(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => x86_64::emit_linux_x64_os_alloc_page(code),
                    TargetTriple::AArch64Linux => aarch64::emit_aarch64_os_alloc_page(code, false),
                    TargetTriple::AArch64MacOS => aarch64::emit_aarch64_os_alloc_page(code, true),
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
                    TargetTriple::X86_64Windows => {
                        x86_64::emit_win64_vec_grow(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => x86_64::emit_linux_x64_vec_grow(code),
                    TargetTriple::AArch64Linux => aarch64::emit_aarch64_vec_grow(code, false),
                    TargetTriple::AArch64MacOS => aarch64::emit_aarch64_vec_grow(code, true),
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
                    TargetTriple::X86_64Windows => {
                        x86_64::emit_win64_vec_free(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => x86_64::emit_linux_x64_vec_free(code),
                    TargetTriple::AArch64Linux => aarch64::emit_aarch64_vec_free(code, false),
                    TargetTriple::AArch64MacOS => aarch64::emit_aarch64_vec_free(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.vec_free_fn, "vec_free_fn")?;
                    emit_jit_direct_bridge(code, target, cb.vec_free_fn as u64)
                }
            };
            symbol_offsets.insert("__rux_rt_vec_free".to_string(), off);
            rt.vec_free = Some(off);
        }

        if needs.fs_read_all {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => {
                        sys_x64::emit_win64_fs_read_all(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => sys_x64::emit_linux_x64_fs_read_all(code),
                    TargetTriple::AArch64Linux => sys_a64::emit_aarch64_fs_read_all(code, false),
                    TargetTriple::AArch64MacOS => sys_a64::emit_aarch64_fs_read_all(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.fs_read_all_fn, "fs_read_all_fn")?;
                    emit_jit_direct_bridge(code, target, cb.fs_read_all_fn as u64)
                }
            };
            symbol_offsets.insert("__rux_rt_fs_read_all".to_string(), off);
            rt.fs_read_all = Some(off);
        }

        if needs.cli_args {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => {
                        sys_x64::emit_win64_cli_args(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => sys_x64::emit_linux_x64_cli_args(code),
                    TargetTriple::AArch64Linux => sys_a64::emit_aarch64_cli_args(code, false),
                    TargetTriple::AArch64MacOS => sys_a64::emit_aarch64_cli_args(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.cli_argc_fn, "cli_argc_fn")?;
                    require_jit_fn(cb.cli_arg_at_fn, "cli_arg_at_fn")?;
                    match target.isa() {
                        IsaKind::X86_64 => sys_x64::emit_x86_64_jit_cli_args_bridge(
                            code,
                            target.abi(),
                            cb.cli_argc_fn as u64,
                            cb.cli_arg_at_fn as u64,
                        ),
                        IsaKind::AArch64 => sys_a64::emit_aarch64_jit_cli_args_bridge(
                            code,
                            cb.cli_argc_fn as u64,
                            cb.cli_arg_at_fn as u64,
                        ),
                    }
                }
            };
            symbol_offsets.insert("__rux_rt_cli_args".to_string(), off);
            rt.cli_args = Some(off);
        }

        if needs.assert_fail {
            align_buf(code, fn_align);
            let off = match kind {
                RuntimeKind::Standalone => match target {
                    TargetTriple::X86_64Windows => {
                        sys_x64::emit_win64_assert_fail(code, win64_iat_patches)
                    }
                    TargetTriple::X86_64Linux => sys_x64::emit_linux_x64_assert_fail(code),
                    TargetTriple::AArch64Linux => sys_a64::emit_aarch64_assert_fail(code, false),
                    TargetTriple::AArch64MacOS => sys_a64::emit_aarch64_assert_fail(code, true),
                },
                RuntimeKind::HostJit(cb) => {
                    require_jit_fn(cb.test_fail_fn, "test_fail_fn")?;
                    emit_jit_direct_bridge(code, target, cb.test_fail_fn as u64)
                }
            };
            symbol_offsets.insert("__rux_rt_assert_fail".to_string(), off);
            rt.assert_fail = Some(off);
        }

        if !needs.std_rt.is_empty() {
            rt.std_dyn_imports =
                synthesize_std_rt(code, target, kind, needs.std_rt, symbol_offsets)?;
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

    pub(super) fn fs_read_all(&self) -> Result<usize, String> {
        self.fs_read_all
            .ok_or_else(|| "Missing runtime fs_read_all stub".to_string())
    }

    pub(super) fn cli_args(&self) -> Result<usize, String> {
        self.cli_args
            .ok_or_else(|| "Missing runtime cli_args stub".to_string())
    }

    pub(super) fn assert_fail(&self) -> Result<usize, String> {
        self.assert_fail
            .ok_or_else(|| "Missing runtime assert_fail stub".to_string())
    }

    pub(super) fn print_float(&self, is_f64: bool, newline: bool) -> Result<usize, String> {
        match (is_f64, newline) {
            (false, false) => self.print_f32,
            (false, true) => self.print_f32_ln,
            (true, false) => self.print_f64,
            (true, true) => self.print_f64_ln,
        }
        .ok_or_else(|| "Missing runtime print_float stub".to_string())
    }

    pub(super) fn print_int64(&self, signed: bool, newline: bool) -> Result<usize, String> {
        match (signed, newline) {
            (true, false) => self.print_i64,
            (true, true) => self.print_i64_ln,
            (false, false) => self.print_u64,
            (false, true) => self.print_u64_ln,
        }
        .ok_or_else(|| "Missing runtime print_int64 stub".to_string())
    }
}

#[inline]
pub(in crate::link) fn require_jit_fn(addr: usize, name: &str) -> Result<(), String> {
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
pub(in crate::link) fn align_buf(code: &mut Vec<u8>, align: usize) {
    let step = align.max(1);
    if !code.is_empty() {
        let rem = code.len() % step;
        if rem != 0 {
            code.resize(code.len() + (step - rem), 0);
        }
    }
}

fn synthesize_standalone_console(
    code: &mut Vec<u8>,
    target: TargetTriple,
    win64_iat_patches: &mut Vec<IatPatch>,
) -> (usize, usize, usize) {
    match target {
        TargetTriple::X86_64Windows => {
            let p_str = x86_64::emit_win64_print_str(code, win64_iat_patches);
            let p_i32 = x86_64::emit_x86_64_print_i32(code, AbiKind::Win64, false, p_str);
            let p_ln = x86_64::emit_x86_64_print_i32(code, AbiKind::Win64, true, p_str);
            (p_str, p_i32, p_ln)
        }
        TargetTriple::X86_64Linux => {
            let p_str = x86_64::emit_linux_x64_print_str(code);
            let p_i32 = x86_64::emit_x86_64_print_i32(code, AbiKind::SysV64, false, p_str);
            let p_ln = x86_64::emit_x86_64_print_i32(code, AbiKind::SysV64, true, p_str);
            (p_str, p_i32, p_ln)
        }
        TargetTriple::AArch64Linux => {
            let p_str = aarch64::emit_aarch64_print_str(code, false);
            let p_i32 = aarch64::emit_aarch64_print_i32(code, false, false);
            let p_ln = aarch64::emit_aarch64_print_i32(code, true, false);
            (p_str, p_i32, p_ln)
        }
        TargetTriple::AArch64MacOS => {
            let p_str = aarch64::emit_aarch64_print_str(code, true);
            let p_i32 = aarch64::emit_aarch64_print_i32(code, false, true);
            let p_ln = aarch64::emit_aarch64_print_i32(code, true, true);
            (p_str, p_i32, p_ln)
        }
    }
}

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

pub(in crate::link) fn emit_jit_direct_bridge(code: &mut Vec<u8>, target: TargetTriple, fn_addr: u64) -> usize {
    match target.isa() {
        IsaKind::X86_64 => x86_64::emit_x86_64_jit_direct_bridge(code, fn_addr),
        IsaKind::AArch64 => aarch64::emit_aarch64_jit_bridge(code, None, fn_addr),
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
            x86_64::emit_x86_64_jit_print_i32_bridge(code, target.abi(), newline, fn_addr)
        }
        IsaKind::AArch64 => aarch64::emit_aarch64_jit_bridge(code, Some(newline), fn_addr),
    }
}

fn emit_jit_print_float_bridge(
    code: &mut Vec<u8>,
    target: TargetTriple,
    newline: bool,
    fn_addr: u64,
) -> usize {
    match target.isa() {
        IsaKind::X86_64 => {
            x86_64::emit_x86_64_jit_print_float_bridge(code, target.abi(), newline, fn_addr)
        }
        IsaKind::AArch64 => aarch64::emit_aarch64_jit_print_float_bridge(code, newline, fn_addr),
    }
}
