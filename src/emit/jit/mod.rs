//! Host native physical CPU W^X in-memory JIT executor, stdout capture, and OS callbacks.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::link`, maintaining
//! complete orthogonality from all frontend, MIR, ISA, and sibling `emit` container backends.

mod callbacks;
mod dyn_sym;
mod platform;
mod std_rt;

pub use crate::link::HostRuntimeCallbacks;
pub use callbacks::{
    host_jit_cli_arg_at, host_jit_cli_argc, host_jit_fs_read_all, host_jit_fs_read_byte,
    host_jit_fs_size, host_jit_fs_write, host_jit_live_alloc_count, host_jit_os_alloc_page,
    host_jit_print_f32, host_jit_print_f64, host_jit_print_i32, host_jit_print_i32_ptr,
    host_jit_print_i64, host_jit_print_str, host_jit_print_str_ptr, host_jit_print_u64,
    host_jit_test_fail, host_jit_vec_free, host_jit_vec_grow, host_print_i32_ptr,
    host_print_str_ptr,
};
pub use std_rt::{
    host_jit_alloc, host_jit_alloc_zeroed, host_jit_catch_unwind, host_jit_dealloc,
    host_jit_panic_abort, host_jit_realloc, host_jit_std_live_alloc_count, host_jit_tls_get,
    host_jit_unwind_pop, host_jit_unwind_push, host_jit_unwind_raise,
};

use crate::core::TargetTriple;
use crate::link::LinkedImage;
use std::time::Duration;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Execution outcome returned by `JitExecutor::execute_audited`, capturing the live heap allocation
/// count in `JIT_VEC_ARENA` prior to post-run cleanup.
#[derive(Debug, Clone)]
pub struct JitExecReport {
    pub exit_code: i32,
    pub stdout: String,
    pub elapsed: Duration,
    pub live_allocs: usize,
    pub assertion_failed: Option<u32>,
}

pub struct JitExecutor;

/// Type alias matching top-level `JitRunner` contract.
pub type JitRunner = JitExecutor;

impl JitExecutor {
    /// Returns the complete table of host `extern "C"` runtime callbacks for `StaticLinker::link_host_jit`.
    #[inline]
    pub fn host_callbacks() -> HostRuntimeCallbacks {
        callbacks::build_host_callbacks(std_rt::build_std_host_callbacks())
    }

    #[inline]
    pub fn host_print_i32_ptr() -> u64 {
        host_print_i32_ptr()
    }

    #[inline]
    pub fn host_print_str_ptr() -> u64 {
        host_print_str_ptr()
    }

    /// Executes a `LinkedImage` on the host CPU with strict W^X memory protection (`RW` -> `RX`),
    /// sampling `live_allocs` before clearing `JIT_VEC_ARENA`.
    pub fn execute_audited(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<JitExecReport, String> {
        Self::execute_audited_with_args(image, arg0, arg1, &[])
    }

    /// Executes a `LinkedImage` on the host CPU with injected `cli_args`, sampling `live_allocs`
    /// and `assertion_failed` before clearing TLS arenas.
    pub fn execute_audited_with_args(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
        cli_args: &[String],
    ) -> Result<JitExecReport, String> {
        let host = TargetTriple::host();
        if image.target != host {
            return Err(format!(
                "JIT target mismatch: LinkedImage was compiled for `{}`, cannot execute on host `{}`",
                image.target.as_str(),
                host.as_str()
            ));
        }
        if image.code.is_empty() {
            return Err("Cannot JIT-execute an empty LinkedImage::code".to_string());
        }
        if image.entry_offset >= image.code.len() {
            return Err(format!(
                "JIT entry_offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }
        if matches!(
            host,
            TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS
        ) && image.entry_offset % 4 != 0
        {
            return Err(format!(
                "AArch64 JIT entry_offset ({}) must be 4-byte aligned",
                image.entry_offset
            ));
        }

        callbacks::prepare_tls_for_run(cli_args);
        std_rt::prepare_std_tls_for_run();

        let mut prepared = match dyn_sym::prepare_jit_image(image) {
            Ok(p) => p,
            Err(e) => {
                let _ = std_rt::drain_std_tls_after_run();
                let _ = callbacks::drain_tls_after_run();
                return Err(e);
            }
        };
        if let Err(e) = prepared.validate_rw_region() {
            let _ = std_rt::drain_std_tls_after_run();
            let _ = callbacks::drain_tls_after_run();
            return Err(e);
        }

        // Allocate 16KB-aligned pages compatible with both 4KB (x86_64/Linux) and 16KB (Apple Silicon) hosts.
        let alloc_size = align_up(prepared.code.len(), 0x4000);
        let run_res = platform::run_machine_code(
            &prepared.code,
            alloc_size,
            image.entry_offset,
            arg0,
            arg1,
            std_rt::call_with_panic_trap,
        );
        drop(prepared);
        let std_live = std_rt::drain_std_tls_after_run();
        let (vec_live, assertion_failed, captured) = callbacks::drain_tls_after_run();
        let live_allocs = vec_live + std_live;
        let (mut exit_code, elapsed) = run_res?;
        if assertion_failed.is_some() {
            exit_code = 101;
        }

        Ok(JitExecReport {
            exit_code,
            stdout: captured,
            elapsed,
            live_allocs,
            assertion_failed,
        })
    }

    /// Executes a `LinkedImage` on the host CPU with strict W^X memory protection (`RW` -> `RX`),
    /// returning `(exit_code, captured_stdout, elapsed)`.
    pub fn execute(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<(i32, String, Duration), String> {
        let report = Self::execute_audited(image, arg0, arg1)?;
        Ok((report.exit_code, report.stdout, report.elapsed))
    }

    #[inline]
    pub fn run(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
    ) -> Result<(i32, String, Duration), String> {
        Self::execute(image, arg0, arg1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::OptLevel;
    use crate::link::{IcfReport, ImageLayoutStats};
    use std::collections::HashMap;

    fn make_host_image(code: Vec<u8>) -> LinkedImage {
        LinkedImage {
            target: TargetTriple::host(),
            opt_level: OptLevel::O0,
            code,
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: true,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(),
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn emit_x64_alloc_stub(free_after: bool) -> Vec<u8> {
        let cb = JitExecutor::host_callbacks();
        let grow = (cb.vec_grow_fn as u64).to_le_bytes();
        let free = (cb.vec_free_fn as u64).to_le_bytes();
        let mut code = Vec::new();
        if cfg!(windows) {
            // sub rsp, 0x38; xor eax, eax; mov [rsp+0x20], rax; mov [rsp+0x28], rax
            code.extend_from_slice(&[
                0x48, 0x83, 0xEC, 0x38, 0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x20, 0x48, 0x89,
                0x44, 0x24, 0x28,
            ]);
            // lea rcx, [rsp+0x20]; mov edx, 4; mov rax, grow; call rax
            code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x20, 0xBA, 0x04, 0x00, 0x00, 0x00]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow);
            code.extend_from_slice(&[0xFF, 0xD0]);
            if free_after {
                code.extend_from_slice(&[
                    0x48, 0x8D, 0x4C, 0x24, 0x20, 0xBA, 0x04, 0x00, 0x00, 0x00,
                ]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            // mov eax, 42; add rsp, 0x38; ret
            code.extend_from_slice(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x38, 0xC3]);
        } else {
            // sub rsp, 0x18; xor eax, eax; mov [rsp], rax; mov [rsp+8], rax
            code.extend_from_slice(&[
                0x48, 0x83, 0xEC, 0x18, 0x31, 0xC0, 0x48, 0x89, 0x04, 0x24, 0x48, 0x89, 0x44,
                0x24, 0x08,
            ]);
            // mov rdi, rsp; mov esi, 4; mov rax, grow; call rax
            code.extend_from_slice(&[0x48, 0x89, 0xE7, 0xBE, 0x04, 0x00, 0x00, 0x00]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow);
            code.extend_from_slice(&[0xFF, 0xD0]);
            if free_after {
                code.extend_from_slice(&[0x48, 0x89, 0xE7, 0xBE, 0x04, 0x00, 0x00, 0x00]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            // mov eax, 42; add rsp, 0x18; ret
            code.extend_from_slice(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x18, 0xC3]);
        }
        code
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_execute_audited_samples_live_allocs_before_arena_clear() {
        let leak_img = make_host_image(emit_x64_alloc_stub(false));
        let leak_report = JitExecutor::execute_audited(&leak_img, 0, 0).unwrap();
        assert_eq!(leak_report.exit_code, 42);
        assert_eq!(leak_report.live_allocs, 1);
        assert_eq!(host_jit_live_alloc_count(), 0);

        let clean_img = make_host_image(emit_x64_alloc_stub(true));
        let clean_report = JitExecutor::execute_audited(&clean_img, 0, 0).unwrap();
        assert_eq!(clean_report.exit_code, 42);
        assert_eq!(clean_report.live_allocs, 0);
        assert_eq!(host_jit_live_alloc_count(), 0);
    }

    #[test]
    fn test_execute_audited_rejects_empty_code() {
        let empty = make_host_image(Vec::new());
        assert!(JitExecutor::execute_audited(&empty, 0, 0).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_host_jit_vec_free_skips_cap_zero_static_rodata_and_frees_heap() {
        let cb = JitExecutor::host_callbacks();
        let free_addr = (cb.vec_free_fn as u64).to_le_bytes();
        let grow_addr = (cb.vec_grow_fn as u64).to_le_bytes();
        let print_addr = (cb.print_str_fn as u64).to_le_bytes();
        let static_msg = b"JitStaticOk";
        let mut code = Vec::new();

        if cfg!(windows) {
            // sub rsp, 0x48 (32B shadow + 2x16B descriptors at [rsp+0x20] and [rsp+0x30])
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x48]);
            // lea rax, [rip + disp32] -> patched to point at static_msg at end of code
            let lea_off = code.len();
            code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
            // Store [ptr_lo, ptr_hi, len=11, cap=0] at [rsp+0x20..0x30]
            code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20]); // mov [rsp+0x20], rax
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x28]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x2C, 0, 0, 0, 0]);
            // print_str_fn(rcx = ptr, rdx = 11)
            code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x20]);
            code.extend_from_slice(&[0xBA]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&print_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // Free static descriptor twice (cap == 0 must never panic or corrupt arena)
            for _ in 0..2 {
                code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x20, 0xBA, 0x01, 0, 0, 0]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free_addr);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            // Also allocate and free a heap descriptor at [rsp+0x30]
            code.extend_from_slice(&[
                0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x30, 0x48, 0x89, 0x44, 0x24, 0x38,
            ]);
            code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x30, 0xBA, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x30, 0xBA, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&free_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // Check [rsp+0x20] and [rsp+0x28] were zeroed by free: return 42 if zero else 1
            code.extend_from_slice(&[0x48, 0x8B, 0x44, 0x24, 0x20, 0x48, 0x0B, 0x44, 0x24, 0x28]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x74, 0x05, 0xB8, 1, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);

            let msg_off = code.len();
            code.extend_from_slice(static_msg);
            let disp32 = (msg_off as i64 - (lea_off + 7) as i64) as i32;
            code[lea_off + 3..lea_off + 7].copy_from_slice(&disp32.to_le_bytes());
        } else {
            // SysV64: sub rsp, 0x28 (two 16B descriptors at [rsp] and [rsp+0x10])
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            let lea_off = code.len();
            code.extend_from_slice(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x89, 0x04, 0x24]);
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x08]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0xC7, 0x44, 0x24, 0x0C, 0, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x8B, 0x3C, 0x24, 0xBE]);
            code.extend_from_slice(&(static_msg.len() as u32).to_le_bytes());
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&print_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            for _ in 0..2 {
                code.extend_from_slice(&[0x48, 0x89, 0xE7, 0xBE, 0x01, 0, 0, 0]);
                code.extend_from_slice(&[0x48, 0xB8]);
                code.extend_from_slice(&free_addr);
                code.extend_from_slice(&[0xFF, 0xD0]);
            }
            code.extend_from_slice(&[
                0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x10, 0x48, 0x89, 0x44, 0x24, 0x18,
            ]);
            code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x10, 0xBE, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&grow_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0x8D, 0x7C, 0x24, 0x10, 0xBE, 0x04, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&free_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0x8B, 0x04, 0x24, 0x48, 0x0B, 0x44, 0x24, 0x08]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x74, 0x05, 0xB8, 1, 0, 0, 0]);
            code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

            let msg_off = code.len();
            code.extend_from_slice(static_msg);
            let disp32 = (msg_off as i64 - (lea_off + 7) as i64) as i32;
            code[lea_off + 3..lea_off + 7].copy_from_slice(&disp32.to_le_bytes());
        }

        let img = make_host_image(code);
        let report = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(report.exit_code, 42);
        assert_eq!(report.stdout, "JitStaticOk");
        assert_eq!(report.live_allocs, 0);
        assert_eq!(host_jit_live_alloc_count(), 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_host_jit_print_f32_and_f64_live_execution() {
        let cb = JitExecutor::host_callbacks();
        let f32_addr = (cb.print_f32_fn as u64).to_le_bytes();
        let f64_addr = (cb.print_f64_fn as u64).to_le_bytes();
        let mut code = Vec::new();
        let f32_bits = 2.5_f32.to_bits();
        let f64_bits = (-0.0_f64).to_bits();

        if cfg!(windows) {
            // sub rsp, 0x28
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            // mov eax, f32_bits; movd xmm0, eax; mov edx, 1; mov rax, f32_addr; call rax
            code.push(0xB8);
            code.extend_from_slice(&f32_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0, 0xBA, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&f32_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // mov rax, f64_bits; movq xmm0, rax; xor edx, edx; mov rax, f64_addr; call rax
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&f64_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x31, 0xD2, 0x48, 0xB8]);
            code.extend_from_slice(&f64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // mov eax, 7; add rsp, 0x28; ret
            code.extend_from_slice(&[0xB8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        } else {
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
            code.push(0xB8);
            code.extend_from_slice(&f32_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0, 0xBF, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&f32_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&f64_bits.to_le_bytes());
            code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x31, 0xFF, 0x48, 0xB8]);
            code.extend_from_slice(&f64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0xB8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);
        }

        let img = make_host_image(code);
        let rep = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(rep.exit_code, 7);
        assert_eq!(rep.stdout, "2.5\n-0");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_host_jit_print_i64_and_u64_live_execution() {
        let cb = JitExecutor::host_callbacks();
        assert_ne!(cb.print_i64_fn, 0);
        assert_ne!(cb.print_u64_fn, 0);
        let i64_addr = (cb.print_i64_fn as u64).to_le_bytes();
        let u64_addr = (cb.print_u64_fn as u64).to_le_bytes();
        let mut code = Vec::new();
        let min_i64 = (i64::MIN as u64).to_le_bytes();
        let max_u64 = u64::MAX.to_le_bytes();
        let neg42 = (-42i64 as u64).to_le_bytes();

        if cfg!(windows) {
            // sub rsp, 0x28
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
            // print_i64(i64::MIN, newline=1)
            code.extend_from_slice(&[0x48, 0xB9]); // mov rcx, imm64
            code.extend_from_slice(&min_i64);
            code.extend_from_slice(&[0xBA, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // print_u64(u64::MAX, newline=1)
            code.extend_from_slice(&[0x48, 0xB9]);
            code.extend_from_slice(&max_u64);
            code.extend_from_slice(&[0xBA, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&u64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // print_i64(-42, newline=0)
            code.extend_from_slice(&[0x48, 0xB9]);
            code.extend_from_slice(&neg42);
            code.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]); // xor edx, edx; mov rax, addr
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            // mov eax, 42; add rsp, 0x28; ret
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        } else {
            code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
            code.extend_from_slice(&[0x48, 0xBF]); // mov rdi, imm64
            code.extend_from_slice(&min_i64);
            code.extend_from_slice(&[0xBE, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0xBF]);
            code.extend_from_slice(&max_u64);
            code.extend_from_slice(&[0xBE, 1, 0, 0, 0, 0x48, 0xB8]);
            code.extend_from_slice(&u64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0x48, 0xBF]);
            code.extend_from_slice(&neg42);
            code.extend_from_slice(&[0x31, 0xF6, 0x48, 0xB8]); // xor esi, esi
            code.extend_from_slice(&i64_addr);
            code.extend_from_slice(&[0xFF, 0xD0]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);
        }

        let img = make_host_image(code);
        let rep = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(rep.exit_code, 42);
        assert_eq!(
            rep.stdout,
            "-9223372036854775808\n18446744073709551615\n-42"
        );
    }
}
