//! x86-64 zero-CRT M2-B runtime stubs (`FsReadAll`, `CliArgs`, `AssertFail`) for Win64 and Linux SysV64.

use super::x86_64::X64Stub;
use crate::core::AbiKind;
use crate::link::{IatPatch, Win64Import};

const LBL_0: u8 = 0;
const LBL_1: u8 = 1;
const LBL_2: u8 = 2;
const LBL_3: u8 = 3;
const LBL_4: u8 = 4;
const LBL_5: u8 = 5;
const LBL_6: u8 = 6;
const LBL_7: u8 = 7;
const LBL_8: u8 = 8;
const LBL_9: u8 = 9;

/// Emits the HostJit trampoline for `RuntimeCliArgs(idx: i32, dst_str: *mut u32)`.
pub(super) fn emit_x86_64_jit_cli_args_bridge(
    code: &mut Vec<u8>,
    abi: AbiKind,
    argc_fn: u64,
    arg_at_fn: u64,
) -> usize {
    let start = code.len();
    match abi {
        AbiKind::Win64 => code.extend_from_slice(&[0x85, 0xC9]), // test ecx, ecx
        _ => code.extend_from_slice(&[0x85, 0xFF]),              // test edi, edi
    }
    code.extend_from_slice(&[0x7C, 12]); // jl .argc (+12)
    code.extend_from_slice(&[0x48, 0xB8]); // mov rax, arg_at_fn
    code.extend_from_slice(&arg_at_fn.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
    code.extend_from_slice(&[0x48, 0xB8]); // .argc: mov rax, argc_fn
    code.extend_from_slice(&argc_fn.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
    start
}

/// Emits Win64 `AssertFail(_line: i32)` -> `ExitProcess(101)`.
pub(super) fn emit_win64_assert_fail(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    let mut s = X64Stub::new();
    s.emit(&[0xB9, 101, 0, 0, 0]); // mov ecx, 101
    s.emit(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    s.call_iat(Win64Import::ExitProcess);
    s.emit(&[0xC3]); // ret
    s.append_to(code, iat_patches)
}

/// Emits Linux x86-64 `AssertFail(_line: i32)` -> `SYS_exit(101)`.
pub(super) fn emit_linux_x64_assert_fail(code: &mut Vec<u8>) -> usize {
    let start = code.len();
    code.extend_from_slice(&[0xBF, 101, 0, 0, 0]); // mov edi, 101
    code.extend_from_slice(&[0xB8, 60, 0, 0, 0]); // mov eax, 60 (SYS_exit)
    code.extend_from_slice(&[0x0F, 0x05]); // syscall
    start
}

/// Emits Win64 `FsReadAll(path_desc: *const u32, dst_vec: *mut u32, _is_string: i32) -> i32`.
pub(super) fn emit_win64_fs_read_all(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    let mut s = X64Stub::new();
    // Save callee-saved registers (8 pushes) + sub rsp, 0x458 (16-byte aligned).
    s.emit(&[0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    s.emit(&[0x48, 0x81, 0xEC, 0x58, 0x04, 0x00, 0x00]); // sub rsp, 0x458

    // r12 = dst_vec; zero-initialize dst_vec[0..16].
    s.emit(&[0x49, 0x89, 0xD4]); // mov r12, rdx
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.emit(&[0x49, 0x89, 0x04, 0x24]); // mov [r12], rax
    s.emit(&[0x49, 0x89, 0x44, 0x24, 0x08]); // mov [r12+8], rax

    // rsi = path_ptr, ebx = path_len.
    s.emit(&[0x48, 0x8B, 0x31]); // mov rsi, [rcx]
    s.emit(&[0x8B, 0x59, 0x08]); // mov ebx, [rcx+8]
    s.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    s.jcc8(0x74, LBL_0); // jz .err
    s.emit(&[0x81, 0xFB, 0x00, 0x04, 0x00, 0x00]); // cmp ebx, 1024
    s.jcc8(0x73, LBL_0); // jae .err

    // Copy path_len bytes to [rsp + 0x40] and NUL-terminate.
    s.emit(&[0x48, 0x8D, 0x7C, 0x24, 0x40]); // lea rdi, [rsp+0x40]
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.bind(LBL_1); // .copy_loop
    s.emit(&[0x39, 0xD9]); // cmp ecx, ebx
    s.jcc8(0x73, LBL_2); // jae .copy_done
    s.emit(&[0x8A, 0x04, 0x0E]); // mov al, [rsi+rcx]
    s.emit(&[0x88, 0x04, 0x0F]); // mov [rdi+rcx], al
    s.emit(&[0xFF, 0xC1]); // inc ecx
    s.jcc8(0xEB, LBL_1); // jmp .copy_loop
    s.bind(LBL_2); // .copy_done
    s.emit(&[0xC6, 0x04, 0x0F, 0x00]); // mov byte ptr [rdi+rcx], 0

    // CreateFileA(rdi, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, 0)
    s.emit(&[0x48, 0x89, 0xF9]); // mov rcx, rdi
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000
    s.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1
    s.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    s.emit(&[0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]); // [rsp+0x20] = 3
    s.emit(&[0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]); // [rsp+0x28] = 0x80
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x30] = 0
    s.call_iat(Win64Import::CreateFileA);
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]); // cmp rax, -1
    s.jcc8(0x74, LBL_0); // je .err
    s.emit(&[0x49, 0x89, 0xC5]); // mov r13, rax (hFile)

    // GetFileSize(r13, 0)
    s.emit(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    s.emit(&[0x31, 0xD2]); // xor edx, edx
    s.call_iat(Win64Import::GetFileSize);
    s.emit(&[0x83, 0xF8, 0xFF]); // cmp eax, -1
    s.jcc8(0x74, LBL_4); // je .close_err
    s.emit(&[0x41, 0x89, 0xC6]); // mov r14d, eax (file_size)
    s.emit(&[0x45, 0x85, 0xF6]); // test r14d, r14d
    s.jcc8(0x74, LBL_5); // jz .close_ok

    // r15d = (r14d + 4095) & !4095
    s.emit(&[0x45, 0x8D, 0xBE, 0xFF, 0x0F, 0x00, 0x00]); // lea r15d, [r14+4095]
    s.emit(&[0x41, 0x81, 0xE7, 0x00, 0xF0, 0xFF, 0xFF]); // and r15d, -4096

    // VirtualAlloc(0, r15d, 0x3000, 0x04)
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.emit(&[0x44, 0x89, 0xFA]); // mov edx, r15d
    s.emit(&[0x41, 0xB8, 0x00, 0x30, 0x00, 0x00]); // mov r8d, 0x3000
    s.emit(&[0x41, 0xB9, 0x04, 0x00, 0x00, 0x00]); // mov r9d, 4
    s.call_iat(Win64Import::VirtualAlloc);
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x74, LBL_4); // jz .close_err
    s.emit(&[0x48, 0x89, 0xC5]); // mov rbp, rax (buf)

    // ReadFile(r13, rbp, r14d, &[rsp+0x38], 0)
    s.emit(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    s.emit(&[0x48, 0x89, 0xEA]); // mov rdx, rbp
    s.emit(&[0x45, 0x89, 0xF0]); // mov r8d, r14d
    s.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x38]); // lea r9, [rsp+0x38]
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x20] = 0
    s.call_iat(Win64Import::ReadFile);
    s.emit(&[0x85, 0xC0]); // test eax, eax
    s.jcc8(0x74, LBL_3); // jz .free_close_err

    // Write dst_vec = [rbp, bytes_read, aligned].
    s.emit(&[0x49, 0x89, 0x2C, 0x24]); // mov [r12], rbp
    s.emit(&[0x8B, 0x44, 0x24, 0x38]); // mov eax, [rsp+0x38]
    s.emit(&[0x41, 0x89, 0x44, 0x24, 0x08]); // mov [r12+8], eax
    s.emit(&[0x45, 0x89, 0x7C, 0x24, 0x0C]); // mov [r12+12], r15d

    s.bind(LBL_5); // .close_ok
    s.emit(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    s.call_iat(Win64Import::CloseHandle);
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.jcc8(0xEB, LBL_6); // jmp .ret

    s.bind(LBL_3); // .free_close_err
    s.emit(&[0x48, 0x89, 0xE9]); // mov rcx, rbp
    s.emit(&[0x31, 0xD2]); // xor edx, edx
    s.emit(&[0x41, 0xB8, 0x00, 0x80, 0x00, 0x00]); // mov r8d, 0x8000 (MEM_RELEASE)
    s.call_iat(Win64Import::VirtualFree);

    s.bind(LBL_4); // .close_err
    s.emit(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    s.call_iat(Win64Import::CloseHandle);

    s.bind(LBL_0); // .err
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]); // mov eax, -1

    s.bind(LBL_6); // .ret
    s.emit(&[0x48, 0x81, 0xC4, 0x58, 0x04, 0x00, 0x00]); // add rsp, 0x458
    s.emit(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B]);
    s.emit(&[0xC3]);
    s.append_to(code, iat_patches)
}

/// Emits Linux x86-64 `FsReadAll(path_desc: *const u32, dst_vec: *mut u32, _is_string: i32) -> i32`.
pub(super) fn emit_linux_x64_fs_read_all(code: &mut Vec<u8>) -> usize {
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]); // push rbx, r12..r15
    s.emit(&[0x48, 0x81, 0xEC, 0x10, 0x04, 0x00, 0x00]); // sub rsp, 1040

    // r12 = dst_vec; zero-initialize dst_vec.
    s.emit(&[0x49, 0x89, 0xF4]); // mov r12, rsi
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.emit(&[0x49, 0x89, 0x04, 0x24]); // mov [r12], rax
    s.emit(&[0x49, 0x89, 0x44, 0x24, 0x08]); // mov [r12+8], rax

    // rsi = path_ptr, ebx = path_len.
    s.emit(&[0x48, 0x8B, 0x37]); // mov rsi, [rdi]
    s.emit(&[0x8B, 0x5F, 0x08]); // mov ebx, [rdi+8]
    s.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    s.jcc8(0x74, LBL_0); // jz .err
    s.emit(&[0x81, 0xFB, 0x00, 0x04, 0x00, 0x00]); // cmp ebx, 1024
    s.jcc8(0x73, LBL_0); // jae .err

    // Copy path to [rsp] and NUL-terminate.
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.bind(LBL_1);
    s.emit(&[0x39, 0xD9]); // cmp ecx, ebx
    s.jcc8(0x73, LBL_2); // jae .copy_done
    s.emit(&[0x8A, 0x04, 0x0E]); // mov al, [rsi+rcx]
    s.emit(&[0x88, 0x04, 0x0C]); // mov [rsp+rcx], al
    s.emit(&[0xFF, 0xC1]); // inc ecx
    s.jcc8(0xEB, LBL_1);
    s.bind(LBL_2);
    s.emit(&[0xC6, 0x04, 0x0C, 0x00]); // mov byte ptr [rsp+rcx], 0

    // openat(-100, rsp, 0, 0) -> rax = 257
    s.emit(&[0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF]); // mov rdi, -100
    s.emit(&[0x48, 0x89, 0xE6]); // mov rsi, rsp
    s.emit(&[0x31, 0xD2]); // xor edx, edx
    s.emit(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    s.emit(&[0xB8, 0x01, 0x01, 0x00, 0x00]); // mov eax, 257
    s.emit(&[0x0F, 0x05]); // syscall
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x78, LBL_0); // js .err
    s.emit(&[0x49, 0x89, 0xC5]); // mov r13, rax (fd)

    // lseek(fd, 0, SEEK_END=2) -> rax = 8
    s.emit(&[0x4C, 0x89, 0xEF]); // mov rdi, r13
    s.emit(&[0x31, 0xF6]); // xor esi, esi
    s.emit(&[0xBA, 0x02, 0x00, 0x00, 0x00]); // mov edx, 2
    s.emit(&[0xB8, 0x08, 0x00, 0x00, 0x00]); // mov eax, 8
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x78, LBL_4); // js .close_err
    s.emit(&[0x49, 0x89, 0xC6]); // mov r14, rax (file_size)
    s.emit(&[0x4D, 0x85, 0xF6]); // test r14, r14
    s.jcc8(0x74, LBL_5); // jz .close_ok

    // lseek(fd, 0, SEEK_SET=0)
    s.emit(&[0x4C, 0x89, 0xEF]); // mov rdi, r13
    s.emit(&[0x31, 0xF6]); // xor esi, esi
    s.emit(&[0x31, 0xD2]); // xor edx, edx
    s.emit(&[0xB8, 0x08, 0x00, 0x00, 0x00]); // mov eax, 8
    s.emit(&[0x0F, 0x05]);

    // r15 = (r14 + 4095) & !4095
    s.emit(&[0x4D, 0x8D, 0xBE, 0xFF, 0x0F, 0x00, 0x00]); // lea r15, [r14+4095]
    s.emit(&[0x49, 0x81, 0xE7, 0x00, 0xF0, 0xFF, 0xFF]); // and r15, -4096

    // mmap(0, r15, 3, 0x22, -1, 0) -> rax = 9
    s.emit(&[0x31, 0xFF]); // xor edi, edi
    s.emit(&[0x4C, 0x89, 0xFE]); // mov rsi, r15
    s.emit(&[0xBA, 0x03, 0x00, 0x00, 0x00]); // mov edx, 3
    s.emit(&[0x41, 0xBA, 0x22, 0x00, 0x00, 0x00]); // mov r10d, 0x22
    s.emit(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]); // mov r8, -1
    s.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    s.emit(&[0xB8, 0x09, 0x00, 0x00, 0x00]); // mov eax, 9
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x48, 0x3D, 0x00, 0xF0, 0xFF, 0xFF]); // cmp rax, -4096
    s.jcc8(0x77, LBL_4); // ja .close_err
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax (buf)

    // Loop read(r13, rbx + total, r14 - total), rcx = total_read = 0.
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.bind(LBL_3); // .read_loop
    s.emit(&[0x4C, 0x39, 0xF1]); // cmp rcx, r14
    s.jcc8(0x73, LBL_7); // jae .read_done
    s.emit(&[0x4C, 0x89, 0xEF]); // mov rdi, r13
    s.emit(&[0x48, 0x8D, 0x34, 0x0B]); // lea rsi, [rbx+rcx]
    s.emit(&[0x4C, 0x89, 0xF2]); // mov rdx, r14
    s.emit(&[0x48, 0x29, 0xCA]); // sub rdx, rcx
    s.emit(&[0x51]); // push rcx
    s.emit(&[0x31, 0xC0]); // xor eax, eax (SYS_read = 0)
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x59]); // pop rcx
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x7E, LBL_7); // jle .read_done
    s.emit(&[0x48, 0x01, 0xC1]); // add rcx, rax
    s.jcc8(0xEB, LBL_3);
    s.bind(LBL_7); // .read_done

    s.emit(&[0x49, 0x89, 0x1C, 0x24]); // mov [r12], rbx
    s.emit(&[0x41, 0x89, 0x4C, 0x24, 0x08]); // mov [r12+8], ecx
    s.emit(&[0x45, 0x89, 0x7C, 0x24, 0x0C]); // mov [r12+12], r15d

    s.bind(LBL_5); // .close_ok
    s.emit(&[0x4C, 0x89, 0xEF]); // mov rdi, r13
    s.emit(&[0xB8, 0x03, 0x00, 0x00, 0x00]); // mov eax, 3 (SYS_close)
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.jcc8(0xEB, LBL_6);

    s.bind(LBL_4); // .close_err
    s.emit(&[0x4C, 0x89, 0xEF]);
    s.emit(&[0xB8, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x0F, 0x05]);

    s.bind(LBL_0); // .err
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]); // mov eax, -1

    s.bind(LBL_6); // .ret
    s.emit(&[0x48, 0x81, 0xC4, 0x10, 0x04, 0x00, 0x00]); // add rsp, 1040
    s.emit(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B]);
    s.emit(&[0xC3]);
    let mut dummy = Vec::new();
    s.append_to(code, &mut dummy)
}

/// Emits Win64 `RuntimeCliArgs(idx: i32, dst_str: *mut u32) -> i32`.
/// If `idx < 0`, returns `argc`; otherwise writes `argv[idx]` to `dst_str` via `VirtualAlloc`.
pub(super) fn emit_win64_cli_args(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    let mut s = X64Stub::new();
    // Save rbx, rsi, rdi, r12, r13, r14 (6 pushes) + sub rsp, 0x28 (aligned).
    s.emit(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]);
    s.emit(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28

    s.emit(&[0x41, 0x89, 0xCC]); // mov r12d, ecx (idx)
    s.emit(&[0x49, 0x89, 0xD5]); // mov r13, rdx (dst_str)
    s.emit(&[0x45, 0x85, 0xE4]); // test r12d, r12d
    s.jcc8(0x78, LBL_0); // js .skip_zero
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.emit(&[0x49, 0x89, 0x45, 0x00]); // mov [r13], rax
    s.emit(&[0x49, 0x89, 0x45, 0x08]); // mov [r13+8], rax
    s.bind(LBL_0);

    s.call_iat(Win64Import::GetCommandLineA);
    s.emit(&[0x48, 0x89, 0xC6]); // mov rsi, rax (cursor)
    s.emit(&[0x31, 0xDB]); // xor ebx, ebx (arg_count = 0)

    // Tokenize command line: skip spaces/tabs; handle "..." quotes.
    s.bind(LBL_1); // .next_tok
    s.emit(&[0x8A, 0x06]); // mov al, [rsi]
    s.emit(&[0x84, 0xC0]); // test al, al
    s.jcc8(0x74, LBL_5); // jz .end_scan
    s.emit(&[0x3C, 0x20]); // cmp al, ' '
    s.jcc8(0x74, LBL_2); // je .skip_ws
    s.emit(&[0x3C, 0x09]); // cmp al, '\t'
    s.jcc8(0x75, LBL_3); // jne .tok_start
    s.bind(LBL_2); // .skip_ws
    s.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    s.jcc8(0xEB, LBL_1);

    s.bind(LBL_3); // .tok_start
    s.emit(&[0x3C, 0x22]); // cmp al, '"'
    s.jcc8(0x75, LBL_4); // jne .unquoted
    // Quoted token: advance past opening '"', find closing '"' or NUL.
    s.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    s.emit(&[0x48, 0x89, 0xF7]); // mov rdi, rsi (tok_start)
    s.bind(LBL_6); // .q_loop
    s.emit(&[0x8A, 0x06]); // mov al, [rsi]
    s.emit(&[0x84, 0xC0]); // test al, al
    s.jcc8(0x74, LBL_7); // jz .tok_end
    s.emit(&[0x3C, 0x22]); // cmp al, '"'
    s.jcc8(0x74, LBL_7); // je .tok_end
    s.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    s.jcc8(0xEB, LBL_6);

    s.bind(LBL_4); // .unquoted
    s.emit(&[0x48, 0x89, 0xF7]); // mov rdi, rsi (tok_start)
    // Scan until space, tab, or NUL.
    let uq_pos = s.buf_len();
    s.emit(&[0x8A, 0x06]); // mov al, [rsi]
    s.emit(&[0x84, 0xC0]); // test al, al
    s.jcc8(0x74, LBL_7);
    s.emit(&[0x3C, 0x20]); // cmp al, ' '
    s.jcc8(0x74, LBL_7);
    s.emit(&[0x3C, 0x09]); // cmp al, '\t'
    s.jcc8(0x74, LBL_7);
    s.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    let uq_back = (uq_pos as isize - (s.buf_len() as isize + 2)) as i8;
    s.emit(&[0xEB, uq_back as u8]);

    s.bind(LBL_7); // .tok_end: rdi = start, rsi = end
    s.emit(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
    s.emit(&[0x48, 0x29, 0xF9]); // sub rcx, rdi (tok_len)
    // If rsi points to '"', advance rsi past closing '"'.
    s.emit(&[0x80, 0x3E, 0x22]); // cmp byte ptr [rsi], '"'
    s.emit(&[0x75, 0x03]); // jne +3
    s.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    // Check if ebx == r12d (found target idx).
    s.emit(&[0x44, 0x39, 0xE3]); // cmp ebx, r12d
    s.jcc8(0x75, LBL_8); // jne .next_count
    // Found target arg: allocate aligned page if len > 0.
    s.emit(&[0x85, 0xC9]); // test ecx, ecx
    s.jcc8(0x74, LBL_5); // jz .end_scan (returns 0, dst_str already zeroed)
    s.emit(&[0x41, 0x89, 0xCE]); // mov r14d, ecx (len)
    s.emit(&[0x8D, 0x91, 0xFF, 0x0F, 0x00, 0x00]); // lea edx, [rcx+4095]
    s.emit(&[0x81, 0xE2, 0x00, 0xF0, 0xFF, 0xFF]); // and edx, -4096 (aligned)
    s.emit(&[0x89, 0xD3]); // mov ebx, edx (save aligned in ebx)
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.emit(&[0x41, 0xB8, 0x00, 0x30, 0x00, 0x00]); // mov r8d, 0x3000
    s.emit(&[0x41, 0xB9, 0x04, 0x00, 0x00, 0x00]); // mov r9d, 4
    s.call_iat(Win64Import::VirtualAlloc);
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x74, LBL_5); // jz .end_scan
    // Copy r14d bytes from rdi to rax: `mov rdx, rax; rep movsb` (rdi=src -> swap rsi/rdi).
    s.emit(&[0x48, 0x89, 0xFE]); // mov rsi, rdi
    s.emit(&[0x48, 0x89, 0xC7]); // mov rdi, rax
    s.emit(&[0x44, 0x89, 0xF1]); // mov ecx, r14d
    s.emit(&[0xF3, 0xA4]); // rep movsb
    s.emit(&[0x49, 0x89, 0x45, 0x00]); // mov [r13], rax
    s.emit(&[0x45, 0x89, 0x75, 0x08]); // mov [r13+8], r14d
    s.emit(&[0x41, 0x89, 0x5D, 0x0C]); // mov [r13+12], ebx
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.jcc8(0xEB, LBL_9); // jmp .ret
    s.bind(LBL_8); // .next_count
    s.emit(&[0xFF, 0xC3]); // inc ebx
    s.jcc8(0xEB, LBL_1); // jmp .next_tok

    s.bind(LBL_5); // .end_scan
    // If r12d < 0, return ebx (argc); else return 0.
    s.emit(&[0x31, 0xC0]); // xor eax, eax
    s.emit(&[0x45, 0x85, 0xE4]); // test r12d, r12d
    s.emit(&[0x79, 0x02]); // jns +2
    s.emit(&[0x89, 0xD8]); // mov eax, ebx

    s.bind(LBL_9); // .ret
    s.emit(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    s.emit(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B]);
    s.emit(&[0xC3]);
    s.append_to(code, iat_patches)
}

/// Emits Linux x86-64 `RuntimeCliArgs(idx: i32, dst_str: *mut u32) -> i32` via `/proc/self/cmdline`.
pub(super) fn emit_linux_x64_cli_args(code: &mut Vec<u8>) -> usize {
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]); // 6 pushes (rbx, rbp, r12..r15)
    s.emit(&[0x41, 0x89, 0xFC]); // mov r12d, edi (idx)
    s.emit(&[0x49, 0x89, 0xF5]); // mov r13, rsi (dst_str)
    s.emit(&[0x45, 0x85, 0xE4]); // test r12d, r12d
    s.jcc8(0x78, LBL_0);
    s.emit(&[0x31, 0xC0]);
    s.emit(&[0x49, 0x89, 0x45, 0x00]); // mov [r13], rax
    s.emit(&[0x49, 0x89, 0x45, 0x08]); // mov [r13+8], rax
    s.bind(LBL_0);

    // openat(-100, "/proc/self/cmdline", 0, 0)
    s.emit(&[0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF]); // mov rdi, -100
    s.emit(&[0x48, 0x8D, 0x35]); // lea rsi, [rip + disp32]
    let path_disp_pos = s.buf_len();
    s.emit(&[0, 0, 0, 0]);
    s.emit(&[0x31, 0xD2]); // xor edx, edx
    s.emit(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
    s.emit(&[0xB8, 0x01, 0x01, 0x00, 0x00]); // mov eax, 257
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, LBL_1); // js .fail_zero
    s.emit(&[0x49, 0x89, 0xC6]); // mov r14, rax (fd)

    // mmap(0, 16384, 3, 0x22, -1, 0)
    s.emit(&[0x31, 0xFF]);
    s.emit(&[0xBE, 0x00, 0x40, 0x00, 0x00]); // mov esi, 16384
    s.emit(&[0xBA, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x41, 0xBA, 0x22, 0x00, 0x00, 0x00]);
    s.emit(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]);
    s.emit(&[0x45, 0x31, 0xC9]);
    s.emit(&[0xB8, 0x09, 0x00, 0x00, 0x00]);
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x48, 0x3D, 0x00, 0xF0, 0xFF, 0xFF]);
    s.jcc8(0x77, LBL_2); // ja .close_fail
    s.emit(&[0x48, 0x89, 0xC5]); // mov rbp, rax (tmp_buf)

    // read(fd, tmp_buf, 16384) -> r15 = total_bytes
    s.emit(&[0x4C, 0x89, 0xF7]); // mov rdi, r14
    s.emit(&[0x48, 0x89, 0xEE]); // mov rsi, rbp
    s.emit(&[0xBA, 0x00, 0x40, 0x00, 0x00]); // mov edx, 16384
    s.emit(&[0x31, 0xC0]); // SYS_read = 0
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x49, 0x89, 0xC7]); // mov r15, rax
    // close(fd)
    s.emit(&[0x4C, 0x89, 0xF7]);
    s.emit(&[0xB8, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x0F, 0x05]);

    s.emit(&[0x4D, 0x85, 0xFF]); // test r15, r15
    s.jcc8(0x7E, LBL_3); // jle .munmap_zero

    // Scan tmp_buf[0..r15]: rcx = offset, ebx = arg_idx, rsi = cur_start.
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.emit(&[0x31, 0xDB]); // xor ebx, ebx
    s.emit(&[0x48, 0x89, 0xEE]); // mov rsi, rbp (cur_start)
    s.bind(LBL_4); // .scan_loop
    s.emit(&[0x4C, 0x39, 0xF9]); // cmp rcx, r15
    s.jcc8(0x73, LBL_5); // jae .scan_done
    s.emit(&[0x80, 0x7C, 0x0D, 0x00, 0x00]); // cmp byte ptr [rbp+rcx], 0
    s.jcc8(0x75, LBL_6); // jne .next_byte
    // Found NUL at rbp+rcx; len = (rbp+rcx) - rsi.
    s.emit(&[0x44, 0x39, 0xE3]); // cmp ebx, r12d
    s.jcc8(0x75, LBL_7); // jne .advance_arg
    // Matched target arg: len = rdx = (rbp + rcx) - rsi.
    s.emit(&[0x48, 0x89, 0xEA]); // mov rdx, rbp
    s.emit(&[0x48, 0x01, 0xCA]); // add rdx, rcx
    s.emit(&[0x48, 0x29, 0xF2]); // sub rdx, rsi (len)
    s.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    s.jcc8(0x74, LBL_3); // jz .munmap_zero
    s.emit(&[0x56, 0x52]); // push rsi (src), push rdx (len)
    // aligned = (rdx + 4095) & !4095 in rsi
    s.emit(&[0x48, 0x8D, 0xB2, 0xFF, 0x0F, 0x00, 0x00]); // lea rsi, [rdx+4095]
    s.emit(&[0x48, 0x81, 0xE6, 0x00, 0xF0, 0xFF, 0xFF]); // and rsi, -4096
    s.emit(&[0x56]); // push rsi (aligned)
    s.emit(&[0x31, 0xFF]); // xor edi, edi
    s.emit(&[0xBA, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x41, 0xBA, 0x22, 0x00, 0x00, 0x00]);
    s.emit(&[0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF]);
    s.emit(&[0x45, 0x31, 0xC9]);
    s.emit(&[0xB8, 0x09, 0x00, 0x00, 0x00]);
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x5B, 0x5A, 0x5E]); // pop rbx (aligned), pop rdx (len), pop rsi (src)
    s.emit(&[0x48, 0x3D, 0x00, 0xF0, 0xFF, 0xFF]);
    s.jcc8(0x77, LBL_3); // ja .munmap_zero
    s.emit(&[0x49, 0x89, 0x45, 0x00]); // mov [r13], rax
    s.emit(&[0x41, 0x89, 0x55, 0x08]); // mov [r13+8], edx
    s.emit(&[0x41, 0x89, 0x5D, 0x0C]); // mov [r13+12], ebx
    s.emit(&[0x48, 0x89, 0xC7]); // mov rdi, rax
    s.emit(&[0x48, 0x89, 0xD1]); // mov rcx, rdx
    s.emit(&[0xF3, 0xA4]); // rep movsb
    s.emit(&[0x31, 0xDB]); // xor ebx, ebx (return 0)
    s.jcc8(0xEB, LBL_5);

    s.bind(LBL_7); // .advance_arg
    s.emit(&[0xFF, 0xC3]); // inc ebx
    s.emit(&[0x48, 0x8D, 0x74, 0x0D, 0x01]); // lea rsi, [rbp+rcx+1]

    s.bind(LBL_6); // .next_byte
    s.emit(&[0x48, 0xFF, 0xC1]); // inc rcx
    s.jcc8(0xEB, LBL_4);

    s.bind(LBL_3); // .munmap_zero
    s.emit(&[0x31, 0xDB]); // xor ebx, ebx

    s.bind(LBL_5); // .scan_done: munmap(rbp, 16384), return ebx if r12d < 0 else 0
    s.emit(&[0x48, 0x89, 0xEF]); // mov rdi, rbp
    s.emit(&[0xBE, 0x00, 0x40, 0x00, 0x00]); // mov esi, 16384
    s.emit(&[0xB8, 0x0B, 0x00, 0x00, 0x00]); // mov eax, 11 (SYS_munmap)
    s.emit(&[0x0F, 0x05]);
    s.emit(&[0x31, 0xC0]);
    s.emit(&[0x45, 0x85, 0xE4]); // test r12d, r12d
    s.emit(&[0x79, 0x02]); // jns +2
    s.emit(&[0x89, 0xD8]); // mov eax, ebx
    s.emit(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    s.bind(LBL_2); // .close_fail
    s.emit(&[0x4C, 0x89, 0xF7]);
    s.emit(&[0xB8, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x0F, 0x05]);

    s.bind(LBL_1); // .fail_zero
    s.emit(&[0x31, 0xC0]);
    s.emit(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    let path_off = s.buf_len();
    s.emit(b"/proc/self/cmdline\0");
    s.patch_rel32(path_disp_pos, path_off);
    let mut dummy = Vec::new();
    s.append_to(code, &mut dummy)
}
