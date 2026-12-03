//! Wave C2 TLS (`__rux_rt_tls_get`) and panic abort (`__rux_rt_panic_abort`) runtime synthesis.

use super::{a64_ldp_post, a64_stp_pre, A64RtStub, DynImportCollector, X64RtStub};
use crate::core::TargetTriple;
use crate::link::runtime::aarch64::{
    a64_add_imm_x, a64_ldr_x_sp, a64_mov_x, a64_movz_x, a64_ret, a64_str_x_sp, a64_sub_imm_x,
};

const L0: u8 = 0;
const L1: u8 = 1;
const L2: u8 = 2;
const L3: u8 = 3;
const L4: u8 = 4;
const L5: u8 = 5;

#[inline]
const fn a64_ldar_x(rt: u32, rn: u32) -> u32 {
    0xC8DF_FC00 | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_ldaxr_x(rt: u32, rn: u32) -> u32 {
    0xC85F_FC00 | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_stlxr_x(rs: u32, rt: u32, rn: u32) -> u32 {
    0xC800_FC00 | ((rs & 31) << 16) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_cbnz_w(rt: u32, words: i32) -> u32 {
    0x3500_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31)
}

#[inline]
const fn a64_blr(rn: u32) -> u32 {
    0xD63F_0000 | ((rn & 31) << 5)
}

pub(super) fn emit_tls_get(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    match target {
        TargetTriple::X86_64Windows => emit_win64_tls_get(code, collector),
        TargetTriple::X86_64Linux => emit_sysv64_tls_get(code, collector),
        TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => {
            emit_a64_tls_get(code, target, collector)
        }
    }
}

pub(super) fn emit_panic_abort(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    match target {
        TargetTriple::X86_64Windows => emit_win64_panic_abort(code, collector),
        TargetTriple::X86_64Linux => emit_sysv64_panic_abort(code, collector),
        TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => {
            emit_a64_panic_abort(code, target, collector)
        }
    }
}

// ============================================================================
// TLS (`__rux_rt_tls_get`)
// ============================================================================

fn emit_win64_tls_get(code: &mut Vec<u8>, collector: &mut DynImportCollector) -> usize {
    let mut s = X64RtStub::new();
    // push rbx; push rsi; push rdi; push r12; sub rsp, 0x28
    s.emit(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x28]);
    // if key_slot == null -> return 0
    s.emit(&[0x48, 0x85, 0xC9]);
    s.jcc8(0x75, L0);
    s.emit(&[0x31, 0xC0]);
    s.jcc8(0xEB, L5);

    s.bind(L0);
    s.emit(&[0x48, 0x89, 0xCB, 0x48, 0x89, 0xD6]); // rbx = key_slot, rsi = init_fn
    s.emit(&[0x48, 0x8B, 0x03, 0x48, 0x85, 0xC0]); // mov rax, [rbx]; test rax, rax
    s.jcc8(0x75, L1);

    s.call_os(true, "TlsAlloc");
    s.emit(&[0x83, 0xF8, 0xFF]); // cmp eax, -1 (TLS_OUT_OF_INDEXES)
    s.jcc8(0x75, L2);
    s.emit(&[0xB9, 101, 0, 0, 0]);
    s.call_os(true, "ExitProcess");

    s.bind(L2);
    s.emit(&[
        0x89, 0xC7, // mov edi, eax (zero-ext to rdi)
        0x48, 0x8D, 0x4F, 0x01, // lea rcx, [rdi + 1]
        0x31, 0xC0, // xor eax, eax
        0xF0, 0x48, 0x0F, 0xB1, 0x0B, // lock cmpxchg [rbx], rcx
    ]);
    s.jcc8(0x74, L3);
    // Lost race: rax has winner's encoded slot; free our duplicate edi.
    s.emit(&[0x4C, 0x8D, 0x60, 0xFF, 0x89, 0xF9]); // lea r12, [rax - 1]; mov ecx, edi
    s.call_os(true, "TlsFree");
    s.emit(&[0x44, 0x89, 0xE7]); // mov edi, r12d
    s.jcc8(0xEB, L3);

    s.bind(L1);
    s.emit(&[0x48, 0x8D, 0x78, 0xFF]); // lea rdi, [rax - 1]

    s.bind(L3);
    s.emit(&[0x89, 0xF9]); // mov ecx, edi
    s.call_os(true, "TlsGetValue");
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x75, L5);
    s.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    s.jcc8(0x74, L5);
    s.emit(&[0xFF, 0xD6, 0x49, 0x89, 0xC4, 0x89, 0xF9, 0x4C, 0x89, 0xE2]); // call rsi; r12=rax; ecx=edi; rdx=r12
    s.call_os(true, "TlsSetValue");
    s.emit(&[0x4C, 0x89, 0xE0]); // mov rax, r12

    s.bind(L5);
    s.emit(&[0x48, 0x83, 0xC4, 0x28, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Windows, collector)
}

fn emit_sysv64_tls_get(code: &mut Vec<u8>, collector: &mut DynImportCollector) -> usize {
    let mut s = X64RtStub::new();
    // push rbx; push r12; push r13; sub rsp, 0x10 (3*8 + 16 + 8 ret = 48, 16B aligned)
    s.emit(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x10]);
    s.emit(&[0x48, 0x85, 0xFF]); // test rdi, rdi
    s.jcc8(0x75, L0);
    s.emit(&[0x31, 0xC0]);
    s.jcc8(0xEB, L5);

    s.bind(L0);
    s.emit(&[0x48, 0x89, 0xFB, 0x49, 0x89, 0xF4]); // rbx = key_slot, r12 = init_fn
    s.emit(&[0x48, 0x8B, 0x03, 0x48, 0x85, 0xC0]);
    s.jcc8(0x75, L1);

    s.emit(&[0x31, 0xC0, 0x48, 0x89, 0x04, 0x24, 0x48, 0x89, 0xE7, 0x31, 0xF6]); // [rsp]=0; rdi=rsp; esi=0
    s.call_os(false, "pthread_key_create");
    s.emit(&[0x85, 0xC0]);
    s.jcc8(0x74, L2);
    s.emit(&[0x31, 0xC0]);
    s.jcc8(0xEB, L5);

    s.bind(L2);
    s.emit(&[
        0x4C, 0x8B, 0x2C, 0x24, // mov r13, [rsp]
        0x49, 0x8D, 0x4D, 0x01, // lea rcx, [r13 + 1]
        0x31, 0xC0, // xor eax, eax
        0xF0, 0x48, 0x0F, 0xB1, 0x0B, // lock cmpxchg [rbx], rcx
    ]);
    s.jcc8(0x74, L3);
    s.emit(&[0x48, 0x8D, 0x78, 0xFF, 0x48, 0x89, 0x3C, 0x24, 0x4C, 0x89, 0xEF]); // rdi=rax-1; [rsp]=rdi; rdi=r13
    s.call_os(false, "pthread_key_delete");
    s.emit(&[0x4C, 0x8B, 0x2C, 0x24]); // mov r13, [rsp]
    s.jcc8(0xEB, L3);

    s.bind(L1);
    s.emit(&[0x4C, 0x8D, 0x68, 0xFF]); // lea r13, [rax - 1]

    s.bind(L3);
    s.emit(&[0x4C, 0x89, 0xEF]); // mov rdi, r13
    s.call_os(false, "pthread_getspecific");
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x75, L5);
    s.emit(&[0x4D, 0x85, 0xE4]); // test r12, r12
    s.jcc8(0x74, L5);
    s.emit(&[0x41, 0xFF, 0xD4, 0x48, 0x89, 0xC3, 0x4C, 0x89, 0xEF, 0x48, 0x89, 0xDE]); // call r12; rbx=rax; rdi=r13; rsi=rbx
    s.call_os(false, "pthread_setspecific");
    s.emit(&[0x48, 0x89, 0xD8]); // mov rax, rbx

    s.bind(L5);
    s.emit(&[0x48, 0x83, 0xC4, 0x10, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Linux, collector)
}

fn emit_a64_tls_get(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = A64RtStub::new();
    s.emit(a64_stp_pre(29, 30, 31, -64));
    s.emit(a64_str_x_sp(19, 2));
    s.emit(a64_str_x_sp(20, 3));
    s.emit(a64_str_x_sp(21, 4));
    s.emit(a64_mov_x(19, 0)); // x19 = key_slot
    s.emit(a64_mov_x(20, 1)); // x20 = init_fn
    s.cbz_x(19, L4);

    s.emit(a64_ldar_x(0, 19));
    s.cbnz_x(0, L1);

    s.emit(a64_str_x_sp(31, 5)); // str xzr, [sp, #40]
    s.emit(a64_add_imm_x(0, 31, 40));
    s.emit(a64_movz_x(1, 0));
    s.call_os("pthread_key_create");
    s.cbnz_x(0, L4);

    s.emit(a64_ldr_x_sp(21, 5)); // tmp_key
    s.emit(a64_add_imm_x(9, 21, 1));
    s.bind(L0);
    s.emit(a64_ldaxr_x(10, 19));
    s.cbnz_x(10, L2);
    s.emit(a64_stlxr_x(11, 9, 19));
    s.emit(a64_cbnz_w(11, -3));
    s.b(L3);

    s.bind(L2);
    s.emit(a64_sub_imm_x(9, 10, 1));
    s.emit(a64_str_x_sp(9, 5));
    s.emit(a64_mov_x(0, 21));
    s.call_os("pthread_key_delete");
    s.emit(a64_ldr_x_sp(21, 5));
    s.b(L3);

    s.bind(L1);
    s.emit(a64_sub_imm_x(21, 0, 1));

    s.bind(L3);
    s.emit(a64_mov_x(0, 21));
    s.call_os("pthread_getspecific");
    s.cbnz_x(0, L5);
    s.cbz_x(20, L5);
    s.emit(a64_blr(20));
    s.emit(a64_mov_x(19, 0));
    s.emit(a64_mov_x(0, 21));
    s.emit(a64_mov_x(1, 19));
    s.call_os("pthread_setspecific");
    s.emit(a64_mov_x(0, 19));
    s.b(L5);

    s.bind(L4);
    s.emit(a64_movz_x(0, 0));

    s.bind(L5);
    s.emit(a64_ldr_x_sp(21, 4));
    s.emit(a64_ldr_x_sp(20, 3));
    s.emit(a64_ldr_x_sp(19, 2));
    s.emit(a64_ldp_post(29, 30, 31, 64));
    s.emit(a64_ret());
    s.append_to(code, target, collector)
}

// ============================================================================
// Panic Abort (`__rux_rt_panic_abort`)
// ============================================================================

fn emit_win64_panic_abort(code: &mut Vec<u8>, collector: &mut DynImportCollector) -> usize {
    let mut s = X64RtStub::new();
    // push rbx; push rsi; sub rsp, 0x38 (16 + 56 + 8 ret = 80, 16B aligned)
    s.emit(&[0x53, 0x56, 0x48, 0x83, 0xEC, 0x38]);
    s.emit(&[0x48, 0x85, 0xC9]); // test rcx, rcx
    s.jcc8(0x74, L0);
    s.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    s.jcc8(0x74, L0);
    s.emit(&[0x48, 0x89, 0xCB, 0x48, 0x89, 0xD6]); // mov rbx, rcx; mov rsi, rdx
    s.emit(&[0xB9, 0xF4, 0xFF, 0xFF, 0xFF]); // mov ecx, -12 (STD_ERROR_HANDLE)
    s.call_os(true, "GetStdHandle");
    s.emit(&[
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x48, 0x89, 0xDA, // mov rdx, rbx
        0x41, 0x89, 0xF0, // mov r8d, esi
        0x4C, 0x8D, 0x4C, 0x24, 0x28, // lea r9, [rsp + 0x28]
        0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x20, // mov [rsp+0x20], 0
    ]);
    s.call_os(true, "WriteFile");
    s.bind(L0);
    s.emit(&[0xB9, 101, 0, 0, 0]);
    s.call_os(true, "ExitProcess");
    s.emit(&[0x0F, 0x0B]); // ud2
    s.append_to(code, TargetTriple::X86_64Windows, collector)
}

fn emit_sysv64_panic_abort(code: &mut Vec<u8>, collector: &mut DynImportCollector) -> usize {
    let mut s = X64RtStub::new();
    s.emit(&[0x48, 0x83, 0xEC, 0x08]);
    s.emit(&[0x48, 0x85, 0xFF]);
    s.jcc8(0x74, L0);
    s.emit(&[0x48, 0x85, 0xF6]);
    s.jcc8(0x74, L0);
    s.emit(&[0x48, 0x89, 0xF2, 0x48, 0x89, 0xFE, 0xBF, 0x02, 0x00, 0x00, 0x00]); // rdx=rsi; rsi=rdi; edi=2
    s.call_os(false, "write");
    s.bind(L0);
    s.emit(&[0xBF, 101, 0, 0, 0]);
    s.call_os(false, "_exit");
    s.emit(&[0x0F, 0x0B]);
    s.append_to(code, TargetTriple::X86_64Linux, collector)
}

fn emit_a64_panic_abort(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = A64RtStub::new();
    s.emit(a64_stp_pre(29, 30, 31, -16));
    s.cbz_x(0, L0);
    s.cbz_x(1, L0);
    s.emit(a64_mov_x(2, 1));
    s.emit(a64_mov_x(1, 0));
    s.emit(a64_movz_x(0, 2));
    s.call_os("write");
    s.bind(L0);
    s.emit(a64_movz_x(0, 101));
    s.call_os("_exit");
    s.emit(a64_ret());
    s.append_to(code, target, collector)
}
