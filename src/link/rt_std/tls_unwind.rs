//! Wave C2 TLS (`__rux_rt_tls_get`), panic abort (`__rux_rt_panic_abort`), and shadow unwind
//! runtime (`__rux_rt_catch_unwind`, `__rux_rt_unwind_push`, `__rux_rt_unwind_pop`, `__rux_rt_unwind_raise`).

use super::{
    A64RtStub, DynImportCollector, StdRtNeeds, X64RtStub, SYM_CATCH_UNWIND, SYM_UNWIND_POP,
    SYM_UNWIND_PUSH, SYM_UNWIND_RAISE,
};
use crate::core::TargetTriple;
use crate::link::runtime::aarch64::{
    a64_add_imm_x, a64_cmp_imm_x, a64_ldr_x_sp, a64_ldrb_uoff, a64_mov_x, a64_movz_x, a64_ret,
    a64_str_x_sp, a64_strb_uoff, a64_sub_imm_x,
};
use std::collections::HashMap;

const L0: u8 = 0;
const L1: u8 = 1;
const L2: u8 = 2;
const L3: u8 = 3;
const L4: u8 = 4;
const L5: u8 = 5;
const L6: u8 = 6;
const L7: u8 = 7;

#[inline]
const fn a64_stp_pre(rt1: u32, rt2: u32, rn: u32, imm7_signed: i32) -> u32 {
    let imm7 = ((imm7_signed / 8) as u32) & 0x7F;
    0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
}

#[inline]
const fn a64_ldp_post(rt1: u32, rt2: u32, rn: u32, imm7_signed: i32) -> u32 {
    let imm7 = ((imm7_signed / 8) as u32) & 0x7F;
    0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
}

#[inline]
const fn a64_ldr_x_uoff(rt: u32, rn: u32, slot8: u32) -> u32 {
    0xF940_0000 | ((slot8 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_str_x_uoff(rt: u32, rn: u32, slot8: u32) -> u32 {
    0xF900_0000 | ((slot8 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_str_d_uoff(dt: u32, rn: u32, slot8: u32) -> u32 {
    0xFD00_0000 | ((slot8 & 0xFFF) << 10) | ((rn & 31) << 5) | (dt & 31)
}

#[inline]
const fn a64_ldr_d_uoff(dt: u32, rn: u32, slot8: u32) -> u32 {
    0xFD40_0000 | ((slot8 & 0xFFF) << 10) | ((rn & 31) << 5) | (dt & 31)
}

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
const fn a64_adr_x(rd: u32, byte_off: i32) -> u32 {
    let imm = byte_off as u32;
    0x1000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7_FFFF) << 5) | (rd & 31)
}

#[inline]
const fn a64_blr(rn: u32) -> u32 {
    0xD63F_0000 | ((rn & 31) << 5)
}

#[inline]
const fn a64_br(rn: u32) -> u32 {
    0xD61F_0000 | ((rn & 31) << 5)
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

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_unwind_suite(
    code: &mut Vec<u8>,
    target: TargetTriple,
    needs: StdRtNeeds,
    alloc_off: Option<usize>,
    dealloc_off: Option<usize>,
    panic_off: Option<usize>,
    collector: &mut DynImportCollector,
    symbol_offsets: &mut HashMap<String, usize>,
) {
    match target {
        TargetTriple::X86_64Windows => emit_win64_unwind_suite(
            code,
            needs,
            alloc_off,
            dealloc_off,
            panic_off,
            collector,
            symbol_offsets,
        ),
        TargetTriple::X86_64Linux => emit_sysv64_unwind_suite(
            code,
            needs,
            alloc_off,
            dealloc_off,
            panic_off,
            collector,
            symbol_offsets,
        ),
        TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => emit_a64_unwind_suite(
            code,
            target,
            needs,
            alloc_off,
            dealloc_off,
            panic_off,
            collector,
            symbol_offsets,
        ),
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

// ============================================================================
// Win64 Shadow Unwind Stack (`gs:[0x28]` + callee-saved setjmp/longjmp)
// ============================================================================

fn emit_win64_unwind_suite(
    code: &mut Vec<u8>,
    needs: StdRtNeeds,
    alloc_off: Option<usize>,
    dealloc_off: Option<usize>,
    panic_off: Option<usize>,
    collector: &mut DynImportCollector,
    symbol_offsets: &mut HashMap<String, usize>,
) {
    if needs.catch_unwind {
        let mut s = X64RtStub::new();
        // Frame at [rsp + 0x20..0x120] (256B); 0x128 bytes total -> 16B aligned after call ret.
        s.emit(&[0x48, 0x81, 0xEC, 0x28, 0x01, 0x00, 0x00]); // sub rsp, 0x128
        // Save callee-saved GP regs at [rsp + 0x30..0x70]
        s.emit(&[
            0x48, 0x89, 0x5C, 0x24, 0x30, // mov [rsp+0x30], rbx
            0x48, 0x89, 0x6C, 0x24, 0x38, // mov [rsp+0x38], rbp
            0x48, 0x89, 0x7C, 0x24, 0x40, // mov [rsp+0x40], rdi
            0x48, 0x89, 0x74, 0x24, 0x48, // mov [rsp+0x48], rsi
            0x4C, 0x89, 0x64, 0x24, 0x50, // mov [rsp+0x50], r12
            0x4C, 0x89, 0x6C, 0x24, 0x58, // mov [rsp+0x58], r13
            0x4C, 0x89, 0x74, 0x24, 0x60, // mov [rsp+0x60], r14
            0x4C, 0x89, 0x7C, 0x24, 0x68, // mov [rsp+0x68], r15
            0x48, 0x89, 0x64, 0x24, 0x70, // mov [rsp+0x70], rsp
        ]);
        // Save xmm6..xmm15 at [rsp+0x80..0x120]
        for (idx, xmm) in (6u8..=15).enumerate() {
            let disp = (0x80 + idx * 16) as i32;
            let rex = if xmm >= 8 { 0x44 } else { 0x00 };
            if rex != 0 {
                s.emit(&[0xF3, rex, 0x0F, 0x7F]);
            } else {
                s.emit(&[0xF3, 0x0F, 0x7F]);
            }
            s.emit(&[0x84 | ((xmm & 7) << 3), 0x24]);
            s.emit(&disp.to_le_bytes());
        }
        // lea rax, [rip + .unwound]; mov [rsp+0x78], rax
        let lea_pos = s.buf_len();
        s.emit(&[0x48, 0x8D, 0x05, 0, 0, 0, 0]);
        s.emit(&[0x48, 0x89, 0x44, 0x24, 0x78]);
        // Link frame onto gs:[0x28]
        s.emit(&[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, // mov rax, gs:[0x28]
            0x48, 0x89, 0x44, 0x24, 0x20, // frame.prev = prev
            0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0, // frame.drop_head = 0
            0x48, 0x8D, 0x44, 0x24, 0x20, // lea rax, [rsp+0x20]
            0x65, 0x48, 0x89, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, // mov gs:[0x28], rax
            0x48, 0x89, 0xC8, // mov rax, rcx (fn_ptr)
            0x48, 0x89, 0xD1, // mov rcx, rdx (env_ptr)
            0xFF, 0xD0, // call rax
            0x48, 0x8B, 0x4C, 0x24, 0x20, // mov rcx, frame.prev
            0x65, 0x48, 0x89, 0x0C, 0x25, 0x28, 0x00, 0x00, 0x00, // mov gs:[0x28], rcx
            0x31, 0xC0, // xor eax, eax
        ]);
        s.bind(L0); // .unwound
        let unwound_pos = s.buf_len();
        s.patch_rel32(lea_pos + 3, unwound_pos);
        s.emit(&[0x48, 0x81, 0xC4, 0x28, 0x01, 0x00, 0x00, 0xC3]);
        let off = s.append_to(code, TargetTriple::X86_64Windows, collector);
        symbol_offsets.insert(SYM_CATCH_UNWIND.to_string(), off);
    }

    if needs.unwind_push {
        let mut s = X64RtStub::new();
        // push rbx; push rsi; push rdi; sub rsp, 0x20
        s.emit(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x20]);
        s.emit(&[
            0x65, 0x48, 0x8B, 0x3C, 0x25, 0x28, 0x00, 0x00, 0x00, // mov rdi, gs:[0x28]
            0x48, 0x85, 0xFF, // test rdi, rdi
        ]);
        s.jcc8(0x75, L0);
        s.emit(&[0x31, 0xC0]);
        s.jcc8(0xEB, L1);

        s.bind(L0);
        s.emit(&[0x48, 0x89, 0xCB, 0x48, 0x89, 0xD6]); // rbx = drop_fn, rsi = obj_ptr
        s.emit(&[0xB9, 24, 0, 0, 0, 0xBA, 8, 0, 0, 0]);
        s.call_local(alloc_off.expect("unwind_push requires alloc"));
        s.emit(&[0x48, 0x85, 0xC0]);
        s.jcc8(0x74, L1);
        s.emit(&[
            0x48, 0x8B, 0x4F, 0x08, // mov rcx, [rdi+8] (frame.drop_head)
            0x48, 0x89, 0x08, // node.prev = drop_head
            0x48, 0x89, 0x58, 0x08, // node.drop_fn = rbx
            0x48, 0x89, 0x70, 0x10, // node.obj_ptr = rsi
            0x48, 0x89, 0x47, 0x08, // frame.drop_head = node
        ]);
        s.bind(L1);
        s.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5F, 0x5E, 0x5B, 0xC3]);
        let off = s.append_to(code, TargetTriple::X86_64Windows, collector);
        symbol_offsets.insert(SYM_UNWIND_PUSH.to_string(), off);
    }

    if needs.unwind_pop {
        let mut s = X64RtStub::new();
        // test rcx, rcx; jz .done
        s.emit(&[0x48, 0x85, 0xC9]);
        s.jcc8(0x74, L2);
        s.emit(&[
            0x65, 0x48, 0x8B, 0x14, 0x25, 0x28, 0x00, 0x00, 0x00, // mov rdx, gs:[0x28]
            0x48, 0x85, 0xD2,
        ]);
        s.jcc8(0x74, L1);
        // Unlink rcx from rdx+8 chain (walk prev pointers via r8 = &cur)
        s.emit(&[0x4C, 0x8D, 0x42, 0x08]); // lea r8, [rdx+8]
        s.bind(L0);
        s.emit(&[0x4D, 0x8B, 0x08, 0x4D, 0x85, 0xC9]); // mov r9, [r8]; test r9, r9
        s.jcc8(0x74, L1);
        s.emit(&[0x49, 0x39, 0xC9]); // cmp r9, rcx
        s.jcc8(0x74, L3);
        s.emit(&[0x4D, 0x89, 0xC8]); // mov r8, r9 (r9+0 == &r9.prev)
        s.jcc8(0xEB, L0);
        s.bind(L3);
        s.emit(&[0x4D, 0x8B, 0x11, 0x4D, 0x89, 0x10]); // mov r10, [r9]; mov [r8], r10
        s.bind(L1);
        s.emit(&[0xBA, 24, 0, 0, 0, 0x41, 0xB8, 8, 0, 0, 0]);
        s.jmp_local(dealloc_off.expect("unwind_pop requires dealloc"));
        s.bind(L2);
        s.emit(&[0xC3]);
        let off = s.append_to(code, TargetTriple::X86_64Windows, collector);
        symbol_offsets.insert(SYM_UNWIND_POP.to_string(), off);
    }

    if needs.unwind_raise {
        let mut s = X64RtStub::new();
        s.emit(&[0x48, 0x83, 0xEC, 0x28]);
        s.emit(&[
            0x65, 0x48, 0x8B, 0x1C, 0x25, 0x28, 0x00, 0x00, 0x00, // mov rbx, gs:[0x28]
            0x48, 0x85, 0xDB,
        ]);
        s.jcc8(0x75, L0);
        s.emit(&[0x31, 0xC9, 0x31, 0xD2]);
        s.call_local(panic_off.expect("unwind_raise requires panic_abort"));

        s.bind(L0);
        s.emit(&[0x49, 0x89, 0xCC, 0x4D, 0x85, 0xE4]); // mov r12, rcx; test r12, r12
        s.jcc8(0x75, L1);
        s.emit(&[0x41, 0xBC, 1, 0, 0, 0]); // mov r12d, 1
        s.bind(L1);
        s.emit(&[0x48, 0x8B, 0x73, 0x08, 0x48, 0x85, 0xF6]); // mov rsi, [rbx+8]; test rsi, rsi
        s.jcc8(0x74, L2);
        s.emit(&[
            0x48, 0x8B, 0x06, // next = node.prev
            0x48, 0x89, 0x43, 0x08, // frame.drop_head = next
            0x4C, 0x8B, 0x6E, 0x08, // r13 = node.drop_fn
            0x4C, 0x8B, 0x76, 0x10, // r14 = node.obj_ptr
            0x48, 0x89, 0xF1, 0xBA, 24, 0, 0, 0, 0x41, 0xB8, 8, 0, 0, 0,
        ]);
        s.call_local(dealloc_off.expect("unwind_raise requires dealloc"));
        s.emit(&[0x4C, 0x89, 0xF1, 0x41, 0xFF, 0xD5]); // mov rcx, r14; call r13
        s.jcc8(0xEB, L1);

        s.bind(L2);
        s.emit(&[
            0x48, 0x8B, 0x03, // rax = frame.prev
            0x65, 0x48, 0x89, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, // gs:[0x28] = prev
            0x4C, 0x89, 0xE0, // mov rax, r12 (payload)
        ]);
        // Restore xmm6..xmm15 from [rbx + 0x60..0x100]
        for (idx, xmm) in (6u8..=15).enumerate() {
            let disp = (0x60 + idx * 16) as i32;
            let rex = if xmm >= 8 { 0x44 } else { 0x00 };
            if rex != 0 {
                s.emit(&[0xF3, rex, 0x0F, 0x6F]);
            } else {
                s.emit(&[0xF3, 0x0F, 0x6F]);
            }
            s.emit(&[0x83 | ((xmm & 7) << 3)]);
            s.emit(&disp.to_le_bytes());
        }
        s.emit(&[
            0x48, 0x8B, 0x6B, 0x18, // rbp
            0x48, 0x8B, 0x7B, 0x20, // rdi
            0x48, 0x8B, 0x73, 0x28, // rsi
            0x4C, 0x8B, 0x63, 0x30, // r12
            0x4C, 0x8B, 0x6B, 0x38, // r13
            0x4C, 0x8B, 0x73, 0x40, // r14
            0x4C, 0x8B, 0x7B, 0x48, // r15
            0x48, 0x8B, 0x63, 0x50, // rsp
            0x48, 0x8B, 0x4B, 0x58, // rcx = resume_rip
            0x48, 0x8B, 0x5B, 0x10, // rbx
            0xFF, 0xE1, // jmp rcx
        ]);
        let off = s.append_to(code, TargetTriple::X86_64Windows, collector);
        symbol_offsets.insert(SYM_UNWIND_RAISE.to_string(), off);
    }
}

// ============================================================================
// SysV64 Shadow Unwind Stack (`getenv`/`setenv` key + `pthread_getspecific`)
// ============================================================================

/// Helper `emit_sysv64_get_unwind_key() -> rax (pthread_key_t)`.
fn emit_sysv64_get_unwind_key(
    code: &mut Vec<u8>,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = X64RtStub::new();
    // push rbx; sub rsp, 0x30 (8 + 48 + 8 ret = 64, 16B aligned)
    s.emit(&[0x53, 0x48, 0x83, 0xEC, 0x30]);
    // Write "__RUX_UW_K\0" at [rsp]
    s.emit(&[0x48, 0xB8]);
    s.emit(b"__RUX_UW");
    s.emit(&[0x48, 0x89, 0x04, 0x24]);
    s.emit(&[0xC7, 0x44, 0x24, 0x08]);
    s.emit(b"_K\0\0");
    s.emit(&[0x48, 0x89, 0xE7]); // rdi = rsp
    s.call_os(false, "getenv");
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x74, L0);
    // Parse up to 16 hex chars from [rax] into rbx
    s.emit(&[0x31, 0xDB, 0x48, 0x89, 0xC1]); // xor ebx, ebx; mov rcx, rax
    s.bind(L1);
    s.emit(&[0x0F, 0xB6, 0x11, 0x84, 0xD2]); // movzx edx, byte [rcx]; test dl, dl
    s.jcc8(0x74, L4);
    s.emit(&[0x48, 0xC1, 0xE3, 0x04, 0x80, 0xEA, b'0', 0x80, 0xFA, 9]);
    s.jcc8(0x76, L2);
    s.emit(&[0x80, 0xEA, b'a' - b'0' - 10]);
    s.bind(L2);
    s.emit(&[0x48, 0x09, 0xD3, 0x48, 0xFF, 0xC1]); // or rbx, rdx; inc rcx
    s.jcc8(0xEB, L1);

    s.bind(L0);
    s.emit(&[0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x10, 0x48, 0x8D, 0x7C, 0x24, 0x10, 0x31, 0xF6]);
    s.call_os(false, "pthread_key_create");
    s.emit(&[0x48, 0x8B, 0x5C, 0x24, 0x10]); // rbx = key
    // Format rbx as 8 lowercase hex chars into [rsp+0x18..0x21]
    s.emit(&[0x48, 0x89, 0xD8, 0xB9, 8, 0, 0, 0]); // mov rax, rbx; mov ecx, 8
    s.bind(L3);
    s.emit(&[
        0x89, 0xC2, 0x83, 0xE2, 0x0F, 0x80, 0xFA, 9, // edx = al & 0xF; cmp dl, 9
    ]);
    s.jcc8(0x76, L5);
    s.emit(&[0x80, 0xC2, b'a' - b'0' - 10]);
    s.bind(L5);
    s.emit(&[
        0x80, 0xC2, b'0', // add dl, '0'
        0x88, 0x54, 0x0C, 0x17, // mov [rsp + rcx + 0x17], dl
        0x48, 0xC1, 0xE8, 0x04, // shr rax, 4
        0xFF, 0xC9, // dec ecx
    ]);
    s.jcc8(0x75, L3);
    s.emit(&[
        0xC6, 0x44, 0x24, 0x20, 0x00, // [rsp+0x20] = 0
        0x48, 0x89, 0xE7, // rdi = rsp ("__RUX_UW_K")
        0x48, 0x8D, 0x74, 0x24, 0x18, // rsi = rsp+0x18
        0xBA, 0x01, 0x00, 0x00, 0x00, // edx = 1
    ]);
    s.call_os(false, "setenv");

    s.bind(L4);
    s.emit(&[0x48, 0x89, 0xD8, 0x48, 0x83, 0xC4, 0x30, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Linux, collector)
}

fn emit_sysv64_unwind_suite(
    code: &mut Vec<u8>,
    needs: StdRtNeeds,
    alloc_off: Option<usize>,
    dealloc_off: Option<usize>,
    panic_off: Option<usize>,
    collector: &mut DynImportCollector,
    symbol_offsets: &mut HashMap<String, usize>,
) {
    let key_fn = emit_sysv64_get_unwind_key(code, collector);

    if needs.catch_unwind {
        let mut s = X64RtStub::new();
        // Frame at [rsp..rsp+0x50] (80B) + 8B align -> sub rsp, 0x58
        s.emit(&[0x48, 0x83, 0xEC, 0x58]);
        s.emit(&[
            0x48, 0x89, 0x5C, 0x24, 0x10, // rbx
            0x48, 0x89, 0x6C, 0x24, 0x18, // rbp
            0x4C, 0x89, 0x64, 0x24, 0x20, // r12
            0x4C, 0x89, 0x6C, 0x24, 0x28, // r13
            0x4C, 0x89, 0x74, 0x24, 0x30, // r14
            0x4C, 0x89, 0x7C, 0x24, 0x38, // r15
            0x48, 0x89, 0x64, 0x24, 0x40, // rsp
        ]);
        let lea_pos = s.buf_len();
        s.emit(&[0x48, 0x8D, 0x05, 0, 0, 0, 0, 0x48, 0x89, 0x44, 0x24, 0x48]); // resume_rip
        s.emit(&[0x49, 0x89, 0xFC, 0x49, 0x89, 0xF5]); // r12 = fn_ptr, r13 = env_ptr
        s.call_local(key_fn);
        s.emit(&[0x49, 0x89, 0xC6, 0x48, 0x89, 0xC7]); // r14 = key; rdi = key
        s.call_os(false, "pthread_getspecific");
        s.emit(&[
            0x48, 0x89, 0x04, 0x24, // frame.prev = prev
            0x48, 0xC7, 0x44, 0x24, 0x08, 0, 0, 0, 0, // frame.drop_head = 0
            0x4C, 0x89, 0xF7, // rdi = key
            0x48, 0x89, 0xE6, // rsi = &frame
        ]);
        s.call_os(false, "pthread_setspecific");
        s.emit(&[0x4C, 0x89, 0xEF, 0x41, 0xFF, 0xD4]); // mov rdi, r13; call r12
        s.emit(&[0x4C, 0x89, 0xF7, 0x48, 0x8B, 0x34, 0x24]); // rdi = key; rsi = frame.prev
        s.call_os(false, "pthread_setspecific");
        s.emit(&[0x31, 0xC0]); // xor eax, eax
        s.bind(L0);
        let unwound_pos = s.buf_len();
        s.patch_rel32(lea_pos + 3, unwound_pos);
        // Restore rbx/rbp/r12..r15 on normal or unwound return
        s.emit(&[
            0x48, 0x8B, 0x5C, 0x24, 0x10,
            0x48, 0x8B, 0x6C, 0x24, 0x18,
            0x4C, 0x8B, 0x64, 0x24, 0x20,
            0x4C, 0x8B, 0x6C, 0x24, 0x28,
            0x4C, 0x8B, 0x74, 0x24, 0x30,
            0x4C, 0x8B, 0x7C, 0x24, 0x38,
            0x48, 0x83, 0xC4, 0x58, 0xC3,
        ]);
        let off = s.append_to(code, TargetTriple::X86_64Linux, collector);
        symbol_offsets.insert(SYM_CATCH_UNWIND.to_string(), off);
    }

    if needs.unwind_push {
        let mut s = X64RtStub::new();
        // push rbx; push r12; push r13 (3*8 + 8 ret = 32, 16B aligned)
        s.emit(&[0x53, 0x41, 0x54, 0x41, 0x55]);
        s.emit(&[0x48, 0x89, 0xFB, 0x49, 0x89, 0xF4]); // rbx=drop_fn, r12=obj_ptr
        s.call_local(key_fn);
        s.emit(&[0x48, 0x89, 0xC7]);
        s.call_os(false, "pthread_getspecific");
        s.emit(&[0x49, 0x89, 0xC5, 0x48, 0x85, 0xC0]); // r13=frame; test rax, rax
        s.jcc8(0x75, L0);
        s.emit(&[0x31, 0xC0]);
        s.jcc8(0xEB, L1);

        s.bind(L0);
        s.emit(&[0xBF, 24, 0, 0, 0, 0xBE, 8, 0, 0, 0]);
        s.call_local(alloc_off.expect("unwind_push requires alloc"));
        s.emit(&[0x48, 0x85, 0xC0]);
        s.jcc8(0x74, L1);
        s.emit(&[
            0x49, 0x8B, 0x4D, 0x08, // rcx = frame.drop_head
            0x48, 0x89, 0x08, // node.prev = rcx
            0x48, 0x89, 0x58, 0x08, // node.drop_fn = rbx
            0x4C, 0x89, 0x60, 0x10, // node.obj_ptr = r12
            0x49, 0x89, 0x45, 0x08, // frame.drop_head = node
        ]);
        s.bind(L1);
        s.emit(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
        let off = s.append_to(code, TargetTriple::X86_64Linux, collector);
        symbol_offsets.insert(SYM_UNWIND_PUSH.to_string(), off);
    }

    if needs.unwind_pop {
        let mut s = X64RtStub::new();
        s.emit(&[0x48, 0x85, 0xFF]); // test rdi, rdi
        s.jcc8(0x74, L2);
        s.emit(&[0x53, 0x48, 0x89, 0xFB]); // push rbx; mov rbx, rdi
        s.call_local(key_fn);
        s.emit(&[0x48, 0x89, 0xC7]);
        s.call_os(false, "pthread_getspecific");
        s.emit(&[0x48, 0x85, 0xC0]);
        s.jcc8(0x74, L1);
        s.emit(&[0x48, 0x8D, 0x48, 0x08]); // lea rcx, [rax+8]
        s.bind(L0);
        s.emit(&[0x48, 0x8B, 0x11, 0x48, 0x85, 0xD2]); // mov rdx, [rcx]; test rdx, rdx
        s.jcc8(0x74, L1);
        s.emit(&[0x48, 0x39, 0xDA]); // cmp rdx, rbx
        s.jcc8(0x74, L3);
        s.emit(&[0x48, 0x89, 0xD1]);
        s.jcc8(0xEB, L0);
        s.bind(L3);
        s.emit(&[0x4C, 0x8B, 0x02, 0x4C, 0x89, 0x01]); // mov r8, [rdx]; mov [rcx], r8
        s.bind(L1);
        s.emit(&[0x48, 0x89, 0xDF, 0xBE, 24, 0, 0, 0, 0xBA, 8, 0, 0, 0, 0x5B]);
        s.jmp_local(dealloc_off.expect("unwind_pop requires dealloc"));
        s.bind(L2);
        s.emit(&[0xC3]);
        let off = s.append_to(code, TargetTriple::X86_64Linux, collector);
        symbol_offsets.insert(SYM_UNWIND_POP.to_string(), off);
    }

    if needs.unwind_raise {
        let mut s = X64RtStub::new();
        s.emit(&[0x48, 0x83, 0xEC, 0x08]);
        s.emit(&[0x49, 0x89, 0xFC, 0x4D, 0x85, 0xE4]); // r12 = payload
        s.jcc8(0x75, L0);
        s.emit(&[0x41, 0xBC, 1, 0, 0, 0]);
        s.bind(L0);
        s.call_local(key_fn);
        s.emit(&[0x49, 0x89, 0xC7, 0x48, 0x89, 0xC7]); // r15 = key; rdi = key
        s.call_os(false, "pthread_getspecific");
        s.emit(&[0x48, 0x89, 0xC3, 0x48, 0x85, 0xDB]); // rbx = frame
        s.jcc8(0x75, L1);
        s.emit(&[0x31, 0xFF, 0x31, 0xF6]);
        s.call_local(panic_off.expect("unwind_raise requires panic_abort"));

        s.bind(L1);
        s.emit(&[0x48, 0x8B, 0x73, 0x08, 0x48, 0x85, 0xF6]);
        s.jcc8(0x74, L2);
        s.emit(&[
            0x48, 0x8B, 0x06,
            0x48, 0x89, 0x43, 0x08,
            0x4C, 0x8B, 0x6E, 0x08, // r13 = drop_fn
            0x4C, 0x8B, 0x76, 0x10, // r14 = obj_ptr
            0x48, 0x89, 0xF7, 0xBE, 24, 0, 0, 0, 0xBA, 8, 0, 0, 0,
        ]);
        s.call_local(dealloc_off.expect("unwind_raise requires dealloc"));
        s.emit(&[0x4C, 0x89, 0xF7, 0x41, 0xFF, 0xD5]); // mov rdi, r14; call r13
        s.jcc8(0xEB, L1);

        s.bind(L2);
        s.emit(&[0x4C, 0x89, 0xFF, 0x48, 0x8B, 0x33]); // mov rdi, r15 (key); mov rsi, [rbx] (prev)
        s.call_os(false, "pthread_setspecific");
        s.emit(&[
            0x4C, 0x89, 0xE0, // mov rax, r12
            0x48, 0x8B, 0x6B, 0x18, // rbp
            0x4C, 0x8B, 0x63, 0x20, // r12
            0x4C, 0x8B, 0x6B, 0x28, // r13
            0x4C, 0x8B, 0x73, 0x30, // r14
            0x4C, 0x8B, 0x7B, 0x38, // r15
            0x48, 0x8B, 0x63, 0x40, // rsp
            0x48, 0x8B, 0x4B, 0x48, // rcx = resume_rip
            0x48, 0x8B, 0x5B, 0x10, // rbx
            0xFF, 0xE1, // jmp rcx
        ]);
        let off = s.append_to(code, TargetTriple::X86_64Linux, collector);
        symbol_offsets.insert(SYM_UNWIND_RAISE.to_string(), off);
    }
}

// ============================================================================
// AArch64 Shadow Unwind Stack (`getenv`/`setenv` key + `pthread_getspecific`)
// ============================================================================

fn emit_a64_get_unwind_key(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = A64RtStub::new();
    s.emit(a64_stp_pre(29, 30, 31, -64));
    s.emit(a64_str_x_sp(19, 2));
    // Write "__RUX_UW_K\0" at [sp, #24..35]
    let name = b"__RUX_UW_K\0";
    for (i, &b) in name.iter().enumerate() {
        s.emit(a64_movz_x(9, b as u16));
        s.emit(a64_strb_uoff(9, 31, 24 + i as u32));
    }
    s.emit(a64_add_imm_x(0, 31, 24));
    s.call_os("getenv");
    s.cbz_x(0, L0);

    // Parse hex string in x0 -> x19
    s.emit(a64_movz_x(19, 0));
    s.emit(a64_mov_x(9, 0));
    s.bind(L1);
    s.emit(a64_ldrb_uoff(10, 9, 0));
    s.cbz_x(10, L4);
    s.emit(0xD37C_EC00 | (19 << 5) | 19); // lsl x19, x19, #4
    s.emit(a64_sub_imm_x(10, 10, b'0' as u32));
    s.emit(a64_cmp_imm_x(10, 9));
    s.b_cond(0x9, L2); // b.ls
    s.emit(a64_sub_imm_x(10, 10, (b'a' - b'0' - 10) as u32));
    s.bind(L2);
    s.emit(0xAA0A_0273); // orr x19, x19, x10
    s.emit(a64_add_imm_x(9, 9, 1));
    s.b(L1);

    s.bind(L0);
    s.emit(a64_str_x_sp(31, 5)); // [sp, #40] = 0
    s.emit(a64_add_imm_x(0, 31, 40));
    s.emit(a64_movz_x(1, 0));
    s.call_os("pthread_key_create");
    s.emit(a64_ldr_x_sp(19, 5));
    // Format x19 as 8 hex chars at [sp, #48..57]
    s.emit(a64_mov_x(9, 19));
    s.emit(a64_movz_x(10, 8));
    s.bind(L3);
    s.emit(0x9240_0D2B); // and x11, x9, #15
    s.emit(a64_cmp_imm_x(11, 9));
    s.b_cond(0x9, L5);
    s.emit(a64_add_imm_x(11, 11, (b'a' - b'0' - 10) as u32));
    s.bind(L5);
    s.emit(a64_add_imm_x(11, 11, b'0' as u32));
    s.emit(a64_sub_imm_x(10, 10, 1));
    s.emit(a64_add_imm_x(12, 31, 48));
    s.emit(0x382A_698B); // strb w11, [x12, x10]
    s.emit(0xD344_FD29); // lsr x9, x9, #4
    s.cbnz_x(10, L3);
    s.emit(a64_strb_uoff(31, 31, 56));
    s.emit(a64_add_imm_x(0, 31, 24));
    s.emit(a64_add_imm_x(1, 31, 48));
    s.emit(a64_movz_x(2, 1));
    s.call_os("setenv");

    s.bind(L4);
    s.emit(a64_mov_x(0, 19));
    s.emit(a64_ldr_x_sp(19, 2));
    s.emit(a64_ldp_post(29, 30, 31, 64));
    s.emit(a64_ret());
    s.append_to(code, target, collector)
}

#[allow(clippy::too_many_arguments)]
fn emit_a64_unwind_suite(
    code: &mut Vec<u8>,
    target: TargetTriple,
    needs: StdRtNeeds,
    alloc_off: Option<usize>,
    dealloc_off: Option<usize>,
    panic_off: Option<usize>,
    collector: &mut DynImportCollector,
    symbol_offsets: &mut HashMap<String, usize>,
) {
    let key_fn = emit_a64_get_unwind_key(code, target, collector);

    if needs.catch_unwind {
        let mut s = A64RtStub::new();
        // 192-byte frame: [0]=prev, [8]=drop_head, [0x10..0x60]=x19..x28, [0x60]=x29, [0x68]=x30, [0x70]=sp, [0x78]=resume_pc, [0x80..0xC0]=d8..d15
        s.emit(a64_sub_imm_x(31, 31, 192));
        for (i, r) in (19u32..=30).enumerate() {
            s.emit(a64_str_x_sp(r, 2 + i as u32));
        }
        s.emit(a64_add_imm_x(9, 31, 0));
        s.emit(a64_str_x_sp(9, 14)); // [sp+0x70] = sp
        for (i, d) in (8u32..=15).enumerate() {
            s.emit(a64_str_d_uoff(d, 31, 16 + i as u32));
        }
        let adr_pos = s.buf_len();
        s.emit(0); // placeholder for adr x9, .unwound
        s.emit(a64_str_x_sp(9, 15)); // [sp+0x78] = resume_pc

        s.emit(a64_mov_x(19, 0)); // fn_ptr
        s.emit(a64_mov_x(20, 1)); // env_ptr
        s.call_local(key_fn);
        s.emit(a64_mov_x(21, 0)); // key
        s.call_os("pthread_getspecific");
        s.emit(a64_str_x_sp(0, 0)); // frame.prev = prev
        s.emit(a64_str_x_sp(31, 1)); // frame.drop_head = 0
        s.emit(a64_mov_x(0, 21));
        s.emit(a64_add_imm_x(1, 31, 0));
        s.call_os("pthread_setspecific");
        s.emit(a64_mov_x(0, 20));
        s.emit(a64_blr(19));
        s.emit(a64_mov_x(0, 21));
        s.emit(a64_ldr_x_sp(1, 0));
        s.call_os("pthread_setspecific");
        s.emit(a64_movz_x(0, 0));

        s.bind(L0); // .unwound
        let unwound_off = s.buf_len() - adr_pos;
        s.inner_patch_adr(adr_pos, 9, unwound_off as i32);
        for (i, r) in (19u32..=30).enumerate() {
            s.emit(a64_ldr_x_sp(r, 2 + i as u32));
        }
        s.emit(a64_add_imm_x(31, 31, 192));
        s.emit(a64_ret());
        let off = s.append_to(code, target, collector);
        symbol_offsets.insert(SYM_CATCH_UNWIND.to_string(), off);
    }

    if needs.unwind_push {
        let mut s = A64RtStub::new();
        s.emit(a64_stp_pre(29, 30, 31, -48));
        s.emit(a64_str_x_sp(19, 2));
        s.emit(a64_str_x_sp(20, 3));
        s.emit(a64_str_x_sp(21, 4));
        s.emit(a64_mov_x(19, 0));
        s.emit(a64_mov_x(20, 1));
        s.call_local(key_fn);
        s.call_os("pthread_getspecific");
        s.emit(a64_mov_x(21, 0));
        s.cbz_x(21, L0);
        s.emit(a64_movz_x(0, 24));
        s.emit(a64_movz_x(1, 8));
        s.call_local(alloc_off.expect("unwind_push requires alloc"));
        s.cbz_x(0, L0);
        s.emit(a64_ldr_x_uoff(9, 21, 1));
        s.emit(a64_str_x_uoff(9, 0, 0));
        s.emit(a64_str_x_uoff(19, 0, 1));
        s.emit(a64_str_x_uoff(20, 0, 2));
        s.emit(a64_str_x_uoff(0, 21, 1));
        s.bind(L0);
        s.emit(a64_ldr_x_sp(21, 4));
        s.emit(a64_ldr_x_sp(20, 3));
        s.emit(a64_ldr_x_sp(19, 2));
        s.emit(a64_ldp_post(29, 30, 31, 48));
        s.emit(a64_ret());
        let off = s.append_to(code, target, collector);
        symbol_offsets.insert(SYM_UNWIND_PUSH.to_string(), off);
    }

    if needs.unwind_pop {
        let mut s = A64RtStub::new();
        s.cbz_x(0, L3);
        s.emit(a64_stp_pre(29, 30, 31, -32));
        s.emit(a64_str_x_sp(19, 2));
        s.emit(a64_mov_x(19, 0));
        s.call_local(key_fn);
        s.call_os("pthread_getspecific");
        s.cbz_x(0, L2);
        s.emit(a64_add_imm_x(9, 0, 8)); // x9 = &cur
        s.bind(L0);
        s.emit(a64_ldr_x_uoff(10, 9, 0));
        s.cbz_x(10, L2);
        s.emit(0xEB13_015F); // cmp x10, x19
        s.b_cond(0x0, L1);
        s.emit(a64_mov_x(9, 10));
        s.b(L0);
        s.bind(L1);
        s.emit(a64_ldr_x_uoff(11, 10, 0));
        s.emit(a64_str_x_uoff(11, 9, 0));
        s.bind(L2);
        s.emit(a64_mov_x(0, 19));
        s.emit(a64_movz_x(1, 24));
        s.emit(a64_movz_x(2, 8));
        s.emit(a64_ldr_x_sp(19, 2));
        s.emit(a64_ldp_post(29, 30, 31, 32));
        s.jmp_local(dealloc_off.expect("unwind_pop requires dealloc"));
        s.bind(L3);
        s.emit(a64_ret());
        let off = s.append_to(code, target, collector);
        symbol_offsets.insert(SYM_UNWIND_POP.to_string(), off);
    }

    if needs.unwind_raise {
        let mut s = A64RtStub::new();
        s.emit(a64_stp_pre(29, 30, 31, -16));
        s.emit(a64_mov_x(22, 0)); // payload
        s.cbnz_x(22, L0);
        s.emit(a64_movz_x(22, 1));
        s.bind(L0);
        s.call_local(key_fn);
        s.emit(a64_mov_x(23, 0)); // key
        s.call_os("pthread_getspecific");
        s.emit(a64_mov_x(19, 0)); // frame
        s.cbnz_x(19, L1);
        s.emit(a64_movz_x(0, 0));
        s.emit(a64_movz_x(1, 0));
        s.call_local(panic_off.expect("unwind_raise requires panic_abort"));

        s.bind(L1);
        s.emit(a64_ldr_x_uoff(9, 19, 1));
        s.cbz_x(9, L2);
        s.emit(a64_ldr_x_uoff(10, 9, 0));
        s.emit(a64_str_x_uoff(10, 19, 1));
        s.emit(a64_ldr_x_uoff(20, 9, 1)); // drop_fn
        s.emit(a64_ldr_x_uoff(21, 9, 2)); // obj_ptr
        s.emit(a64_mov_x(0, 9));
        s.emit(a64_movz_x(1, 24));
        s.emit(a64_movz_x(2, 8));
        s.call_local(dealloc_off.expect("unwind_raise requires dealloc"));
        s.emit(a64_mov_x(0, 21));
        s.emit(a64_blr(20));
        s.b(L1);

        s.bind(L2);
        s.emit(a64_mov_x(0, 23));
        s.emit(a64_ldr_x_uoff(1, 19, 0));
        s.call_os("pthread_setspecific");
        s.emit(a64_mov_x(0, 22)); // return payload
        for (i, d) in (8u32..=15).enumerate() {
            s.emit(a64_ldr_d_uoff(d, 19, 16 + i as u32));
        }
        s.emit(a64_ldr_x_uoff(9, 19, 14)); // sp
        s.emit(0x9100_013F); // mov sp, x9
        s.emit(a64_ldr_x_uoff(9, 19, 15)); // resume_pc
        for (i, r) in (20u32..=30).enumerate() {
            s.emit(a64_ldr_x_uoff(r, 19, 3 + i as u32));
        }
        s.emit(a64_ldr_x_uoff(19, 19, 2));
        s.emit(a64_br(9));
        let off = s.append_to(code, target, collector);
        symbol_offsets.insert(SYM_UNWIND_RAISE.to_string(), off);
    }
}

trait A64PatchAdr {
    fn inner_patch_adr(&mut self, pos: usize, rd: u32, byte_off: i32);
}

impl A64PatchAdr for A64RtStub {
    fn inner_patch_adr(&mut self, pos: usize, rd: u32, byte_off: i32) {
        self.inner_patch_inst(pos, a64_adr_x(rd, byte_off));
    }
}
