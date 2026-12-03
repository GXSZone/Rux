//! Universal OS heap allocator runtime synthesis (`__rux_rt_alloc`, `__rux_rt_alloc_zeroed`,
//! `__rux_rt_realloc`, `__rux_rt_dealloc`) for Win64 (`KERNEL32.dll`) and POSIX (`libc`).
//!
//! Layout header immediately preceding every returned aligned pointer (`eff_align = max(align, 16)`):
//! - `[ptr - 16]`: `user_size: usize`
//! - `[ptr - 8]`:  `raw_ptr: *mut u8`

use super::{A64RtStub, DynImportCollector, X64RtStub};
use crate::core::TargetTriple;
use crate::link::runtime::aarch64::{
    a64_add_imm_x, a64_add_reg_x, a64_cmp_imm_x, a64_cmp_reg_x, a64_ldr_x_sp, a64_mov_x,
    a64_movz_x, a64_ret, a64_str_x_sp, a64_sub_imm_x,
};

const L0: u8 = 0;
const L1: u8 = 1;
const L2: u8 = 2;
const L3: u8 = 3;
const L4: u8 = 4;
const L5: u8 = 5;
const L6: u8 = 6;

#[inline]
const fn a64_ldr_x_soff(rt: u32, rn: u32, byte_off: i32) -> u32 {
    let imm9 = ((byte_off as u32) & 0x1FF) << 12;
    0xF840_0000 | imm9 | ((rn & 31) << 5) | (rt & 31) // ldur xt, [xn, #simm9]
}

#[inline]
const fn a64_str_x_soff(rt: u32, rn: u32, byte_off: i32) -> u32 {
    let imm9 = ((byte_off as u32) & 0x1FF) << 12;
    0xF800_0000 | imm9 | ((rn & 31) << 5) | (rt & 31) // stur xt, [xn, #simm9]
}

#[inline]
const fn a64_ldrb_reg(rt: u32, rn: u32, rm: u32) -> u32 {
    0x3860_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31) // ldrb wt, [xn, xm]
}

#[inline]
const fn a64_strb_reg(rt: u32, rn: u32, rm: u32) -> u32 {
    0x3820_6800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31) // strb wt, [xn, xm]
}

#[inline]
const fn a64_bic_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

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

pub(super) fn emit_alloc(
    code: &mut Vec<u8>,
    target: TargetTriple,
    zeroed: bool,
    collector: &mut DynImportCollector,
) -> usize {
    match target {
        TargetTriple::X86_64Windows => emit_win64_alloc(code, zeroed, collector),
        TargetTriple::X86_64Linux => emit_sysv64_alloc(code, zeroed, collector),
        TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => {
            emit_a64_alloc(code, target, zeroed, collector)
        }
    }
}

pub(super) fn emit_dealloc(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    match target {
        TargetTriple::X86_64Windows => emit_win64_dealloc(code, collector),
        TargetTriple::X86_64Linux => emit_sysv64_dealloc(code, collector),
        TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => {
            emit_a64_dealloc(code, target, collector)
        }
    }
}

pub(super) fn emit_realloc(
    code: &mut Vec<u8>,
    target: TargetTriple,
    alloc_off: usize,
    dealloc_off: usize,
    collector: &mut DynImportCollector,
) -> usize {
    match target {
        TargetTriple::X86_64Windows => emit_win64_realloc(code, alloc_off, dealloc_off, collector),
        TargetTriple::X86_64Linux => emit_sysv64_realloc(code, alloc_off, dealloc_off, collector),
        TargetTriple::AArch64Linux | TargetTriple::AArch64MacOS => {
            emit_a64_realloc(code, target, alloc_off, dealloc_off, collector)
        }
    }
}

// ============================================================================
// Win64 (`KERNEL32.dll`: GetProcessHeap / HeapAlloc / HeapReAlloc / HeapFree)
// ============================================================================

fn emit_win64_alloc(
    code: &mut Vec<u8>,
    zeroed: bool,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = X64RtStub::new();
    // push rbx; push rsi; push rdi; sub rsp, 0x20 (3*8 + 32 = 56 + 8 ret = 64, 16B aligned)
    s.emit(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x20]);
    // mov rbx, rcx (size); mov rsi, rdx (align)
    s.emit(&[0x48, 0x89, 0xCB, 0x48, 0x89, 0xD6]);
    // cmp rsi, 16; jae .align_ok; mov esi, 16
    s.emit(&[0x48, 0x83, 0xFE, 0x10]);
    s.jcc8(0x73, L0);
    s.emit(&[0xBE, 0x10, 0x00, 0x00, 0x00]);
    s.bind(L0);
    // lea rdi, [rbx + rsi + 15]
    s.emit(&[0x48, 0x8D, 0x7C, 0x33, 0x0F]);
    s.call_os(true, "GetProcessHeap");
    // mov rcx, rax; dwFlags = 0 or 8; mov r8, rdi
    s.emit(&[0x48, 0x89, 0xC1]);
    if zeroed {
        s.emit(&[0xBA, 0x08, 0x00, 0x00, 0x00]);
    } else {
        s.emit(&[0x31, 0xD2]);
    }
    s.emit(&[0x49, 0x89, 0xF8]);
    s.call_os(true, "HeapAlloc");
    // test rax, rax; jz .done
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x74, L1);
    // rcx = (rax + 15 + rsi) & !(rsi - 1)
    s.emit(&[
        0x48, 0x8D, 0x48, 0x0F, // lea rcx, [rax + 15]
        0x48, 0x01, 0xF1, // add rcx, rsi
        0x48, 0x8D, 0x56, 0xFF, // lea rdx, [rsi - 1]
        0x48, 0xF7, 0xD2, // not rdx
        0x48, 0x21, 0xD1, // and rcx, rdx
        0x48, 0x89, 0x41, 0xF8, // mov [rcx - 8], rax
        0x48, 0x89, 0x59, 0xF0, // mov [rcx - 16], rbx
        0x48, 0x89, 0xC8, // mov rax, rcx
    ]);
    s.bind(L1);
    s.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Windows, collector)
}

fn emit_win64_dealloc(code: &mut Vec<u8>, collector: &mut DynImportCollector) -> usize {
    let mut s = X64RtStub::new();
    // test rcx, rcx; jz .done_fast
    s.emit(&[0x48, 0x85, 0xC9]);
    s.jcc8(0x74, L0);
    // push rbx; sub rsp, 0x20 (8 + 32 + 8 ret = 48, 16B aligned)
    s.emit(&[0x53, 0x48, 0x83, 0xEC, 0x20]);
    // mov rbx, [rcx - 8]
    s.emit(&[0x48, 0x8B, 0x59, 0xF8]);
    s.call_os(true, "GetProcessHeap");
    // mov rcx, rax; xor edx, edx; mov r8, rbx
    s.emit(&[0x48, 0x89, 0xC1, 0x31, 0xD2, 0x49, 0x89, 0xD8]);
    s.call_os(true, "HeapFree");
    s.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5B]);
    s.bind(L0);
    s.emit(&[0xC3]);
    s.append_to(code, TargetTriple::X86_64Windows, collector)
}

fn emit_win64_realloc(
    code: &mut Vec<u8>,
    alloc_off: usize,
    dealloc_off: usize,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = X64RtStub::new();
    // if ptr == 0 -> tail-call alloc(new_size, align)
    s.emit(&[0x48, 0x85, 0xC9]);
    s.jcc8(0x75, L0);
    s.emit(&[0x48, 0x89, 0xD1, 0x4C, 0x89, 0xC2]); // mov rcx, rdx; mov rdx, r8
    s.jmp_local(alloc_off);
    s.bind(L0);

    // if new_size == 0 -> dealloc(ptr, 0, align); return 0
    s.emit(&[0x48, 0x85, 0xD2]);
    s.jcc8(0x75, L1);
    s.emit(&[0x48, 0x83, 0xEC, 0x28]);
    s.call_local(dealloc_off);
    s.emit(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    s.bind(L1);

    // push rbx; push rsi; push rdi; push r12; push r13; sub rsp, 0x20 (5*8 + 32 = 72 + 8 = 80)
    s.emit(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x20]);
    s.emit(&[
        0x48, 0x89, 0xCB, // mov rbx, rcx (old_ptr)
        0x48, 0x89, 0xD6, // mov rsi, rdx (new_size)
        0x4C, 0x89, 0xC7, // mov rdi, r8  (align)
        0x4C, 0x8B, 0x63, 0xF8, // mov r12, [rbx - 8] (old_raw)
        0x4C, 0x8B, 0x6B, 0xF0, // mov r13, [rbx - 16] (old_size)
        0x48, 0x83, 0xFF, 0x10, // cmp rdi, 16
    ]);
    s.jcc8(0x77, L2); // ja .fallback
    s.emit(&[0x49, 0x8D, 0x44, 0x24, 0x10, 0x48, 0x39, 0xD8]); // lea rax, [r12+16]; cmp rax, rbx
    s.jcc8(0x75, L2); // jne .fallback

    s.call_os(true, "GetProcessHeap");
    // HeapReAlloc(rax, 0, r12, rsi + 16)
    s.emit(&[
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x31, 0xD2, // xor edx, edx
        0x4D, 0x89, 0xE0, // mov r8, r12
        0x4C, 0x8D, 0x4E, 0x10, // lea r9, [rsi + 16]
    ]);
    s.call_os(true, "HeapReAlloc");
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x74, L4); // jz .done
    // Verify 16B alignment of HeapReAlloc result; if aligned, update header and return rax+16.
    s.emit(&[0xA8, 0x0F]); // test al, 15
    s.jcc8(0x75, L2);
    s.emit(&[
        0x48, 0x8D, 0x48, 0x10, // lea rcx, [rax + 16]
        0x48, 0x89, 0x41, 0xF8, // mov [rcx - 8], rax
        0x48, 0x89, 0x71, 0xF0, // mov [rcx - 16], rsi
        0x48, 0x89, 0xC8, // mov rax, rcx
    ]);
    s.jcc8(0xEB, L4);

    // .fallback: alloc(rsi, rdi), copy min(r13, rsi), dealloc(rbx)
    s.bind(L2);
    s.emit(&[0x48, 0x89, 0xF1, 0x48, 0x89, 0xFA]); // mov rcx, rsi; mov rdx, rdi
    s.call_local(alloc_off);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x74, L4);
    s.emit(&[
        0x4D, 0x89, 0xE8, // mov r8, r13 (old_size)
        0x49, 0x39, 0xF0, // cmp r8, rsi
    ]);
    s.jcc8(0x76, L3);
    s.emit(&[0x49, 0x89, 0xF0]); // mov r8, rsi
    s.bind(L3);
    s.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    s.bind(L5);
    s.emit(&[0x4D, 0x39, 0xC1]); // cmp r9, r8
    s.jcc8(0x73, L6);
    s.emit(&[
        0x46, 0x8A, 0x14, 0x0B, // mov r10b, [rbx + r9]
        0x46, 0x88, 0x14, 0x08, // mov [rax + r9], r10b
        0x49, 0xFF, 0xC1, // inc r9
    ]);
    s.jcc8(0xEB, L5);
    s.bind(L6);
    s.emit(&[0x49, 0x89, 0xC5]); // mov r13, rax
    s.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2, 0x45, 0x31, 0xC0]); // mov rcx, rbx; xor edx, edx; xor r8d, r8d
    s.call_local(dealloc_off);
    s.emit(&[0x4C, 0x89, 0xE8]); // mov rax, r13

    s.bind(L4);
    s.emit(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Windows, collector)
}

// ============================================================================
// SysV64 (`libc.so.6`: malloc / calloc / realloc / free)
// ============================================================================

fn emit_sysv64_alloc(
    code: &mut Vec<u8>,
    zeroed: bool,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = X64RtStub::new();
    // push rbx; push r12; sub rsp, 8 (16B aligned)
    s.emit(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x08]);
    s.emit(&[0x48, 0x89, 0xFB, 0x49, 0x89, 0xF4]); // mov rbx, rdi; mov r12, rsi
    s.emit(&[0x49, 0x83, 0xFC, 0x10]); // cmp r12, 16
    s.jcc8(0x73, L0);
    s.emit(&[0x41, 0xBC, 0x10, 0x00, 0x00, 0x00]); // mov r12d, 16
    s.bind(L0);
    // lea rdi, [rbx + r12 + 15]
    s.emit(&[0x4A, 0x8D, 0x7C, 0x23, 0x0F]);
    if zeroed {
        s.emit(&[0x48, 0x89, 0xFE, 0xBF, 0x01, 0x00, 0x00, 0x00]); // mov rsi, rdi; mov edi, 1
        s.call_os(false, "calloc");
    } else {
        s.call_os(false, "malloc");
    }
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x74, L1);
    s.emit(&[
        0x48, 0x8D, 0x48, 0x0F, // lea rcx, [rax + 15]
        0x4C, 0x01, 0xE1, // add rcx, r12
        0x49, 0x8D, 0x54, 0x24, 0xFF, // lea rdx, [r12 - 1]
        0x48, 0xF7, 0xD2, // not rdx
        0x48, 0x21, 0xD1, // and rcx, rdx
        0x48, 0x89, 0x41, 0xF8, // mov [rcx - 8], rax
        0x48, 0x89, 0x59, 0xF0, // mov [rcx - 16], rbx
        0x48, 0x89, 0xC8, // mov rax, rcx
    ]);
    s.bind(L1);
    s.emit(&[0x48, 0x83, 0xC4, 0x08, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Linux, collector)
}

fn emit_sysv64_dealloc(code: &mut Vec<u8>, collector: &mut DynImportCollector) -> usize {
    let mut s = X64RtStub::new();
    s.emit(&[0x48, 0x85, 0xFF]); // test rdi, rdi
    s.jcc8(0x74, L0);
    s.emit(&[0x48, 0x8B, 0x7F, 0xF8, 0x48, 0x83, 0xEC, 0x08]); // mov rdi, [rdi - 8]; sub rsp, 8
    s.call_os(false, "free");
    s.emit(&[0x48, 0x83, 0xC4, 0x08]);
    s.bind(L0);
    s.emit(&[0xC3]);
    s.append_to(code, TargetTriple::X86_64Linux, collector)
}

fn emit_sysv64_realloc(
    code: &mut Vec<u8>,
    alloc_off: usize,
    dealloc_off: usize,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = X64RtStub::new();
    // if ptr == 0 -> tail-call alloc(new_size, align)
    s.emit(&[0x48, 0x85, 0xFF]);
    s.jcc8(0x75, L0);
    s.emit(&[0x48, 0x89, 0xF7, 0x48, 0x89, 0xD6]); // mov rdi, rsi; mov rsi, rdx
    s.jmp_local(alloc_off);
    s.bind(L0);

    // if new_size == 0 -> dealloc(ptr, 0, align); return 0
    s.emit(&[0x48, 0x85, 0xF6]);
    s.jcc8(0x75, L1);
    s.emit(&[0x48, 0x83, 0xEC, 0x08]);
    s.call_local(dealloc_off);
    s.emit(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);
    s.bind(L1);

    // push rbx; push r12; push r13; push r14; push r15 (5*8 + 8 ret = 48, 16B aligned)
    s.emit(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    s.emit(&[
        0x48, 0x89, 0xFB, // mov rbx, rdi (old_ptr)
        0x49, 0x89, 0xF4, // mov r12, rsi (new_size)
        0x49, 0x89, 0xD5, // mov r13, rdx (align)
        0x4C, 0x8B, 0x73, 0xF8, // mov r14, [rbx - 8] (old_raw)
        0x4C, 0x8B, 0x7B, 0xF0, // mov r15, [rbx - 16] (old_size)
        0x49, 0x83, 0xFD, 0x10, // cmp r13, 16
    ]);
    s.jcc8(0x77, L2);
    s.emit(&[0x49, 0x8D, 0x46, 0x10, 0x48, 0x39, 0xD8]); // lea rax, [r14+16]; cmp rax, rbx
    s.jcc8(0x75, L2);

    s.emit(&[0x4C, 0x89, 0xF7, 0x49, 0x8D, 0x74, 0x24, 0x10]); // mov rdi, r14; lea rsi, [r12+16]
    s.call_os(false, "realloc");
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x74, L4);
    s.emit(&[0xA8, 0x0F]);
    s.jcc8(0x75, L2);
    s.emit(&[
        0x48, 0x8D, 0x48, 0x10, // lea rcx, [rax + 16]
        0x48, 0x89, 0x41, 0xF8, // mov [rcx - 8], rax
        0x4C, 0x89, 0x61, 0xF0, // mov [rcx - 16], r12
        0x48, 0x89, 0xC8, // mov rax, rcx
    ]);
    s.jcc8(0xEB, L4);

    s.bind(L2);
    s.emit(&[0x4C, 0x89, 0xE7, 0x4C, 0x89, 0xEE]); // mov rdi, r12; mov rsi, r13
    s.call_local(alloc_off);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x74, L4);
    s.emit(&[0x4C, 0x89, 0xFA, 0x4C, 0x39, 0xE2]); // mov rdx, r15; cmp rdx, r12
    s.jcc8(0x76, L3);
    s.emit(&[0x4C, 0x89, 0xE2]); // mov rdx, r12
    s.bind(L3);
    s.emit(&[0x31, 0xC9]); // xor ecx, ecx
    s.bind(L5);
    s.emit(&[0x48, 0x39, 0xD1]); // cmp rcx, rdx
    s.jcc8(0x73, L6);
    s.emit(&[
        0x44, 0x8A, 0x04, 0x0B, // mov r8b, [rbx + rcx]
        0x44, 0x88, 0x04, 0x08, // mov [rax + rcx], r8b
        0x48, 0xFF, 0xC1, // inc rcx
    ]);
    s.jcc8(0xEB, L5);
    s.bind(L6);
    s.emit(&[0x49, 0x89, 0xC7]); // mov r15, rax
    s.emit(&[0x48, 0x89, 0xDF, 0x31, 0xF6, 0x31, 0xD2]); // mov rdi, rbx; xor esi, esi; xor edx, edx
    s.call_local(dealloc_off);
    s.emit(&[0x4C, 0x89, 0xF8]); // mov rax, r15

    s.bind(L4);
    s.emit(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, TargetTriple::X86_64Linux, collector)
}

// ============================================================================
// AArch64 (`libc`: malloc / calloc / realloc / free)
// ============================================================================

fn emit_a64_alloc(
    code: &mut Vec<u8>,
    target: TargetTriple,
    zeroed: bool,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = A64RtStub::new();
    s.emit(a64_stp_pre(29, 30, 31, -32));
    s.emit(a64_str_x_sp(19, 2));
    s.emit(a64_str_x_sp(20, 3));
    s.emit(a64_mov_x(19, 0)); // x19 = size
    s.emit(a64_mov_x(20, 1)); // x20 = align
    s.emit(a64_cmp_imm_x(20, 16));
    s.b_cond(0x2, L0); // b.cs (unsigned >=)
    s.emit(a64_movz_x(20, 16));
    s.bind(L0);
    // total = x19 + x20 + 15
    s.emit(a64_add_reg_x(9, 19, 20));
    s.emit(a64_add_imm_x(0, 9, 15));
    if zeroed {
        s.emit(a64_mov_x(1, 0));
        s.emit(a64_movz_x(0, 1));
        s.call_os("calloc");
    } else {
        s.call_os("malloc");
    }
    s.cbz_x(0, L1);
    // x9 = (x0 + 15 + x20) & !(x20 - 1)
    s.emit(a64_add_imm_x(9, 0, 15));
    s.emit(a64_add_reg_x(9, 9, 20));
    s.emit(a64_sub_imm_x(10, 20, 1));
    s.emit(a64_bic_x(9, 9, 10));
    s.emit(a64_str_x_soff(0, 9, -8));
    s.emit(a64_str_x_soff(19, 9, -16));
    s.emit(a64_mov_x(0, 9));
    s.bind(L1);
    s.emit(a64_ldr_x_sp(20, 3));
    s.emit(a64_ldr_x_sp(19, 2));
    s.emit(a64_ldp_post(29, 30, 31, 32));
    s.emit(a64_ret());
    s.append_to(code, target, collector)
}

fn emit_a64_dealloc(
    code: &mut Vec<u8>,
    target: TargetTriple,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = A64RtStub::new();
    s.cbz_x(0, L0);
    s.emit(a64_stp_pre(29, 30, 31, -16));
    s.emit(a64_ldr_x_soff(0, 0, -8));
    s.call_os("free");
    s.emit(a64_ldp_post(29, 30, 31, 16));
    s.bind(L0);
    s.emit(a64_ret());
    s.append_to(code, target, collector)
}

fn emit_a64_realloc(
    code: &mut Vec<u8>,
    target: TargetTriple,
    alloc_off: usize,
    dealloc_off: usize,
    collector: &mut DynImportCollector,
) -> usize {
    let mut s = A64RtStub::new();
    // if ptr == 0 -> tail-call alloc(new_size, align)
    s.cbnz_x(0, L0);
    s.emit(a64_mov_x(0, 1));
    s.emit(a64_mov_x(1, 2));
    s.jmp_local(alloc_off);
    s.bind(L0);

    // if new_size == 0 -> dealloc(ptr, 0, align); return 0
    s.cbnz_x(1, L1);
    s.emit(a64_stp_pre(29, 30, 31, -16));
    s.call_local(dealloc_off);
    s.emit(a64_movz_x(0, 0));
    s.emit(a64_ldp_post(29, 30, 31, 16));
    s.emit(a64_ret());
    s.bind(L1);

    // Save x29, x30, x19..x23 (64B frame)
    s.emit(a64_stp_pre(29, 30, 31, -64));
    s.emit(a64_str_x_sp(19, 2));
    s.emit(a64_str_x_sp(20, 3));
    s.emit(a64_str_x_sp(21, 4));
    s.emit(a64_str_x_sp(22, 5));
    s.emit(a64_str_x_sp(23, 6));

    s.emit(a64_mov_x(19, 0)); // old_ptr
    s.emit(a64_mov_x(20, 1)); // new_size
    s.emit(a64_mov_x(21, 2)); // align
    s.emit(a64_ldr_x_soff(22, 19, -8)); // old_raw
    s.emit(a64_ldr_x_soff(23, 19, -16)); // old_size

    s.emit(a64_cmp_imm_x(21, 16));
    s.b_cond(0x8, L2); // b.hi .fallback
    s.emit(a64_add_imm_x(9, 22, 16));
    s.emit(a64_cmp_reg_x(9, 19));
    s.b_cond(0x1, L2); // b.ne .fallback

    s.emit(a64_mov_x(0, 22));
    s.emit(a64_add_imm_x(1, 20, 16));
    s.call_os("realloc");
    s.cbz_x(0, L4);
    // Check (x0 & 15) == 0 -> tbnz/and
    s.emit(0x9240_0C09); // and x9, x0, #15
    s.cbnz_x(9, L2);
    s.emit(a64_add_imm_x(9, 0, 16));
    s.emit(a64_str_x_soff(0, 9, -8));
    s.emit(a64_str_x_soff(20, 9, -16));
    s.emit(a64_mov_x(0, 9));
    s.b(L4);

    // .fallback
    s.bind(L2);
    s.emit(a64_mov_x(0, 20));
    s.emit(a64_mov_x(1, 21));
    s.call_local(alloc_off);
    s.cbz_x(0, L4);
    s.emit(a64_mov_x(9, 23)); // copy_len = old_size
    s.emit(a64_cmp_reg_x(9, 20));
    s.b_cond(0x9, L3); // b.ls
    s.emit(a64_mov_x(9, 20));
    s.bind(L3);
    s.emit(a64_movz_x(10, 0));
    s.bind(L5);
    s.emit(a64_cmp_reg_x(10, 9));
    s.b_cond(0x2, L6); // b.cs
    s.emit(a64_ldrb_reg(11, 19, 10));
    s.emit(a64_strb_reg(11, 0, 10));
    s.emit(a64_add_imm_x(10, 10, 1));
    s.b(L5);
    s.bind(L6);
    s.emit(a64_mov_x(23, 0)); // save new_ptr
    s.emit(a64_mov_x(0, 19));
    s.emit(a64_movz_x(1, 0));
    s.emit(a64_movz_x(2, 0));
    s.call_local(dealloc_off);
    s.emit(a64_mov_x(0, 23));

    s.bind(L4);
    s.emit(a64_ldr_x_sp(23, 6));
    s.emit(a64_ldr_x_sp(22, 5));
    s.emit(a64_ldr_x_sp(21, 4));
    s.emit(a64_ldr_x_sp(20, 3));
    s.emit(a64_ldr_x_sp(19, 2));
    s.emit(a64_ldp_post(29, 30, 31, 64));
    s.emit(a64_ret());
    s.append_to(code, target, collector)
}
