//! AArch64 zero-CRT native runtime machine-code synthesizer (Linux `svc #0` & Darwin `svc #0x80`).

use super::align_buf;

#[derive(Clone, Copy)]
enum A64FixKind {
    B,
    BCond(u8),
    CbzX(u32),
    CbnzX(u32),
}

pub(in crate::link) struct A64Stub {
    buf: Vec<u8>,
    labels: [Option<usize>; 8],
    fixups: Vec<(usize, u8, A64FixKind)>,
}

impl A64Stub {
    pub(in crate::link) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
            labels: [None; 8],
            fixups: Vec::new(),
        }
    }

    #[inline]
    pub(in crate::link) fn emit(&mut self, inst: u32) {
        self.buf.extend_from_slice(&inst.to_le_bytes());
    }

    #[inline]
    pub(in crate::link) fn buf_len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub(in crate::link) fn patch_inst(&mut self, pos: usize, inst: u32) {
        self.buf[pos..pos + 4].copy_from_slice(&inst.to_le_bytes());
    }

    #[inline]
    pub(super) fn emit_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub(in crate::link) fn bind(&mut self, label: u8) {
        self.labels[label as usize] = Some(self.buf.len());
    }

    #[inline]
    pub(in crate::link) fn b(&mut self, label: u8) {
        self.fixups.push((self.buf.len(), label, A64FixKind::B));
        self.emit(0);
    }

    #[inline]
    pub(in crate::link) fn b_cond(&mut self, cond: u8, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64FixKind::BCond(cond)));
        self.emit(0);
    }

    #[inline]
    pub(in crate::link) fn cbz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64FixKind::CbzX(rt)));
        self.emit(0);
    }

    #[inline]
    pub(in crate::link) fn cbnz_x(&mut self, rt: u32, label: u8) {
        self.fixups
            .push((self.buf.len(), label, A64FixKind::CbnzX(rt)));
        self.emit(0);
    }

    pub(in crate::link) fn append_to(mut self, code: &mut Vec<u8>) -> usize {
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

pub(super) fn emit_aarch64_print_str(code: &mut Vec<u8>, is_macos: bool) -> usize {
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

pub(super) fn emit_aarch64_print_i32(
    code: &mut Vec<u8>,
    newline: bool,
    is_macos: bool,
) -> usize {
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
pub(super) fn emit_aarch64_fs_write(code: &mut Vec<u8>, is_macos: bool) -> usize {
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
pub(super) fn emit_aarch64_fs_size(code: &mut Vec<u8>, is_macos: bool) -> usize {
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
pub(super) fn emit_aarch64_fs_read_byte(code: &mut Vec<u8>, is_macos: bool) -> usize {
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
pub(super) fn emit_aarch64_os_alloc_page(code: &mut Vec<u8>, is_macos: bool) -> usize {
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

/// AArch64 `__rux_rt_vec_grow(x0 = desc_ptr, x1 = elem_bytes)`: doubles anonymous OS page capacity via `mmap` / `munmap`.
pub(super) fn emit_aarch64_vec_grow(code: &mut Vec<u8>, is_macos: bool) -> usize {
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

/// AArch64 `__rux_rt_vec_free(x0 = desc_ptr, x1 = elem_bytes)`: releases anonymous page via `munmap` and clears descriptor.
pub(super) fn emit_aarch64_vec_free(code: &mut Vec<u8>, is_macos: bool) -> usize {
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
// On-demand 64-bit Integer Decimal Print Stubs (`i64` / `u64`)
// ============================================================================

pub(super) struct A64Int64PrintStubs {
    pub(super) print_i64: Option<usize>,
    pub(super) print_i64_ln: Option<usize>,
    pub(super) print_u64: Option<usize>,
    pub(super) print_u64_ln: Option<usize>,
}

fn emit_aarch64_print_int64_one(
    code: &mut Vec<u8>,
    signed: bool,
    newline: bool,
    is_macos: bool,
) -> usize {
    let mut s = A64Stub::new();
    s.emit(a64_sub_imm_x(31, 31, 32));
    s.emit(a64_mov_x(9, 0));
    s.emit(a64_add_imm_x(12, 31, 32));
    s.emit(a64_mov_x(11, 12));
    if newline {
        s.emit(a64_sub_imm_x(11, 11, 1));
        s.emit(a64_movz_x(14, b'\n' as u16));
        s.emit(a64_strb_uoff(14, 11, 0));
    }
    if signed {
        s.emit(a64_movz_x(15, 0));
        s.emit(a64_cmp_imm_x(9, 0));
        s.b_cond(A64_COND_GE, 0);
        s.emit(a64_sub_reg_x(9, 31, 9));
        s.emit(a64_movz_x(15, 1));
        s.bind(0);
    }

    s.emit(a64_movz_x(10, 10));
    s.bind(1);
    s.emit(a64_udiv_x(13, 9, 10));
    s.emit(a64_msub_x(14, 13, 10, 9));
    s.emit(a64_add_imm_x(14, 14, b'0' as u32));
    s.emit(a64_sub_imm_x(11, 11, 1));
    s.emit(a64_strb_uoff(14, 11, 0));
    s.emit(a64_mov_x(9, 13));
    s.cbnz_x(9, 1);

    if signed {
        s.cbz_x(15, 2);
        s.emit(a64_sub_imm_x(11, 11, 1));
        s.emit(a64_movz_x(14, b'-' as u16));
        s.emit(a64_strb_uoff(14, 11, 0));
        s.bind(2);
    }

    s.emit(a64_movz_x(0, 1));
    s.emit(a64_mov_x(1, 11));
    s.emit(a64_sub_reg_x(2, 12, 11));
    emit_a64_syscall(&mut s, is_macos, 64, 4);
    s.emit(a64_add_imm_x(31, 31, 32));
    s.emit(a64_ret());
    s.append_to(code)
}

pub(super) fn emit_aarch64_int64_prints(
    code: &mut Vec<u8>,
    is_macos: bool,
    need_i64: bool,
    need_i64_ln: bool,
    need_u64: bool,
    need_u64_ln: bool,
) -> A64Int64PrintStubs {
    A64Int64PrintStubs {
        print_i64: need_i64.then(|| emit_aarch64_print_int64_one(code, true, false, is_macos)),
        print_i64_ln: need_i64_ln.then(|| emit_aarch64_print_int64_one(code, true, true, is_macos)),
        print_u64: need_u64.then(|| emit_aarch64_print_int64_one(code, false, false, is_macos)),
        print_u64_ln: need_u64_ln.then(|| emit_aarch64_print_int64_one(code, false, true, is_macos)),
    }
}

// ============================================================================
// Host JIT Trampoline (AAPCS64)
// ============================================================================

pub(super) fn emit_aarch64_jit_bridge(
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

/// Host JIT bridge for AAPCS64 `(s0|d0 = val, w0 = newline)`.
pub(super) fn emit_aarch64_jit_print_float_bridge(
    code: &mut Vec<u8>,
    newline: bool,
    fn_addr: u64,
) -> usize {
    let mut s = A64Stub::new();
    s.emit(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    s.emit(0x5280_0000 | (u32::from(newline) << 5)); // movz w0, #0|#1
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
pub(super) fn emit_a64_syscall(s: &mut A64Stub, is_macos: bool, linux_nr: u16, macos_nr: u16) {
    if is_macos {
        s.emit(a64_movz_x(16, macos_nr));
        s.emit(0xD400_1001); // svc #0x80
    } else {
        s.emit(a64_movz_x(8, linux_nr));
        s.emit(0xD400_0001); // svc #0
    }
}

#[inline]
pub(in crate::link) const fn a64_ret() -> u32 {
    0xD65F_03C0
}

#[inline]
pub(in crate::link) const fn a64_movz_x(rd: u32, imm16: u16) -> u32 {
    0xD280_0000 | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_movk_x(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xF280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_mov_x(rd: u32, rm: u32) -> u32 {
    0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_add_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_sub_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xD100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_sub_reg_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_cmp_imm_x(rn: u32, imm12: u32) -> u32 {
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
pub(in crate::link) const fn a64_strb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x3900_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub(in crate::link) const fn a64_ldrb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x3940_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub(in crate::link) const fn a64_str_x_sp(rt: u32, slot8: u32) -> u32 {
    0xF900_03E0 | ((slot8 & 0xFFF) << 10) | (rt & 31)
}

#[inline]
pub(in crate::link) const fn a64_ldr_x_sp(rt: u32, slot8: u32) -> u32 {
    0xF940_03E0 | ((slot8 & 0xFFF) << 10) | (rt & 31)
}

#[inline]
pub(in crate::link) const fn a64_str_w_uoff(rt: u32, rn: u32, slot4: u32) -> u32 {
    0xB900_0000 | ((slot4 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub(in crate::link) const fn a64_ldr_w_uoff(rt: u32, rn: u32, slot4: u32) -> u32 {
    0xB940_0000 | ((slot4 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
pub(in crate::link) const fn a64_add_reg_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
pub(in crate::link) const fn a64_cmp_reg_x(rn: u32, rm: u32) -> u32 {
    0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
}

#[inline]
pub(super) const fn a64_orr_x_lsl32(rd: u32, rn: u32, rm: u32) -> u32 {
    0xAA00_8000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}

#[inline]
pub(super) const fn a64_lsr_x_32(rd: u32, rn: u32) -> u32 {
    0xD360_FC00 | ((rn & 31) << 5) | (rd & 31)
}
