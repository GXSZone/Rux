//! AArch64 zero-CRT M2-B runtime stubs (`FsReadAll`, `CliArgs`, `AssertFail`) for Linux and macOS.

use super::aarch64::{
    a64_add_imm_x, a64_add_reg_x, a64_cmp_imm_x, a64_cmp_reg_x, a64_ldr_w_uoff, a64_ldr_x_sp,
    a64_ldrb_uoff, a64_lsr_x_32, a64_mov_x, a64_movk_x, a64_movz_x, a64_orr_x_lsl32, a64_ret,
    a64_str_w_uoff, a64_str_x_sp, a64_strb_uoff, a64_sub_imm_x, a64_sub_reg_x, emit_a64_syscall,
    A64Stub,
};
use super::align_buf;

const LBL_0: u8 = 0;
const LBL_1: u8 = 1;
const LBL_2: u8 = 2;
const LBL_3: u8 = 3;
const LBL_4: u8 = 4;
const LBL_5: u8 = 5;
const LBL_6: u8 = 6;
const LBL_7: u8 = 7;

#[inline]
const fn a64_ldr_x_uoff(rt: u32, rn: u32, slot8: u32) -> u32 {
    0xF940_0000 | ((slot8 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_str_x_uoff(rt: u32, rn: u32, slot8: u32) -> u32 {
    0xF900_0000 | ((slot8 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}

#[inline]
const fn a64_str_w_sp(rt: u32, slot4: u32) -> u32 {
    0xB900_03E0 | ((slot4 & 0xFFF) << 10) | (rt & 31)
}

#[inline]
const fn a64_ldr_w_sp(rt: u32, slot4: u32) -> u32 {
    0xB940_03E0 | ((slot4 & 0xFFF) << 10) | (rt & 31)
}

#[inline]
const fn a64_mov_w(rd: u32, rm: u32) -> u32 {
    0x2A00_03E0 | ((rm & 31) << 16) | (rd & 31)
}

#[inline]
const fn a64_adr_x(rd: u32, byte_offset: i32) -> u32 {
    let imm = byte_offset as u32;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x7_FFFF;
    0x1000_0000 | (immlo << 29) | (immhi << 5) | (rd & 31)
}

fn emit_mov_x_u64(s: &mut A64Stub, rd: u32, val: u64) {
    s.emit(a64_movz_x(rd, (val & 0xFFFF) as u16));
    s.emit(a64_movk_x(rd, ((val >> 16) & 0xFFFF) as u16, 1));
    s.emit(a64_movk_x(rd, ((val >> 32) & 0xFFFF) as u16, 2));
    s.emit(a64_movk_x(rd, ((val >> 48) & 0xFFFF) as u16, 3));
}

fn emit_mmap_anon(s: &mut A64Stub, is_macos: bool, size_reg: u32) {
    if size_reg != 1 {
        s.emit(a64_mov_x(1, size_reg));
    }
    s.emit(a64_movz_x(0, 0)); // addr = NULL
    s.emit(a64_movz_x(2, 3)); // PROT_READ | PROT_WRITE
    s.emit(a64_movz_x(3, if is_macos { 0x1002 } else { 0x22 })); // MAP_PRIVATE | MAP_ANON
    s.emit(0x9280_0004); // movn x4, #0 (-1)
    s.emit(a64_movz_x(5, 0)); // offset = 0
    emit_a64_syscall(s, is_macos, 222, 197);
}

fn emit_munmap(s: &mut A64Stub, is_macos: bool, addr_reg: u32, size_imm: u16) {
    if addr_reg != 0 {
        s.emit(a64_mov_x(0, addr_reg));
    }
    s.emit(a64_movz_x(1, size_imm));
    emit_a64_syscall(s, is_macos, 215, 73);
}

fn emit_align_page_x(s: &mut A64Stub, rd: u32, src: u32) {
    // rd = ((src + 4095) >> 12) << 12
    s.emit(a64_add_imm_x(rd, src, 4095));
    s.emit(0xD34C_FC00 | ((rd & 31) << 5) | (rd & 31)); // lsr rd, rd, #12
    s.emit(0xD374_CC00 | ((rd & 31) << 5) | (rd & 31)); // lsl rd, rd, #12
}

fn emit_check_mmap_err(s: &mut A64Stub, is_macos: bool, fail_lbl: u8) {
    if is_macos {
        s.b_cond(0x2, fail_lbl); // b.cs
    } else {
        // cmn x0, #4095 -> 0xB13F_FC1F; b.hi fail_lbl
        s.emit(0xB13F_FC1F);
        s.b_cond(0x8, fail_lbl);
    }
}

/// Emits the HostJit trampoline for `RuntimeCliArgs(idx: i32, dst_str: *mut u32)`.
pub(super) fn emit_aarch64_jit_cli_args_bridge(
    code: &mut Vec<u8>,
    argc_fn: u64,
    arg_at_fn: u64,
) -> usize {
    align_buf(code, 4);
    let mut s = A64Stub::new();
    // If w0 < 0 (bit 31 set), branch +20 bytes (5 instructions) to .argc.
    s.emit(0x37F8_00A0); // tbnz w0, #31, #20
    emit_mov_x_u64(&mut s, 16, arg_at_fn);
    s.emit(0xD61F_0200); // br x16
    emit_mov_x_u64(&mut s, 16, argc_fn);
    s.emit(0xD61F_0200); // br x16
    s.append_to(code)
}

/// Emits Linux/macOS AArch64 `AssertFail(_line: i32)` -> `SYS_exit(101)`.
pub(super) fn emit_aarch64_assert_fail(code: &mut Vec<u8>, is_macos: bool) -> usize {
    let mut s = A64Stub::new();
    s.emit(a64_movz_x(0, 101));
    emit_a64_syscall(&mut s, is_macos, 93, 1);
    s.emit(a64_ret());
    s.append_to(code)
}

/// Emits Linux/macOS AArch64 `FsReadAll(path_desc: *const u32, dst_vec: *mut u32, _is_string: i32) -> i32`.
pub(super) fn emit_aarch64_fs_read_all(code: &mut Vec<u8>, is_macos: bool) -> usize {
    let mut s = A64Stub::new();
    // Frame: 64 bytes saved regs (x19..x26) + 1040 bytes stack path buffer = 1104 bytes.
    s.emit(a64_sub_imm_x(31, 31, 1104));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_str_x_sp(reg, slot as u32));
    }

    // x19 = dst_vec; zero-initialize dst_vec[0..16].
    s.emit(a64_mov_x(19, 1));
    s.emit(a64_str_w_uoff(31, 19, 0));
    s.emit(a64_str_w_uoff(31, 19, 1));
    s.emit(a64_str_w_uoff(31, 19, 2));
    s.emit(a64_str_w_uoff(31, 19, 3));

    // x20 = path_ptr, w21 = path_len.
    s.emit(a64_ldr_x_uoff(20, 0, 0));
    s.emit(a64_ldr_w_uoff(21, 0, 2));
    s.cbz_x(20, LBL_0); // .err
    s.emit(a64_cmp_imm_x(21, 1024));
    s.b_cond(0x2, LBL_0); // b.cs .err

    // Copy path_len bytes to x22 = sp + 64 and NUL-terminate.
    s.emit(a64_add_imm_x(22, 31, 64));
    s.emit(a64_movz_x(9, 0));
    s.bind(LBL_1);
    s.emit(a64_cmp_reg_x(9, 21));
    s.b_cond(0x2, LBL_2);
    s.emit(a64_add_reg_x(10, 20, 9));
    s.emit(a64_ldrb_uoff(11, 10, 0));
    s.emit(a64_add_reg_x(10, 22, 9));
    s.emit(a64_strb_uoff(11, 10, 0));
    s.emit(a64_add_imm_x(9, 9, 1));
    s.b(LBL_1);
    s.bind(LBL_2);
    s.emit(a64_add_reg_x(10, 22, 9));
    s.emit(a64_strb_uoff(31, 10, 0));

    // Open file.
    if is_macos {
        s.emit(a64_mov_x(0, 22));
        s.emit(a64_movz_x(1, 0));
        s.emit(a64_movz_x(2, 0));
        emit_a64_syscall(&mut s, true, 0, 5);
        s.b_cond(0x2, LBL_0);
    } else {
        s.emit(0x9280_0C60); // movn x0, #99 (-100)
        s.emit(a64_mov_x(1, 22));
        s.emit(a64_movz_x(2, 0));
        s.emit(a64_movz_x(3, 0));
        emit_a64_syscall(&mut s, false, 56, 0);
        s.emit(a64_cmp_imm_x(0, 0));
        s.b_cond(0xB, LBL_0); // b.lt .err
    }
    s.emit(a64_mov_x(23, 0)); // x23 = fd

    // lseek(fd, 0, SEEK_END=2) -> x24 = file_size
    s.emit(a64_mov_x(0, 23));
    s.emit(a64_movz_x(1, 0));
    s.emit(a64_movz_x(2, 2));
    emit_a64_syscall(&mut s, is_macos, 62, 199);
    if is_macos {
        s.b_cond(0x2, LBL_4); // .close_err
    } else {
        s.emit(a64_cmp_imm_x(0, 0));
        s.b_cond(0xB, LBL_4);
    }
    s.emit(a64_mov_x(24, 0)); // x24 = file_size
    s.cbz_x(24, LBL_5); // .close_ok

    // lseek(fd, 0, SEEK_SET=0)
    s.emit(a64_mov_x(0, 23));
    s.emit(a64_movz_x(1, 0));
    s.emit(a64_movz_x(2, 0));
    emit_a64_syscall(&mut s, is_macos, 62, 199);

    // x25 = aligned_size
    emit_align_page_x(&mut s, 25, 24);
    emit_mmap_anon(&mut s, is_macos, 25);
    emit_check_mmap_err(&mut s, is_macos, LBL_4);
    s.emit(a64_mov_x(26, 0)); // x26 = buf

    // Loop read(x23, x26 + x21, x24 - x21), x21 = total_read = 0.
    s.emit(a64_movz_x(21, 0));
    s.bind(LBL_3);
    s.emit(a64_cmp_reg_x(21, 24));
    s.b_cond(0x2, LBL_7); // b.cs .read_done
    s.emit(a64_mov_x(0, 23));
    s.emit(a64_add_reg_x(1, 26, 21));
    s.emit(a64_sub_reg_x(2, 24, 21));
    emit_a64_syscall(&mut s, is_macos, 63, 3);
    if is_macos {
        s.b_cond(0x2, LBL_7);
    }
    s.emit(a64_cmp_imm_x(0, 0));
    s.b_cond(0xD, LBL_7); // b.le .read_done
    s.emit(a64_add_reg_x(21, 21, 0));
    s.b(LBL_3);

    s.bind(LBL_7); // .read_done: write dst_vec = [x26, w21, w25]
    s.emit(a64_str_w_uoff(26, 19, 0));
    s.emit(a64_lsr_x_32(9, 26));
    s.emit(a64_str_w_uoff(9, 19, 1));
    s.emit(a64_str_w_uoff(21, 19, 2));
    s.emit(a64_str_w_uoff(25, 19, 3));

    s.bind(LBL_5); // .close_ok
    s.emit(a64_mov_x(0, 23));
    emit_a64_syscall(&mut s, is_macos, 57, 6);
    s.emit(a64_movz_x(0, 0));
    s.b(LBL_6);

    s.bind(LBL_4); // .close_err
    s.emit(a64_mov_x(0, 23));
    emit_a64_syscall(&mut s, is_macos, 57, 6);

    s.bind(LBL_0); // .err
    s.emit(0x1280_0000); // movn w0, #0 (-1)

    s.bind(LBL_6); // .ret
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_ldr_x_sp(reg, slot as u32));
    }
    s.emit(a64_add_imm_x(31, 31, 1104));
    s.emit(a64_ret());
    s.append_to(code)
}

/// Emits Linux/macOS AArch64 `RuntimeCliArgs(idx: i32, dst_str: *mut u32) -> i32`.
pub(super) fn emit_aarch64_cli_args(code: &mut Vec<u8>, is_macos: bool) -> usize {
    if is_macos {
        emit_macos_a64_cli_args(code)
    } else {
        emit_linux_a64_cli_args(code)
    }
}

fn emit_linux_a64_cli_args(code: &mut Vec<u8>) -> usize {
    let mut s = A64Stub::new();
    s.emit(a64_sub_imm_x(31, 31, 64));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_str_x_sp(reg, slot as u32));
    }

    s.emit(a64_mov_w(19, 0)); // w19 = idx (sign-check via tbnz)
    s.emit(a64_mov_x(20, 1)); // x20 = dst_str
    s.emit(0x37F8_00C0); // tbnz w0, #31, #24 (skip 5 insts)
    s.emit(a64_str_w_uoff(31, 20, 0));
    s.emit(a64_str_w_uoff(31, 20, 1));
    s.emit(a64_str_w_uoff(31, 20, 2));
    s.emit(a64_str_w_uoff(31, 20, 3));
    s.emit(0xD503_201F); // nop (keeps exact +24 offset)

    // openat(-100, "/proc/self/cmdline", 0, 0)
    s.emit(0x9280_0C60); // movn x0, #99 (-100)
    let adr_pos = s.buf_len();
    s.emit(0); // placeholder for adr x1, path
    s.emit(a64_movz_x(2, 0));
    s.emit(a64_movz_x(3, 0));
    emit_a64_syscall(&mut s, false, 56, 0);
    s.emit(a64_cmp_imm_x(0, 0));
    s.b_cond(0xB, LBL_0); // b.lt .fail_zero
    s.emit(a64_mov_x(21, 0)); // x21 = fd

    s.emit(a64_movz_x(9, 16384));
    emit_mmap_anon(&mut s, false, 9);
    emit_check_mmap_err(&mut s, false, LBL_1); // .close_fail
    s.emit(a64_mov_x(22, 0)); // x22 = tmp_buf

    // read(fd, tmp_buf, 16384) -> x23 = total_bytes
    s.emit(a64_mov_x(0, 21));
    s.emit(a64_mov_x(1, 22));
    s.emit(a64_movz_x(2, 16384));
    emit_a64_syscall(&mut s, false, 63, 3);
    s.emit(a64_mov_x(23, 0));

    // close(fd)
    s.emit(a64_mov_x(0, 21));
    emit_a64_syscall(&mut s, false, 57, 6);

    s.emit(a64_cmp_imm_x(23, 0));
    s.b_cond(0xD, LBL_2); // b.le .munmap_zero

    // Scan tmp_buf[0..x23]: x9 = offset, w24 = arg_count, x25 = cur_start.
    s.emit(a64_movz_x(9, 0));
    s.emit(a64_movz_x(24, 0));
    s.emit(a64_mov_x(25, 22));
    s.bind(LBL_3); // .scan_loop
    s.emit(a64_cmp_reg_x(9, 23));
    s.b_cond(0x2, LBL_4); // b.cs .scan_done
    s.emit(a64_add_reg_x(10, 22, 9));
    s.emit(a64_ldrb_uoff(11, 10, 0));
    s.cbnz_x(11, LBL_5); // cbnz x11, .next_byte
    // Found NUL at x10; check w24 == w19.
    s.emit(0x6B13_031F); // cmp w24, w19
    s.b_cond(0x1, LBL_6); // b.ne .advance_arg
    // Matched: x26 = len = x10 - x25.
    s.emit(a64_sub_reg_x(26, 10, 25));
    s.cbz_x(26, LBL_2); // .munmap_zero
    emit_align_page_x(&mut s, 21, 26); // reuse x21 = aligned
    emit_mmap_anon(&mut s, false, 21);
    emit_check_mmap_err(&mut s, false, LBL_2);
    // Copy x26 bytes from x25 to x0.
    s.emit(a64_movz_x(9, 0));
    let loop_pos = s.buf_len();
    s.emit(a64_cmp_reg_x(9, 26));
    s.emit(0x5400_00E2); // b.cs +28 bytes (skip 6 insts)
    s.emit(a64_add_reg_x(10, 25, 9));
    s.emit(a64_ldrb_uoff(11, 10, 0));
    s.emit(a64_add_reg_x(10, 0, 9));
    s.emit(a64_strb_uoff(11, 10, 0));
    s.emit(a64_add_imm_x(9, 9, 1));
    let back_words = ((loop_pos as isize - s.buf_len() as isize) / 4) as i32;
    s.emit(0x1400_0000 | ((back_words as u32) & 0x03FF_FFFF));
    // Write dst_str = [x0, w26, w21].
    s.emit(a64_str_w_uoff(0, 20, 0));
    s.emit(a64_lsr_x_32(9, 0));
    s.emit(a64_str_w_uoff(9, 20, 1));
    s.emit(a64_str_w_uoff(26, 20, 2));
    s.emit(a64_str_w_uoff(21, 20, 3));
    s.emit(a64_movz_x(24, 0));
    s.b(LBL_4); // .scan_done

    s.bind(LBL_6); // .advance_arg
    s.emit(a64_add_imm_x(24, 24, 1));
    s.emit(a64_add_imm_x(25, 10, 1));

    s.bind(LBL_5); // .next_byte
    s.emit(a64_add_imm_x(9, 9, 1));
    s.b(LBL_3);

    s.bind(LBL_2); // .munmap_zero
    s.emit(a64_movz_x(24, 0));

    s.bind(LBL_4); // .scan_done: munmap(x22, 16384), return w24 if w19 < 0 else 0
    emit_munmap(&mut s, false, 22, 16384);
    s.emit(a64_movz_x(0, 0));
    s.emit(0x36F8_0040 | 19); // tbz w19, #31, +8 (skip next inst)
    s.emit(a64_mov_w(0, 24));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_ldr_x_sp(reg, slot as u32));
    }
    s.emit(a64_add_imm_x(31, 31, 64));
    s.emit(a64_ret());

    s.bind(LBL_1); // .close_fail
    s.emit(a64_mov_x(0, 21));
    emit_a64_syscall(&mut s, false, 57, 6);

    s.bind(LBL_0); // .fail_zero
    s.emit(a64_movz_x(0, 0));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_ldr_x_sp(reg, slot as u32));
    }
    s.emit(a64_add_imm_x(31, 31, 64));
    s.emit(a64_ret());

    let path_off = s.buf_len();
    s.patch_inst(adr_pos, a64_adr_x(1, (path_off - adr_pos) as i32));
    s.emit_bytes(b"/proc/self/cmdline\0\0");
    s.append_to(code)
}

fn emit_macos_a64_cli_args(code: &mut Vec<u8>) -> usize {
    let mut s = A64Stub::new();
    // Frame: 64 bytes saved regs (x19..x26) + 32 bytes scratch (sp+64: mib[3], sp+80: oldlen) = 96 bytes.
    s.emit(a64_sub_imm_x(31, 31, 96));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_str_x_sp(reg, slot as u32));
    }

    s.emit(a64_mov_w(19, 0)); // w19 = idx
    s.emit(a64_mov_x(20, 1)); // x20 = dst_str
    s.emit(0x37F8_00A0); // tbnz w0, #31, #20 (skip 4 stores)
    s.emit(a64_str_w_uoff(31, 20, 0));
    s.emit(a64_str_w_uoff(31, 20, 1));
    s.emit(a64_str_w_uoff(31, 20, 2));
    s.emit(a64_str_w_uoff(31, 20, 3));

    // getpid() -> w21 = pid
    emit_a64_syscall(&mut s, true, 0, 20);
    s.emit(a64_mov_w(21, 0));

    // mmap(0, 16384, ...) -> x22 = tmp_buf
    s.emit(a64_movz_x(9, 16384));
    emit_mmap_anon(&mut s, true, 9);
    emit_check_mmap_err(&mut s, true, LBL_0);
    s.emit(a64_mov_x(22, 0));

    // Populate mib[3] = [1, 49, pid] at [sp+64..76], oldlen = 16384 at [sp+80].
    s.emit(a64_movz_x(9, 1));
    s.emit(a64_str_w_sp(9, 16)); // sp + 64
    s.emit(a64_movz_x(9, 49));
    s.emit(a64_str_w_sp(9, 17)); // sp + 68
    s.emit(a64_str_w_sp(21, 18)); // sp + 72
    s.emit(a64_movz_x(9, 16384));
    s.emit(a64_str_x_sp(9, 10)); // sp + 80

    // __sysctl(&mib, 3, tmp_buf, &oldlen, 0, 0)
    s.emit(a64_add_imm_x(0, 31, 64));
    s.emit(a64_movz_x(1, 3));
    s.emit(a64_mov_x(2, 22));
    s.emit(a64_add_imm_x(3, 31, 80));
    s.emit(a64_movz_x(4, 0));
    s.emit(a64_movz_x(5, 0));
    emit_a64_syscall(&mut s, true, 0, 202);
    s.b_cond(0x2, LBL_1); // b.cs .munmap_zero

    // w23 = argc = *(u32*)tmp_buf
    s.emit(a64_ldr_w_uoff(23, 22, 0));
    // If w19 < 0, return w23.
    s.emit(0x37F8_0040 | 19); // tbnz w19, #31, +8
    s.b(LBL_2); // .find_arg
    s.emit(a64_mov_w(24, 23));
    s.b(LBL_3); // .munmap_ret_w24

    s.bind(LBL_2); // .find_arg: if w19 >= w23 -> .munmap_zero
    s.emit(0x6B17_027F); // cmp w19, w23
    s.b_cond(0x2, LBL_1); // b.cs .munmap_zero

    // x24 = cursor = tmp_buf + 4; skip exec_path until NUL.
    s.emit(a64_add_imm_x(24, 22, 4));
    let skip_exec = s.buf_len();
    s.emit(a64_ldrb_uoff(9, 24, 0));
    s.emit(a64_add_imm_x(24, 24, 1));
    s.emit(0x3500_0009 | (((((skip_exec as isize - s.buf_len() as isize) / 4) as u32) & 0x7FFFF) << 5)); // cbnz w9, skip_exec

    // Skip trailing NUL padding bytes.
    let skip_pad = s.buf_len();
    s.emit(a64_ldrb_uoff(9, 24, 0));
    s.emit(0x3500_0069); // cbnz w9, +12 (skip 2 insts)
    s.emit(a64_add_imm_x(24, 24, 1));
    let back_pad = ((skip_pad as isize - s.buf_len() as isize) / 4) as i32;
    s.emit(0x1400_0000 | ((back_pad as u32) & 0x03FF_FFFF));

    // Skip w19 strings: w25 = 0..w19.
    s.emit(a64_movz_x(25, 0));
    s.bind(LBL_4);
    s.emit(0x6B13_033F); // cmp w25, w19
    s.b_cond(0x2, LBL_5); // b.cs .at_target
    let skip_str = s.buf_len();
    s.emit(a64_ldrb_uoff(9, 24, 0));
    s.emit(a64_add_imm_x(24, 24, 1));
    s.emit(0x3500_0009 | (((((skip_str as isize - s.buf_len() as isize) / 4) as u32) & 0x7FFFF) << 5));
    s.emit(a64_add_imm_x(25, 25, 1));
    s.b(LBL_4);

    s.bind(LBL_5); // .at_target: measure len in x26.
    s.emit(a64_movz_x(26, 0));
    let len_loop = s.buf_len();
    s.emit(a64_add_reg_x(10, 24, 26));
    s.emit(a64_ldrb_uoff(9, 10, 0));
    s.emit(0x3400_0069); // cbz w9, +12
    s.emit(a64_add_imm_x(26, 26, 1));
    let back_len = ((len_loop as isize - s.buf_len() as isize) / 4) as i32;
    s.emit(0x1400_0000 | ((back_len as u32) & 0x03FF_FFFF));

    s.cbz_x(26, LBL_1); // .munmap_zero
    emit_align_page_x(&mut s, 21, 26); // x21 = aligned
    emit_mmap_anon(&mut s, true, 21);
    emit_check_mmap_err(&mut s, true, LBL_1);

    // Copy x26 bytes from x24 to x0.
    s.emit(a64_movz_x(9, 0));
    let cp_loop = s.buf_len();
    s.emit(a64_cmp_reg_x(9, 26));
    s.emit(0x5400_00E2); // b.cs +28
    s.emit(a64_add_reg_x(10, 24, 9));
    s.emit(a64_ldrb_uoff(11, 10, 0));
    s.emit(a64_add_reg_x(10, 0, 9));
    s.emit(a64_strb_uoff(11, 10, 0));
    s.emit(a64_add_imm_x(9, 9, 1));
    let back_cp = ((cp_loop as isize - s.buf_len() as isize) / 4) as i32;
    s.emit(0x1400_0000 | ((back_cp as u32) & 0x03FF_FFFF));

    s.emit(a64_str_w_uoff(0, 20, 0));
    s.emit(a64_lsr_x_32(9, 0));
    s.emit(a64_str_w_uoff(9, 20, 1));
    s.emit(a64_str_w_uoff(26, 20, 2));
    s.emit(a64_str_w_uoff(21, 20, 3));

    s.bind(LBL_1); // .munmap_zero
    s.emit(a64_movz_x(24, 0));

    s.bind(LBL_3); // .munmap_ret_w24
    emit_munmap(&mut s, true, 22, 16384);
    s.emit(a64_mov_w(0, 24));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_ldr_x_sp(reg, slot as u32));
    }
    s.emit(a64_add_imm_x(31, 31, 96));
    s.emit(a64_ret());

    s.bind(LBL_0); // .fail_zero
    s.emit(a64_movz_x(0, 0));
    for (slot, reg) in (19..=26u32).enumerate() {
        s.emit(a64_ldr_x_sp(reg, slot as u32));
    }
    s.emit(a64_add_imm_x(31, 31, 96));
    s.emit(a64_ret());

    let _ = (a64_ldr_w_sp, a64_str_x_uoff, a64_orr_x_lsl32);
    s.append_to(code)
}
