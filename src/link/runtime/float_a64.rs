//! AArch64 zero-CRT native floating-point (`f32`/`f64`) formatting & console output stubs.
//!
//! Synthesized strictly on demand only when an image references `RelocTarget::RuntimePrintFloat`.
//! Uses stack-local formatting buffers only (W^X compliant, zero libc dependencies).

use super::align_buf;

const F64_1E15: u64 = 1e15_f64.to_bits();
const F64_1E16: u64 = 1e16_f64.to_bits();
const F64_1E_6: u64 = 1e-6_f64.to_bits();
const F64_1E_16: u64 = 1e-16_f64.to_bits();
const F64_10: u64 = 10.0_f64.to_bits();
const F64_1: u64 = 1.0_f64.to_bits();
const F64_0_5: u64 = 0.5_f64.to_bits();
const F64_1E9: u64 = 1_000_000_000.0_f64.to_bits();
const F64_1E6: u64 = 1_000_000.0_f64.to_bits();

/// Result offsets for the synthesized AArch64 float print entry points.
pub(super) struct A64FloatPrintStubs {
    pub(super) print_f32: Option<usize>,
    pub(super) print_f32_ln: Option<usize>,
    pub(super) print_f64: Option<usize>,
    pub(super) print_f64_ln: Option<usize>,
}

/// Emits only the requested `print_f32`/`print_f64` entry stubs sharing one compact `f64` core.
pub(super) fn emit_aarch64_float_prints(
    code: &mut Vec<u8>,
    is_macos: bool,
    need_f32: bool,
    need_f32_ln: bool,
    need_f64: bool,
    need_f64_ln: bool,
) -> A64FloatPrintStubs {
    let core_off = emit_a64_print_f64_core(code, is_macos);

    let emit_wrapper = |code: &mut Vec<u8>, cvt_f32: bool, flags: u16| -> usize {
        align_buf(code, 4);
        let start = code.len();
        if cvt_f32 {
            code.extend_from_slice(&0x1E22_C000u32.to_le_bytes()); // fcvt d0, s0
        }
        code.extend_from_slice(&(0x5280_0009u32 | ((flags as u32) << 5)).to_le_bytes()); // movz w9, #flags
        let words = (((core_off as isize) - (code.len() as isize)) / 4) as i32;
        code.extend_from_slice(&(0x1400_0000u32 | ((words as u32) & 0x03FF_FFFF)).to_le_bytes()); // b core
        start
    };

    A64FloatPrintStubs {
        print_f32: need_f32.then(|| emit_wrapper(code, true, 0)),
        print_f32_ln: need_f32_ln.then(|| emit_wrapper(code, true, 1)),
        print_f64: need_f64.then(|| emit_wrapper(code, false, 2)),
        print_f64_ln: need_f64_ln.then(|| emit_wrapper(code, false, 3)),
    }
}

#[derive(Clone, Copy)]
enum Fix {
    B,
    BCond(u8),
    CbzX(u32),
    CbnzX(u32),
    Tbz(u32, u32),
}

struct A64FloatAsm {
    buf: Vec<u8>,
    labels: [Option<usize>; 32],
    fixups: Vec<(usize, u8, Fix)>,
}

impl A64FloatAsm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
            labels: [None; 32],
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
        self.fixups.push((self.buf.len(), label, Fix::B));
        self.emit(0);
    }

    #[inline]
    fn b_cond(&mut self, cond: u8, label: u8) {
        self.fixups.push((self.buf.len(), label, Fix::BCond(cond)));
        self.emit(0);
    }

    #[inline]
    fn cbz_x(&mut self, rt: u32, label: u8) {
        self.fixups.push((self.buf.len(), label, Fix::CbzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn cbnz_x(&mut self, rt: u32, label: u8) {
        self.fixups.push((self.buf.len(), label, Fix::CbnzX(rt)));
        self.emit(0);
    }

    #[inline]
    fn tbz(&mut self, rt: u32, bit: u32, label: u8) {
        self.fixups.push((self.buf.len(), label, Fix::Tbz(rt, bit)));
        self.emit(0);
    }

    fn load_u64(&mut self, rd: u32, val: u64) {
        let mut first = true;
        for hw in 0..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u16;
            if chunk != 0 || (first && hw == 3) {
                if first {
                    self.emit(0xD280_0000 | (hw << 21) | ((chunk as u32) << 5) | (rd & 31));
                    first = false;
                } else {
                    self.emit(0xF280_0000 | (hw << 21) | ((chunk as u32) << 5) | (rd & 31));
                }
            }
        }
    }

    fn load_d_imm(&mut self, dt: u32, tmp_x: u32, bits: u64) {
        self.load_u64(tmp_x, bits);
        self.emit(0x9E67_0000 | ((tmp_x & 31) << 5) | (dt & 31)); // fmov d_t, x_tmp
    }

    fn append_to(mut self, code: &mut Vec<u8>) -> usize {
        align_buf(code, 4);
        for (pos, label, kind) in self.fixups {
            let target = self.labels[label as usize].expect("unbound a64 float label");
            let words = (((target as isize) - (pos as isize)) / 4) as i32;
            let inst = match kind {
                Fix::B => 0x1400_0000 | ((words as u32) & 0x03FF_FFFF),
                Fix::BCond(c) => {
                    0x5400_0000 | (((words as u32) & 0x7FFFF) << 5) | ((c as u32) & 0xF)
                }
                Fix::CbzX(rt) => 0xB400_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31),
                Fix::CbnzX(rt) => 0xB500_0000 | (((words as u32) & 0x7FFFF) << 5) | (rt & 31),
                Fix::Tbz(rt, bit) => {
                    let b5 = (bit >> 5) & 1;
                    let b40 = bit & 0x1F;
                    0x3600_0000
                        | (b5 << 31)
                        | (b40 << 19)
                        | (((words as u32) & 0x3FFF) << 5)
                        | (rt & 31)
                }
            };
            self.buf[pos..pos + 4].copy_from_slice(&inst.to_le_bytes());
        }
        let base = code.len();
        code.extend_from_slice(&self.buf);
        base
    }
}

#[inline(always)]
const fn movz_x(rd: u32, imm16: u16) -> u32 {
    0xD280_0000 | ((imm16 as u32) << 5) | (rd & 31)
}
#[inline(always)]
const fn mov_x(rd: u32, rm: u32) -> u32 {
    0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31)
}
#[inline(always)]
const fn add_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}
#[inline(always)]
const fn sub_imm_x(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xD100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}
#[inline(always)]
const fn add_reg_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}
#[inline(always)]
const fn sub_reg_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCB00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}
#[inline(always)]
const fn cmp_reg_x(rn: u32, rm: u32) -> u32 {
    0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
}
#[inline(always)]
const fn cmp_imm_x(rn: u32, imm12: u32) -> u32 {
    0xF100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
}
#[inline(always)]
const fn strb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x3900_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}
#[inline(always)]
const fn ldrb_uoff(rt: u32, rn: u32, imm12: u32) -> u32 {
    0x3940_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
}
#[inline(always)]
const fn udiv_x(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)
}
#[inline(always)]
const fn msub_x(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x9B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)
}

fn emit_a64_print_f64_core(code: &mut Vec<u8>, is_macos: bool) -> usize {
    const L_NOT_NAN: u8 = 0;
    const L_NOT_NEG: u8 = 1;
    const L_NOT_INF: u8 = 2;
    const L_FINITE_POS: u8 = 3;
    const L_CHECK_SMALL: u8 = 4;
    const L_LOOP_DIV16: u8 = 5;
    const L_LOOP_DIV10: u8 = 6;
    const L_LOOP_MUL16: u8 = 7;
    const L_LOOP_MUL10: u8 = 8;
    const L_FORMAT_NUM: u8 = 9;
    const L_SCALE_F64: u8 = 10;
    const L_SCALE_DONE: u8 = 11;
    const L_NO_CARRY: u8 = 12;
    const L_INT_DIV_LOOP: u8 = 13;
    const L_INT_COPY_LOOP: u8 = 14;
    const L_AFTER_FRAC: u8 = 15;
    const L_FRAC_DIV_LOOP: u8 = 16;
    const L_FRAC_TRIM_LOOP: u8 = 17;
    const L_FRAC_COPY_LOOP: u8 = 18;
    const L_CHECK_EXP: u8 = 19;
    const L_EXP_POS: u8 = 20;
    const L_EXP_DIV_LOOP: u8 = 21;
    const L_EXP_COPY_LOOP: u8 = 22;
    const L_FLUSH: u8 = 23;
    const L_NO_NEWLINE: u8 = 24;

    const C_HI: u8 = 0x8;
    const C_NE: u8 = 0x1;
    const C_CS: u8 = 0x2;
    const C_CC: u8 = 0x3;
    const C_MI: u8 = 0x4;

    let mut s = A64FloatAsm::new();
    // Frame (96 bytes): [sp+0..64] output buf, [sp+64..88] temp digit buf.
    // w15 = flags, x14 = out_cursor (starts at sp), x12 = exp10, x13 = has_exp.
    s.emit(sub_imm_x(31, 31, 96));
    s.emit(mov_x(15, 9)); // w15 = flags
    s.emit(add_imm_x(14, 31, 0)); // x14 = sp (buf cursor)

    s.emit(0x9E66_0009); // fmov x9, d0
    s.load_u64(10, 0x7FFF_FFFF_FFFF_FFFF);
    s.emit(0x8A0A_012A); // and x10, x9, x10 (abs_bits)
    s.load_u64(11, 0x7FF0_0000_0000_0000); // inf_bits
    s.emit(cmp_reg_x(10, 11));
    s.b_cond(0x9 /* LS: <= */, L_NOT_NAN);

    // "NaN"
    s.emit(movz_x(0, b'N' as u16));
    s.emit(strb_uoff(0, 14, 0));
    s.emit(movz_x(0, b'a' as u16));
    s.emit(strb_uoff(0, 14, 1));
    s.emit(movz_x(0, b'N' as u16));
    s.emit(strb_uoff(0, 14, 2));
    s.emit(add_imm_x(14, 14, 3));
    s.b(L_FLUSH);

    s.bind(L_NOT_NAN);
    s.tbz(9, 63, L_NOT_NEG);
    s.emit(movz_x(0, b'-' as u16));
    s.emit(strb_uoff(0, 14, 0));
    s.emit(add_imm_x(14, 14, 1));
    s.bind(L_NOT_NEG);
    s.emit(0x9E67_0140); // fmov d0, x10 (abs)

    s.emit(cmp_reg_x(10, 11));
    s.b_cond(C_NE, L_NOT_INF);
    s.emit(movz_x(0, b'i' as u16));
    s.emit(strb_uoff(0, 14, 0));
    s.emit(movz_x(0, b'n' as u16));
    s.emit(strb_uoff(0, 14, 1));
    s.emit(movz_x(0, b'f' as u16));
    s.emit(strb_uoff(0, 14, 2));
    s.emit(add_imm_x(14, 14, 3));
    s.b(L_FLUSH);

    s.bind(L_NOT_INF);
    s.cbnz_x(10, L_FINITE_POS);
    s.emit(movz_x(0, b'0' as u16));
    s.emit(strb_uoff(0, 14, 0));
    s.emit(add_imm_x(14, 14, 1));
    s.b(L_FLUSH);

    s.bind(L_FINITE_POS);
    s.emit(movz_x(12, 0)); // exp10 = 0
    s.emit(movz_x(13, 0)); // has_exp = 0
    s.load_d_imm(1, 10, F64_1E15);
    s.emit(0x1E61_2000); // fcmp d0, d1
    s.b_cond(C_MI, L_CHECK_SMALL);
    s.emit(movz_x(13, 1));
    s.load_d_imm(1, 10, F64_1E16);
    s.bind(L_LOOP_DIV16);
    s.emit(0x1E61_2000);
    s.b_cond(C_MI, L_LOOP_DIV10);
    s.emit(0x1E61_1800); // fdiv d0, d0, d1
    s.emit(add_imm_x(12, 12, 16));
    s.b(L_LOOP_DIV16);

    s.bind(L_LOOP_DIV10);
    s.load_d_imm(1, 10, F64_10);
    const L_DIV10_HEAD: u8 = 26;
    s.bind(L_DIV10_HEAD);
    s.emit(0x1E61_2000);
    s.b_cond(C_MI, L_FORMAT_NUM);
    s.emit(0x1E61_1800); // fdiv d0, d0, d1
    s.emit(add_imm_x(12, 12, 1));
    s.b(L_DIV10_HEAD);

    s.bind(L_CHECK_SMALL);
    s.load_d_imm(1, 10, F64_1E_6);
    s.emit(0x1E61_2000);
    s.b_cond(C_CS, L_FORMAT_NUM);
    s.emit(movz_x(13, 1));
    s.load_d_imm(1, 10, F64_1E_16);
    s.load_d_imm(2, 10, F64_1E16);
    s.bind(L_LOOP_MUL16);
    s.emit(0x1E61_2000);
    s.b_cond(C_CS, L_LOOP_MUL10);
    s.emit(0x1E62_0800); // fmul d0, d0, d2 (1e16)
    s.emit(sub_imm_x(12, 12, 16));
    s.b(L_LOOP_MUL16);

    s.bind(L_LOOP_MUL10);
    s.load_d_imm(1, 10, F64_1);
    s.load_d_imm(2, 10, F64_10);
    const L_MUL10_HEAD: u8 = 27;
    s.bind(L_MUL10_HEAD);
    s.emit(0x1E61_2000);
    s.b_cond(C_CS, L_FORMAT_NUM);
    s.emit(0x1E62_0800); // fmul d0, d0, d2 (10.0)
    s.emit(sub_imm_x(12, 12, 1));
    s.b(L_MUL10_HEAD);

    s.bind(L_FORMAT_NUM);
    // x11 = int_part = trunc(d0); d0 = d0 - ucvtf(x11)
    s.emit(0x9E79_000B); // fcvtzu x11, d0
    s.emit(0x9E63_0161); // ucvtf d1, x11
    s.emit(0x1E61_3800); // fsub d0, d0, d1

    // Branch on bit 1 of w15 (is_f64).
    const L_SCALE_F32: u8 = 25;
    s.tbz(15, 1, L_SCALE_F32);
    s.load_d_imm(1, 10, F64_1E9);
    s.load_u64(9, 1_000_000_000); // scale_int
    s.emit(movz_x(8, 9)); // scale_digits
    s.b(L_SCALE_DONE);

    s.bind(L_SCALE_F32);
    s.load_d_imm(1, 10, F64_1E6);
    s.load_u64(9, 1_000_000);
    s.emit(movz_x(8, 6));

    s.bind(L_SCALE_DONE);
    // x10 = frac_int = trunc(d0 * d1 + 0.5)
    s.emit(0x1E61_0800); // fmul d0, d0, d1
    s.load_d_imm(2, 0, F64_0_5);
    s.emit(0x1E62_2800); // fadd d0, d0, d2
    s.emit(0x9E79_000A); // fcvtzu x10, d0

    // Rounding carry: if x10 >= x9: x10 -= x9; x11 += 1; if x13 != 0 && x11 >= 10 { x11 = 1; x12 += 1; x10 = 0; }
    s.emit(cmp_reg_x(10, 9));
    s.b_cond(C_CC, L_NO_CARRY);
    s.emit(sub_reg_x(10, 10, 9));
    s.emit(add_imm_x(11, 11, 1));
    s.cbz_x(13, L_NO_CARRY);
    s.emit(cmp_imm_x(11, 10));
    s.b_cond(C_CC, L_NO_CARRY);
    s.emit(movz_x(11, 1));
    s.emit(add_imm_x(12, 12, 1));
    s.emit(movz_x(10, 0));

    s.bind(L_NO_CARRY);
    // Format integer part x11 into [sp+64..88] backwards from x2 = sp + 88.
    s.emit(add_imm_x(2, 31, 88));
    s.emit(mov_x(3, 2)); // cursor x3 = sp + 88
    s.emit(movz_x(4, 10)); // radix 10
    s.bind(L_INT_DIV_LOOP);
    s.emit(udiv_x(5, 11, 4));
    s.emit(msub_x(6, 5, 4, 11));
    s.emit(add_imm_x(6, 6, b'0' as u32));
    s.emit(sub_imm_x(3, 3, 1));
    s.emit(strb_uoff(6, 3, 0));
    s.emit(mov_x(11, 5));
    s.cbnz_x(11, L_INT_DIV_LOOP);

    s.bind(L_INT_COPY_LOOP);
    s.emit(ldrb_uoff(6, 3, 0));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(3, 3, 1));
    s.emit(add_imm_x(14, 14, 1));
    s.emit(cmp_reg_x(3, 2));
    s.b_cond(C_CC, L_INT_COPY_LOOP);

    // Format fractional part x10 if non-zero.
    s.cbz_x(10, L_AFTER_FRAC);
    s.emit(movz_x(6, b'.' as u16));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(14, 14, 1));

    // Fill x8 digits backwards into [sp+64 .. sp+64+x8].
    s.emit(add_imm_x(2, 31, 64)); // start
    s.emit(add_reg_x(3, 2, 8)); // end
    s.emit(mov_x(7, 3)); // save end in x7
    s.emit(movz_x(4, 10));
    s.bind(L_FRAC_DIV_LOOP);
    s.emit(udiv_x(5, 10, 4));
    s.emit(msub_x(6, 5, 4, 10));
    s.emit(add_imm_x(6, 6, b'0' as u32));
    s.emit(sub_imm_x(7, 7, 1));
    s.emit(strb_uoff(6, 7, 0));
    s.emit(mov_x(10, 5));
    s.emit(cmp_reg_x(7, 2));
    s.b_cond(C_HI, L_FRAC_DIV_LOOP);

    // Trim trailing '0's from x3.
    s.bind(L_FRAC_TRIM_LOOP);
    s.emit(sub_imm_x(5, 3, 1));
    s.emit(ldrb_uoff(6, 5, 0));
    s.emit(cmp_imm_x(6, b'0' as u32));
    s.b_cond(C_NE, L_FRAC_COPY_LOOP);
    s.emit(mov_x(3, 5));
    s.b(L_FRAC_TRIM_LOOP);

    s.bind(L_FRAC_COPY_LOOP);
    s.emit(ldrb_uoff(6, 2, 0));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(2, 2, 1));
    s.emit(add_imm_x(14, 14, 1));
    s.emit(cmp_reg_x(2, 3));
    s.b_cond(C_CC, L_FRAC_COPY_LOOP);

    s.bind(L_AFTER_FRAC);
    s.cbz_x(13, L_CHECK_EXP);
    s.emit(movz_x(6, b'e' as u16));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(14, 14, 1));
    s.emit(cmp_imm_x(12, 0));
    s.b_cond(0xA /* GE */, L_EXP_POS);
    s.emit(movz_x(6, b'-' as u16));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(14, 14, 1));
    s.emit(sub_reg_x(12, 31, 12)); // x12 = -x12
    s.bind(L_EXP_POS);
    s.emit(add_imm_x(2, 31, 88));
    s.emit(mov_x(3, 2));
    s.emit(movz_x(4, 10));
    s.bind(L_EXP_DIV_LOOP);
    s.emit(udiv_x(5, 12, 4));
    s.emit(msub_x(6, 5, 4, 12));
    s.emit(add_imm_x(6, 6, b'0' as u32));
    s.emit(sub_imm_x(3, 3, 1));
    s.emit(strb_uoff(6, 3, 0));
    s.emit(mov_x(12, 5));
    s.cbnz_x(12, L_EXP_DIV_LOOP);
    s.bind(L_EXP_COPY_LOOP);
    s.emit(ldrb_uoff(6, 3, 0));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(3, 3, 1));
    s.emit(add_imm_x(14, 14, 1));
    s.emit(cmp_reg_x(3, 2));
    s.b_cond(C_CC, L_EXP_COPY_LOOP);

    s.bind(L_CHECK_EXP);
    s.bind(L_FLUSH);
    s.tbz(15, 0, L_NO_NEWLINE);
    s.emit(movz_x(6, b'\n' as u16));
    s.emit(strb_uoff(6, 14, 0));
    s.emit(add_imm_x(14, 14, 1));
    s.bind(L_NO_NEWLINE);

    // write(fd=1, buf=sp, len=x14-sp)
    s.emit(movz_x(0, 1));
    s.emit(add_imm_x(1, 31, 0));
    s.emit(sub_reg_x(2, 14, 1));
    if is_macos {
        s.emit(movz_x(16, 4));
        s.emit(0xD400_1001); // svc #0x80
    } else {
        s.emit(movz_x(8, 64));
        s.emit(0xD400_0001); // svc #0
    }
    s.emit(add_imm_x(31, 31, 96));
    s.emit(0xD65F_03C0); // ret
    let _ = L_SCALE_F64;
    s.append_to(code)
}
