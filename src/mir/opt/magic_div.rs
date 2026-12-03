//! Constant division and remainder strength reduction (`Div`/`UDiv`/`Rem`/`URem`).
//!
//! - Power-of-two divisors and `-1`/`i32::MIN` lower to 32-bit shift/mask/select ops inside `local.rs`.
//! - Non-power-of-two 32-bit divisors lower via Granlund-Montgomery 64-bit magic multiplication
//!   and shift (`IntCvt` + `LoadImm64` + `BinOp64(Mul)` + `UShr`/`Shr`), eliminating `idiv`/`div`.

use super::a3_opt::{find_max_vreg, inst_defined_vregs};
use super::flat::FlatEpochTable;
use crate::core::BinaryOp;
use crate::mir::{CallArgEntry, MirAsmSpec, MirInst, MirOptStats};
use std::collections::HashMap;

/// Emits 32-bit shift/mask/add strength reduction for `cval == -1`, `i32::MIN`, or `|cval| == 2^k`.
/// Returns `true` if `inst` was reduced and appended into `out`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_pow2_div_rem(
    op: BinaryOp,
    dst: u16,
    lhs: u16,
    cval: i32,
    next_synth_reg: &mut u16,
    out: &mut Vec<MirInst>,
    consts: &mut FlatEpochTable<i32>,
    copies: &mut FlatEpochTable<u16>,
    slot_regs: &mut FlatEpochTable<u16>,
) -> bool {
    if *next_synth_reg >= 64_000 {
        return false;
    }

    let invalidate_dst = |r: u16,
                          c: &mut FlatEpochTable<i32>,
                          cp: &mut FlatEpochTable<u16>,
                          sr: &mut FlatEpochTable<u16>| {
        c.remove(r);
        cp.remove(r);
        cp.remove_if_val_eq(r);
        sr.remove_if_val_eq(r);
    };
    let emit_const = |r: u16, val: i32, c: &mut FlatEpochTable<i32>, buf: &mut Vec<MirInst>| {
        c.insert(r, val);
        buf.push(MirInst::LoadImm { dst: r, imm: val });
    };

    match op {
        BinaryOp::UDiv => {
            let u = cval as u32;
            if u > 1 && u.is_power_of_two() {
                let k = u.trailing_zeros() as i32;
                let sreg = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(sreg, k, consts, out);
                invalidate_dst(dst, consts, copies, slot_regs);
                out.push(MirInst::BinOp {
                    op: BinaryOp::UShr,
                    dst,
                    lhs,
                    rhs: sreg,
                });
                return true;
            }
            false
        }
        BinaryOp::URem => {
            let u = cval as u32;
            if u > 1 && u.is_power_of_two() {
                let mask = (u - 1) as i32;
                let mreg = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(mreg, mask, consts, out);
                invalidate_dst(dst, consts, copies, slot_regs);
                out.push(MirInst::BinOp {
                    op: BinaryOp::BitAnd,
                    dst,
                    lhs,
                    rhs: mreg,
                });
                return true;
            }
            false
        }
        BinaryOp::Div => {
            if cval == -1 {
                let z = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(z, 0, consts, out);
                invalidate_dst(dst, consts, copies, slot_regs);
                out.push(MirInst::BinOp {
                    op: BinaryOp::Sub,
                    dst,
                    lhs: z,
                    rhs: lhs,
                });
                return true;
            }
            if cval == i32::MIN {
                let cmin = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(cmin, i32::MIN, consts, out);
                invalidate_dst(dst, consts, copies, slot_regs);
                out.push(MirInst::BinOp {
                    op: BinaryOp::Eq,
                    dst,
                    lhs,
                    rhs: cmin,
                });
                return true;
            }
            let abs_u = cval.unsigned_abs();
            if abs_u > 1 && abs_u.is_power_of_two() {
                let k = abs_u.trailing_zeros();
                let bias = if k == 1 {
                    let s31 = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(s31, 31, consts, out);
                    let b = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::UShr,
                        dst: b,
                        lhs,
                        rhs: s31,
                    });
                    b
                } else {
                    let s31 = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(s31, 31, consts, out);
                    let sign = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::Shr,
                        dst: sign,
                        lhs,
                        rhs: s31,
                    });
                    let sb = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(sb, (32 - k) as i32, consts, out);
                    let b = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::UShr,
                        dst: b,
                        lhs: sign,
                        rhs: sb,
                    });
                    b
                };
                let adj = *next_synth_reg;
                *next_synth_reg += 1;
                out.push(MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: adj,
                    lhs,
                    rhs: bias,
                });
                let sk = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(sk, k as i32, consts, out);
                if cval > 0 {
                    invalidate_dst(dst, consts, copies, slot_regs);
                    out.push(MirInst::BinOp {
                        op: BinaryOp::Shr,
                        dst,
                        lhs: adj,
                        rhs: sk,
                    });
                } else {
                    let q_pos = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::Shr,
                        dst: q_pos,
                        lhs: adj,
                        rhs: sk,
                    });
                    let z = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(z, 0, consts, out);
                    invalidate_dst(dst, consts, copies, slot_regs);
                    out.push(MirInst::BinOp {
                        op: BinaryOp::Sub,
                        dst,
                        lhs: z,
                        rhs: q_pos,
                    });
                }
                return true;
            }
            false
        }
        BinaryOp::Rem => {
            if cval == -1 {
                invalidate_dst(dst, consts, copies, slot_regs);
                emit_const(dst, 0, consts, out);
                return true;
            }
            if cval == i32::MIN {
                let cmin = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(cmin, i32::MIN, consts, out);
                let is_min = *next_synth_reg;
                *next_synth_reg += 1;
                out.push(MirInst::BinOp {
                    op: BinaryOp::Eq,
                    dst: is_min,
                    lhs,
                    rhs: cmin,
                });
                let z = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(z, 0, consts, out);
                invalidate_dst(dst, consts, copies, slot_regs);
                out.push(MirInst::Select {
                    dst,
                    cond_reg: is_min,
                    true_val: z,
                    false_val: lhs,
                });
                return true;
            }
            let abs_u = cval.unsigned_abs();
            if abs_u > 1 && abs_u.is_power_of_two() {
                let k = abs_u.trailing_zeros();
                let bias = if k == 1 {
                    let s31 = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(s31, 31, consts, out);
                    let b = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::UShr,
                        dst: b,
                        lhs,
                        rhs: s31,
                    });
                    b
                } else {
                    let s31 = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(s31, 31, consts, out);
                    let sign = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::Shr,
                        dst: sign,
                        lhs,
                        rhs: s31,
                    });
                    let sb = *next_synth_reg;
                    *next_synth_reg += 1;
                    emit_const(sb, (32 - k) as i32, consts, out);
                    let b = *next_synth_reg;
                    *next_synth_reg += 1;
                    out.push(MirInst::BinOp {
                        op: BinaryOp::UShr,
                        dst: b,
                        lhs: sign,
                        rhs: sb,
                    });
                    b
                };
                let adj = *next_synth_reg;
                *next_synth_reg += 1;
                out.push(MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: adj,
                    lhs,
                    rhs: bias,
                });
                let mask = *next_synth_reg;
                *next_synth_reg += 1;
                emit_const(mask, (abs_u - 1) as i32, consts, out);
                let masked = *next_synth_reg;
                *next_synth_reg += 1;
                out.push(MirInst::BinOp {
                    op: BinaryOp::BitAnd,
                    dst: masked,
                    lhs: adj,
                    rhs: mask,
                });
                invalidate_dst(dst, consts, copies, slot_regs);
                out.push(MirInst::BinOp {
                    op: BinaryOp::Sub,
                    dst,
                    lhs: masked,
                    rhs: bias,
                });
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Computes `(multiplier_i64, shift_s)` for signed 32-bit division `x / d` (`|d| >= 2`, non-pow2).
/// Satisfies `q_raw = ((x as i64) * multiplier_i64) >> (32 + s)`, `q = q_raw + ((q_raw >> 63) & 1)`.
fn compute_signed_magic64(d: i32) -> (i64, u32) {
    let ad = d.unsigned_abs() as u128;
    let two31 = 1u128 << 31;
    let (max_same, max_opp) = if d > 0 {
        (two31 - 1, two31)
    } else {
        (two31, two31 - 1)
    };
    let largest_crit = |lim: u128| -> u128 {
        if lim < ad - 1 {
            0
        } else {
            ((lim + 1) / ad) * ad - 1
        }
    };
    let nc_same = largest_crit(max_same);
    let nc_opp = largest_crit(max_opp);

    for p in 32..64u32 {
        let pow_p = 1u128 << p;
        let m_abs = pow_p.div_ceil(ad);
        if m_abs > u32::MAX as u128 {
            continue;
        }
        let err = m_abs * ad - pow_p;
        if nc_same * err < pow_p && nc_opp * err <= pow_p {
            let mul_i64 = if d > 0 {
                m_abs as i64
            } else {
                -(m_abs as i64)
            };
            return (mul_i64, p - 32);
        }
    }
    unreachable!("signed 32-bit magic multiplier must exist for |d| >= 2: d={}", d)
}

enum UnsignedMagic {
    Simple { mul: u64, shift: u32 },
    AddShift { mul: u64, shift_after: u32 },
}

fn compute_unsigned_magic64(d: u32) -> UnsignedMagic {
    let k = 31 - d.leading_zeros();
    let shift = 32 + k;
    let pow_s = 1u128 << shift;
    let d128 = d as u128;
    let m = pow_s.div_ceil(d128);
    let err = m * d128 - pow_s;
    if m <= u32::MAX as u128 && err * (u32::MAX as u128) < pow_s {
        return UnsignedMagic::Simple {
            mul: m as u64,
            shift,
        };
    }

    // Hacker's Delight Ch 10 general add-shift formula (32-bit magic multiplier fits in u32).
    let l = 32 - d.leading_zeros(); // 2^(l-1) < d < 2^l, 2 <= l <= 32
    let rem_pow = (1u128 << l) - d128;
    let m_prime = (((1u128 << 32) * rem_pow) / d128) + 1;
    UnsignedMagic::AddShift {
        mul: m_prime as u64,
        shift_after: l - 1,
    }
}

fn emit_load_imm64(out: &mut Vec<MirInst>, dst: u16, val: u64) {
    out.push(MirInst::LoadImm64 {
        dst,
        lo: val as u32,
        hi: (val >> 32) as u32,
    });
}

fn emit_unsigned_magic_div(
    lhs: u16,
    dst: u16,
    d: u32,
    next_reg: &mut u16,
    out: &mut Vec<MirInst>,
) {
    let mut reg = || {
        let r = *next_reg;
        *next_reg += 1;
        r
    };
    let x64 = reg();
    out.push(MirInst::IntCvt {
        dst: x64,
        src: lhs,
        src_bits: 32,
        dst_bits: 64,
        signed: false,
    });
    match compute_unsigned_magic64(d) {
        UnsignedMagic::Simple { mul, shift } => {
            let m64 = reg();
            emit_load_imm64(out, m64, mul);
            let prod = reg();
            out.push(MirInst::BinOp64 {
                op: BinaryOp::Mul,
                dst: prod,
                lhs: x64,
                rhs: m64,
            });
            let s64 = reg();
            emit_load_imm64(out, s64, shift as u64);
            let q64 = reg();
            out.push(MirInst::BinOp64 {
                op: BinaryOp::UShr,
                dst: q64,
                lhs: prod,
                rhs: s64,
            });
            out.push(MirInst::IntCvt {
                dst,
                src: q64,
                src_bits: 64,
                dst_bits: 32,
                signed: false,
            });
        }
        UnsignedMagic::AddShift { mul, shift_after } => {
            let m64 = reg();
            emit_load_imm64(out, m64, mul);
            let prod = reg();
            out.push(MirInst::BinOp64 {
                op: BinaryOp::Mul,
                dst: prod,
                lhs: x64,
                rhs: m64,
            });
            let s32 = reg();
            emit_load_imm64(out, s32, 32);
            let t64 = reg();
            out.push(MirInst::BinOp64 {
                op: BinaryOp::UShr,
                dst: t64,
                lhs: prod,
                rhs: s32,
            });
            let t = reg();
            out.push(MirInst::IntCvt {
                dst: t,
                src: t64,
                src_bits: 64,
                dst_bits: 32,
                signed: false,
            });
            let diff = reg();
            out.push(MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: diff,
                lhs,
                rhs: t,
            });
            let c1 = reg();
            out.push(MirInst::LoadImm { dst: c1, imm: 1 });
            let half = reg();
            out.push(MirInst::BinOp {
                op: BinaryOp::UShr,
                dst: half,
                lhs: diff,
                rhs: c1,
            });
            if shift_after == 0 {
                out.push(MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst,
                    lhs: t,
                    rhs: half,
                });
            } else {
                let sum = reg();
                out.push(MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: sum,
                    lhs: t,
                    rhs: half,
                });
                let sa = reg();
                out.push(MirInst::LoadImm {
                    dst: sa,
                    imm: shift_after as i32,
                });
                out.push(MirInst::BinOp {
                    op: BinaryOp::UShr,
                    dst,
                    lhs: sum,
                    rhs: sa,
                });
            }
        }
    }
}

fn emit_signed_magic_div(
    lhs: u16,
    dst: u16,
    d: i32,
    next_reg: &mut u16,
    out: &mut Vec<MirInst>,
) {
    let mut reg = || {
        let r = *next_reg;
        *next_reg += 1;
        r
    };
    let (mul_i64, s) = compute_signed_magic64(d);
    let x64 = reg();
    out.push(MirInst::IntCvt {
        dst: x64,
        src: lhs,
        src_bits: 32,
        dst_bits: 64,
        signed: true,
    });
    let m64 = reg();
    emit_load_imm64(out, m64, mul_i64 as u64);
    let prod = reg();
    out.push(MirInst::BinOp64 {
        op: BinaryOp::Mul,
        dst: prod,
        lhs: x64,
        rhs: m64,
    });
    let s64 = reg();
    emit_load_imm64(out, s64, (32 + s) as u64);
    let q64 = reg();
    out.push(MirInst::BinOp64 {
        op: BinaryOp::Shr,
        dst: q64,
        lhs: prod,
        rhs: s64,
    });
    let q_low = reg();
    out.push(MirInst::IntCvt {
        dst: q_low,
        src: q64,
        src_bits: 64,
        dst_bits: 32,
        signed: true,
    });
    let c31 = reg();
    out.push(MirInst::LoadImm { dst: c31, imm: 31 });
    let sign_fix = reg();
    out.push(MirInst::BinOp {
        op: BinaryOp::UShr,
        dst: sign_fix,
        lhs: q_low,
        rhs: c31,
    });
    out.push(MirInst::BinOp {
        op: BinaryOp::Add,
        dst,
        lhs: q_low,
        rhs: sign_fix,
    });
}

/// Rewrites non-power-of-two constant 32-bit `Div`/`Rem`/`UDiv`/`URem` into 64-bit magic
/// multiplications and shifts, reusing the quotient across `div` + `rem` pairs in the same block.
pub(super) fn pass_magic_div_rem(
    mir: &[MirInst],
    inline_asms: Option<&[MirAsmSpec]>,
    call_args_pool: &[CallArgEntry],
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    let has_div = mir.iter().any(|i| {
        matches!(
            i,
            MirInst::BinOp {
                op: BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem,
                ..
            }
        )
    });
    if !has_div {
        return mir.to_vec();
    }

    let mut max_r = find_max_vreg(mir, call_args_pool);
    if max_r >= 64_000 {
        return mir.to_vec();
    }
    let mut next_reg = max_r.saturating_add(1);
    let mut consts: HashMap<u16, i32> = HashMap::new();
    let mut q_cache: HashMap<(u16, i32, bool), u16> = HashMap::new();
    let mut out = Vec::with_capacity(mir.len() + 32);

    let invalidate = |r: u16, c: &mut HashMap<u16, i32>, qc: &mut HashMap<(u16, i32, bool), u16>| {
        c.remove(&r);
        qc.retain(|&(l, _, _), &mut q| l != r && q != r);
    };

    for &inst in mir {
        match inst {
            MirInst::Label(_) | MirInst::Jump(_) | MirInst::InlineAsm { .. } => {
                consts.clear();
                q_cache.clear();
                out.push(inst);
            }
            MirInst::LoadImm { dst, imm } => {
                invalidate(dst, &mut consts, &mut q_cache);
                consts.insert(dst, imm);
                out.push(inst);
            }
            MirInst::MoveReg { dst, src } => {
                invalidate(dst, &mut consts, &mut q_cache);
                if let Some(&v) = consts.get(&src) {
                    consts.insert(dst, v);
                }
                out.push(inst);
            }
            MirInst::BinOp { op, dst, lhs, rhs }
                if matches!(
                    op,
                    BinaryOp::Div | BinaryOp::Rem | BinaryOp::UDiv | BinaryOp::URem
                ) && next_reg < 64_000 =>
            {
                let is_signed = matches!(op, BinaryOp::Div | BinaryOp::Rem);
                let is_rem = matches!(op, BinaryOp::Rem | BinaryOp::URem);
                if let Some(&cval) = consts.get(&rhs) {
                    let eligible = if is_signed {
                        cval != 0
                            && cval != -1
                            && cval != 1
                            && cval != i32::MIN
                            && !cval.unsigned_abs().is_power_of_two()
                    } else {
                        let u = cval as u32;
                        u > 1 && !u.is_power_of_two()
                    };
                    if eligible {
                        stats.algebraic_simplified += 1;
                        let q_reg = if let Some(&cached_q) = q_cache.get(&(lhs, cval, is_signed)) {
                            cached_q
                        } else if !is_rem && dst != lhs {
                            if is_signed {
                                emit_signed_magic_div(lhs, dst, cval, &mut next_reg, &mut out);
                            } else {
                                emit_unsigned_magic_div(
                                    lhs,
                                    dst,
                                    cval as u32,
                                    &mut next_reg,
                                    &mut out,
                                );
                            }
                            invalidate(dst, &mut consts, &mut q_cache);
                            q_cache.insert((lhs, cval, is_signed), dst);
                            max_r = max_r.max(next_reg);
                            continue;
                        } else {
                            let qr = next_reg;
                            next_reg += 1;
                            if is_signed {
                                emit_signed_magic_div(lhs, qr, cval, &mut next_reg, &mut out);
                            } else {
                                emit_unsigned_magic_div(
                                    lhs,
                                    qr,
                                    cval as u32,
                                    &mut next_reg,
                                    &mut out,
                                );
                            }
                            if !is_rem {
                                out.push(MirInst::MoveReg { dst, src: qr });
                                invalidate(dst, &mut consts, &mut q_cache);
                                max_r = max_r.max(next_reg);
                                continue;
                            }
                            q_cache.insert((lhs, cval, is_signed), qr);
                            qr
                        };

                        if is_rem {
                            let c_reg = if consts.get(&rhs) == Some(&cval) && rhs != dst {
                                rhs
                            } else {
                                let cr = next_reg;
                                next_reg += 1;
                                out.push(MirInst::LoadImm { dst: cr, imm: cval });
                                cr
                            };
                            let prod = next_reg;
                            next_reg += 1;
                            out.push(MirInst::BinOp {
                                op: BinaryOp::Mul,
                                dst: prod,
                                lhs: q_reg,
                                rhs: c_reg,
                            });
                            out.push(MirInst::BinOp {
                                op: BinaryOp::Sub,
                                dst,
                                lhs,
                                rhs: prod,
                            });
                            invalidate(dst, &mut consts, &mut q_cache);
                            max_r = max_r.max(next_reg);
                            continue;
                        } else {
                            out.push(MirInst::MoveReg { dst, src: q_reg });
                            invalidate(dst, &mut consts, &mut q_cache);
                            max_r = max_r.max(next_reg);
                            continue;
                        }
                    }
                }
                invalidate(dst, &mut consts, &mut q_cache);
                out.push(inst);
            }
            other => {
                for d in inst_defined_vregs(other, inline_asms) {
                    invalidate(d, &mut consts, &mut q_cache);
                }
                out.push(other);
            }
        }
    }
    let _ = max_r;
    out
}
