//! IEEE-754 floating-point constant folding and def/use analysis helpers for `mir::opt`.

use crate::mir::{FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp, MirInst, MirOptStats};
use std::collections::HashMap;

#[inline]
pub(super) fn float_op_max_vreg(fop: MirFloatOp) -> u16 {
    match fop {
        MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => dst,
        MirFloatOp::Bin { dst, lhs, rhs, .. } | MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
            dst.max(lhs).max(rhs)
        }
        MirFloatOp::Neg { dst, src, .. } | MirFloatOp::Cvt { dst, src, .. } => dst.max(src),
        MirFloatOp::StackLoad { dst, index_reg, .. } => dst.max(index_reg),
        MirFloatOp::StackStore { index_reg, src, .. } => index_reg.max(src),
        MirFloatOp::Print { src, .. } => src,
    }
}

#[inline]
pub(super) fn float_op_dst(fop: MirFloatOp) -> Option<u16> {
    match fop {
        MirFloatOp::LoadConst { dst, .. }
        | MirFloatOp::LoadParam { dst, .. }
        | MirFloatOp::Bin { dst, .. }
        | MirFloatOp::Cmp { dst, .. }
        | MirFloatOp::Neg { dst, .. }
        | MirFloatOp::Cvt { dst, .. }
        | MirFloatOp::StackLoad { dst, .. } => Some(dst),
        MirFloatOp::StackStore { .. } | MirFloatOp::Print { .. } => None,
    }
}

#[inline]
pub(super) fn cvt_src_is_gp(kind: FloatCvtKind) -> bool {
    matches!(
        kind,
        FloatCvtKind::I32ToF32
            | FloatCvtKind::U32ToF32
            | FloatCvtKind::I64ToF32
            | FloatCvtKind::U64ToF32
            | FloatCvtKind::I32ToF64
            | FloatCvtKind::U32ToF64
            | FloatCvtKind::I64ToF64
            | FloatCvtKind::U64ToF64
            | FloatCvtKind::F32FromBits
            | FloatCvtKind::F64FromBits
    )
}

#[inline]
pub(super) fn cvt_dst_is_gp(kind: FloatCvtKind) -> bool {
    matches!(
        kind,
        FloatCvtKind::F32ToI32
            | FloatCvtKind::F64ToI32
            | FloatCvtKind::F32ToU32
            | FloatCvtKind::F64ToU32
            | FloatCvtKind::F32ToI64
            | FloatCvtKind::F64ToI64
            | FloatCvtKind::F32ToU64
            | FloatCvtKind::F64ToU64
            | FloatCvtKind::F32ToBits
            | FloatCvtKind::F64ToBits
    )
}

#[inline]
pub(super) fn float_op_gp_dst(fop: MirFloatOp) -> Option<u16> {
    match fop {
        MirFloatOp::Cmp { dst, .. } => Some(dst),
        MirFloatOp::Cvt { kind, dst, .. } if cvt_dst_is_gp(kind) => Some(dst),
        _ => None,
    }
}

#[inline]
pub(super) fn float_op_has_side_effect(fop: MirFloatOp) -> bool {
    matches!(fop, MirFloatOp::StackStore { .. } | MirFloatOp::Print { .. })
}

#[inline]
pub(super) fn float_op_uses(fop: MirFloatOp) -> (Option<u16>, Option<u16>) {
    match fop {
        MirFloatOp::LoadConst { .. } | MirFloatOp::LoadParam { .. } => (None, None),
        MirFloatOp::Bin { lhs, rhs, .. } | MirFloatOp::Cmp { lhs, rhs, .. } => {
            (Some(lhs), Some(rhs))
        }
        MirFloatOp::Neg { src, .. }
        | MirFloatOp::Cvt { src, .. }
        | MirFloatOp::Print { src, .. } => (Some(src), None),
        MirFloatOp::StackLoad {
            index_reg,
            has_index,
            ..
        } => (has_index.then_some(index_reg), None),
        MirFloatOp::StackStore {
            index_reg,
            has_index,
            src,
            ..
        } => (Some(src), has_index.then_some(index_reg)),
    }
}

#[inline]
pub(super) fn rewrite_float_op_gp_uses(fop: MirFloatOp, map: &mut impl FnMut(u16) -> u16) -> MirFloatOp {
    match fop {
        MirFloatOp::StackLoad {
            dst,
            base_slot,
            index_reg,
            has_index,
            is_f64,
        } => MirFloatOp::StackLoad {
            dst,
            base_slot,
            index_reg: if has_index { map(index_reg) } else { index_reg },
            has_index,
            is_f64,
        },
        MirFloatOp::StackStore {
            base_slot,
            index_reg,
            has_index,
            src,
            is_f64,
        } => MirFloatOp::StackStore {
            base_slot,
            index_reg: if has_index { map(index_reg) } else { index_reg },
            has_index,
            src,
            is_f64,
        },
        MirFloatOp::Cvt { kind, dst, src } if cvt_src_is_gp(kind) => MirFloatOp::Cvt {
            kind,
            dst,
            src: map(src),
        },
        other => other,
    }
}

#[inline]
pub(super) fn remap_float_op_vregs(fop: MirFloatOp, map: &mut impl FnMut(u16) -> u16) -> MirFloatOp {
    match fop {
        MirFloatOp::LoadConst {
            dst,
            pool_idx,
            is_f64,
        } => MirFloatOp::LoadConst {
            dst: map(dst),
            pool_idx,
            is_f64,
        },
        MirFloatOp::LoadParam {
            dst,
            param_idx,
            is_f64,
        } => MirFloatOp::LoadParam {
            dst: map(dst),
            param_idx,
            is_f64,
        },
        MirFloatOp::Bin {
            op,
            is_f64,
            dst,
            lhs,
            rhs,
        } => {
            let l = map(lhs);
            let r = map(rhs);
            MirFloatOp::Bin {
                op,
                is_f64,
                dst: map(dst),
                lhs: l,
                rhs: r,
            }
        }
        MirFloatOp::Cmp {
            op,
            is_f64,
            dst,
            lhs,
            rhs,
        } => {
            let l = map(lhs);
            let r = map(rhs);
            MirFloatOp::Cmp {
                op,
                is_f64,
                dst: map(dst),
                lhs: l,
                rhs: r,
            }
        }
        MirFloatOp::Neg { is_f64, dst, src } => {
            let s = map(src);
            MirFloatOp::Neg {
                is_f64,
                dst: map(dst),
                src: s,
            }
        }
        MirFloatOp::Cvt { kind, dst, src } => {
            let s = map(src);
            MirFloatOp::Cvt {
                kind,
                dst: map(dst),
                src: s,
            }
        }
        MirFloatOp::StackLoad {
            dst,
            base_slot,
            index_reg,
            has_index,
            is_f64,
        } => {
            let ir = if has_index { map(index_reg) } else { 0 };
            MirFloatOp::StackLoad {
                dst: map(dst),
                base_slot,
                index_reg: ir,
                has_index,
                is_f64,
            }
        }
        MirFloatOp::StackStore {
            base_slot,
            index_reg,
            has_index,
            src,
            is_f64,
        } => {
            let ir = if has_index { map(index_reg) } else { 0 };
            let s = map(src);
            MirFloatOp::StackStore {
                base_slot,
                index_reg: ir,
                has_index,
                src: s,
                is_f64,
            }
        }
        MirFloatOp::Print {
            src,
            is_f64,
            newline,
        } => MirFloatOp::Print {
            src: map(src),
            is_f64,
            newline,
        },
    }
}

#[inline]
fn intern_pool_bits(float_consts: &mut Vec<u64>, bits: u64) -> u32 {
    if let Some(pos) = float_consts.iter().position(|&b| b == bits) {
        return pos as u32;
    }
    let idx = float_consts.len() as u32;
    float_consts.push(bits);
    idx
}

#[inline]
fn eval_float_bin(op: FloatBinOp, is_f64: bool, lb: u64, rb: u64) -> u64 {
    if is_f64 {
        let l = f64::from_bits(lb);
        let r = f64::from_bits(rb);
        let res = match op {
            FloatBinOp::Add => l + r,
            FloatBinOp::Sub => l - r,
            FloatBinOp::Mul => l * r,
            FloatBinOp::Div => l / r,
            FloatBinOp::Rem => l % r,
        };
        res.to_bits()
    } else {
        let l = f32::from_bits(lb as u32);
        let r = f32::from_bits(rb as u32);
        let res = match op {
            FloatBinOp::Add => l + r,
            FloatBinOp::Sub => l - r,
            FloatBinOp::Mul => l * r,
            FloatBinOp::Div => l / r,
            FloatBinOp::Rem => l % r,
        };
        res.to_bits() as u64
    }
}

#[inline]
fn eval_float_cmp(op: FloatCmpOp, is_f64: bool, lb: u64, rb: u64) -> bool {
    if is_f64 {
        let l = f64::from_bits(lb);
        let r = f64::from_bits(rb);
        match op {
            FloatCmpOp::Eq => l == r,
            FloatCmpOp::Ne => l != r,
            FloatCmpOp::Lt => l < r,
            FloatCmpOp::Le => l <= r,
            FloatCmpOp::Gt => l > r,
            FloatCmpOp::Ge => l >= r,
        }
    } else {
        let l = f32::from_bits(lb as u32);
        let r = f32::from_bits(rb as u32);
        match op {
            FloatCmpOp::Eq => l == r,
            FloatCmpOp::Ne => l != r,
            FloatCmpOp::Lt => l < r,
            FloatCmpOp::Le => l <= r,
            FloatCmpOp::Gt => l > r,
            FloatCmpOp::Ge => l >= r,
        }
    }
}

/// Folds pure IEEE-754 floating-point constant operations within each basic block,
/// preserving `-0.0`, `Inf`, and `NaN` bit patterns.
pub(super) fn pass_float_const_fold(
    mir: &[MirInst],
    float_consts: &mut Vec<u64>,
    stats: &mut MirOptStats,
) -> Vec<MirInst> {
    let mut out = Vec::with_capacity(mir.len());
    let mut fconsts: HashMap<u16, (u64, bool)> = HashMap::new();
    let mut iconsts: HashMap<u16, i32> = HashMap::new();

    for &inst in mir {
        match inst {
            MirInst::Label(_) | MirInst::Jump(_) => {
                fconsts.clear();
                iconsts.clear();
                out.push(inst);
            }
            MirInst::JumpIfZero { .. } | MirInst::Ret { .. } => {
                out.push(inst);
            }
            MirInst::LoadImm { dst, imm } => {
                fconsts.remove(&dst);
                iconsts.insert(dst, imm);
                out.push(inst);
            }
            MirInst::MoveReg { dst, src } => {
                fconsts.remove(&dst);
                if let Some(&iv) = iconsts.get(&src) {
                    iconsts.insert(dst, iv);
                } else {
                    iconsts.remove(&dst);
                }
                out.push(inst);
            }
            MirInst::LoadParam { dst, .. }
            | MirInst::LoadByteSlice { dst, .. }
            | MirInst::SliceLen { dst, .. }
            | MirInst::SliceLoadByte { dst, .. }
            | MirInst::Select { dst, .. }
            | MirInst::BinOp { dst, .. }
            | MirInst::StackLoad { dst, .. }
            | MirInst::Call { dst, .. }
            | MirInst::CallIndirect { dst, .. }
            | MirInst::CallExtern { dst, .. }
            | MirInst::SysCall { dst, .. } => {
                fconsts.remove(&dst);
                iconsts.remove(&dst);
                out.push(inst);
            }
            MirInst::VecOp(vop) => {
                if let crate::mir::MirVecOp::Get { dst, .. }
                | crate::mir::MirVecOp::GetUnchecked { dst, .. }
                | crate::mir::MirVecOp::GetSlotField { dst, .. }
                | crate::mir::MirVecOp::GetByte { dst, .. } = vop
                {
                    fconsts.remove(&dst);
                    iconsts.remove(&dst);
                }
                out.push(inst);
            }
            MirInst::FloatOp(fop) => match fop {
                MirFloatOp::LoadConst {
                    dst,
                    pool_idx,
                    is_f64,
                } => {
                    iconsts.remove(&dst);
                    if let Some(&bits) = float_consts.get(pool_idx as usize) {
                        fconsts.insert(dst, (bits, is_f64));
                    } else {
                        fconsts.remove(&dst);
                    }
                    out.push(inst);
                }
                MirFloatOp::Neg { is_f64, dst, src } => {
                    iconsts.remove(&dst);
                    if let Some(&(sb, _s_f64)) = fconsts.get(&src).filter(|&&(_, sf)| sf == is_f64) {
                        let nb = if is_f64 {
                            (-f64::from_bits(sb)).to_bits()
                        } else {
                            (-f32::from_bits(sb as u32)).to_bits() as u64
                        };
                        let pool_idx = intern_pool_bits(float_consts, nb);
                        fconsts.insert(dst, (nb, is_f64));
                        stats.constants_folded += 1;
                        out.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                            dst,
                            pool_idx,
                            is_f64,
                        }));
                    } else {
                        fconsts.remove(&dst);
                        out.push(inst);
                    }
                }
                MirFloatOp::Bin {
                    op,
                    is_f64,
                    dst,
                    lhs,
                    rhs,
                } => {
                    iconsts.remove(&dst);
                    if let (Some(&(lb, lf)), Some(&(rb, rf))) =
                        (fconsts.get(&lhs), fconsts.get(&rhs))
                    {
                        if lf == is_f64 && rf == is_f64 {
                            let rb_out = eval_float_bin(op, is_f64, lb, rb);
                            let pool_idx = intern_pool_bits(float_consts, rb_out);
                            fconsts.insert(dst, (rb_out, is_f64));
                            stats.constants_folded += 1;
                            out.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                                dst,
                                pool_idx,
                                is_f64,
                            }));
                            continue;
                        }
                    }
                    fconsts.remove(&dst);
                    out.push(inst);
                }
                MirFloatOp::Cmp {
                    op,
                    is_f64,
                    dst,
                    lhs,
                    rhs,
                } => {
                    fconsts.remove(&dst);
                    if let (Some(&(lb, lf)), Some(&(rb, rf))) =
                        (fconsts.get(&lhs), fconsts.get(&rhs))
                    {
                        if lf == is_f64 && rf == is_f64 {
                            let res = i32::from(eval_float_cmp(op, is_f64, lb, rb));
                            iconsts.insert(dst, res);
                            stats.constants_folded += 1;
                            out.push(MirInst::LoadImm { dst, imm: res });
                            continue;
                        }
                    }
                    iconsts.remove(&dst);
                    out.push(inst);
                }
                MirFloatOp::Cvt { kind, dst, src } => {
                    if let Some(&(sb, s_f64)) = fconsts.get(&src) {
                        match (kind, s_f64) {
                            (FloatCvtKind::F32ToF64, false) => {
                                let out_b = (f32::from_bits(sb as u32) as f64).to_bits();
                                let pool_idx = intern_pool_bits(float_consts, out_b);
                                iconsts.remove(&dst);
                                fconsts.insert(dst, (out_b, true));
                                stats.constants_folded += 1;
                                out.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                                    dst,
                                    pool_idx,
                                    is_f64: true,
                                }));
                                continue;
                            }
                            (FloatCvtKind::F64ToF32, true) => {
                                let out_b = (f64::from_bits(sb) as f32).to_bits() as u64;
                                let pool_idx = intern_pool_bits(float_consts, out_b);
                                iconsts.remove(&dst);
                                fconsts.insert(dst, (out_b, false));
                                stats.constants_folded += 1;
                                out.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                                    dst,
                                    pool_idx,
                                    is_f64: false,
                                }));
                                continue;
                            }
                            (FloatCvtKind::F32ToI32, false) => {
                                let imm = f32::from_bits(sb as u32) as i32;
                                fconsts.remove(&dst);
                                iconsts.insert(dst, imm);
                                stats.constants_folded += 1;
                                out.push(MirInst::LoadImm { dst, imm });
                                continue;
                            }
                            (FloatCvtKind::F64ToI32, true) => {
                                let imm = f64::from_bits(sb) as i32;
                                fconsts.remove(&dst);
                                iconsts.insert(dst, imm);
                                stats.constants_folded += 1;
                                out.push(MirInst::LoadImm { dst, imm });
                                continue;
                            }
                            (FloatCvtKind::F32ToU32, false) => {
                                let imm = (f32::from_bits(sb as u32) as u32) as i32;
                                fconsts.remove(&dst);
                                iconsts.insert(dst, imm);
                                stats.constants_folded += 1;
                                out.push(MirInst::LoadImm { dst, imm });
                                continue;
                            }
                            (FloatCvtKind::F64ToU32, true) => {
                                let imm = (f64::from_bits(sb) as u32) as i32;
                                fconsts.remove(&dst);
                                iconsts.insert(dst, imm);
                                stats.constants_folded += 1;
                                out.push(MirInst::LoadImm { dst, imm });
                                continue;
                            }
                            (FloatCvtKind::F32ToBits, false) => {
                                let imm = sb as u32 as i32;
                                fconsts.remove(&dst);
                                iconsts.insert(dst, imm);
                                stats.constants_folded += 1;
                                out.push(MirInst::LoadImm { dst, imm });
                                continue;
                            }
                            _ => {}
                        }
                    } else if let Some(&iv) = iconsts.get(&src) {
                        let folded = match kind {
                            FloatCvtKind::I32ToF32 => Some(((iv as f32).to_bits() as u64, false)),
                            FloatCvtKind::U32ToF32 => {
                                Some((((iv as u32) as f32).to_bits() as u64, false))
                            }
                            FloatCvtKind::I32ToF64 => Some(((iv as f64).to_bits(), true)),
                            FloatCvtKind::U32ToF64 => Some((((iv as u32) as f64).to_bits(), true)),
                            FloatCvtKind::F32FromBits => Some((iv as u32 as u64, false)),
                            _ => None,
                        };
                        if let Some((out_b, out_f64)) = folded {
                            let pool_idx = intern_pool_bits(float_consts, out_b);
                            iconsts.remove(&dst);
                            fconsts.insert(dst, (out_b, out_f64));
                            stats.constants_folded += 1;
                            out.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                                dst,
                                pool_idx,
                                is_f64: out_f64,
                            }));
                            continue;
                        }
                    }
                    fconsts.remove(&dst);
                    iconsts.remove(&dst);
                    out.push(inst);
                }
                MirFloatOp::LoadParam { dst, .. } | MirFloatOp::StackLoad { dst, .. } => {
                    fconsts.remove(&dst);
                    iconsts.remove(&dst);
                    out.push(inst);
                }
                MirFloatOp::StackStore { .. } | MirFloatOp::Print { .. } => {
                    out.push(inst);
                }
            },
            MirInst::StdRt { op, dst, .. } => {
                if let Some(d) = op.dst_vreg(dst) {
                    fconsts.remove(&d);
                    iconsts.remove(&d);
                }
                out.push(inst);
            }
            _ => out.push(inst),
        }
    }
    out
}
