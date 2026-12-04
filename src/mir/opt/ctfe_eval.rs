use super::float_fold::float_op_max_vreg;
use crate::core::BinaryOp;
use crate::mir::vm::MirVm;
use crate::mir::{
    call_args_slice, CallArgEntry, MirFunction, MirInst, MirModule, MirPtrOp, MirVecOp,
    SysIntrinsic,
};
use std::collections::HashSet;

const CTFE_MAX_DEPTH: usize = 64;

pub(super) fn max_vreg_and_label(insts: &[MirInst], call_args_pool: &[CallArgEntry]) -> (u16, u16) {
    let mut max_r = 0u16;
    let mut max_l = 0u16;
    for &inst in insts {
        match inst {
            MirInst::LoadImm { dst, .. }
            | MirInst::LoadParam { dst, .. }
            | MirInst::LoadByteSlice { dst, .. } => max_r = max_r.max(dst),
            MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                max_r = max_r.max(dst).max(src);
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                max_r = max_r.max(dst).max(cond_reg).max(true_val).max(false_val);
            }
            MirInst::SliceLoadByte { dst, slice, index } => {
                max_r = max_r.max(dst).max(slice).max(index);
            }
            MirInst::BinOp { dst, lhs, rhs, .. } => {
                max_r = max_r.max(dst).max(lhs).max(rhs);
            }
            MirInst::StackLoad { dst, index_reg, .. } => {
                max_r = max_r.max(dst).max(index_reg);
            }
            MirInst::StackStore { index_reg, src, .. } => {
                max_r = max_r.max(index_reg).max(src);
            }
            MirInst::Call {
                dst,
                arg_start,
                arg_count,
                ..
            }
            | MirInst::CallIndirect {
                dst,
                arg_start,
                arg_count,
                ..
            }
            | MirInst::CallExtern {
                dst,
                arg_start,
                arg_count,
                ..
            } => {
                max_r = max_r.max(dst);
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if entry.is_vreg() {
                        max_r = max_r.max(entry.reg_or_slot);
                    }
                }
            }
            MirInst::FnAddr { .. }
            | MirInst::VTableAddr { .. }
            | MirInst::VTableLoadMethod { .. } => {}
            MirInst::PtrOp(pop) => match pop {
                MirPtrOp::AddrOfSlot {
                    index_reg,
                    has_index: true,
                    ..
                }
                | MirPtrOp::OffsetPtr {
                    index_reg,
                    has_index: true,
                    ..
                }
                | MirPtrOp::OffsetBytes {
                    index_reg,
                    has_index: true,
                    ..
                }
                | MirPtrOp::AddrOfVecElem { index_reg, .. } => {
                    max_r = max_r.max(index_reg);
                }
                MirPtrOp::LoadFromPtrBytes { dst, .. }
                | MirPtrOp::LoadFloatFromPtr { dst, .. }
                | MirPtrOp::StackLoadBytes { dst, .. }
                | MirPtrOp::PtrToInt { dst, .. } => {
                    max_r = max_r.max(dst);
                }
                MirPtrOp::StoreToPtrBytes { src, .. }
                | MirPtrOp::StoreFloatToPtr { src, .. }
                | MirPtrOp::StackStoreBytes { src, .. }
                | MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
                    max_r = max_r.max(src);
                }
                _ => {}
            },
            MirInst::SysCall { dst, op } => {
                max_r = max_r.max(dst);
                match op {
                    SysIntrinsic::FsReadByte { index_reg, .. } => max_r = max_r.max(index_reg),
                    SysIntrinsic::OsAllocPage { size_reg } => max_r = max_r.max(size_reg),
                    SysIntrinsic::CliArgAt { idx_reg, .. } => max_r = max_r.max(idx_reg),
                    _ => {}
                }
            }
            MirInst::VecOp(vop) => match vop {
                MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                    max_r = max_r.max(val_reg);
                }
                MirVecOp::Get { dst, index_reg, .. }
                | MirVecOp::GetUnchecked { dst, index_reg, .. }
                | MirVecOp::GetSlotField { dst, index_reg, .. }
                | MirVecOp::GetByte { dst, index_reg, .. } => {
                    max_r = max_r.max(dst).max(index_reg);
                }
                MirVecOp::Set {
                    index_reg, val_reg, ..
                }
                | MirVecOp::SetUnchecked {
                    index_reg, val_reg, ..
                }
                | MirVecOp::SetSlotField {
                    index_reg,
                    src: val_reg,
                    ..
                } => max_r = max_r.max(index_reg).max(val_reg),
                MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                    max_r = max_r.max(index_reg)
                }
                MirVecOp::Init { .. }
                | MirVecOp::InitStaticStr { .. }
                | MirVecOp::PopOption { .. }
                | MirVecOp::PushSlots { .. }
                | MirVecOp::PrintDynStr { .. }
                | MirVecOp::AllocZero { .. }
                | MirVecOp::Free { .. } => {}
            },
            MirInst::PrintInt { src, .. } | MirInst::Ret { src } => max_r = max_r.max(src),
            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                max_r = max_r.max(cond_reg);
                max_l = max_l.max(target_label);
            }
            MirInst::Label(l) | MirInst::Jump(l) => max_l = max_l.max(l),
            MirInst::PrintStr { .. } => {}
            MirInst::FloatOp(fop) => max_r = max_r.max(float_op_max_vreg(fop)),
            MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                max_r = max_r.max(dst)
            }
            MirInst::BinOp64 { dst, lhs, rhs, .. } => max_r = max_r.max(dst).max(lhs).max(rhs),
            MirInst::IntCvt { dst, src, .. } => max_r = max_r.max(dst).max(src),
            MirInst::StackLoad64 { dst, index_reg, .. } => max_r = max_r.max(dst).max(index_reg),
            MirInst::StackStore64 { index_reg, src, .. } => max_r = max_r.max(index_reg).max(src),
            MirInst::PrintInt64 { src, .. } => max_r = max_r.max(src),
            MirInst::AtomicOp(aop) => match aop {
                crate::mir::MirAtomicOp::Load { dst, .. } => max_r = max_r.max(dst),
                crate::mir::MirAtomicOp::Store { val_reg, .. } => max_r = max_r.max(val_reg),
                crate::mir::MirAtomicOp::Swap { dst, val_reg, .. }
                | crate::mir::MirAtomicOp::Rmw {
                    dst_old: dst,
                    val_reg,
                    ..
                } => {
                    max_r = max_r.max(dst).max(val_reg);
                }
                crate::mir::MirAtomicOp::Cas {
                    dst_old,
                    dst_ok,
                    expected_reg,
                    new_reg,
                    ..
                } => {
                    max_r = max_r
                        .max(dst_old)
                        .max(dst_ok)
                        .max(expected_reg)
                        .max(new_reg);
                }
                crate::mir::MirAtomicOp::Fence { .. } => {}
            },
            MirInst::InlineAsm { .. } => {}
            MirInst::Intrinsic(iop) => max_r = max_r.max(iop.max_vreg()),
            MirInst::StdRt { op, dst, a, b, c } => max_r = max_r.max(op.max_vreg(dst, a, b, c)),
            MirInst::SimdOp(sop) => max_r = max_r.max(sop.max_vreg()),
        }
    }
    (max_r, max_l)
}

pub(super) fn eval_pure_fn_ctfe(
    snapshot: &[MirFunction],
    module: &MirModule,
    pure_fns: &HashSet<usize>,
    fn_idx: usize,
    args: &[i32],
    rem_steps: &mut usize,
    depth: usize,
) -> Option<i32> {
    if depth > CTFE_MAX_DEPTH || *rem_steps == 0 {
        return None;
    }
    let mf = snapshot.get(fn_idx)?;
    let (max_r, max_l) = max_vreg_and_label(&mf.insts, &mf.call_args_pool);
    let rlen = (max_r as usize) + 1;
    let mut regs = vec![0i32; rlen];
    let mut regs64 = vec![0i64; rlen];
    let mut is64 = vec![false; rlen];
    let stack_len = mf.agg_slots.max(512);
    let mut stack = vec![0i32; stack_len];
    let mut labels = vec![usize::MAX; (max_l as usize) + 1];
    for (i, &inst) in mf.insts.iter().enumerate() {
        if let MirInst::Label(l) = inst {
            labels[l as usize] = i;
        }
    }

    let mut pc = 0usize;
    while pc < mf.insts.len() {
        if *rem_steps == 0 {
            return None;
        }
        *rem_steps -= 1;
        match mf.insts[pc] {
            MirInst::LoadImm { dst, imm } => {
                regs[dst as usize] = imm;
                is64[dst as usize] = false;
            }
            MirInst::LoadImm64 { dst, lo, hi } => {
                let bits = (((hi as u64) << 32) | (lo as u64)) as i64;
                regs[dst as usize] = bits as i32;
                regs64[dst as usize] = bits;
                is64[dst as usize] = true;
            }
            MirInst::LoadParam { dst, param_idx } => {
                regs[dst as usize] = args.get(param_idx as usize).copied().unwrap_or(0);
                is64[dst as usize] = false;
            }
            MirInst::MoveReg { dst, src } => {
                let (d, s) = (dst as usize, src as usize);
                regs[d] = regs[s];
                regs64[d] = regs64[s];
                is64[d] = is64[s];
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                let chosen = if regs[cond_reg as usize] != 0 {
                    true_val as usize
                } else {
                    false_val as usize
                };
                let d = dst as usize;
                regs[d] = regs[chosen];
                regs64[d] = regs64[chosen];
                is64[d] = is64[chosen];
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                regs[dst as usize] =
                    MirVm::eval_binop(op, regs[lhs as usize], regs[rhs as usize]);
                is64[dst as usize] = false;
            }
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                let read_i = |r: u16| -> i64 {
                    if is64[r as usize] {
                        regs64[r as usize]
                    } else {
                        regs[r as usize] as i64
                    }
                };
                let read_u = |r: u16| -> u64 {
                    if is64[r as usize] {
                        regs64[r as usize] as u64
                    } else {
                        regs[r as usize] as u32 as u64
                    }
                };
                let li = read_i(lhs);
                let ri = read_i(rhs);
                let lu = read_u(lhs);
                let ru = read_u(rhs);
                let d = dst as usize;
                let v = match op {
                    BinaryOp::Add => li.wrapping_add(ri),
                    BinaryOp::Sub => li.wrapping_sub(ri),
                    BinaryOp::Mul => li.wrapping_mul(ri),
                    BinaryOp::Shl => li.wrapping_shl((ru & 63) as u32),
                    BinaryOp::Shr => li.wrapping_shr((ru & 63) as u32),
                    BinaryOp::UShr => lu.wrapping_shr((ru & 63) as u32) as i64,
                    BinaryOp::BitAnd => li & ri,
                    BinaryOp::BitOr => li | ri,
                    BinaryOp::BitXor => li ^ ri,
                    _ => return None,
                };
                regs[d] = v as i32;
                regs64[d] = v;
                is64[d] = true;
            }
            MirInst::IntCvt {
                dst,
                src,
                src_bits,
                dst_bits,
                signed,
            } => {
                let raw = if is64[src as usize] {
                    regs64[src as usize] as u64
                } else {
                    regs[src as usize] as u32 as u64
                };
                let val64: i64 = match src_bits {
                    1 => (raw & 1) as i64,
                    8 => {
                        if signed {
                            (raw as u8 as i8) as i64
                        } else {
                            (raw as u8) as i64
                        }
                    }
                    16 => {
                        if signed {
                            (raw as u16 as i16) as i64
                        } else {
                            (raw as u16) as i64
                        }
                    }
                    32 => {
                        if signed {
                            (raw as u32 as i32) as i64
                        } else {
                            (raw as u32) as i64
                        }
                    }
                    _ => raw as i64,
                };
                let d = dst as usize;
                regs[d] = val64 as i32;
                regs64[d] = val64;
                is64[d] = dst_bits == 64;
            }
            MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            } => {
                let off = if has_index {
                    regs[index_reg as usize].max(0) as usize
                } else {
                    0
                };
                regs[dst as usize] = stack[(base_slot as usize + off).min(stack_len - 1)];
            }
            MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            } => {
                let off = if has_index {
                    regs[index_reg as usize].max(0) as usize
                } else {
                    0
                };
                stack[(base_slot as usize + off).min(stack_len - 1)] = regs[src as usize];
            }
            MirInst::Call {
                dst,
                callee_idx,
                arg_start,
                arg_count,
                ..
            } => {
                let entries = mf.call_args(arg_start, arg_count);
                let mut sub = Vec::with_capacity(entries.len());
                for entry in entries {
                    if entry.is_ptr() {
                        return None;
                    }
                    sub.push(regs[entry.reg_or_slot as usize]);
                }
                let cname = mf.callees.get(callee_idx as usize)?;
                let target_idx = MirVm::resolve_callee_index(module, cname)?;
                if !pure_fns.contains(&target_idx) {
                    return None;
                }
                regs[dst as usize] = eval_pure_fn_ctfe(
                    snapshot,
                    module,
                    pure_fns,
                    target_idx,
                    &sub,
                    rem_steps,
                    depth + 1,
                )?;
            }
            MirInst::Label(_) => {}
            MirInst::Jump(lbl) => {
                let t = *labels.get(lbl as usize)?;
                if t == usize::MAX {
                    return None;
                }
                pc = t;
                continue;
            }
            MirInst::JumpIfZero {
                cond_reg,
                target_label,
            } => {
                if regs[cond_reg as usize] == 0 {
                    let t = *labels.get(target_label as usize)?;
                    if t == usize::MAX {
                        return None;
                    }
                    pc = t;
                    continue;
                }
            }
            MirInst::Ret { src } => return Some(regs[src as usize]),
            _ => return None,
        }
        pc += 1;
    }
    Some(regs[0])
}
