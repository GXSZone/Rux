//! # DP4 `mir::ctfe_inline` — Inter-Procedural Small-Function Inlining & Compile-Time Const Evaluation
//!
//! Performs module-level pure-function discovery, bounded compile-time function evaluation (CTFE)
//! on constant-argument call sites (including recursive pure functions such as `fib_rec(10)`),
//! and register-safe leaf-function inlining before re-running intraprocedural fixed-point optimization.

use super::flat::FlatEpochTable;
use super::float_fold::{float_op_gp_dst, float_op_max_vreg};
use crate::mir::opt::{MirOptStats, MirOptimizer};
use crate::mir::vm::MirVm;
use crate::mir::{
    call_args_slice, CallArgEntry, MirFunction, MirInst, MirModule, MirPtrOp, MirVecOp,
    SysIntrinsic,
};
use std::collections::HashSet;

const CTFE_STEP_BUDGET: usize = 20_000;
const CTFE_MAX_DEPTH: usize = 64;
const INLINE_MAX_INSTS: usize = 36;
const MAX_SAFE_VREG: usize = 16_384;

pub(in crate::mir) fn optimize_mir_module(module: &mut MirModule) {
    if module.functions.len() <= 1 && !has_self_calls(module) {
        return;
    }

    let pure_fns = compute_pure_functions(module);

    // Phase 1: Leaf-function inlining into callers (e.g., `is_digit`, `is_alpha`, `combine4`)
    let snapshot: Vec<MirFunction> = module.functions.clone();
    for caller_idx in 0..module.functions.len() {
        let mut inlined_count = 0usize;
        let new_insts = try_inline_leaf_calls(
            caller_idx,
            &module.functions[caller_idx],
            &snapshot,
            module,
            &mut inlined_count,
        );
        if inlined_count > 0 {
            let prev_raw = module.functions[caller_idx].opt_stats.raw_inst_count;
            let mut fconsts = std::mem::take(&mut module.functions[caller_idx].float_consts);
            let mut asms = std::mem::take(&mut module.functions[caller_idx].inline_asms);
            let mut call_pool = std::mem::take(&mut module.functions[caller_idx].call_args_pool);
            let ptr_offs = std::mem::take(&mut module.functions[caller_idx].ptr_offsets);
            let (opt_insts, mut new_stats) = MirOptimizer::optimize_with_pools(
                &new_insts,
                &mut fconsts,
                &mut asms,
                &mut call_pool,
                &ptr_offs,
            );
            new_stats.raw_inst_count = prev_raw;
            new_stats.inlined_calls += inlined_count;
            module.functions[caller_idx].float_consts = fconsts;
            module.functions[caller_idx].inline_asms = asms;
            module.functions[caller_idx].call_args_pool = call_pool;
            module.functions[caller_idx].ptr_offsets = ptr_offs;
            module.functions[caller_idx].insts = opt_insts;
            module.functions[caller_idx].opt_stats = new_stats;
        }
    }

    // Phase 2: Compile-Time Function Evaluation (CTFE) for pure calls with all-constant arguments
    let snapshot_ctfe: Vec<MirFunction> = module.functions.clone();
    for caller_idx in 0..module.functions.len() {
        let mut ctfe_hits = 0usize;
        let folded_insts = fold_ctfe_calls(
            &module.functions[caller_idx],
            &snapshot_ctfe,
            module,
            &pure_fns,
            &mut ctfe_hits,
        );
        if ctfe_hits > 0 {
            let prev_stats: MirOptStats = module.functions[caller_idx].opt_stats.clone();
            let mut fconsts = std::mem::take(&mut module.functions[caller_idx].float_consts);
            let mut asms = std::mem::take(&mut module.functions[caller_idx].inline_asms);
            let mut call_pool = std::mem::take(&mut module.functions[caller_idx].call_args_pool);
            let ptr_offs = std::mem::take(&mut module.functions[caller_idx].ptr_offsets);
            let (opt_insts, mut new_stats) = MirOptimizer::optimize_with_pools(
                &folded_insts,
                &mut fconsts,
                &mut asms,
                &mut call_pool,
                &ptr_offs,
            );
            new_stats.raw_inst_count = prev_stats.raw_inst_count;
            new_stats.inlined_calls = prev_stats.inlined_calls;
            new_stats.const_eval_calls = prev_stats.const_eval_calls + ctfe_hits;
            module.functions[caller_idx].float_consts = fconsts;
            module.functions[caller_idx].inline_asms = asms;
            module.functions[caller_idx].call_args_pool = call_pool;
            module.functions[caller_idx].ptr_offsets = ptr_offs;
            module.functions[caller_idx].insts = opt_insts;
            module.functions[caller_idx].opt_stats = new_stats;
        }
    }
}

fn has_self_calls(module: &MirModule) -> bool {
    module.functions.iter().any(|mf| {
        mf.insts
            .iter()
            .any(|i| matches!(i, MirInst::Call { .. }))
    })
}

fn compute_pure_functions(module: &MirModule) -> HashSet<usize> {
    let mut pure: HashSet<usize> = (0..module.functions.len()).collect();

    loop {
        let mut removed = false;
        for (idx, mf) in module.functions.iter().enumerate() {
            if !pure.contains(&idx) {
                continue;
            }
            let is_clean = mf.insts.iter().all(|inst| match inst {
                MirInst::PrintInt { .. }
                | MirInst::PrintStr { .. }
                | MirInst::SysCall { .. }
                | MirInst::PtrOp(_)
                | MirInst::VecOp(_)
                | MirInst::LoadByteSlice { .. }
                | MirInst::SliceLoadByte { .. }
                | MirInst::FloatOp(_)
                | MirInst::LoadImm64 { .. }
                | MirInst::LoadParam64 { .. }
                | MirInst::BinOp64 { .. }
                | MirInst::IntCvt { .. }
                | MirInst::StackLoad64 { .. }
                | MirInst::StackStore64 { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::AtomicOp(_)
                | MirInst::InlineAsm { .. } => false,
                MirInst::Call {
                    callee_idx,
                    arg_start,
                    arg_count,
                    ..
                } => {
                    if mf
                        .call_args(*arg_start, *arg_count)
                        .iter()
                        .any(|e| e.is_ptr())
                    {
                        return false;
                    }
                    mf.callees
                        .get(*callee_idx as usize)
                        .and_then(|name| MirVm::resolve_callee_index(module, name))
                        .map(|target| pure.contains(&target))
                        .unwrap_or(false)
                }
                _ => true,
            });
            if !is_clean {
                pure.remove(&idx);
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
    pure
}

fn is_inlinable_leaf(mf: &MirFunction) -> bool {
    if mf.insts.is_empty() || mf.insts.len() > INLINE_MAX_INSTS || mf.agg_slots > 0 || !mf.strings.is_empty() {
        return false;
    }
    mf.insts.iter().all(|inst| {
        !matches!(
            inst,
            MirInst::Call { .. }
                | MirInst::PtrOp(_)
                | MirInst::SysCall { .. }
                | MirInst::VecOp(_)
                | MirInst::PrintStr { .. }
                | MirInst::LoadByteSlice { .. }
                | MirInst::StackLoad { .. }
                | MirInst::StackStore { .. }
                | MirInst::FloatOp(_)
                | MirInst::LoadImm64 { .. }
                | MirInst::LoadParam64 { .. }
                | MirInst::BinOp64 { .. }
                | MirInst::IntCvt { .. }
                | MirInst::StackLoad64 { .. }
                | MirInst::StackStore64 { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::AtomicOp(_)
                | MirInst::InlineAsm { .. }
        )
    })
}

fn max_vreg_and_label(insts: &[MirInst], call_args_pool: &[CallArgEntry]) -> (u16, u16) {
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
            } => {
                max_r = max_r.max(dst);
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if !entry.is_ptr() {
                        max_r = max_r.max(entry.reg_or_slot);
                    }
                }
            }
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
                crate::mir::MirPtrOp::LoadFromPtrBytes { dst, .. }
                | crate::mir::MirPtrOp::LoadFloatFromPtr { dst, .. }
                | crate::mir::MirPtrOp::StackLoadBytes { dst, .. }
                | crate::mir::MirPtrOp::PtrToInt { dst, .. } => {
                    max_r = max_r.max(dst);
                }
                crate::mir::MirPtrOp::StoreToPtrBytes { src, .. }
                | crate::mir::MirPtrOp::StoreFloatToPtr { src, .. }
                | crate::mir::MirPtrOp::StackStoreBytes { src, .. }
                | crate::mir::MirPtrOp::PtrFromInt { addr_reg: src, .. } => {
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
                MirVecOp::GetSlots { index_reg, .. }
                | MirVecOp::SetSlots { index_reg, .. } => max_r = max_r.max(index_reg),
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
            MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => max_r = max_r.max(dst),
            MirInst::BinOp64 { dst, lhs, rhs, .. } => max_r = max_r.max(dst).max(lhs).max(rhs),
            MirInst::IntCvt { dst, src, .. } => max_r = max_r.max(dst).max(src),
            MirInst::StackLoad64 { dst, index_reg, .. } => max_r = max_r.max(dst).max(index_reg),
            MirInst::StackStore64 { index_reg, src, .. } => max_r = max_r.max(index_reg).max(src),
            MirInst::PrintInt64 { src, .. } => max_r = max_r.max(src),
            MirInst::AtomicOp(aop) => match aop {
                crate::mir::MirAtomicOp::Load { dst, .. } => max_r = max_r.max(dst),
                crate::mir::MirAtomicOp::Store { val_reg, .. } => max_r = max_r.max(val_reg),
                crate::mir::MirAtomicOp::Swap { dst, val_reg, .. }
                | crate::mir::MirAtomicOp::Rmw { dst_old: dst, val_reg, .. } => {
                    max_r = max_r.max(dst).max(val_reg);
                }
                crate::mir::MirAtomicOp::Cas { dst_old, dst_ok, expected_reg, new_reg, .. } => {
                    max_r = max_r.max(dst_old).max(dst_ok).max(expected_reg).max(new_reg);
                }
                crate::mir::MirAtomicOp::Fence { .. } => {}
            },
            MirInst::InlineAsm { .. } => {}
        }
    }
    (max_r, max_l)
}

fn try_inline_leaf_calls(
    caller_idx: usize,
    caller: &MirFunction,
    snapshot: &[MirFunction],
    module: &MirModule,
    inlined_count: &mut usize,
) -> Vec<MirInst> {
    let (mut cur_max_reg, mut cur_max_lbl) =
        max_vreg_and_label(&caller.insts, &caller.call_args_pool);
    let mut out = Vec::with_capacity(caller.insts.len() + 32);

    for &inst in &caller.insts {
        let MirInst::Call {
            dst: call_dst,
            callee_idx,
            arg_start,
            arg_count,
            ..
        } = inst
        else {
            out.push(inst);
            continue;
        };
        let call_args = caller.call_args(arg_start, arg_count);
        if call_args.iter().any(|e| e.is_ptr()) {
            out.push(inst);
            continue;
        }

        let Some(cname) = caller.callees.get(callee_idx as usize) else {
            out.push(inst);
            continue;
        };
        let Some(target_idx) = MirVm::resolve_callee_index(module, cname) else {
            out.push(inst);
            continue;
        };
        if target_idx == caller_idx || !is_inlinable_leaf(&snapshot[target_idx]) {
            out.push(inst);
            continue;
        }

        let callee = &snapshot[target_idx];
        let (callee_max_reg, callee_max_lbl) =
            max_vreg_and_label(&callee.insts, &callee.call_args_pool);
        let next_reg_ceil = (cur_max_reg as usize) + 1 + (callee_max_reg as usize) + 1;
        if next_reg_ceil > MAX_SAFE_VREG {
            out.push(inst);
            continue;
        }

        let reg_bias = cur_max_reg.saturating_add(1);
        let lbl_bias = cur_max_lbl.saturating_add(1);
        let exit_lbl = lbl_bias.saturating_add(callee_max_lbl).saturating_add(1);

        for &c_inst in &callee.insts {
            match c_inst {
                MirInst::LoadImm { dst, imm } => out.push(MirInst::LoadImm {
                    dst: dst + reg_bias,
                    imm,
                }),
                MirInst::LoadParam { dst, param_idx } => {
                    if let Some(entry) = call_args.get(param_idx as usize) {
                        out.push(MirInst::MoveReg {
                            dst: dst + reg_bias,
                            src: entry.reg_or_slot,
                        });
                    } else {
                        out.push(MirInst::LoadImm {
                            dst: dst + reg_bias,
                            imm: 0,
                        });
                    }
                }
                MirInst::MoveReg { dst, src } => out.push(MirInst::MoveReg {
                    dst: dst + reg_bias,
                    src: src + reg_bias,
                }),
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => out.push(MirInst::Select {
                    dst: dst + reg_bias,
                    cond_reg: cond_reg + reg_bias,
                    true_val: true_val + reg_bias,
                    false_val: false_val + reg_bias,
                }),
                MirInst::SliceLen { dst, src } => out.push(MirInst::SliceLen {
                    dst: dst + reg_bias,
                    src: src + reg_bias,
                }),
                MirInst::SliceLoadByte { dst, slice, index } => out.push(MirInst::SliceLoadByte {
                    dst: dst + reg_bias,
                    slice: slice + reg_bias,
                    index: index + reg_bias,
                }),
                MirInst::BinOp { op, dst, lhs, rhs } => out.push(MirInst::BinOp {
                    op,
                    dst: dst + reg_bias,
                    lhs: lhs + reg_bias,
                    rhs: rhs + reg_bias,
                }),
                MirInst::PrintInt { src, newline } => out.push(MirInst::PrintInt {
                    src: src + reg_bias,
                    newline,
                }),
                MirInst::Label(l) => out.push(MirInst::Label(l + lbl_bias)),
                MirInst::Jump(l) => out.push(MirInst::Jump(l + lbl_bias)),
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                } => out.push(MirInst::JumpIfZero {
                    cond_reg: cond_reg + reg_bias,
                    target_label: target_label + lbl_bias,
                }),
                MirInst::Ret { src } => {
                    out.push(MirInst::MoveReg {
                        dst: call_dst,
                        src: src + reg_bias,
                    });
                    out.push(MirInst::Jump(exit_lbl));
                }
                _ => {}
            }
        }
        out.push(MirInst::Label(exit_lbl));

        cur_max_reg = reg_bias.saturating_add(callee_max_reg);
        cur_max_lbl = exit_lbl;
        *inlined_count += 1;
    }

    out
}

fn fold_ctfe_calls(
    caller: &MirFunction,
    snapshot: &[MirFunction],
    module: &MirModule,
    pure_fns: &HashSet<usize>,
    ctfe_hits: &mut usize,
) -> Vec<MirInst> {
    let (max_r, _) = max_vreg_and_label(&caller.insts, &caller.call_args_pool);
    let mut consts = FlatEpochTable::<i32>::with_capacity((max_r as usize).saturating_add(16));
    let mut out = Vec::with_capacity(caller.insts.len());

    for &inst in &caller.insts {
        match inst {
            MirInst::Label(_) | MirInst::Jump(_) => {
                consts.clear();
                out.push(inst);
            }
            MirInst::LoadImm { dst, imm } => {
                consts.insert(dst, imm);
                out.push(inst);
            }
            MirInst::MoveReg { dst, src } => {
                if let Some(v) = consts.get(src) {
                    consts.insert(dst, v);
                } else {
                    consts.remove(dst);
                }
                out.push(inst);
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                if let (Some(lv), Some(rv)) = (consts.get(lhs), consts.get(rhs)) {
                    let v = MirVm::eval_binop(op, lv, rv);
                    consts.insert(dst, v);
                } else {
                    consts.remove(dst);
                }
                out.push(inst);
            }
            MirInst::Call {
                dst,
                callee_idx,
                arg_start,
                arg_count,
                ..
            } => {
                let entries = caller.call_args(arg_start, arg_count);
                let mut const_args = Vec::with_capacity(entries.len());
                let mut all_const = true;
                for entry in entries {
                    if entry.is_ptr() {
                        all_const = false;
                        break;
                    }
                    if let Some(cv) = consts.get(entry.reg_or_slot) {
                        const_args.push(cv);
                    } else {
                        all_const = false;
                        break;
                    }
                }

                if all_const {
                    if let Some(cname) = caller.callees.get(callee_idx as usize) {
                        if let Some(target_idx) = MirVm::resolve_callee_index(module, cname) {
                            if pure_fns.contains(&target_idx) {
                                let mut steps = CTFE_STEP_BUDGET;
                                if let Some(val) = eval_pure_fn_ctfe(
                                    snapshot,
                                    module,
                                    pure_fns,
                                    target_idx,
                                    &const_args,
                                    &mut steps,
                                    0,
                                ) {
                                    consts.insert(dst, val);
                                    out.push(MirInst::LoadImm { dst, imm: val });
                                    *ctfe_hits += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }

                consts.remove(dst);
                out.push(inst);
            }
            MirInst::LoadParam { dst, .. }
            | MirInst::LoadByteSlice { dst, .. }
            | MirInst::SliceLen { dst, .. }
            | MirInst::SliceLoadByte { dst, .. }
            | MirInst::StackLoad { dst, .. }
            | MirInst::Select { dst, .. }
            | MirInst::VecOp(
                MirVecOp::Get { dst, .. }
                | MirVecOp::GetUnchecked { dst, .. }
                | MirVecOp::GetSlotField { dst, .. }
                | MirVecOp::GetByte { dst, .. },
            )
            | MirInst::SysCall { dst, .. } => {
                consts.remove(dst);
                out.push(inst);
            }
            MirInst::FloatOp(fop) => {
                if let Some(dst) = float_op_gp_dst(fop) {
                    consts.remove(dst);
                }
                out.push(inst);
            }
            MirInst::InlineAsm { .. } => {
                consts.clear();
                out.push(inst);
            }
            other => {
                for d in super::a3_opt::wave_a3_defs_uses(other).0.into_iter().flatten() {
                    consts.remove(d);
                }
                out.push(other);
            }
        }
    }

    out
}

fn eval_pure_fn_ctfe(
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
    let mut regs = vec![0i32; (max_r as usize) + 1];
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
            MirInst::LoadImm { dst, imm } => regs[dst as usize] = imm,
            MirInst::LoadParam { dst, param_idx } => {
                regs[dst as usize] = args.get(param_idx as usize).copied().unwrap_or(0);
            }
            MirInst::MoveReg { dst, src } => regs[dst as usize] = regs[src as usize],
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => {
                regs[dst as usize] = if regs[cond_reg as usize] != 0 {
                    regs[true_val as usize]
                } else {
                    regs[false_val as usize]
                };
            }
            MirInst::BinOp { op, dst, lhs, rhs } => {
                regs[dst as usize] =
                    MirVm::eval_binop(op, regs[lhs as usize], regs[rhs as usize]);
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
