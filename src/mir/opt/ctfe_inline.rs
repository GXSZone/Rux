//! # DP4 `mir::ctfe_inline` — Inter-Procedural Small-Function Inlining & Compile-Time Const Evaluation
//!
//! Performs module-level pure-function discovery, bounded compile-time function evaluation (CTFE)
//! on constant-argument call sites (including recursive pure functions such as `fib_rec(10)`),
//! and register-safe leaf-function inlining before re-running intraprocedural fixed-point optimization.

use super::ctfe_eval::{eval_pure_fn_ctfe, max_vreg_and_label};
use super::flat::FlatEpochTable;
use super::float_fold::float_op_gp_dst;
use crate::core::cold_meta::InlineHint;
use crate::mir::opt::{MirOptStats, MirOptimizer};
use crate::mir::vm::MirVm;
use crate::mir::{MirFunction, MirInst, MirIntrinsicOp, MirModule, MirVecOp};
use std::collections::HashSet;

const CTFE_STEP_BUDGET: usize = 20_000;
const INLINE_MAX_ROUNDS: usize = 3;
const INLINE_LEAF_INSTS_COLD: usize = 72;
const INLINE_LEAF_INSTS_HOT: usize = 120;
const INLINE_LEAF_INSTS_ALWAYS: usize = 512;
const INLINE_LOOP_CALLEE_MAX_INSTS: usize = 48;
const MAX_INLINE_GROWTH_PER_FN: usize = 1_200;
const MAX_INLINE_TOTAL_FN_INSTS: usize = 4_000;
const MAX_SAFE_VREG: usize = 16_384;

pub(in crate::mir) fn optimize_mir_module(module: &mut MirModule) {
    if module.functions.len() <= 1 && !has_self_calls(module) {
        return;
    }

    let initial_lens: Vec<usize> = module.functions.iter().map(|f| f.insts.len()).collect();

    // Phase 1: Multi-round cost-model inlining (up to 3 rounds for recursive/layered leaf expansion)
    for _round in 0..INLINE_MAX_ROUNDS {
        let snapshot: Vec<MirFunction> = module.functions.clone();
        let call_counts = compute_callee_call_counts(&snapshot, module);
        let mut any_inlined = false;

        for caller_idx in 0..module.functions.len() {
            let growth_cap = initial_lens[caller_idx]
                .saturating_add(MAX_INLINE_GROWTH_PER_FN)
                .min(MAX_INLINE_TOTAL_FN_INSTS);
            let mut caller_agg_slots = module.functions[caller_idx].agg_slots;
            let mut inlined_count = 0usize;
            let new_insts = try_inline_leaf_calls(
                caller_idx,
                &module.functions[caller_idx],
                &snapshot,
                module,
                &call_counts,
                growth_cap,
                &mut caller_agg_slots,
                &mut inlined_count,
            );
            if inlined_count > 0 {
                any_inlined = true;
                module.functions[caller_idx].agg_slots = caller_agg_slots;
                let prev_raw = module.functions[caller_idx].opt_stats.raw_inst_count;
                let prev_inlined = module.functions[caller_idx].opt_stats.inlined_calls;
                let mut fconsts = std::mem::take(&mut module.functions[caller_idx].float_consts);
                let mut asms = std::mem::take(&mut module.functions[caller_idx].inline_asms);
                let mut call_pool = std::mem::take(&mut module.functions[caller_idx].call_args_pool);
                let ptr_offs = std::mem::take(&mut module.functions[caller_idx].ptr_offsets);
                let (opt_insts, mut new_stats) = MirOptimizer::optimize_with_pools_and_slots(
                    &new_insts,
                    &mut fconsts,
                    &mut asms,
                    &mut call_pool,
                    &ptr_offs,
                    &mut module.functions[caller_idx].agg_slots,
                );
                new_stats.raw_inst_count = prev_raw;
                new_stats.inlined_calls = prev_inlined + inlined_count;
                module.functions[caller_idx].float_consts = fconsts;
                module.functions[caller_idx].inline_asms = asms;
                module.functions[caller_idx].call_args_pool = call_pool;
                module.functions[caller_idx].ptr_offsets = ptr_offs;
                module.functions[caller_idx].insts = opt_insts;
                module.functions[caller_idx].opt_stats = new_stats;
            }
        }
        if !any_inlined {
            break;
        }
    }

    let pure_fns = compute_pure_functions(module);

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
            let (opt_insts, mut new_stats) = MirOptimizer::optimize_with_pools_and_slots(
                &folded_insts,
                &mut fconsts,
                &mut asms,
                &mut call_pool,
                &ptr_offs,
                &mut module.functions[caller_idx].agg_slots,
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

fn compute_callee_call_counts(functions: &[MirFunction], module: &MirModule) -> Vec<usize> {
    let mut counts = vec![0usize; functions.len()];
    for mf in functions {
        for &inst in &mf.insts {
            if let MirInst::Call { callee_idx, .. } = inst {
                if let Some(cname) = mf.callees.get(callee_idx as usize) {
                    if let Some(target_idx) = MirVm::resolve_callee_index(module, cname) {
                        if let Some(c) = counts.get_mut(target_idx) {
                            *c += 1;
                        }
                    }
                }
            }
        }
    }
    counts
}

fn collect_loop_ranges(insts: &[MirInst]) -> Vec<(usize, usize)> {
    let mut max_l = 0u16;
    for &inst in insts {
        match inst {
            MirInst::Label(l) | MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                max_l = max_l.max(l);
            }
            _ => {}
        }
    }
    let mut lbl_pos = vec![usize::MAX; max_l as usize + 1];
    let mut loops = Vec::new();
    for (idx, &inst) in insts.iter().enumerate() {
        match inst {
            MirInst::Label(l) => lbl_pos[l as usize] = idx,
            MirInst::Jump(l) | MirInst::JumpIfZero { target_label: l, .. } => {
                let target = lbl_pos[l as usize];
                if target <= idx {
                    loops.push((target, idx));
                }
            }
            _ => {}
        }
    }
    loops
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
                | MirInst::LoadParam64 { .. }
                | MirInst::StackLoad64 { .. }
                | MirInst::StackStore64 { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::AtomicOp(_)
                | MirInst::Intrinsic(_)
                | MirInst::StdRt { .. }
                | MirInst::FnAddr { .. }
                | MirInst::VTableAddr { .. }
                | MirInst::VTableLoadMethod { .. }
                | MirInst::CallIndirect { .. }
                | MirInst::CallExtern { .. }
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

fn is_inlinable_leaf(
    mf: &MirFunction,
    in_loop: bool,
    static_call_count: usize,
) -> bool {
    if mf.inline_hint == InlineHint::Never || mf.is_cold {
        return false;
    }
    let is_always = mf.inline_hint == InlineHint::Always;
    if mf.insts.is_empty() || !mf.strings.is_empty() {
        return false;
    }
    if (!is_always && mf.agg_slots > 0) || mf.agg_slots > 16 {
        return false;
    }
    let callee_has_loop = !collect_loop_ranges(&mf.insts).is_empty();
    let max_len = if is_always {
        INLINE_LEAF_INSTS_ALWAYS
    } else if callee_has_loop {
        if in_loop {
            INLINE_LOOP_CALLEE_MAX_INSTS
        } else {
            36
        }
    } else if in_loop || static_call_count <= 1 {
        INLINE_LEAF_INSTS_HOT
    } else {
        INLINE_LEAF_INSTS_COLD
    };
    if mf.insts.len() > max_len {
        return false;
    }
    mf.insts.iter().all(|inst| {
        !matches!(
            inst,
            MirInst::Call { .. }
                | MirInst::FnAddr { .. }
                | MirInst::VTableAddr { .. }
                | MirInst::VTableLoadMethod { .. }
                | MirInst::CallIndirect { .. }
                | MirInst::CallExtern { .. }
                | MirInst::PtrOp(_)
                | MirInst::SysCall { .. }
                | MirInst::VecOp(_)
                | MirInst::PrintStr { .. }
                | MirInst::LoadByteSlice { .. }
                | MirInst::FloatOp(_)
                | MirInst::AtomicOp(_)
                | MirInst::StdRt { .. }
                | MirInst::InlineAsm { .. }
        ) && (is_always
            || !matches!(
                inst,
                MirInst::StackLoad { .. }
                    | MirInst::StackStore { .. }
                    | MirInst::StackLoad64 { .. }
                    | MirInst::StackStore64 { .. }
            ))
    })
}

fn try_inline_leaf_calls(
    caller_idx: usize,
    caller: &MirFunction,
    snapshot: &[MirFunction],
    module: &MirModule,
    call_counts: &[usize],
    growth_cap: usize,
    caller_agg_slots: &mut usize,
    inlined_count: &mut usize,
) -> Vec<MirInst> {
    let (mut cur_max_reg, mut cur_max_lbl) =
        max_vreg_and_label(&caller.insts, &caller.call_args_pool);
    let caller_loops = collect_loop_ranges(&caller.insts);
    let mut out = Vec::with_capacity(caller.insts.len() + 32);
    let mut projected_len = caller.insts.len();

    for (inst_pos, &inst) in caller.insts.iter().enumerate() {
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
        if call_args.iter().any(|e| e.is_ptr() || e.is_fp()) {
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
        let in_loop = caller_loops
            .iter()
            .any(|&(ls, le)| inst_pos >= ls && inst_pos <= le);
        let static_calls = call_counts.get(target_idx).copied().unwrap_or(2);
        if target_idx == caller_idx
            || !is_inlinable_leaf(&snapshot[target_idx], in_loop, static_calls)
        {
            out.push(inst);
            continue;
        }

        let callee = &snapshot[target_idx];
        let param64_safe = callee.insts.iter().all(|c| match c {
            MirInst::LoadParam64 { param_idx, .. } => call_args
                .get(*param_idx as usize)
                .is_none_or(|e| e.is_wide64()),
            _ => true,
        });
        if !param64_safe {
            out.push(inst);
            continue;
        }

        let effective_cap = if callee.inline_hint == InlineHint::Always {
            MAX_INLINE_TOTAL_FN_INSTS
        } else {
            growth_cap
        };
        let new_projected = projected_len.saturating_add(callee.insts.len());
        if new_projected > effective_cap {
            out.push(inst);
            continue;
        }

        let (callee_max_reg, callee_max_lbl) =
            max_vreg_and_label(&callee.insts, &callee.call_args_pool);
        let next_reg_ceil = (cur_max_reg as usize) + 1 + (callee_max_reg as usize) + 1;
        if next_reg_ceil > MAX_SAFE_VREG {
            out.push(inst);
            continue;
        }
        let next_agg_slots = (*caller_agg_slots).saturating_add(callee.agg_slots);
        let agg_cap = if callee.inline_hint == InlineHint::Always {
            128
        } else {
            64
        };
        if callee.agg_slots > 0 && next_agg_slots > agg_cap {
            out.push(inst);
            continue;
        }

        let slot_bias = (*caller_agg_slots) as u16;
        *caller_agg_slots = next_agg_slots;
        let reg_bias = cur_max_reg.saturating_add(1);
        let lbl_bias = cur_max_lbl.saturating_add(1);
        let exit_lbl = lbl_bias.saturating_add(callee_max_lbl).saturating_add(1);

        for &c_inst in &callee.insts {
            match c_inst {
                MirInst::LoadImm { dst, imm } => out.push(MirInst::LoadImm {
                    dst: dst + reg_bias,
                    imm,
                }),
                MirInst::LoadImm64 { dst, lo, hi } => out.push(MirInst::LoadImm64 {
                    dst: dst + reg_bias,
                    lo,
                    hi,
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
                MirInst::LoadParam64 { dst, param_idx } => {
                    if let Some(entry) = call_args.get(param_idx as usize) {
                        out.push(MirInst::MoveReg {
                            dst: dst + reg_bias,
                            src: entry.reg_or_slot,
                        });
                    } else {
                        out.push(MirInst::LoadImm64 {
                            dst: dst + reg_bias,
                            lo: 0,
                            hi: 0,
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
                MirInst::BinOp64 { op, dst, lhs, rhs } => out.push(MirInst::BinOp64 {
                    op,
                    dst: dst + reg_bias,
                    lhs: lhs + reg_bias,
                    rhs: rhs + reg_bias,
                }),
                MirInst::IntCvt {
                    dst,
                    src,
                    src_bits,
                    dst_bits,
                    signed,
                } => out.push(MirInst::IntCvt {
                    dst: dst + reg_bias,
                    src: src + reg_bias,
                    src_bits,
                    dst_bits,
                    signed,
                }),
                MirInst::PrintInt { src, newline } => out.push(MirInst::PrintInt {
                    src: src + reg_bias,
                    newline,
                }),
                MirInst::PrintInt64 {
                    src,
                    signed,
                    newline,
                } => out.push(MirInst::PrintInt64 {
                    src: src + reg_bias,
                    signed,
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
                MirInst::StackLoad {
                    dst,
                    base_slot,
                    index_reg,
                    has_index,
                } => out.push(MirInst::StackLoad {
                    dst: dst + reg_bias,
                    base_slot: base_slot + slot_bias,
                    index_reg: if has_index { index_reg + reg_bias } else { 0 },
                    has_index,
                }),
                MirInst::StackStore {
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                } => out.push(MirInst::StackStore {
                    base_slot: base_slot + slot_bias,
                    index_reg: if has_index { index_reg + reg_bias } else { 0 },
                    has_index,
                    src: src + reg_bias,
                }),
                MirInst::StackLoad64 {
                    dst,
                    base_slot,
                    index_reg,
                    has_index,
                } => out.push(MirInst::StackLoad64 {
                    dst: dst + reg_bias,
                    base_slot: base_slot + slot_bias,
                    index_reg: if has_index { index_reg + reg_bias } else { 0 },
                    has_index,
                }),
                MirInst::StackStore64 {
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                } => out.push(MirInst::StackStore64 {
                    base_slot: base_slot + slot_bias,
                    index_reg: if has_index { index_reg + reg_bias } else { 0 },
                    has_index,
                    src: src + reg_bias,
                }),
                MirInst::Intrinsic(mut iop) => {
                    iop.rewrite_vregs(true, |r| r + reg_bias);
                    match &mut iop {
                        MirIntrinsicOp::MemCopy {
                            dst_ptr_slot,
                            src_ptr_slot,
                            ..
                        } => {
                            *dst_ptr_slot += slot_bias;
                            *src_ptr_slot += slot_bias;
                        }
                        MirIntrinsicOp::MemWriteBytes { dst_ptr_slot, .. } => {
                            *dst_ptr_slot += slot_bias;
                        }
                        MirIntrinsicOp::BitOp { .. }
                        | MirIntrinsicOp::BlackBox { .. }
                        | MirIntrinsicOp::Abort => {}
                    }
                    out.push(MirInst::Intrinsic(iop));
                }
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
        projected_len = new_projected;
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
            | MirInst::CallIndirect { dst, .. }
            | MirInst::CallExtern { dst, .. }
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
            MirInst::Intrinsic(iop) => {
                if matches!(
                    iop,
                    MirIntrinsicOp::MemCopy { .. }
                        | MirIntrinsicOp::MemWriteBytes { .. }
                        | MirIntrinsicOp::Abort
                ) {
                    consts.clear();
                } else if let Some(d) = iop.dst_vreg() {
                    consts.remove(d);
                }
                out.push(inst);
            }
            MirInst::StdRt { op, dst, .. } => {
                if matches!(
                    op,
                    crate::mir::StdRtOp::PanicAbort
                        | crate::mir::StdRtOp::UnwindRaise
                        | crate::mir::StdRtOp::CatchUnwind
                ) {
                    consts.clear();
                } else if let Some(d) = op.dst_vreg(dst) {
                    consts.remove(d);
                }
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
