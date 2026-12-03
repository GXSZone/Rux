//! 64-bit scalar GP instruction lowering (`LoadImm64`, `BinOp64`, `IntCvt`, `LoadParam64`,
//! `StackLoad64`, `StackStore64`, `PrintInt64`) for `isa::x86_64`.

use super::enc::{
    emit_call_rel32, emit_load_rbp, emit_load_rbp64, emit_mov_reg_imm32, emit_mov_reg_imm64,
    emit_mov_rr32, emit_mov_rr64, emit_store_rbp, emit_store_rbp64, load_vreg_wide, spill_disp,
    store_vreg_wide, PhysReg, EAX, ECX,
};
use super::fp::{
    self, emit_sysv_call_restore_xmms, emit_sysv_call_save_xmms, FrameLayout, ParamAbiTable,
    ParamSlotLoc,
};
use crate::core::cold_meta::AsmDir;
use crate::core::{AbiKind, BinaryOp};
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, MirAsmSpec, MirAtomicOp, MirFloatOp, MirInst,
    MirIntrinsicOp, MirPtrOp, MirVecOp, SysIntrinsic,
};
use std::collections::{HashMap, HashSet};

/// Visits all GP virtual register reads and definitions of a single MIR instruction.
pub(super) fn visit_inst_vregs(
    inst: MirInst,
    fp_vregs: &HashMap<u16, bool>,
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
    mut on_read: impl FnMut(u16),
    mut on_def: impl FnMut(u16),
) {
    match inst {
        MirInst::LoadImm { dst, .. }
        | MirInst::LoadParam { dst, .. }
        | MirInst::LoadByteSlice { dst, .. } => on_def(dst),
        MirInst::MoveReg { dst, src } => {
            if !fp_vregs.contains_key(&dst) && !fp_vregs.contains_key(&src) {
                on_read(src);
                on_def(dst);
            }
        }
        MirInst::Select {
            dst,
            cond_reg,
            true_val,
            false_val,
        } => {
            on_read(cond_reg);
            if !fp_vregs.contains_key(&dst)
                && !fp_vregs.contains_key(&true_val)
                && !fp_vregs.contains_key(&false_val)
            {
                on_read(true_val);
                on_read(false_val);
                on_def(dst);
            }
        }
        MirInst::SliceLen { dst, src } => {
            on_read(src);
            on_def(dst);
        }
        MirInst::SliceLoadByte { dst, slice, index } => {
            on_read(slice);
            on_read(index);
            on_def(dst);
        }
        MirInst::BinOp { dst, lhs, rhs, .. } => {
            on_read(lhs);
            on_read(rhs);
            on_def(dst);
        }
        MirInst::StackLoad {
            dst,
            index_reg,
            has_index,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_def(dst);
        }
        MirInst::StackStore {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_read(src);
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
            for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                if !entry.is_stack_slot() && !fp_vregs.contains_key(&entry.reg_or_slot) {
                    on_read(entry.reg_or_slot);
                }
            }
            if !fp_vregs.contains_key(&dst) {
                on_def(dst);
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
            | MirPtrOp::AddrOfVecElem { index_reg, .. }
            | MirPtrOp::OffsetBytes {
                index_reg,
                has_index: true,
                ..
            }
            | MirPtrOp::StoreToPtrBytes { src: index_reg, .. }
            | MirPtrOp::StackStoreBytes { src: index_reg, .. }
            | MirPtrOp::PtrFromInt {
                addr_reg: index_reg,
                ..
            } => on_read(index_reg),
            MirPtrOp::LoadFromPtrBytes { dst, .. }
            | MirPtrOp::StackLoadBytes { dst, .. }
            | MirPtrOp::PtrToInt { dst, .. } => on_def(dst),
            _ => {}
        },
        MirInst::SysCall { dst, op } => {
            match op {
                SysIntrinsic::FsReadByte { index_reg, .. } => on_read(index_reg),
                SysIntrinsic::OsAllocPage { size_reg } => on_read(size_reg),
                SysIntrinsic::CliArgAt { idx_reg, .. } => on_read(idx_reg),
                SysIntrinsic::FsWrite { .. }
                | SysIntrinsic::FsSize { .. }
                | SysIntrinsic::FsReadAll { .. }
                | SysIntrinsic::CliArgCount { .. }
                | SysIntrinsic::AssertFail { .. } => {}
            }
            on_def(dst);
        }
        MirInst::VecOp(vop) => match vop {
            MirVecOp::Init { .. }
            | MirVecOp::InitStaticStr { .. }
            | MirVecOp::PopOption { .. }
            | MirVecOp::PushSlots { .. }
            | MirVecOp::PrintDynStr { .. }
            | MirVecOp::AllocZero { .. }
            | MirVecOp::Free { .. } => {}
            MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                on_read(val_reg)
            }
            MirVecOp::Get { dst, index_reg, .. }
            | MirVecOp::GetUnchecked { dst, index_reg, .. }
            | MirVecOp::GetSlotField { dst, index_reg, .. }
            | MirVecOp::GetByte { dst, index_reg, .. } => {
                on_read(index_reg);
                on_def(dst);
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
            } => {
                on_read(index_reg);
                on_read(val_reg);
            }
            MirVecOp::GetSlots { index_reg, .. } | MirVecOp::SetSlots { index_reg, .. } => {
                on_read(index_reg);
            }
        },
        MirInst::PrintInt { src, .. } => on_read(src),
        MirInst::Ret { src } => {
            if !fp_vregs.contains_key(&src) {
                on_read(src);
            }
        }
        MirInst::JumpIfZero { cond_reg, .. } => on_read(cond_reg),
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::Cmp { dst, .. } => on_def(dst),
            MirFloatOp::Cvt { kind, dst, src } => {
                if !fp::cvt_src_is_float(kind) {
                    on_read(src);
                }
                if fp::cvt_dst_float_kind(kind).is_none() {
                    on_def(dst);
                }
            }
            MirFloatOp::StackLoad {
                index_reg,
                has_index: true,
                ..
            }
            | MirFloatOp::StackStore {
                index_reg,
                has_index: true,
                ..
            } => on_read(index_reg),
            _ => {}
        },
        MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::Jump(_) => {}
        MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => on_def(dst),
        MirInst::BinOp64 { dst, lhs, rhs, .. } => {
            on_read(lhs);
            on_read(rhs);
            on_def(dst);
        }
        MirInst::IntCvt { dst, src, .. } => {
            on_read(src);
            on_def(dst);
        }
        MirInst::StackLoad64 {
            dst,
            index_reg,
            has_index,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_def(dst);
        }
        MirInst::StackStore64 {
            index_reg,
            has_index,
            src,
            ..
        } => {
            if has_index {
                on_read(index_reg);
            }
            on_read(src);
        }
        MirInst::PrintInt64 { src, .. } => on_read(src),
        MirInst::AtomicOp(aop) => match aop {
            MirAtomicOp::Load { dst, .. } => on_def(dst),
            MirAtomicOp::Store { val_reg, .. } => on_read(val_reg),
            MirAtomicOp::Swap { dst, val_reg, .. }
            | MirAtomicOp::Rmw {
                dst_old: dst,
                val_reg,
                ..
            } => {
                on_read(val_reg);
                on_def(dst);
            }
            MirAtomicOp::Cas {
                dst_old,
                dst_ok,
                expected_reg,
                new_reg,
                ..
            } => {
                on_read(expected_reg);
                on_read(new_reg);
                on_def(dst_old);
                on_def(dst_ok);
            }
            MirAtomicOp::Fence { .. } => {}
        },
        MirInst::InlineAsm { spec_idx } => {
            if let Some(spec) = inline_asms.get(spec_idx as usize) {
                for op in &spec.operands {
                    if matches!(op.dir, AsmDir::In | AsmDir::InOut) {
                        on_read(op.vreg);
                    }
                    if matches!(op.dir, AsmDir::Out | AsmDir::LateOut | AsmDir::InOut) {
                        on_def(op.vreg);
                    }
                }
            }
        }
        MirInst::Intrinsic(iop) => {
            iop.visit_vregs(|r, is_def| if is_def { on_def(r) } else { on_read(r) })
        }
        MirInst::StdRt { op, dst, a, b, c } => {
            op.visit_vregs(dst, a, b, c, |r, is_def| {
                if is_def { on_def(r) } else { on_read(r) }
            })
        }
    }
}

pub(super) fn max_vreg_in(
    mir: &[MirInst],
    fp_vregs: &HashMap<u16, bool>,
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
) -> usize {
    let mut max_r = 0usize;
    let mut max_w = 0usize;
    for &inst in mir {
        visit_inst_vregs(
            inst,
            fp_vregs,
            inline_asms,
            call_args_pool,
            |r| max_r = max_r.max(r as usize),
            |d| max_w = max_w.max(d as usize),
        );
    }
    max_r.max(max_w)
}

/// Builds a direct stack-spill allocation plan for `-O0` compilation.
pub(super) fn build_spill_only_plan(
    mir: &[MirInst],
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
) -> RegAllocPlan {
    let has_calls = mir.iter().any(|inst| {
        matches!(
            inst,
            MirInst::Call { .. }
                | MirInst::CallIndirect { .. }
                | MirInst::CallExtern { .. }
                | MirInst::SysCall { .. }
                | MirInst::VecOp(
                    MirVecOp::Push { .. }
                        | MirVecOp::PushSlots { .. }
                        | MirVecOp::PushByte { .. }
                        | MirVecOp::PrintDynStr { .. }
                        | MirVecOp::AllocZero { .. }
                        | MirVecOp::Free { .. }
                )
                | MirInst::PrintInt { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::PrintStr { .. }
                | MirInst::FloatOp(MirFloatOp::Print { .. })
                | MirInst::StdRt { .. }
        )
    });

    let fp_vregs = fp::collect_fp_vregs(mir, call_args_pool);
    let wide_vregs = collect_wide_vregs(mir, call_args_pool);
    let has_64bit_vreg = !wide_vregs.is_empty();
    let mut fp_keys: Vec<u16> = fp_vregs.keys().copied().collect();
    fp_keys.sort_unstable();
    let mut fp_locations = HashMap::with_capacity(fp_keys.len());
    for (slot, vreg) in fp_keys.iter().enumerate() {
        fp_locations.insert(*vreg, RegLocation::Spill(slot as u16));
    }
    let fp_spill_slots = fp_keys.len();

    let max_vreg = max_vreg_in(mir, &fp_vregs, inline_asms, call_args_pool);
    let mut seen_use = vec![false; max_vreg + 1];
    let mut seen_def = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            &fp_vregs,
            inline_asms,
            call_args_pool,
            |r| seen_use[r as usize] = true,
            |d| seen_def[d as usize] = true,
        );
    }

    let mut locations = HashMap::new();
    let mut spill_slots = 0usize;
    for vreg in 0..=max_vreg {
        if !fp_vregs.contains_key(&(vreg as u16)) && (seen_use[vreg] || seen_def[vreg]) {
            locations.insert(vreg as u16, RegLocation::Spill(spill_slots as u16));
            spill_slots += 1;
        }
    }

    RegAllocPlan {
        has_calls,
        locations,
        used_pool_indices: Vec::new(),
        spill_slots,
        phys_assigned_count: 0,
        spilled_count: spill_slots,
        fp_locations,
        used_fp_pool_indices: Vec::new(),
        fp_spill_slots,
        fp_vregs,
        wide_vregs,
        has_64bit_vreg,
    }
}

/// Collects virtual registers read without any defining instruction (e.g. implicit unit `Ret { src: 0 }`).
pub(super) fn collect_undef_read_vregs(
    mir: &[MirInst],
    fp_vregs: &HashMap<u16, bool>,
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
) -> Vec<u16> {
    let max_vreg = max_vreg_in(mir, fp_vregs, inline_asms, call_args_pool);
    let mut defined = vec![false; max_vreg + 1];
    let mut read = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            fp_vregs,
            inline_asms,
            call_args_pool,
            |r| read[r as usize] = true,
            |d| defined[d as usize] = true,
        );
    }
    (0..=max_vreg)
        .filter(|&r| !fp_vregs.contains_key(&(r as u16)) && read[r] && !defined[r])
        .map(|r| r as u16)
        .collect()
}

pub(super) fn ensure_o2_ptr_vregs(
    mir: &[MirInst],
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
    plan: &mut RegAllocPlan,
) {
    let full_fp = fp::collect_fp_vregs(mir, call_args_pool);
    let mut fp_missing: Vec<(u16, bool)> = full_fp
        .into_iter()
        .filter(|(v, _)| !plan.fp_vregs.contains_key(v))
        .collect();
    fp_missing.sort_unstable_by_key(|(v, _)| *v);
    for (v, is_f64) in fp_missing {
        plan.fp_vregs.insert(v, is_f64);
        plan.locations.remove(&v);
        if !plan.fp_locations.contains_key(&v) {
            plan.fp_locations
                .insert(v, RegLocation::Spill(plan.fp_spill_slots as u16));
            plan.fp_spill_slots += 1;
        }
    }
    if plan.has_64bit_vreg || plan.spill_slots == 0 {
        for v in collect_wide_vregs(mir, call_args_pool) {
            if !plan.fp_vregs.contains_key(&v) && plan.wide_vregs.insert(v) {
                plan.has_64bit_vreg = true;
            }
        }
    }

    let max_vreg = max_vreg_in(mir, &plan.fp_vregs, inline_asms, call_args_pool);
    let mut seen_use = vec![false; max_vreg + 1];
    let mut seen_def = vec![false; max_vreg + 1];
    for &inst in mir {
        visit_inst_vregs(
            inst,
            &plan.fp_vregs,
            inline_asms,
            call_args_pool,
            |r| seen_use[r as usize] = true,
            |d| seen_def[d as usize] = true,
        );
    }
    for vreg in 0..=max_vreg {
        let v = vreg as u16;
        if (seen_use[vreg] || seen_def[vreg])
            && !plan.fp_vregs.contains_key(&v)
            && !plan.locations.contains_key(&v)
        {
            plan.locations
                .insert(v, RegLocation::Spill(plan.spill_slots as u16));
            plan.spill_slots += 1;
            plan.spilled_count += 1;
        }
    }
    if !inline_asms.is_empty() {
        let mut asm_vregs: Vec<u16> = Vec::new();
        for &inst in mir {
            if let MirInst::InlineAsm { spec_idx } = inst {
                if let Some(spec) = inline_asms.get(spec_idx as usize) {
                    for op in &spec.operands {
                        if !plan.fp_vregs.contains_key(&op.vreg) && !asm_vregs.contains(&op.vreg) {
                            asm_vregs.push(op.vreg);
                        }
                    }
                }
            }
        }
        // `LinearScanRegAlloc` ignores `InlineAsm` operands, so move them to dedicated spill slots
        // so live values in `Phys` registers are never clobbered across `asm!`.
        for v in asm_vregs {
            if !matches!(plan.locations.get(&v), Some(RegLocation::Spill(_))) {
                if matches!(plan.locations.get(&v), Some(RegLocation::Phys(_))) {
                    plan.phys_assigned_count = plan.phys_assigned_count.saturating_sub(1);
                }
                plan.locations
                    .insert(v, RegLocation::Spill(plan.spill_slots as u16));
                plan.spill_slots += 1;
                plan.spilled_count += 1;
            }
        }
    }
}

/// Scans `mir` to identify all 64-bit GP virtual registers (matching `LinearScanRegAlloc::collect_wide_vregs`).
pub(super) fn collect_wide_vregs(mir: &[MirInst], call_args_pool: &[CallArgEntry]) -> HashSet<u16> {
    let mut wide = HashSet::new();
    for &inst in mir {
        match inst {
            MirInst::LoadImm64 { dst, .. }
            | MirInst::LoadParam64 { dst, .. }
            | MirInst::StackLoad64 { dst, .. } => {
                wide.insert(dst);
            }
            MirInst::StackStore64 { src, .. } | MirInst::PrintInt64 { src, .. } => {
                wide.insert(src);
            }
            MirInst::Call {
                dst,
                arg_start,
                arg_count,
                ret_flags,
                ..
            }
            | MirInst::CallIndirect {
                dst,
                arg_start,
                arg_count,
                ret_flags,
                ..
            }
            | MirInst::CallExtern {
                dst,
                arg_start,
                arg_count,
                ret_flags,
                ..
            } => {
                if (ret_flags & (CallArgEntry::IS_FP | CallArgEntry::IS_PTR)) == 0
                    && (ret_flags & CallArgEntry::IS_WIDE64) != 0
                {
                    wide.insert(dst);
                }
                for entry in call_args_slice(call_args_pool, arg_start, arg_count) {
                    if entry.kind != CallArgEntry::KIND_C_ABI_SIG
                        && !entry.is_ptr()
                        && !entry.is_fp()
                        && entry.is_wide64()
                    {
                        wide.insert(entry.reg_or_slot);
                    }
                }
            }
            MirInst::BinOp64 { op, dst, lhs, rhs } => {
                wide.insert(lhs);
                wide.insert(rhs);
                if !matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::ULt
                        | BinaryOp::ULe
                        | BinaryOp::UGt
                        | BinaryOp::UGe
                ) {
                    wide.insert(dst);
                }
            }
            MirInst::IntCvt {
                dst,
                src,
                src_bits,
                dst_bits,
                ..
            } => {
                if src_bits == 64 {
                    wide.insert(src);
                }
                if dst_bits == 64 {
                    wide.insert(dst);
                }
            }
            MirInst::AtomicOp(aop) => match aop {
                MirAtomicOp::Load {
                    dst,
                    width_bytes: 8,
                    ..
                } => {
                    wide.insert(dst);
                }
                MirAtomicOp::Store {
                    val_reg,
                    width_bytes: 8,
                    ..
                } => {
                    wide.insert(val_reg);
                }
                MirAtomicOp::Swap {
                    dst,
                    val_reg,
                    width_bytes: 8,
                    ..
                }
                | MirAtomicOp::Rmw {
                    dst_old: dst,
                    val_reg,
                    width_bytes: 8,
                    ..
                } => {
                    wide.insert(dst);
                    wide.insert(val_reg);
                }
                MirAtomicOp::Cas {
                    dst_old,
                    dst_ok,
                    expected_reg,
                    new_reg,
                    width_bytes: 8,
                    ..
                } => {
                    wide.insert(dst_old);
                    wide.insert(dst_ok);
                    wide.insert(expected_reg);
                    wide.insert(new_reg);
                }
                _ => {}
            },
            MirInst::Intrinsic(iop) => match iop {
                MirIntrinsicOp::BitOp {
                    op,
                    is_64: true,
                    dst,
                    src,
                    ..
                } => {
                    wide.insert(src);
                    if matches!(
                        op,
                        BitIntrinsicKind::Bswap | BitIntrinsicKind::Rol | BitIntrinsicKind::Ror
                    ) {
                        wide.insert(dst);
                    }
                }
                MirIntrinsicOp::BlackBox {
                    dst,
                    src,
                    is_64: true,
                } => {
                    wide.insert(src);
                    wide.insert(dst);
                }
                _ => {}
            },
            MirInst::StdRt { op, dst, a, b, c } => {
                op.visit_vregs(dst, a, b, c, |r, _| { wide.insert(r); });
            }
            _ => {}
        }
    }
    if !wide.is_empty() {
        loop {
            let mut changed = false;
            for &inst in mir {
                if let MirInst::MoveReg { dst, src } = inst {
                    if wide.contains(&src) && wide.insert(dst) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    wide
}

pub(super) fn emit_wide_move_reg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst: u16,
    src: u16,
) {
    if dst == src {
        return;
    }
    let src_wide = plan.is_wide_vreg(src);
    let dst_wide = plan.is_wide_vreg(dst);
    let wide_frame = plan.has_64bit_vreg;
    match (plan.loc_of(dst), plan.loc_of(src)) {
        (RegLocation::Phys(d), RegLocation::Phys(s)) => {
            if src_wide {
                emit_mov_rr64(code, pool[d as usize], pool[s as usize]);
            } else {
                emit_mov_rr32(code, pool[d as usize], pool[s as usize]);
            }
        }
        (RegLocation::Phys(d), RegLocation::Spill(s)) => {
            let disp = spill_disp(cs_bytes, s, wide_frame);
            if src_wide {
                emit_load_rbp64(code, pool[d as usize], disp);
            } else {
                emit_load_rbp(code, pool[d as usize], disp);
            }
        }
        (RegLocation::Spill(d), RegLocation::Phys(s)) => {
            let ddisp = spill_disp(cs_bytes, d, wide_frame);
            if src_wide && dst_wide {
                emit_store_rbp64(code, ddisp, pool[s as usize]);
            } else if dst_wide {
                emit_mov_rr32(code, EAX, pool[s as usize]);
                emit_store_rbp64(code, ddisp, EAX);
            } else {
                emit_store_rbp(code, ddisp, pool[s as usize]);
            }
        }
        (RegLocation::Spill(d), RegLocation::Spill(s)) => {
            if d != s {
                let sdisp = spill_disp(cs_bytes, s, wide_frame);
                let ddisp = spill_disp(cs_bytes, d, wide_frame);
                if src_wide {
                    emit_load_rbp64(code, EAX, sdisp);
                } else {
                    emit_load_rbp(code, EAX, sdisp);
                }
                if dst_wide {
                    emit_store_rbp64(code, ddisp, EAX);
                } else {
                    emit_store_rbp(code, ddisp, EAX);
                }
            }
        }
    }
}

pub(super) fn emit_load_imm64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst: u16,
    lo: u32,
    hi: u32,
) {
    let imm = ((hi as u64) << 32) | (lo as u64);
    match plan.loc_of(dst) {
        RegLocation::Phys(idx) => emit_mov_reg_imm64(code, pool[idx as usize], imm),
        RegLocation::Spill(slot) => {
            emit_mov_reg_imm64(code, EAX, imm);
            let disp = spill_disp(cs_bytes, slot, plan.has_64bit_vreg);
            if plan.is_wide_vreg(dst) {
                emit_store_rbp64(code, disp, EAX);
            } else {
                emit_store_rbp(code, disp, EAX);
            }
        }
    }
}

pub(super) fn emit_binop64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    op: BinaryOp,
    dst: u16,
    lhs: u16,
    rhs: u16,
) {
    load_vreg_wide(code, plan, pool, cs_bytes, EAX, lhs);
    load_vreg_wide(code, plan, pool, cs_bytes, ECX, rhs);
    match op {
        BinaryOp::Add => code.extend_from_slice(&[0x48, 0x01, 0xC8]), // add rax, rcx
        BinaryOp::Sub => code.extend_from_slice(&[0x48, 0x29, 0xC8]), // sub rax, rcx
        BinaryOp::Mul => code.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]), // imul rax, rcx
        BinaryOp::Div => {
            // Safe 64-bit signed division: rhs == 0 -> 0; rhs == -1 -> neg rax (i64::MIN stays i64::MIN).
            code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]); // test rcx, rcx; jz .zero
            let jz_zero = code.len();
            code.extend_from_slice(&[0x48, 0x83, 0xF9, 0xFF, 0x74, 0x00]); // cmp rcx, -1; je .neg1
            let je_neg1 = code.len();
            code.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9, 0xEB, 0x00]); // cqo; idiv rcx; jmp .done
            let jmp_done1 = code.len();

            let neg1_pos = code.len();
            code[je_neg1 - 1] = (neg1_pos - je_neg1) as u8;
            code.extend_from_slice(&[0x48, 0xF7, 0xD8, 0xEB, 0x00]); // neg rax; jmp .done
            let jmp_done2 = code.len();

            let zero_pos = code.len();
            code[jz_zero - 1] = (zero_pos - jz_zero) as u8;
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax

            let done_pos = code.len();
            code[jmp_done1 - 1] = (done_pos - jmp_done1) as u8;
            code[jmp_done2 - 1] = (done_pos - jmp_done2) as u8;
        }
        BinaryOp::Rem => {
            code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]); // test rcx, rcx; jz .zero
            let jz_zero = code.len();
            code.extend_from_slice(&[0x48, 0x83, 0xF9, 0xFF, 0x74, 0x00]); // cmp rcx, -1; je .zero
            let je_zero = code.len();
            code.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9, 0x48, 0x89, 0xD0, 0xEB, 0x00]); // cqo; idiv rcx; mov rax, rdx; jmp .done
            let jmp_done = code.len();

            let zero_pos = code.len();
            code[jz_zero - 1] = (zero_pos - jz_zero) as u8;
            code[je_zero - 1] = (zero_pos - je_zero) as u8;
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax

            let done_pos = code.len();
            code[jmp_done - 1] = (done_pos - jmp_done) as u8;
        }
        BinaryOp::UDiv => {
            code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]); // test rcx, rcx; jz .zero
            let jz_zero = code.len();
            code.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1, 0xEB, 0x00]); // xor edx, edx; div rcx; jmp .done
            let jmp_done = code.len();

            let zero_pos = code.len();
            code[jz_zero - 1] = (zero_pos - jz_zero) as u8;
            code.extend_from_slice(&[0x31, 0xC0]);

            let done_pos = code.len();
            code[jmp_done - 1] = (done_pos - jmp_done) as u8;
        }
        BinaryOp::URem => {
            code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]); // test rcx, rcx; jz .zero
            let jz_zero = code.len();
            code.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1, 0x48, 0x89, 0xD0, 0xEB, 0x00]);
            let jmp_done = code.len();

            let zero_pos = code.len();
            code[jz_zero - 1] = (zero_pos - jz_zero) as u8;
            code.extend_from_slice(&[0x31, 0xC0]);

            let done_pos = code.len();
            code[jmp_done - 1] = (done_pos - jmp_done) as u8;
        }
        BinaryOp::BitAnd => code.extend_from_slice(&[0x48, 0x21, 0xC8]), // and rax, rcx
        BinaryOp::BitOr => code.extend_from_slice(&[0x48, 0x09, 0xC8]),  // or rax, rcx
        BinaryOp::BitXor => code.extend_from_slice(&[0x48, 0x31, 0xC8]), // xor rax, rcx
        BinaryOp::Shl => code.extend_from_slice(&[0x48, 0xD3, 0xE0]),    // shl rax, cl
        BinaryOp::Shr => code.extend_from_slice(&[0x48, 0xD3, 0xF8]),    // sar rax, cl
        BinaryOp::UShr => code.extend_from_slice(&[0x48, 0xD3, 0xE8]),   // shr rax, cl
        BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge
        | BinaryOp::ULt
        | BinaryOp::ULe
        | BinaryOp::UGt
        | BinaryOp::UGe => {
            let setcc = match op {
                BinaryOp::Eq => 0x94,  // sete
                BinaryOp::Ne => 0x95,  // setne
                BinaryOp::Lt => 0x9C,  // setl
                BinaryOp::Le => 0x9E,  // setle
                BinaryOp::Gt => 0x9F,  // setg
                BinaryOp::Ge => 0x9D,  // setge
                BinaryOp::ULt => 0x92, // setb
                BinaryOp::ULe => 0x96, // setbe
                BinaryOp::UGt => 0x97, // seta
                BinaryOp::UGe => 0x93, // setae
                _ => unreachable!(),
            };
            code.extend_from_slice(&[0x48, 0x39, 0xC8, 0x0F, setcc, 0xC0, 0x0F, 0xB6, 0xC0]);
        }
    }
    store_vreg_wide(code, plan, pool, cs_bytes, dst, EAX);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_int_cvt(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    dst: u16,
    src: u16,
    src_bits: u8,
    dst_bits: u8,
    signed: bool,
) {
    load_vreg_wide(code, plan, pool, cs_bytes, EAX, src);
    let eff_bits = dst_bits.min(src_bits);
    match eff_bits {
        1 => {
            code.extend_from_slice(&[0x83, 0xE0, 0x01]); // and eax, 1
            if signed && dst_bits > 1 {
                if dst_bits == 64 {
                    code.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                } else {
                    code.extend_from_slice(&[0xF7, 0xD8]); // neg eax
                }
            }
        }
        8 => {
            if signed {
                if dst_bits == 64 {
                    code.extend_from_slice(&[0x48, 0x0F, 0xBE, 0xC0]); // movsx rax, al
                } else {
                    code.extend_from_slice(&[0x0F, 0xBE, 0xC0]); // movsx eax, al
                }
            } else {
                code.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
            }
        }
        16 => {
            if signed {
                if dst_bits == 64 {
                    code.extend_from_slice(&[0x48, 0x0F, 0xBF, 0xC0]); // movsx rax, ax
                } else {
                    code.extend_from_slice(&[0x0F, 0xBF, 0xC0]); // movsx eax, ax
                }
            } else {
                code.extend_from_slice(&[0x0F, 0xB7, 0xC0]); // movzx eax, ax
            }
        }
        32 => {
            if dst_bits == 64 && signed {
                code.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
            } else {
                code.extend_from_slice(&[0x89, 0xC0]); // mov eax, eax (zero-extends to rax)
            }
        }
        64 => {}
        _ => unreachable!("unsupported IntCvt bit width: {} -> {}", src_bits, dst_bits),
    }
    store_vreg_wide(code, plan, pool, cs_bytes, dst, EAX);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_load_param64(
    code: &mut Vec<u8>,
    abi: AbiKind,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    param_regs: &[PhysReg],
    param_table: &ParamAbiTable,
    dst: u16,
    param_idx: u8,
) {
    match param_table.loc_of(abi, param_idx, param_regs) {
        ParamSlotLoc::GpReg(preg) => {
            store_vreg_wide(code, plan, pool, cs_bytes, dst, preg);
        }
        ParamSlotLoc::FpReg(_) => {
            emit_mov_reg_imm32(code, EAX, 0);
            store_vreg_wide(code, plan, pool, cs_bytes, dst, EAX);
        }
        ParamSlotLoc::Stack(stack_slot) => {
            let in_shadow = if abi == AbiKind::Win64 { 32i32 } else { 0i32 };
            let disp = 16 + in_shadow + (stack_slot as i32) * 8;
            emit_load_rbp64(code, EAX, disp);
            store_vreg_wide(code, plan, pool, cs_bytes, dst, EAX);
        }
    }
}

pub(super) fn emit_stack_load64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    dst: u16,
    base_slot: u16,
    index_reg: u16,
    has_index: bool,
) {
    let disp = layout.agg_slot_disp(base_slot);
    if has_index {
        load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, index_reg);
        if !plan.is_wide_vreg(index_reg) {
            code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
        } else {
            code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
        }
        if (-128..=127).contains(&disp) {
            code.extend_from_slice(&[0x48, 0x8B, 0x44, 0x8D, disp as i8 as u8]);
        } else {
            code.extend_from_slice(&[0x48, 0x8B, 0x84, 0x8D]); // mov rax, [rbp + rcx*4 + disp32]
            code.extend_from_slice(&disp.to_le_bytes());
        }
        store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
    } else {
        match plan.loc_of(dst) {
            RegLocation::Phys(idx) => {
                emit_load_rbp64(code, pool[idx as usize], disp);
            }
            RegLocation::Spill(slot) => {
                emit_load_rbp64(code, EAX, disp);
                emit_store_rbp64(
                    code,
                    spill_disp(layout.cs_bytes, slot, plan.has_64bit_vreg),
                    EAX,
                );
            }
        }
    }
}

pub(super) fn emit_stack_store64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    base_slot: u16,
    index_reg: u16,
    has_index: bool,
    src: u16,
) {
    let disp = layout.agg_slot_disp(base_slot);
    if has_index {
        load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, index_reg);
        if !plan.is_wide_vreg(index_reg) {
            code.extend_from_slice(&[0x48, 0x63, 0xC8]); // movsxd rcx, eax
        } else {
            code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
        }
        load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, src);
        if (-128..=127).contains(&disp) {
            code.extend_from_slice(&[0x48, 0x89, 0x44, 0x8D, disp as i8 as u8]);
        } else {
            code.extend_from_slice(&[0x48, 0x89, 0x84, 0x8D]); // mov [rbp + rcx*4 + disp32], rax
            code.extend_from_slice(&disp.to_le_bytes());
        }
    } else {
        match plan.loc_of(src) {
            RegLocation::Phys(idx) => {
                emit_store_rbp64(code, disp, pool[idx as usize]);
            }
            RegLocation::Spill(slot) => {
                let sdisp = spill_disp(layout.cs_bytes, slot, plan.has_64bit_vreg);
                if plan.is_wide_vreg(src) {
                    emit_load_rbp64(code, EAX, sdisp);
                } else {
                    emit_load_rbp(code, EAX, sdisp);
                }
                emit_store_rbp64(code, disp, EAX);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_print_int64(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    param_regs: &[PhysReg],
    call_save_xmms: &[(u8, u8)],
    src: u16,
    signed: bool,
    newline: bool,
) {
    if !call_save_xmms.is_empty() {
        emit_sysv_call_save_xmms(code, layout, call_save_xmms);
    }
    load_vreg_wide(code, plan, pool, layout.cs_bytes, param_regs[0], src);
    let call_offset = emit_call_rel32(code);
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::RuntimePrintInt64 { signed, newline },
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });
    if !call_save_xmms.is_empty() {
        emit_sysv_call_restore_xmms(code, layout, call_save_xmms);
    }
}
