//! 64-bit scalar GP lowering, register-use analysis, and `-O0` plan builder for `isa::aarch64`.

use super::enc::{
    emit_agg_addr_x, emit_ldr_sp_x, emit_load_imm_x, emit_str_sp_word, emit_str_sp_x,
    enc_add_x_lsl, enc_add_x_reg, enc_and_w_imm1, enc_and_x, enc_asrv_x, enc_bl, enc_cmp_w_imm12,
    enc_cmp_x_imm12, enc_cmp_x_reg, enc_csel_w, enc_csel_x, enc_cset_w, enc_eor_x, enc_ldr_x_uoff,
    enc_lslv_x, enc_lsrv_x, enc_mov_w, enc_mov_x, enc_movz_w, enc_movz_x, enc_msub_x, enc_mul_x,
    enc_orr_x, enc_sbfm_w, enc_sbfm_x, enc_sdiv_x, enc_str_x_uoff, enc_sub_w_reg, enc_sub_x_reg,
    enc_sxtw_x, enc_ubfm_w, enc_udiv_x, phys_of, push_inst, read_vreg_64, read_vreg_into_64,
    spill_slot8_offset, spill_word_offset, write_vreg_from_64, SCRATCH0, SCRATCH1, SCRATCH2,
};
use super::fp::{self, AapcsParamLoc, AapcsParamTable};
use crate::core::cold_meta::AsmDir;
use crate::core::BinaryOp;
use crate::isa::{CodeReloc, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::{
    call_args_slice, BitIntrinsicKind, CallArgEntry, MirAsmSpec, MirAtomicOp, MirFloatOp, MirInst,
    MirIntrinsicOp, MirPtrOp, MirVecOp, SysIntrinsic,
};
use std::collections::{HashMap, HashSet};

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
        MirInst::SimdOp(sop) => {
            sop.visit_vregs(|r, is_def| if is_def { on_def(r) } else { on_read(r) })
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
                    if !entry.is_ptr() && !entry.is_fp() && entry.is_wide64() {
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
                op.visit_vregs(dst, a, b, c, |r, _| {
                    wide.insert(r);
                });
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

pub(super) fn build_o0_plan(
    mir: &[MirInst],
    inline_asms: &[MirAsmSpec],
    call_args_pool: &[CallArgEntry],
) -> RegAllocPlan {
    let has_calls = mir.iter().any(|i| {
        matches!(
            i,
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
    let mut count = 0usize;
    for vreg in 0..=max_vreg {
        if !fp_vregs.contains_key(&(vreg as u16)) && (seen_use[vreg] || seen_def[vreg]) {
            locations.insert(vreg as u16, RegLocation::Spill(count as u16));
            count += 1;
        }
    }

    RegAllocPlan {
        has_calls,
        locations,
        used_pool_indices: Vec::new(),
        spill_slots: count,
        phys_assigned_count: 0,
        spilled_count: count,
        fp_locations,
        used_fp_pool_indices: Vec::new(),
        fp_spill_slots,
        fp_vregs,
        wide_vregs,
        has_64bit_vreg,
        uses_call_span_pool: false,
    }
}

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

pub(super) fn emit_wide_move_reg(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    dst: u16,
    src: u16,
) {
    if dst == src {
        return;
    }
    match plan.loc_of(dst) {
        RegLocation::Phys(idx) => {
            read_vreg_into_64(code, plan, pool, spill_word_base, src, phys_of(pool, idx));
        }
        RegLocation::Spill(s) => {
            let rs = read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH0);
            if plan.is_wide_vreg(dst) {
                if !plan.is_wide_vreg(src) {
                    push_inst(code, enc_mov_w(SCRATCH0, rs));
                    emit_str_sp_x(code, SCRATCH0, spill_slot8_offset(spill_word_base, s));
                } else {
                    emit_str_sp_x(code, rs, spill_slot8_offset(spill_word_base, s));
                }
            } else {
                emit_str_sp_word(code, rs, spill_word_offset(plan, spill_word_base, s));
            }
        }
    }
}

pub(super) fn emit_load_imm64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    dst: u16,
    lo: u32,
    hi: u32,
) {
    let val = (((hi as u64) << 32) | (lo as u64)) as i64;
    match plan.loc_of(dst) {
        RegLocation::Phys(idx) => emit_load_imm_x(code, phys_of(pool, idx), val),
        RegLocation::Spill(s) => {
            emit_load_imm_x(code, SCRATCH0, val);
            if plan.is_wide_vreg(dst) {
                emit_str_sp_x(code, SCRATCH0, spill_slot8_offset(spill_word_base, s));
            } else {
                emit_str_sp_word(code, SCRATCH0, spill_word_offset(plan, spill_word_base, s));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_binop64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    op: BinaryOp,
    dst: u16,
    lhs: u16,
    rhs: u16,
) {
    let rl = read_vreg_64(code, plan, pool, spill_word_base, lhs, SCRATCH0);
    let rr = read_vreg_64(code, plan, pool, spill_word_base, rhs, SCRATCH1);
    let (rd, spill_slot) = match plan.loc_of(dst) {
        RegLocation::Phys(idx) => (phys_of(pool, idx), None),
        RegLocation::Spill(s) => (SCRATCH0, Some(s)),
    };

    match op {
        BinaryOp::Add => push_inst(code, enc_add_x_reg(rd, rl, rr)),
        BinaryOp::Sub => push_inst(code, enc_sub_x_reg(rd, rl, rr)),
        BinaryOp::Mul => push_inst(code, enc_mul_x(rd, rl, rr)),
        BinaryOp::Div => push_inst(code, enc_sdiv_x(rd, rl, rr)),
        BinaryOp::UDiv => push_inst(code, enc_udiv_x(rd, rl, rr)),
        BinaryOp::Rem => {
            push_inst(code, enc_sdiv_x(SCRATCH2, rl, rr));
            push_inst(code, enc_msub_x(SCRATCH2, SCRATCH2, rr, rl));
            push_inst(code, enc_cmp_x_imm12(rr, 0));
            push_inst(code, enc_csel_x(rd, 31, SCRATCH2, 0x0));
        }
        BinaryOp::URem => {
            push_inst(code, enc_udiv_x(SCRATCH2, rl, rr));
            push_inst(code, enc_msub_x(SCRATCH2, SCRATCH2, rr, rl));
            push_inst(code, enc_cmp_x_imm12(rr, 0));
            push_inst(code, enc_csel_x(rd, 31, SCRATCH2, 0x0));
        }
        BinaryOp::BitAnd => push_inst(code, enc_and_x(rd, rl, rr)),
        BinaryOp::BitOr => push_inst(code, enc_orr_x(rd, rl, rr)),
        BinaryOp::BitXor => push_inst(code, enc_eor_x(rd, rl, rr)),
        BinaryOp::Shl => push_inst(code, enc_lslv_x(rd, rl, rr)),
        BinaryOp::Shr => push_inst(code, enc_asrv_x(rd, rl, rr)),
        BinaryOp::UShr => push_inst(code, enc_lsrv_x(rd, rl, rr)),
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
            let cond = match op {
                BinaryOp::Eq => 0x0,
                BinaryOp::Ne => 0x1,
                BinaryOp::Lt => 0xB,
                BinaryOp::Le => 0xD,
                BinaryOp::Gt => 0xC,
                BinaryOp::Ge => 0xA,
                BinaryOp::ULt => 0x3,
                BinaryOp::ULe => 0x9,
                BinaryOp::UGt => 0x8,
                BinaryOp::UGe => 0x2,
                _ => unreachable!(),
            };
            push_inst(code, enc_cmp_x_reg(rl, rr));
            push_inst(code, enc_cset_w(rd, cond));
        }
    }

    if let Some(s) = spill_slot {
        if plan.is_wide_vreg(dst) {
            emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
        } else {
            emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_int_cvt(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    dst: u16,
    src: u16,
    src_bits: u8,
    dst_bits: u8,
    signed: bool,
) {
    let rs = read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH0);
    let (rd, spill_slot) = match plan.loc_of(dst) {
        RegLocation::Phys(idx) => (phys_of(pool, idx), None),
        RegLocation::Spill(s) => (SCRATCH0, Some(s)),
    };

    let eff_bits = dst_bits.min(src_bits);
    match eff_bits {
        1 => {
            push_inst(code, enc_and_w_imm1(rd, rs));
            if signed && dst_bits > 1 {
                if dst_bits == 64 {
                    push_inst(code, enc_sub_x_reg(rd, 31, rd));
                } else {
                    push_inst(code, enc_sub_w_reg(rd, 31, rd));
                }
            }
        }
        8 => {
            if signed {
                if dst_bits == 64 {
                    push_inst(code, enc_sbfm_x(rd, rs, 0, 7));
                } else {
                    push_inst(code, enc_sbfm_w(rd, rs, 0, 7));
                }
            } else {
                push_inst(code, enc_ubfm_w(rd, rs, 0, 7));
            }
        }
        16 => {
            if signed {
                if dst_bits == 64 {
                    push_inst(code, enc_sbfm_x(rd, rs, 0, 15));
                } else {
                    push_inst(code, enc_sbfm_w(rd, rs, 0, 15));
                }
            } else {
                push_inst(code, enc_ubfm_w(rd, rs, 0, 15));
            }
        }
        32 => {
            if dst_bits == 64 && signed {
                push_inst(code, enc_sxtw_x(rd, rs));
            } else {
                push_inst(code, enc_mov_w(rd, rs));
            }
        }
        64 => {
            if rd != rs {
                push_inst(code, enc_mov_x(rd, rs));
            }
        }
        _ => unreachable!("unsupported IntCvt bit width: {} -> {}", src_bits, dst_bits),
    }

    if let Some(s) = spill_slot {
        if plan.is_wide_vreg(dst) {
            emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
        } else {
            emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_load_param64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    frame_bytes: usize,
    param_table: &AapcsParamTable,
    dst: u16,
    param_idx: u8,
) {
    match param_table.loc_of(param_idx) {
        AapcsParamLoc::GpReg(reg) => {
            write_vreg_from_64(code, plan, pool, spill_word_base, dst, reg);
        }
        AapcsParamLoc::FpReg(_) => {
            push_inst(code, enc_movz_x(SCRATCH0, 0, 0));
            write_vreg_from_64(code, plan, pool, spill_word_base, dst, SCRATCH0);
        }
        AapcsParamLoc::Stack(stack_slot) => {
            let slot8 = (frame_bytes / 8) + stack_slot;
            match plan.loc_of(dst) {
                RegLocation::Phys(idx) => {
                    let rd = phys_of(pool, idx);
                    emit_ldr_sp_x(code, rd, slot8);
                }
                RegLocation::Spill(s) => {
                    emit_ldr_sp_x(code, SCRATCH0, slot8);
                    if plan.is_wide_vreg(dst) {
                        emit_str_sp_x(code, SCRATCH0, spill_slot8_offset(spill_word_base, s));
                    } else {
                        emit_str_sp_word(
                            code,
                            SCRATCH0,
                            spill_word_offset(plan, spill_word_base, s),
                        );
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_stack_load64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    dst: u16,
    base_slot: u16,
    index_reg: u16,
    has_index: bool,
) {
    let (rd, spill_slot) = match plan.loc_of(dst) {
        RegLocation::Phys(idx) => (phys_of(pool, idx), None),
        RegLocation::Spill(s) => (SCRATCH0, Some(s)),
    };

    if has_index {
        read_vreg_into_64(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
        if plan.is_wide_vreg(index_reg) {
            push_inst(code, enc_cmp_x_imm12(SCRATCH1, 0));
            push_inst(code, enc_csel_x(SCRATCH1, SCRATCH1, 31, 0xA));
        } else {
            push_inst(code, enc_cmp_w_imm12(SCRATCH1, 0));
            push_inst(code, enc_csel_w(SCRATCH1, SCRATCH1, 31, 0xA));
        }
        emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
        push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
        push_inst(code, enc_ldr_x_uoff(rd, SCRATCH0, 0));
    } else {
        emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
        push_inst(code, enc_ldr_x_uoff(rd, SCRATCH0, 0));
    }

    if let Some(s) = spill_slot {
        if plan.is_wide_vreg(dst) {
            emit_str_sp_x(code, rd, spill_slot8_offset(spill_word_base, s));
        } else {
            emit_str_sp_word(code, rd, spill_word_offset(plan, spill_word_base, s));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_stack_store64(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    agg_word_base: usize,
    base_slot: u16,
    index_reg: u16,
    has_index: bool,
    src: u16,
) {
    if has_index {
        read_vreg_into_64(code, plan, pool, spill_word_base, index_reg, SCRATCH1);
        if plan.is_wide_vreg(index_reg) {
            push_inst(code, enc_cmp_x_imm12(SCRATCH1, 0));
            push_inst(code, enc_csel_x(SCRATCH1, SCRATCH1, 31, 0xA));
        } else {
            push_inst(code, enc_cmp_w_imm12(SCRATCH1, 0));
            push_inst(code, enc_csel_w(SCRATCH1, SCRATCH1, 31, 0xA));
        }
        emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
        push_inst(code, enc_add_x_lsl(SCRATCH0, SCRATCH0, SCRATCH1, 2));
        let rs = read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH2);
        push_inst(code, enc_str_x_uoff(rs, SCRATCH0, 0));
    } else {
        let rs = read_vreg_64(code, plan, pool, spill_word_base, src, SCRATCH2);
        emit_agg_addr_x(code, SCRATCH0, agg_word_base, base_slot);
        push_inst(code, enc_str_x_uoff(rs, SCRATCH0, 0));
    }
}

pub(super) fn emit_print_int64(
    code: &mut Vec<u8>,
    relocs: &mut Vec<CodeReloc>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    src: u16,
    signed: bool,
    newline: bool,
) {
    read_vreg_into_64(code, plan, pool, spill_word_base, src, 0);
    let call_offset = code.len();
    push_inst(code, enc_bl(0));
    relocs.push(CodeReloc {
        call_offset,
        target: RelocTarget::RuntimePrintInt64 { signed, newline },
        addr_load_offset: None,
        aux_addr_load_offset: None,
    });
    let _ = enc_movz_w;
}
