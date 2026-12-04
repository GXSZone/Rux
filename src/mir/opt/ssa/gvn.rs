//! Dominator-scoped Hash-based Global Value Numbering (GVN) over [`super::ssa_build::SsaProgram`].
//! Eliminates redundant pure computations, copy chains, and single-predecessor-chain redundant loads.

use super::super::SsaOptReport;
use super::cfg::{classify_mem_effect, is_pure_speculative_inst, BlockId, MemEffect};
use super::dom::DomTree;
use super::ssa_build::SsaProgram;
use crate::core::BinaryOp;
use crate::mir::{FloatBinOp, MirFloatOp, MirInst, MirPtrOp, MirVecOp};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ExprKey {
    Imm32(i32),
    Imm64(u32, u32),
    ByteSlice(u16),
    SliceLen(u16),
    SliceLoadByte(u16, u16),
    Bin32(u8, u16, u16),
    Bin64(u8, u16, u16),
    IntCvt(u16, u8, u8, bool),
    Select(u16, u16, u16),
    FloatConst(u32, bool),
    FloatBin(u8, bool, u16, u16),
    FloatCmp(u8, bool, u16, u16),
    FloatNeg(bool, u16),
    FloatCvt(u8, u16),
    StackLoad(u16, u64),
    VecGet(u16, u16, u64),
    PtrLoadBytes(u16, u32, u8, bool, u64),
}

fn is_commutative_int(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Mul
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Eq
            | BinaryOp::Ne
    )
}

fn canonical_pair(commutative: bool, a: u16, b: u16) -> (u16, u16) {
    if commutative && a > b {
        (b, a)
    } else {
        (a, b)
    }
}

struct GvnState {
    expr_table: HashMap<ExprKey, u16>,
    leader_of: HashMap<u16, u16>,
    slot_epoch: HashMap<u16, u64>,
    global_epoch: u64,
    eliminated: usize,
}

impl GvnState {
    fn new() -> Self {
        Self {
            expr_table: HashMap::new(),
            leader_of: HashMap::new(),
            slot_epoch: HashMap::new(),
            global_epoch: 1,
            eliminated: 0,
        }
    }

    fn leader(&self, mut v: u16) -> u16 {
        for _ in 0..16 {
            let Some(&next) = self.leader_of.get(&v) else {
                break;
            };
            if next == v {
                break;
            }
            v = next;
        }
        v
    }

    fn slot_ver(&self, slot: u16) -> u64 {
        self.slot_epoch
            .get(&slot)
            .copied()
            .unwrap_or(0)
            .max(self.global_epoch)
    }

    fn bump_slot(&mut self, slot: u16) {
        let next = self.slot_ver(slot) + 1;
        self.slot_epoch.insert(slot, next);
    }

    fn bump_global(&mut self) {
        self.global_epoch += 1;
        self.slot_epoch.clear();
    }
}

/// Runs dominator-scoped GVN over `ssa`, eliminating redundant pure operations and dominated loads.
pub(super) fn run_gvn(ssa: &mut SsaProgram, dom: &DomTree, report: &mut SsaOptReport) {
    if ssa.blocks.is_empty() {
        return;
    }
    let mut state = GvnState::new();
    let mut replacements: Vec<(u16, u16)> = Vec::new();
    visit_dom_gvn(0, ssa, dom, &mut state, &mut replacements);
    for (old_v, new_v) in replacements {
        ssa.replace_all_uses(old_v, new_v);
    }
    report.gvn_eliminated += state.eliminated;
}

fn visit_dom_gvn(
    bb: BlockId,
    ssa: &mut SsaProgram,
    dom: &DomTree,
    state: &mut GvnState,
    replacements: &mut Vec<(u16, u16)>,
) {
    if !ssa.reachable.get(bb).copied().unwrap_or(false) {
        return;
    }
    // Memory state can only be inherited across single-predecessor straight-line edges;
    // at join/loop-header blocks we advance `global_epoch` so backedges/stores stay sound.
    let saved_global_epoch = state.global_epoch;
    let saved_slot_epoch = state.slot_epoch.clone();
    if ssa.blocks[bb].preds.len() != 1 || bb == 0 {
        state.bump_global();
    }

    let mut added_exprs: Vec<ExprKey> = Vec::new();
    let mut added_leaders: Vec<u16> = Vec::new();

    let mut new_insts = Vec::with_capacity(ssa.blocks[bb].insts.len());
    for &inst in &ssa.blocks[bb].insts {
        // Handle copy propagation directly.
        if let MirInst::MoveReg { dst, src } = inst {
            let l = state.leader(src);
            state.leader_of.insert(dst, l);
            added_leaders.push(dst);
            replacements.push((dst, l));
            state.eliminated += 1;
            continue;
        }

        let key_opt = build_expr_key(inst, state);
        if let Some((dst, key)) = key_opt {
            if let Some(&prev_leader) = state.expr_table.get(&key) {
                let l = state.leader(prev_leader);
                state.leader_of.insert(dst, l);
                added_leaders.push(dst);
                replacements.push((dst, l));
                state.eliminated += 1;
                continue;
            }
            state.expr_table.insert(key, dst);
            added_exprs.push(key);
        }

        // Apply memory invalidations AFTER probing load keys.
        match classify_mem_effect(inst) {
            MemEffect::None | MemEffect::ReadSlot(_) | MemEffect::ReadVec(_) => {}
            MemEffect::WriteSlot(s) => state.bump_slot(s),
            MemEffect::WriteSlotRange(s, cnt) => {
                for off in 0..cnt {
                    state.bump_slot(s.saturating_add(off));
                }
            }
            MemEffect::WriteVec(base) => {
                for off in 0..4u16 {
                    state.bump_slot(base.saturating_add(off));
                }
                state.bump_global();
            }
            MemEffect::OpaqueMem | MemEffect::CallOrBarrier => state.bump_global(),
        }

        new_insts.push(inst);
    }
    ssa.blocks[bb].insts = new_insts;

    let children = dom.children(bb).to_vec();
    for child in children {
        visit_dom_gvn(child, ssa, dom, state, replacements);
    }

    for k in added_exprs {
        state.expr_table.remove(&k);
    }
    for v in added_leaders {
        state.leader_of.remove(&v);
    }
    state.global_epoch = saved_global_epoch;
    state.slot_epoch = saved_slot_epoch;
}

fn build_expr_key(inst: MirInst, state: &GvnState) -> Option<(u16, ExprKey)> {
    match inst {
        MirInst::LoadImm { dst, imm } => Some((dst, ExprKey::Imm32(imm))),
        MirInst::LoadImm64 { dst, lo, hi } => Some((dst, ExprKey::Imm64(lo, hi))),
        MirInst::LoadByteSlice { dst, str_idx } => Some((dst, ExprKey::ByteSlice(str_idx))),
        MirInst::SliceLen { dst, src } => Some((dst, ExprKey::SliceLen(state.leader(src)))),
        MirInst::SliceLoadByte { dst, slice, index } => Some((
            dst,
            ExprKey::SliceLoadByte(state.leader(slice), state.leader(index)),
        )),
        MirInst::BinOp { op, dst, lhs, rhs } if is_pure_speculative_inst(inst) => {
            let (l, r) = canonical_pair(is_commutative_int(op), state.leader(lhs), state.leader(rhs));
            Some((dst, ExprKey::Bin32(op as u8, l, r)))
        }
        MirInst::BinOp64 { op, dst, lhs, rhs } if is_pure_speculative_inst(inst) => {
            let (l, r) = canonical_pair(is_commutative_int(op), state.leader(lhs), state.leader(rhs));
            Some((dst, ExprKey::Bin64(op as u8, l, r)))
        }
        MirInst::IntCvt { dst, src, src_bits, dst_bits, signed } => {
            Some((dst, ExprKey::IntCvt(state.leader(src), src_bits, dst_bits, signed)))
        }
        MirInst::Select { dst, cond_reg, true_val, false_val } => Some((
            dst,
            ExprKey::Select(
                state.leader(cond_reg),
                state.leader(true_val),
                state.leader(false_val),
            ),
        )),
        MirInst::FloatOp(fop) => match fop {
            MirFloatOp::LoadConst { dst, pool_idx, is_f64 } => {
                Some((dst, ExprKey::FloatConst(pool_idx, is_f64)))
            }
            MirFloatOp::Bin { op, is_f64, dst, lhs, rhs }
                if matches!(op, FloatBinOp::Add | FloatBinOp::Sub | FloatBinOp::Mul) =>
            {
                let comm = matches!(op, FloatBinOp::Add | FloatBinOp::Mul);
                let (l, r) = canonical_pair(comm, state.leader(lhs), state.leader(rhs));
                Some((dst, ExprKey::FloatBin(op as u8, is_f64, l, r)))
            }
            MirFloatOp::Cmp { op, is_f64, dst, lhs, rhs } => Some((
                dst,
                ExprKey::FloatCmp(
                    op as u8,
                    is_f64,
                    state.leader(lhs),
                    state.leader(rhs),
                ),
            )),
            MirFloatOp::Neg { is_f64, dst, src } => {
                Some((dst, ExprKey::FloatNeg(is_f64, state.leader(src))))
            }
            MirFloatOp::Cvt { kind, dst, src } => {
                Some((dst, ExprKey::FloatCvt(kind as u8, state.leader(src))))
            }
            _ => None,
        },
        MirInst::StackLoad { dst, base_slot, has_index: false, .. } => {
            Some((dst, ExprKey::StackLoad(base_slot, state.slot_ver(base_slot))))
        }
        MirInst::VecOp(MirVecOp::Get { dst, base_slot, index_reg })
        | MirInst::VecOp(MirVecOp::GetUnchecked { dst, base_slot, index_reg }) => {
            let ver = state
                .slot_ver(base_slot)
                .max(state.slot_ver(base_slot + 2))
                .max(state.global_epoch);
            Some((dst, ExprKey::VecGet(base_slot, state.leader(index_reg), ver)))
        }
        MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst,
            ptr_slot,
            byte_offset,
            width_bytes,
            signed,
        }) => Some((
            dst,
            ExprKey::PtrLoadBytes(
                ptr_slot,
                byte_offset,
                width_bytes,
                signed,
                state.global_epoch,
            ),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::cfg::CfgGraph;
    use super::super::phi_elim::eliminate_phis;
    use super::super::ssa_build::build_ssa;
    use super::*;

    #[test]
    fn test_gvn_eliminates_dominated_pure_ops_and_respects_stores() {
        // Compute (a + b) in entry, branch on p0, recompute (b + a) and StackLoad twice in dominated block.
        let insts = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadParam { dst: 1, param_idx: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 0, rhs: 1 },
            MirInst::StackLoad { dst: 3, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::JumpIfZero { cond_reg: 0, target_label: 1 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 4, lhs: 1, rhs: 0 }, // redundant commutative Add
            MirInst::StackLoad { dst: 5, base_slot: 0, index_reg: 0, has_index: false }, // redundant load
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 4 },
            MirInst::StackLoad { dst: 6, base_slot: 0, index_reg: 0, has_index: false }, // MUST NOT eliminate
            MirInst::BinOp { op: BinaryOp::Add, dst: 7, lhs: 4, rhs: 5 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 8, lhs: 7, rhs: 6 },
            MirInst::Ret { src: 8 },
            MirInst::Label(1),
            MirInst::BinOp { op: BinaryOp::Add, dst: 9, lhs: 2, rhs: 3 },
            MirInst::Ret { src: 9 },
        ];
        let cfg = CfgGraph::build(&insts);
        let dom = DomTree::build(&cfg.blocks);
        let mut ssa = build_ssa(&insts, &cfg, &dom).unwrap();
        let mut report = SsaOptReport::default();
        run_gvn(&mut ssa, &dom, &mut report);
        assert_eq!(report.gvn_eliminated, 2);
        let out = eliminate_phis(ssa, true).unwrap();
        let stack_loads = out
            .iter()
            .filter(|i| matches!(i, MirInst::StackLoad { base_slot: 0, .. }))
            .count();
        assert_eq!(stack_loads, 2);
    }
}
