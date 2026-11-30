//! Code-generation helpers for packed sub-slices, dynamic multi-stride `Vec<T>::pop`,
//! and zero-CRT `String` byte loops (`push_str` from literal or sibling `String`).

use crate::core::{BinaryOp, SymbolId};
use super::ir::{MirInst, MirVecOp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DropResource {
    PageBuffer {
        base_slot: u16,
        elem_bytes: u16,
    },
    HashMap {
        base_slot: u16,
        key_is_string: bool,
        bucket_stride: u16,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DropEntry {
    pub(super) sym: SymbolId,
    pub(super) resource: DropResource,
}

#[derive(Debug, Default, Clone)]
pub(super) struct DropScopeTracker {
    pub(super) frames: Vec<Vec<DropEntry>>,
}

impl DropScopeTracker {
    pub(super) fn push_frame(&mut self) {
        self.frames.push(Vec::new());
    }

    pub(super) fn depth(&self) -> usize {
        self.frames.len()
    }

    pub(super) fn register(&mut self, sym: SymbolId, resource: DropResource) {
        if self.frames.is_empty() {
            self.frames.push(Vec::new());
        }
        if let Some(top) = self.frames.last_mut() {
            top.retain(|e| e.sym != sym);
            top.push(DropEntry { sym, resource });
        }
    }

    pub(super) fn move_out(&mut self, sym: SymbolId) -> Option<DropEntry> {
        for frame in self.frames.iter_mut().rev() {
            if let Some(pos) = frame.iter().rposition(|e| e.sym == sym) {
                return Some(frame.remove(pos));
            }
        }
        None
    }

    pub(super) fn pop_and_emit(
        &mut self,
        insts: &mut Vec<MirInst>,
        next_reg: &mut u16,
        next_lbl: &mut u16,
        next_agg: &mut u16,
        peak_agg: &mut usize,
    ) {
        if let Some(frame) = self.frames.pop() {
            for entry in frame.into_iter().rev() {
                emit_drop_resource(insts, next_reg, next_lbl, next_agg, peak_agg, entry.resource);
            }
        }
    }

    pub(super) fn emit_from_depth_preserving(
        &self,
        from_depth: usize,
        insts: &mut Vec<MirInst>,
        next_reg: &mut u16,
        next_lbl: &mut u16,
        next_agg: &mut u16,
        peak_agg: &mut usize,
    ) {
        if from_depth >= self.frames.len() {
            return;
        }
        for frame in self.frames[from_depth..].iter().rev() {
            for entry in frame.iter().rev() {
                emit_drop_resource(insts, next_reg, next_lbl, next_agg, peak_agg, entry.resource);
            }
        }
    }

    pub(super) fn drop_sym_now(
        &mut self,
        sym: SymbolId,
        insts: &mut Vec<MirInst>,
        next_reg: &mut u16,
        next_lbl: &mut u16,
        next_agg: &mut u16,
        peak_agg: &mut usize,
    ) {
        if let Some(entry) = self.move_out(sym) {
            emit_drop_resource(insts, next_reg, next_lbl, next_agg, peak_agg, entry.resource);
        }
    }
}

pub(super) fn emit_drop_resource(
    insts: &mut Vec<MirInst>,
    next_reg: &mut u16,
    next_lbl: &mut u16,
    next_agg: &mut u16,
    peak_agg: &mut usize,
    resource: DropResource,
) {
    match resource {
        DropResource::PageBuffer {
            base_slot,
            elem_bytes,
        } => {
            insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot,
                elem_bytes: elem_bytes.max(1),
            }));
        }
        DropResource::HashMap {
            base_slot,
            key_is_string,
            bucket_stride,
        } => {
            if key_is_string {
                let mut view = MirEmitView {
                    insts,
                    next_reg,
                    next_lbl,
                };
                let tmp_bucket = *next_agg;
                *next_agg = next_agg.saturating_add(bucket_stride.max(6));
                *peak_agg = (*peak_agg).max(*next_agg as usize);
                let cap_r = view.reg();
                view.insts.push(MirInst::StackLoad {
                    dst: cap_r,
                    base_slot: base_slot + 3,
                    index_reg: 0,
                    has_index: false,
                });
                let idx_r = view.reg();
                let one_r = view.reg();
                view.insts.push(MirInst::LoadImm { dst: idx_r, imm: 0 });
                view.insts.push(MirInst::LoadImm { dst: one_r, imm: 1 });
                let lh = view.lbl();
                let lx = view.lbl();
                view.insts.push(MirInst::Label(lh));
                let cond = view.reg();
                view.insts.push(MirInst::BinOp {
                    op: BinaryOp::Lt,
                    dst: cond,
                    lhs: idx_r,
                    rhs: cap_r,
                });
                view.insts.push(MirInst::JumpIfZero {
                    cond_reg: cond,
                    target_label: lx,
                });
                view.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                    dst_slot: tmp_bucket,
                    base_slot,
                    index_reg: idx_r,
                    stride_slots: bucket_stride,
                }));
                let st_r = view.reg();
                view.insts.push(MirInst::StackLoad {
                    dst: st_r,
                    base_slot: tmp_bucket,
                    index_reg: 0,
                    has_index: false,
                });
                let is_occ = view.reg();
                view.insts.push(MirInst::BinOp {
                    op: BinaryOp::Eq,
                    dst: is_occ,
                    lhs: st_r,
                    rhs: one_r,
                });
                let lskip = view.lbl();
                view.insts.push(MirInst::JumpIfZero {
                    cond_reg: is_occ,
                    target_label: lskip,
                });
                view.insts.push(MirInst::VecOp(MirVecOp::Free {
                    base_slot: tmp_bucket + 2,
                    elem_bytes: 1,
                }));
                view.insts.push(MirInst::Label(lskip));
                let next_idx = view.reg();
                view.insts.push(MirInst::BinOp {
                    op: BinaryOp::Add,
                    dst: next_idx,
                    lhs: idx_r,
                    rhs: one_r,
                });
                view.insts.push(MirInst::MoveReg {
                    dst: idx_r,
                    src: next_idx,
                });
                view.insts.push(MirInst::Jump(lh));
                view.insts.push(MirInst::Label(lx));
            }
            insts.push(MirInst::VecOp(MirVecOp::Free {
                base_slot,
                elem_bytes: (bucket_stride.max(1)) * 4,
            }));
            let zr = *next_reg;
            *next_reg = next_reg.saturating_add(1);
            insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            for off in 4..6u16 {
                insts.push(MirInst::StackStore {
                    base_slot: base_slot + off,
                    index_reg: 0,
                    has_index: false,
                    src: zr,
                });
            }
        }
    }
}

pub(super) struct MirEmitView<'a> {
    pub(super) insts: &'a mut Vec<MirInst>,
    pub(super) next_reg: &'a mut u16,
    pub(super) next_lbl: &'a mut u16,
}

impl<'a> MirEmitView<'a> {
    #[inline]
    fn reg(&mut self) -> u16 {
        let r = *self.next_reg;
        *self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    #[inline]
    fn lbl(&mut self) -> u16 {
        let l = *self.next_lbl;
        *self.next_lbl = self.next_lbl.saturating_add(1);
        l
    }

    pub(super) fn emit_subslice_pack(&mut self, br: u16, sr: u16, er: u16) -> u16 {
        let c16 = self.reg();
        self.insts.push(MirInst::LoadImm { dst: c16, imm: 16 });
        let mask = self.reg();
        self.insts.push(MirInst::LoadImm {
            dst: mask,
            imm: 0xFFFF,
        });
        let zero = self.reg();
        self.insts.push(MirInst::LoadImm { dst: zero, imm: 0 });

        let shr_off = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Shr,
            dst: shr_off,
            lhs: br,
            rhs: c16,
        });
        let old_off = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: old_off,
            lhs: shr_off,
            rhs: mask,
        });
        let sum_off = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: sum_off,
            lhs: old_off,
            rhs: sr,
        });
        let clamp_off = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: clamp_off,
            lhs: sum_off,
            rhs: mask,
        });
        let hi_off = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Shl,
            dst: hi_off,
            lhs: clamp_off,
            rhs: c16,
        });

        let raw_len = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Sub,
            dst: raw_len,
            lhs: er,
            rhs: sr,
        });
        let is_pos = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Gt,
            dst: is_pos,
            lhs: raw_len,
            rhs: zero,
        });
        let pos_mask = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Sub,
            dst: pos_mask,
            lhs: zero,
            rhs: is_pos,
        });
        let pos_len = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: pos_len,
            lhs: raw_len,
            rhs: pos_mask,
        });
        let lo_len = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: lo_len,
            lhs: pos_len,
            rhs: mask,
        });

        let dst = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitOr,
            dst,
            lhs: hi_off,
            rhs: lo_len,
        });
        dst
    }

    pub(super) fn emit_string_append(
        &mut self,
        dest_slot: u16,
        is_lit: bool,
        src_id: u16,
        len_reg: u16,
    ) {
        let idx = self.reg();
        let one = self.reg();
        self.insts.push(MirInst::LoadImm { dst: idx, imm: 0 });
        self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
        let lh = self.lbl();
        let lx = self.lbl();
        self.insts.push(MirInst::Label(lh));
        let cond = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: cond,
            lhs: idx,
            rhs: len_reg,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: lx,
        });
        let ch = self.reg();
        if is_lit {
            self.insts.push(MirInst::SliceLoadByte {
                dst: ch,
                slice: src_id,
                index: idx,
            });
        } else {
            self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                dst: ch,
                base_slot: src_id,
                index_reg: idx,
            }));
        }
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: ch,
        }));
        let next_idx = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: next_idx,
            lhs: idx,
            rhs: one,
        });
        self.insts.push(MirInst::MoveReg {
            dst: idx,
            src: next_idx,
        });
        self.insts.push(MirInst::Jump(lh));
        self.insts.push(MirInst::Label(lx));
    }

    pub(super) fn emit_copy_slots(&mut self, src_base: u16, dst_base: u16, count: u16) -> u16 {
        if src_base == dst_base {
            return 0;
        }
        let mut tmp = 0u16;
        for off in 0..count {
            let r = self.reg();
            self.insts.push(MirInst::StackLoad {
                dst: r,
                base_slot: src_base + off,
                index_reg: 0,
                has_index: false,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: dst_base + off,
                index_reg: 0,
                has_index: false,
                src: r,
            });
            tmp = r;
        }
        tmp
    }

    pub(super) fn emit_main_result_branch(&mut self, tag_r: u16, err_v: u16) -> u16 {
        let err_l = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: tag_r,
            target_label: err_l,
        });
        let z = self.reg();
        self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
        self.insts.push(MirInst::Ret { src: z });
        self.insts.push(MirInst::Label(err_l));
        let z2 = self.reg();
        self.insts.push(MirInst::LoadImm { dst: z2, imm: 0 });
        let is_z = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: is_z,
            lhs: err_v,
            rhs: z2,
        });
        let exit_r = self.reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitOr,
            dst: exit_r,
            lhs: err_v,
            rhs: is_z,
        });
        self.insts.push(MirInst::Ret { src: exit_r });
        exit_r
    }

    pub(super) fn emit_dyn_pop(&mut self, vslot: u16, dst_opt_slot: u16, stride: u16) {
        if stride <= 1 {
            self.insts.push(MirInst::VecOp(MirVecOp::PopOption {
                base_slot: vslot,
                dst_opt_slot,
            }));
            return;
        }
        let len_r = self.reg();
        self.insts.push(MirInst::StackLoad {
            dst: len_r,
            base_slot: vslot + 2,
            index_reg: 0,
            has_index: false,
        });
        let l_empty = self.lbl();
        let l_done = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: len_r,
            target_label: l_empty,
        });
        let one = self.reg();
        let new_len = self.reg();
        let some_tag = self.reg();
        self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Sub,
            dst: new_len,
            lhs: len_r,
            rhs: one,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
            dst_slot: dst_opt_slot + 1,
            base_slot: vslot,
            index_reg: new_len,
            stride_slots: stride,
        }));
        self.insts.push(MirInst::StackStore {
            base_slot: vslot + 2,
            index_reg: 0,
            has_index: false,
            src: new_len,
        });
        self.insts
            .push(MirInst::LoadImm { dst: some_tag, imm: 1 });
        self.insts.push(MirInst::StackStore {
            base_slot: dst_opt_slot,
            index_reg: 0,
            has_index: false,
            src: some_tag,
        });
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_empty));
        let none_tag = self.reg();
        self.insts
            .push(MirInst::LoadImm { dst: none_tag, imm: 0 });
        self.insts.push(MirInst::StackStore {
            base_slot: dst_opt_slot,
            index_reg: 0,
            has_index: false,
            src: none_tag,
        });
        self.insts.push(MirInst::Label(l_done));
    }
}
