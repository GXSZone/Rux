//! Code-generation helpers for packed sub-slices, dynamic multi-stride `Vec<T>::pop`,
//! and zero-CRT `String` byte loops (`push_str` from literal or sibling `String`).

use crate::core::BinaryOp;
use super::ir::{MirInst, MirVecOp};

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
