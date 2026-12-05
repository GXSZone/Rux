//! Code-generation helpers for packed sub-slices, dynamic multi-stride `Vec<T>::pop`,
//! and zero-CRT `String` byte loops (`push_str` from literal or sibling `String`).

use crate::core::BinaryOp;
use crate::mir::ir::{MirInst, MirVecOp};

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) enum StrSource {
    SliceHandle(u16),
    DynStringSlot(u16),
}

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) enum RtEmitOp {
    PushInt { dest_slot: u16, val_reg: u16, buf_slot: u16 },
    StrTrimSlice { slice_reg: u16 },
    StrTrimToDyn { src: StrSource, dest_slot: u16 },
    CopyStrRangeToDyn { src: StrSource, start_reg: u16, end_reg: u16, dest_slot: u16 },
    StrStartsWith { src: StrSource, prefix: StrSource },
    StrEndsWith { src: StrSource, suffix: StrSource },
    StrEq { lhs: StrSource, rhs: StrSource, is_ne: bool },
    StrParseI32 { src: StrSource, dst_res_slot: u16 },
    SubslicePack { br: u16, sr: u16, er: u16 },
    StringAppend { dest_slot: u16, is_lit: bool, src_id: u16, len_reg: u16 },
    CopySlots { src_base: u16, dst_base: u16, count: u16 },
    MainResultBranch { tag_r: u16, err_v: u16 },
    DynPop { vslot: u16, dst_opt_slot: u16, stride: u16 },
}

pub(in crate::mir) struct MirEmitView<'a> {
    insts: &'a mut Vec<MirInst>,
    next_reg: &'a mut u16,
    next_lbl: &'a mut u16,
}

impl<'a> MirEmitView<'a> {
    pub(in crate::mir) fn new(
        insts: &'a mut Vec<MirInst>,
        next_reg: &'a mut u16,
        next_lbl: &'a mut u16,
    ) -> Self {
        Self {
            insts,
            next_reg,
            next_lbl,
        }
    }

    pub(in crate::mir) fn emit(&mut self, op: RtEmitOp) -> u16 {
        match op {
            RtEmitOp::PushInt { dest_slot, val_reg, buf_slot } => {
                self.emit_push_int(dest_slot, val_reg, buf_slot);
                0
            }
            RtEmitOp::StrTrimSlice { slice_reg } => self.emit_str_trim_slice(slice_reg),
            RtEmitOp::StrTrimToDyn { src, dest_slot } => {
                self.emit_str_trim_to_dyn(src, dest_slot);
                0
            }
            RtEmitOp::CopyStrRangeToDyn { src, start_reg, end_reg, dest_slot } => {
                self.emit_copy_str_range_to_dyn(src, start_reg, end_reg, dest_slot);
                0
            }
            RtEmitOp::StrStartsWith { src, prefix } => self.emit_str_cmp(src, prefix, false, false, false),
            RtEmitOp::StrEndsWith { src, suffix } => self.emit_str_cmp(src, suffix, false, false, true),
            RtEmitOp::StrEq { lhs, rhs, is_ne } => self.emit_str_cmp(lhs, rhs, true, is_ne, false),
            RtEmitOp::StrParseI32 { src, dst_res_slot } => self.emit_str_parse_i32(src, dst_res_slot),
            RtEmitOp::SubslicePack { br, sr, er } => self.emit_subslice_pack(br, sr, er),
            RtEmitOp::StringAppend { dest_slot, is_lit, src_id, len_reg } => {
                self.emit_string_append(dest_slot, is_lit, src_id, len_reg);
                0
            }
            RtEmitOp::CopySlots { src_base, dst_base, count } => {
                self.emit_copy_slots(src_base, dst_base, count)
            }
            RtEmitOp::MainResultBranch { tag_r, err_v } => self.emit_main_result_branch(tag_r, err_v),
            RtEmitOp::DynPop { vslot, dst_opt_slot, stride } => {
                self.emit_dyn_pop(vslot, dst_opt_slot, stride);
                0
            }
        }
    }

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

    #[inline]
    fn imm(&mut self, v: i32) -> u16 {
        let r = self.reg();
        self.insts.push(MirInst::LoadImm { dst: r, imm: v });
        r
    }

    #[inline]
    fn bin(&mut self, op: BinaryOp, lhs: u16, rhs: u16) -> u16 {
        let r = self.reg();
        self.insts.push(MirInst::BinOp {
            op,
            dst: r,
            lhs,
            rhs,
        });
        r
    }

    fn emit_str_len(&mut self, src: StrSource) -> u16 {
        let d = self.reg();
        match src {
            StrSource::SliceHandle(sreg) => {
                self.insts.push(MirInst::SliceLen { dst: d, src: sreg });
            }
            StrSource::DynStringSlot(slot) => {
                self.insts.push(MirInst::StackLoad {
                    dst: d,
                    base_slot: slot + 2,
                    index_reg: 0,
                    has_index: false,
                });
            }
        }
        d
    }

    fn emit_str_byte(&mut self, src: StrSource, idx_reg: u16) -> u16 {
        let d = self.reg();
        match src {
            StrSource::SliceHandle(sreg) => {
                self.insts.push(MirInst::SliceLoadByte {
                    dst: d,
                    slice: sreg,
                    index: idx_reg,
                });
            }
            StrSource::DynStringSlot(slot) => {
                self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                    dst: d,
                    base_slot: slot,
                    index_reg: idx_reg,
                }));
            }
        }
        d
    }

    fn emit_is_ascii_ws(&mut self, ch: u16) -> u16 {
        let c32 = self.imm(32);
        let c9 = self.imm(9);
        let c10 = self.imm(10);
        let c13 = self.imm(13);
        let e1 = self.bin(BinaryOp::Eq, ch, c32);
        let e2 = self.bin(BinaryOp::Eq, ch, c9);
        let e3 = self.bin(BinaryOp::Eq, ch, c10);
        let e4 = self.bin(BinaryOp::Eq, ch, c13);
        let o12 = self.bin(BinaryOp::BitOr, e1, e2);
        let o34 = self.bin(BinaryOp::BitOr, e3, e4);
        self.bin(BinaryOp::BitOr, o12, o34)
    }

    fn emit_push_int(&mut self, dest_slot: u16, val_reg: u16, buf_slot: u16) {
        let zero = self.imm(0);
        let one = self.imm(1);
        let ten = self.imm(10);
        let c45 = self.imm(45);
        let c48 = self.imm(48);

        let n = self.reg();
        let is_neg = self.bin(BinaryOp::Lt, val_reg, zero);
        let l_nonneg = self.lbl();
        let l_check_zero = self.lbl();
        let l_nonzero = self.lbl();
        let l_div_loop = self.lbl();
        let l_emit_loop = self.lbl();
        let l_done = self.lbl();

        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_neg,
            target_label: l_nonneg,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: c45,
        }));
        self.insts.push(MirInst::MoveReg {
            dst: n,
            src: val_reg,
        });
        self.insts.push(MirInst::Jump(l_check_zero));

        self.insts.push(MirInst::Label(l_nonneg));
        let neg_v = self.bin(BinaryOp::Sub, zero, val_reg);
        self.insts.push(MirInst::MoveReg { dst: n, src: neg_v });

        self.insts.push(MirInst::Label(l_check_zero));
        let is_zero = self.bin(BinaryOp::Eq, n, zero);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_zero,
            target_label: l_nonzero,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: c48,
        }));
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_nonzero));
        let cnt = self.imm(0);
        self.insts.push(MirInst::Label(l_div_loop));
        let has_more = self.bin(BinaryOp::Lt, n, zero);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: has_more,
            target_label: l_emit_loop,
        });
        let rem = self.bin(BinaryOp::Rem, n, ten);
        let digit = self.bin(BinaryOp::Sub, c48, rem);
        self.insts.push(MirInst::StackStore {
            base_slot: buf_slot,
            index_reg: cnt,
            has_index: true,
            src: digit,
        });
        let next_cnt = self.bin(BinaryOp::Add, cnt, one);
        self.insts.push(MirInst::MoveReg {
            dst: cnt,
            src: next_cnt,
        });
        let next_n = self.bin(BinaryOp::Div, n, ten);
        self.insts.push(MirInst::MoveReg {
            dst: n,
            src: next_n,
        });
        self.insts.push(MirInst::Jump(l_div_loop));

        self.insts.push(MirInst::Label(l_emit_loop));
        let emit_more = self.bin(BinaryOp::Gt, cnt, zero);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: emit_more,
            target_label: l_done,
        });
        let dec_cnt = self.bin(BinaryOp::Sub, cnt, one);
        self.insts.push(MirInst::MoveReg {
            dst: cnt,
            src: dec_cnt,
        });
        let ch = self.reg();
        self.insts.push(MirInst::StackLoad {
            dst: ch,
            base_slot: buf_slot,
            index_reg: cnt,
            has_index: true,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: ch,
        }));
        self.insts.push(MirInst::Jump(l_emit_loop));

        self.insts.push(MirInst::Label(l_done));
    }

    fn emit_str_trim_bounds(&mut self, src: StrSource) -> (u16, u16) {
        let len_r = self.emit_str_len(src);
        let start = self.imm(0);
        let end = self.reg();
        self.insts.push(MirInst::MoveReg {
            dst: end,
            src: len_r,
        });
        let one = self.imm(1);

        let l_left = self.lbl();
        let l_right = self.lbl();
        let l_done = self.lbl();

        self.insts.push(MirInst::Label(l_left));
        let cond_l = self.bin(BinaryOp::Lt, start, end);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond_l,
            target_label: l_right,
        });
        let ch_l = self.emit_str_byte(src, start);
        let ws_l = self.emit_is_ascii_ws(ch_l);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ws_l,
            target_label: l_right,
        });
        let next_s = self.bin(BinaryOp::Add, start, one);
        self.insts.push(MirInst::MoveReg {
            dst: start,
            src: next_s,
        });
        self.insts.push(MirInst::Jump(l_left));

        self.insts.push(MirInst::Label(l_right));
        let cond_r = self.bin(BinaryOp::Gt, end, start);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond_r,
            target_label: l_done,
        });
        let prev_e = self.bin(BinaryOp::Sub, end, one);
        let ch_r = self.emit_str_byte(src, prev_e);
        let ws_r = self.emit_is_ascii_ws(ch_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ws_r,
            target_label: l_done,
        });
        self.insts.push(MirInst::MoveReg {
            dst: end,
            src: prev_e,
        });
        self.insts.push(MirInst::Jump(l_right));

        self.insts.push(MirInst::Label(l_done));
        (start, end)
    }

    fn emit_str_trim_slice(&mut self, slice_reg: u16) -> u16 {
        let (start, end) = self.emit_str_trim_bounds(StrSource::SliceHandle(slice_reg));
        self.emit_subslice_pack(slice_reg, start, end)
    }

    fn emit_copy_str_range_to_dyn(
        &mut self,
        src: StrSource,
        start_reg: u16,
        end_reg: u16,
        dest_slot: u16,
    ) {
        self.insts
            .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_slot }));
        let len_r = self.emit_str_len(src);
        let zero = self.imm(0);
        let one = self.imm(1);

        let start = self.reg();
        self.insts.push(MirInst::MoveReg {
            dst: start,
            src: start_reg,
        });
        let s_lt_0 = self.bin(BinaryOp::Lt, start, zero);
        let l_s_nonneg = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: s_lt_0,
            target_label: l_s_nonneg,
        });
        self.insts.push(MirInst::MoveReg {
            dst: start,
            src: zero,
        });
        self.insts.push(MirInst::Label(l_s_nonneg));
        let s_gt_len = self.bin(BinaryOp::Gt, start, len_r);
        let l_s_ok = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: s_gt_len,
            target_label: l_s_ok,
        });
        self.insts.push(MirInst::MoveReg {
            dst: start,
            src: len_r,
        });
        self.insts.push(MirInst::Label(l_s_ok));

        let end = self.reg();
        self.insts.push(MirInst::MoveReg {
            dst: end,
            src: end_reg,
        });
        let e_gt_len = self.bin(BinaryOp::Gt, end, len_r);
        let l_e_le = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: e_gt_len,
            target_label: l_e_le,
        });
        self.insts.push(MirInst::MoveReg {
            dst: end,
            src: len_r,
        });
        self.insts.push(MirInst::Label(l_e_le));
        let e_lt_s = self.bin(BinaryOp::Lt, end, start);
        let l_e_ok = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: e_lt_s,
            target_label: l_e_ok,
        });
        self.insts.push(MirInst::MoveReg {
            dst: end,
            src: start,
        });
        self.insts.push(MirInst::Label(l_e_ok));

        let idx = self.reg();
        self.insts.push(MirInst::MoveReg {
            dst: idx,
            src: start,
        });
        let lh = self.lbl();
        let lx = self.lbl();
        self.insts.push(MirInst::Label(lh));
        let cond = self.bin(BinaryOp::Lt, idx, end);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: lx,
        });
        let ch = self.emit_str_byte(src, idx);
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: ch,
        }));
        let ni = self.bin(BinaryOp::Add, idx, one);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni });
        self.insts.push(MirInst::Jump(lh));
        self.insts.push(MirInst::Label(lx));
    }

    fn emit_str_trim_to_dyn(&mut self, src: StrSource, dest_slot: u16) {
        let (start, end) = self.emit_str_trim_bounds(src);
        self.emit_copy_str_range_to_dyn(src, start, end, dest_slot);
    }

    fn emit_str_cmp(
        &mut self,
        src: StrSource,
        prefix: StrSource,
        exact_len: bool,
        invert: bool,
        from_end: bool,
    ) -> u16 {
        let s_len = self.emit_str_len(src);
        let p_len = self.emit_str_len(prefix);
        let init_val = if invert { 1 } else { 0 };
        let match_val = if invert { 0 } else { 1 };
        let res = self.imm(init_val);
        let idx = self.imm(0);
        let one = self.imm(1);
        let m_const = self.imm(match_val);

        let l_loop = self.lbl();
        let l_match = self.lbl();
        let l_done = self.lbl();

        let len_op = if exact_len { BinaryOp::Eq } else { BinaryOp::Ge };
        let len_ok = self.bin(len_op, s_len, p_len);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: len_ok,
            target_label: l_done,
        });
        let start_off = from_end.then(|| self.bin(BinaryOp::Sub, s_len, p_len));

        self.insts.push(MirInst::Label(l_loop));
        let more = self.bin(BinaryOp::Lt, idx, p_len);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: more,
            target_label: l_match,
        });
        let src_pos = match start_off {
            Some(off) => self.bin(BinaryOp::Add, off, idx),
            None => idx,
        };
        let sb = self.emit_str_byte(src, src_pos);
        let pb = self.emit_str_byte(prefix, idx);
        let eq = self.bin(BinaryOp::Eq, sb, pb);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: eq,
            target_label: l_done,
        });
        let ni = self.bin(BinaryOp::Add, idx, one);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni });
        self.insts.push(MirInst::Jump(l_loop));

        self.insts.push(MirInst::Label(l_match));
        self.insts.push(MirInst::MoveReg {
            dst: res,
            src: m_const,
        });
        self.insts.push(MirInst::Label(l_done));
        res
    }

    fn emit_str_parse_i32(&mut self, src: StrSource, dst_res_slot: u16) -> u16 {
        let len_r = self.emit_str_len(src);
        let zero = self.imm(0);
        let one = self.imm(1);
        let ten = self.imm(10);
        let c43 = self.imm(43);
        let c45 = self.imm(45);
        let c48 = self.imm(48);
        let c57 = self.imm(57);
        let c7 = self.imm(7);
        let c8 = self.imm(8);
        let lim_div10 = self.imm(-214_748_364);

        let tag = self.imm(0);
        let out_val = self.imm(0);
        let idx = self.imm(0);
        let neg = self.imm(0);
        let acc = self.imm(0);

        let l_check_plus = self.lbl();
        let l_after_sign = self.lbl();
        let l_loop = self.lbl();
        let l_accum = self.lbl();
        let l_finish = self.lbl();
        let l_neg_done = self.lbl();
        let l_err = self.lbl();
        let l_store = self.lbl();

        let non_empty = self.bin(BinaryOp::Gt, len_r, zero);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: non_empty,
            target_label: l_err,
        });

        let b0 = self.emit_str_byte(src, idx);
        let is_minus = self.bin(BinaryOp::Eq, b0, c45);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_minus,
            target_label: l_check_plus,
        });
        self.insts.push(MirInst::MoveReg {
            dst: neg,
            src: one,
        });
        self.insts.push(MirInst::MoveReg {
            dst: idx,
            src: one,
        });
        self.insts.push(MirInst::Jump(l_after_sign));

        self.insts.push(MirInst::Label(l_check_plus));
        let is_plus = self.bin(BinaryOp::Eq, b0, c43);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_plus,
            target_label: l_after_sign,
        });
        self.insts.push(MirInst::MoveReg {
            dst: idx,
            src: one,
        });

        self.insts.push(MirInst::Label(l_after_sign));
        let has_digits = self.bin(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: has_digits,
            target_label: l_err,
        });

        self.insts.push(MirInst::Label(l_loop));
        let more = self.bin(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: more,
            target_label: l_finish,
        });
        let ch = self.emit_str_byte(src, idx);
        let ge0 = self.bin(BinaryOp::Ge, ch, c48);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: ge0,
            target_label: l_err,
        });
        let le9 = self.bin(BinaryOp::Le, ch, c57);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: le9,
            target_label: l_err,
        });
        let d = self.bin(BinaryOp::Sub, ch, c48);

        let too_small = self.bin(BinaryOp::Lt, acc, lim_div10);
        let not_too_small = self.bin(BinaryOp::Eq, too_small, zero);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: not_too_small,
            target_label: l_err,
        });
        let at_lim = self.bin(BinaryOp::Eq, acc, lim_div10);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: at_lim,
            target_label: l_accum,
        });
        let max_d = self.reg();
        self.insts.push(MirInst::MoveReg {
            dst: max_d,
            src: c7,
        });
        let l_cmp_d = self.lbl();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: neg,
            target_label: l_cmp_d,
        });
        self.insts.push(MirInst::MoveReg {
            dst: max_d,
            src: c8,
        });
        self.insts.push(MirInst::Label(l_cmp_d));
        let d_ok = self.bin(BinaryOp::Le, d, max_d);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: d_ok,
            target_label: l_err,
        });

        self.insts.push(MirInst::Label(l_accum));
        let acc10 = self.bin(BinaryOp::Mul, acc, ten);
        let next_acc = self.bin(BinaryOp::Sub, acc10, d);
        self.insts.push(MirInst::MoveReg {
            dst: acc,
            src: next_acc,
        });
        let ni = self.bin(BinaryOp::Add, idx, one);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni });
        self.insts.push(MirInst::Jump(l_loop));

        self.insts.push(MirInst::Label(l_finish));
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: neg,
            target_label: l_neg_done,
        });
        self.insts.push(MirInst::MoveReg {
            dst: out_val,
            src: acc,
        });
        self.insts.push(MirInst::MoveReg {
            dst: tag,
            src: one,
        });
        self.insts.push(MirInst::Jump(l_store));

        self.insts.push(MirInst::Label(l_neg_done));
        let pos_v = self.bin(BinaryOp::Sub, zero, acc);
        self.insts.push(MirInst::MoveReg {
            dst: out_val,
            src: pos_v,
        });
        self.insts.push(MirInst::MoveReg {
            dst: tag,
            src: one,
        });
        self.insts.push(MirInst::Jump(l_store));

        self.insts.push(MirInst::Label(l_err));
        self.insts.push(MirInst::MoveReg {
            dst: tag,
            src: zero,
        });
        self.insts.push(MirInst::MoveReg {
            dst: out_val,
            src: zero,
        });

        self.insts.push(MirInst::Label(l_store));
        self.insts.push(MirInst::StackStore {
            base_slot: dst_res_slot,
            index_reg: 0,
            has_index: false,
            src: tag,
        });
        self.insts.push(MirInst::StackStore {
            base_slot: dst_res_slot + 1,
            index_reg: 0,
            has_index: false,
            src: out_val,
        });
        tag
    }

    fn emit_subslice_pack(&mut self, br: u16, sr: u16, er: u16) -> u16 {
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

    fn emit_string_append(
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

    fn emit_copy_slots(&mut self, src_base: u16, dst_base: u16, count: u16) -> u16 {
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

    fn emit_main_result_branch(&mut self, tag_r: u16, err_v: u16) -> u16 {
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

    fn emit_dyn_pop(&mut self, vslot: u16, dst_opt_slot: u16, stride: u16) {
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

