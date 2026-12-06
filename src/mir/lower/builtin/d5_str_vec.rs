//! MIR lowering for `__rux_vec_pop_front_char`, `__rux_str_parse_f64`, and `__rux_str_parse_f32`.

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::is_str_like_ty;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{FloatBinOp, FloatCvtKind, MirFloatOp, MirInst, MirVecOp};
use crate::mir::rt::RtEmitOp;

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn append_str_arg_with_arr(&mut self, dest_slot: u16, arg_expr: ExprId) -> bool {
        if let Some((src_slot, sty)) = self.eval_temp_agg_borrowed_slot_arr(arg_expr) {
            if is_str_like_ty(sty) {
                let lreg = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: lreg,
                    base_slot: src_slot + 2,
                    index_reg: 0,
                    has_index: false,
                });
                self.emit_rt(RtEmitOp::StringAppend {
                    dest_slot,
                    is_lit: false,
                    src_id: src_slot,
                    len_reg: lreg,
                });
                return true;
            }
        }
        false
    }

    pub(in crate::mir::lower) fn lower_vec_pop_front_char(&mut self, args: &[ExprId]) -> u16 {
        let (vslot, wb) = if let Some((slot, _, w)) = self.resolve_mut_agg_target(args[0]) {
            (slot, w)
        } else {
            (self.resolve_vec_slot(args[0]), None)
        };
        let len_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: len_r,
            base_slot: vslot + 2,
            index_reg: 0,
            has_index: false,
        });
        let c0 = self.imm32(0);
        let c1 = self.imm32(1);
        let ch_r = self.alloc_reg();
        self.insts.push(MirInst::VecOp(MirVecOp::Get {
            dst: ch_r,
            base_slot: vslot,
            index_reg: c0,
        }));
        let idx = self.imm32(1);
        let l_shift = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::Label(l_shift));
        let keep = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: keep,
            target_label: l_done,
        });
        let cur_v = self.alloc_reg();
        self.insts.push(MirInst::VecOp(MirVecOp::Get {
            dst: cur_v,
            base_slot: vslot,
            index_reg: idx,
        }));
        let dst_idx = self.bin32(BinaryOp::Sub, idx, c1);
        self.insts.push(MirInst::VecOp(MirVecOp::Set {
            base_slot: vslot,
            index_reg: dst_idx,
            val_reg: cur_v,
        }));
        let next_idx = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg {
            dst: idx,
            src: next_idx,
        });
        self.insts.push(MirInst::Jump(l_shift));
        self.insts.push(MirInst::Label(l_done));
        let new_len = self.bin32(BinaryOp::Sub, len_r, c1);
        self.insts.push(MirInst::StackStore {
            base_slot: vslot + 2,
            index_reg: 0,
            has_index: false,
            src: new_len,
        });
        if let Some(w) = wb {
            self.emit_indirect_or_elem_writeback(&w);
        }
        ch_r
    }

    /// Lowers `__rux_str_parse_f64` / `__rux_str_parse_f32` into `Result<f64|f32, i32>`.
    pub(in crate::mir::lower) fn lower_str_parse_float(
        &mut self,
        arg: ExprId,
        is_f64: bool,
        dest_base: Option<u16>,
    ) -> u16 {
        let target_name = if is_f64 { "__Result_f64_i32" } else { "__Result_f32_i32" };
        let (_, ok_disc, err_disc) = self.find_named_result_meta(target_name);
        let (src, _) = self.prepare_str_input(arg);
        let len_r = self.emit_str_src_len(src);

        let c0 = self.imm32(0);
        let c1 = self.imm32(1);
        let c43 = self.imm32(b'+' as i32);
        let c45 = self.imm32(b'-' as i32);
        let c46 = self.imm32(b'.' as i32);
        let c48 = self.imm32(b'0' as i32);
        let c57 = self.imm32(b'9' as i32);
        let c69 = self.imm32(b'E' as i32);
        let c101 = self.imm32(b'e' as i32);

        let idx = self.imm32(0);
        let is_neg = self.imm32(0);
        let digits = self.imm32(0);
        let acc_f = self.alloc_reg();
        let k0_64 = self.imm64(0);
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::F64FromBits,
            dst: acc_f,
            src: k0_64,
        }));
        let f10 = self.alloc_reg();
        let k10_64 = self.imm64(10);
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::I64ToF64,
            dst: f10,
            src: k10_64,
        }));
        let frac_scale = self.alloc_reg();
        let k1_64 = self.imm64(1);
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::I64ToF64,
            dst: frac_scale,
            src: k1_64,
        }));

        let l_after_sign = self.alloc_label();
        let l_not_minus = self.alloc_label();
        let l_int_loop = self.alloc_label();
        let l_frac_start = self.alloc_label();
        let l_frac_loop = self.alloc_label();
        let l_exp_start = self.alloc_label();
        let l_exp_sign = self.alloc_label();
        let l_exp_not_minus = self.alloc_label();
        let l_exp_loop = self.alloc_label();
        let l_exp_apply = self.alloc_label();
        let l_exp_pos = self.alloc_label();
        let l_exp_neg = self.alloc_label();
        let l_finish = self.alloc_label();
        let l_err = self.alloc_label();
        let l_done = self.alloc_label();

        let non_empty = self.bin32(BinaryOp::Gt, len_r, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: non_empty, target_label: l_err });
        let ch0 = self.emit_str_src_byte(src, idx);
        let eq_minus = self.bin32(BinaryOp::Eq, ch0, c45);
        self.insts.push(MirInst::JumpIfZero { cond_reg: eq_minus, target_label: l_not_minus });
        self.insts.push(MirInst::MoveReg { dst: is_neg, src: c1 });
        self.insts.push(MirInst::MoveReg { dst: idx, src: c1 });
        self.insts.push(MirInst::Jump(l_after_sign));
        self.insts.push(MirInst::Label(l_not_minus));
        let eq_plus = self.bin32(BinaryOp::Eq, ch0, c43);
        self.insts.push(MirInst::JumpIfZero { cond_reg: eq_plus, target_label: l_after_sign });
        self.insts.push(MirInst::MoveReg { dst: idx, src: c1 });
        self.insts.push(MirInst::Label(l_after_sign));

        // Integer digits loop.
        self.insts.push(MirInst::Label(l_int_loop));
        let more_i = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: more_i, target_label: l_finish });
        let chi = self.emit_str_src_byte(src, idx);
        let ge0 = self.bin32(BinaryOp::Ge, chi, c48);
        let le9 = self.bin32(BinaryOp::Le, chi, c57);
        let is_d = self.bin32(BinaryOp::BitAnd, ge0, le9);
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_d, target_label: l_frac_start });
        let d_val = self.bin32(BinaryOp::Sub, chi, c48);
        let d64 = self.alloc_reg();
        self.insts.push(MirInst::IntCvt { dst: d64, src: d_val, src_bits: 32, dst_bits: 64, signed: false });
        let df = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::I64ToF64, dst: df, src: d64 }));
        let mul10 = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64: true, dst: mul10, lhs: acc_f, rhs: f10 }));
        let add_d = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Add, is_f64: true, dst: add_d, lhs: mul10, rhs: df }));
        self.insts.push(MirInst::MoveReg { dst: acc_f, src: add_d });
        let nd1 = self.bin32(BinaryOp::Add, digits, c1);
        self.insts.push(MirInst::MoveReg { dst: digits, src: nd1 });
        let ni1 = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni1 });
        self.insts.push(MirInst::Jump(l_int_loop));

        // Optional fractional part.
        self.insts.push(MirInst::Label(l_frac_start));
        let is_dot = self.bin32(BinaryOp::Eq, chi, c46);
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_dot, target_label: l_exp_start });
        let ni_dot = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni_dot });
        self.insts.push(MirInst::Label(l_frac_loop));
        let more_f = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: more_f, target_label: l_finish });
        let chf = self.emit_str_src_byte(src, idx);
        let ge0f = self.bin32(BinaryOp::Ge, chf, c48);
        let le9f = self.bin32(BinaryOp::Le, chf, c57);
        let is_df = self.bin32(BinaryOp::BitAnd, ge0f, le9f);
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_df, target_label: l_exp_start });
        let df_val = self.bin32(BinaryOp::Sub, chf, c48);
        let df64 = self.alloc_reg();
        self.insts.push(MirInst::IntCvt { dst: df64, src: df_val, src_bits: 32, dst_bits: 64, signed: false });
        let dff = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::I64ToF64, dst: dff, src: df64 }));
        let next_sc = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Div, is_f64: true, dst: next_sc, lhs: frac_scale, rhs: f10 }));
        self.insts.push(MirInst::MoveReg { dst: frac_scale, src: next_sc });
        let term = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64: true, dst: term, lhs: dff, rhs: frac_scale }));
        let add_f = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Add, is_f64: true, dst: add_f, lhs: acc_f, rhs: term }));
        self.insts.push(MirInst::MoveReg { dst: acc_f, src: add_f });
        let nd2 = self.bin32(BinaryOp::Add, digits, c1);
        self.insts.push(MirInst::MoveReg { dst: digits, src: nd2 });
        let ni2 = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni2 });
        self.insts.push(MirInst::Jump(l_frac_loop));

        // Optional exponent part.
        self.insts.push(MirInst::Label(l_exp_start));
        let have_mant = self.bin32(BinaryOp::Gt, digits, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: have_mant, target_label: l_err });
        let che = self.emit_str_src_byte(src, idx);
        let is_el = self.bin32(BinaryOp::Eq, che, c101);
        let is_eu = self.bin32(BinaryOp::Eq, che, c69);
        let is_e = self.bin32(BinaryOp::BitOr, is_el, is_eu);
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_e, target_label: l_err });
        let ni_e = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni_e });
        let exp_neg = self.imm32(0);
        let exp_val = self.imm32(0);
        let exp_digits = self.imm32(0);
        let has_ec = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: has_ec, target_label: l_err });
        self.insts.push(MirInst::Label(l_exp_sign));
        let ces = self.emit_str_src_byte(src, idx);
        let e_min = self.bin32(BinaryOp::Eq, ces, c45);
        self.insts.push(MirInst::JumpIfZero { cond_reg: e_min, target_label: l_exp_not_minus });
        self.insts.push(MirInst::MoveReg { dst: exp_neg, src: c1 });
        let ni_em = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni_em });
        self.insts.push(MirInst::Jump(l_exp_loop));
        self.insts.push(MirInst::Label(l_exp_not_minus));
        let e_pls = self.bin32(BinaryOp::Eq, ces, c43);
        self.insts.push(MirInst::JumpIfZero { cond_reg: e_pls, target_label: l_exp_loop });
        let ni_ep = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni_ep });

        self.insts.push(MirInst::Label(l_exp_loop));
        let more_e = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: more_e, target_label: l_exp_apply });
        let ch_ed = self.emit_str_src_byte(src, idx);
        let ge0e = self.bin32(BinaryOp::Ge, ch_ed, c48);
        let le9e = self.bin32(BinaryOp::Le, ch_ed, c57);
        let is_ed = self.bin32(BinaryOp::BitAnd, ge0e, le9e);
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_ed, target_label: l_err });
        let ed_v = self.bin32(BinaryOp::Sub, ch_ed, c48);
        let c10 = self.imm32(10);
        let ev10 = self.bin32(BinaryOp::Mul, exp_val, c10);
        let ev_n = self.bin32(BinaryOp::Add, ev10, ed_v);
        self.insts.push(MirInst::MoveReg { dst: exp_val, src: ev_n });
        let ned = self.bin32(BinaryOp::Add, exp_digits, c1);
        self.insts.push(MirInst::MoveReg { dst: exp_digits, src: ned });
        let ni_ed = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: ni_ed });
        self.insts.push(MirInst::Jump(l_exp_loop));

        self.insts.push(MirInst::Label(l_exp_apply));
        let have_ed = self.bin32(BinaryOp::Gt, exp_digits, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: have_ed, target_label: l_err });
        self.insts.push(MirInst::JumpIfZero { cond_reg: exp_neg, target_label: l_exp_pos });
        self.insts.push(MirInst::Label(l_exp_neg));
        let en_rem = self.bin32(BinaryOp::Gt, exp_val, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: en_rem, target_label: l_finish });
        let div10 = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Div, is_f64: true, dst: div10, lhs: acc_f, rhs: f10 }));
        self.insts.push(MirInst::MoveReg { dst: acc_f, src: div10 });
        let ev_d = self.bin32(BinaryOp::Sub, exp_val, c1);
        self.insts.push(MirInst::MoveReg { dst: exp_val, src: ev_d });
        self.insts.push(MirInst::Jump(l_exp_neg));

        self.insts.push(MirInst::Label(l_exp_pos));
        let ep_rem = self.bin32(BinaryOp::Gt, exp_val, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: ep_rem, target_label: l_finish });
        let m10 = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64: true, dst: m10, lhs: acc_f, rhs: f10 }));
        self.insts.push(MirInst::MoveReg { dst: acc_f, src: m10 });
        let ev_d2 = self.bin32(BinaryOp::Sub, exp_val, c1);
        self.insts.push(MirInst::MoveReg { dst: exp_val, src: ev_d2 });
        self.insts.push(MirInst::Jump(l_exp_pos));

        self.insts.push(MirInst::Label(l_finish));
        let has_d = self.bin32(BinaryOp::Gt, digits, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: has_d, target_label: l_err });
        let l_sign_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_neg, target_label: l_sign_done });
        let neg_f = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Neg { is_f64: true, dst: neg_f, src: acc_f }));
        self.insts.push(MirInst::MoveReg { dst: acc_f, src: neg_f });
        self.insts.push(MirInst::Label(l_sign_done));

        let tag_reg = self.alloc_reg();
        let out_bits = self.alloc_reg();
        let ok_r = self.imm32(ok_disc);
        self.insts.push(MirInst::MoveReg { dst: tag_reg, src: ok_r });
        if is_f64 {
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToBits,
                dst: out_bits,
                src: acc_f,
            }));
        } else {
            let f32_r = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToF32,
                dst: f32_r,
                src: acc_f,
            }));
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F32ToBits,
                dst: out_bits,
                src: f32_r,
            }));
        }
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_err));
        let err_r = self.imm32(err_disc);
        self.insts.push(MirInst::MoveReg { dst: tag_reg, src: err_r });
        self.insts.push(MirInst::MoveReg { dst: out_bits, src: k0_64 });

        self.insts.push(MirInst::Label(l_done));
        if let Some(db) = dest_base {
            self.insts.push(MirInst::StackStore {
                base_slot: db,
                index_reg: 0,
                has_index: false,
                src: tag_reg,
            });
            if is_f64 {
                self.insts.push(MirInst::StackStore64 {
                    base_slot: db + 1,
                    index_reg: 0,
                    has_index: false,
                    src: out_bits,
                });
            } else {
                self.insts.push(MirInst::StackStore {
                    base_slot: db + 1,
                    index_reg: 0,
                    has_index: false,
                    src: out_bits,
                });
            }
            0
        } else {
            let _ = TypeKind::Primitive("f64");
            let _ = TypeId::F64;
            tag_reg
        }
    }

    /// Lowers `__rux_eprint(val, newline)` using the MIR print lowering path.
    pub(super) fn lower_eprint_call(&mut self, args: &[ExprId]) -> u16 {
        let nl = args
            .get(1)
            .and_then(|&id| self.table.pod.expr_node(id))
            .is_some_and(|(v, _)| matches!(v, ExprView::BoolLit(true)));
        let _ = self.lower_print_value(args[0], nl);
        self.imm32(0)
    }

    /// Lowers `std::iter::repeat(ch).take(n).collect::<String>()` into repeated UTF-8 pushes.
    pub(super) fn lower_str_repeat_char(&mut self, args: &[ExprId], dest_base: Option<u16>) -> u16 {
        let slot = dest_base.unwrap_or_else(|| self.alloc_agg(4));
        self.insts.push(MirInst::VecOp(MirVecOp::Init { base_slot: slot }));
        let ch_r = (self.eval_expr_cb)(self, args[0]);
        let cnt_r = (self.eval_expr_cb)(self, args[1]);
        let c0 = self.imm32(0);
        let c1 = self.imm32(1);
        let idx = self.alloc_reg();
        self.insts.push(MirInst::MoveReg { dst: idx, src: c0 });
        let (l_loop, l_done) = (self.alloc_label(), self.alloc_label());
        self.insts.push(MirInst::Label(l_loop));
        let cond = self.bin32(BinaryOp::ULt, idx, cnt_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: cond, target_label: l_done });
        self.emit_push_utf8_char(slot, ch_r);
        let next = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg { dst: idx, src: next });
        self.insts.push(MirInst::Jump(l_loop));
        self.insts.push(MirInst::Label(l_done));
        if dest_base.is_some() { 0 } else { slot }
    }

    /// Lowers `str::is_char_boundary(idx)` using byte length and UTF-8 continuation-byte mask.
    pub(super) fn lower_str_is_char_boundary(&mut self, args: &[ExprId]) -> u16 {
        let (src, tmp) = self.prepare_str_input(args[0]);
        let idx_r = (self.eval_expr_cb)(self, args[1]);
        let len_r = self.emit_str_src_len(src);
        let (c0, c1) = (self.imm32(0), self.imm32(1));
        let out_r = self.alloc_reg();
        self.insts.push(MirInst::MoveReg { dst: out_r, src: c0 });
        let (l_chk_b, l_done) = (self.alloc_label(), self.alloc_label());
        let is_end = self.bin32(BinaryOp::Eq, idx_r, len_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_end, target_label: l_chk_b });
        self.insts.push(MirInst::MoveReg { dst: out_r, src: c1 });
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_chk_b));
        let in_b = self.bin32(BinaryOp::ULt, idx_r, len_r);
        self.insts.push(MirInst::JumpIfZero { cond_reg: in_b, target_label: l_done });
        let b = self.emit_str_src_byte(src, idx_r);
        let c_0xc0 = self.imm32(0xC0);
        let c_0x80 = self.imm32(0x80);
        let m = self.bin32(BinaryOp::BitAnd, b, c_0xc0);
        let ok = self.bin32(BinaryOp::Ne, m, c_0x80);
        self.insts.push(MirInst::MoveReg { dst: out_r, src: ok });
        self.insts.push(MirInst::Label(l_done));
        self.free_temp_str(tmp);
        out_r
    }

    /// Lowers `f64::is_finite()` via IEEE-754 exponent bit inspection.
    pub(super) fn lower_f64_is_finite(&mut self, arg: ExprId) -> u16 {
        let f_r = (self.eval_expr_cb)(self, arg);
        let bits = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::F64ToBits, dst: bits, src: f_r,
        }));
        let exp_m = self.imm64(0x7FF0_0000_0000_0000);
        let exp = self.bin64(BinaryOp::BitAnd, bits, exp_m);
        self.bin64(BinaryOp::Ne, exp, exp_m)
    }

    /// Lowers `f64::fract()` as `x - trunc(x)` with large-magnitude and NaN handling.
    pub(super) fn lower_f64_fract(&mut self, arg: ExprId) -> u16 {
        let f_r = (self.eval_expr_cb)(self, arg);
        let bits = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::F64ToBits, dst: bits, src: f_r,
        }));
        let abs_mask = self.imm64(0x7FFF_FFFF_FFFF_FFFF);
        let lim_2p52 = self.imm64(0x4330_0000_0000_0000);
        let abs_b = self.bin64(BinaryOp::BitAnd, bits, abs_mask);
        let small = self.bin64(BinaryOp::ULt, abs_b, lim_2p52);
        let (l_big, l_done) = (self.alloc_label(), self.alloc_label());
        let out_r = self.alloc_reg();
        self.insts.push(MirInst::JumpIfZero { cond_reg: small, target_label: l_big });
        let (i_r, tr_r) = (self.alloc_reg(), self.alloc_reg());
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI64, dst: i_r, src: f_r }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::I64ToF64, dst: tr_r, src: i_r }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Sub, is_f64: true, dst: out_r, lhs: f_r, rhs: tr_r,
        }));
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_big));
        self.insts.push(MirInst::MoveReg { dst: out_r, src: f_r });
        let inf_b = self.imm64(0x7FF0_0000_0000_0000);
        let is_nan = self.bin64(BinaryOp::UGt, abs_b, inf_b);
        let c0 = self.imm32(0);
        let not_nan = self.bin32(BinaryOp::Eq, is_nan, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: not_nan, target_label: l_done });
        let z0 = self.imm64(0);
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64FromBits, dst: out_r, src: z0 }));
        self.insts.push(MirInst::Label(l_done));
        out_r
    }

    /// Lowers `f64::to_string()` for JSON/diagnostic decimal serialization.
    pub(super) fn lower_f64_to_string(&mut self, arg: ExprId, dest_base: Option<u16>) -> u16 {
        let slot = dest_base.unwrap_or_else(|| self.alloc_agg(4));
        self.insts.push(MirInst::VecOp(MirVecOp::Init { base_slot: slot }));
        let f_r = (self.eval_expr_cb)(self, arg);
        let bits = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToBits, dst: bits, src: f_r }));
        let k_sign = self.imm64(0x8000_0000_0000_0000);
        let k0_64 = self.imm64(0);
        let neg_b = self.bin64(BinaryOp::BitAnd, bits, k_sign);
        let is_neg = self.bin64(BinaryOp::Ne, neg_b, k0_64);
        let (l_pos, l_frac, l_done) = (self.alloc_label(), self.alloc_label(), self.alloc_label());
        let mag_r = self.alloc_reg();
        self.insts.push(MirInst::MoveReg { dst: mag_r, src: f_r });
        self.insts.push(MirInst::JumpIfZero { cond_reg: is_neg, target_label: l_pos });
        let minus_ch = self.imm32(b'-' as i32);
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte { base_slot: slot, byte_reg: minus_ch }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Neg { is_f64: true, dst: mag_r, src: f_r }));
        self.insts.push(MirInst::Label(l_pos));
        let (int_r, tr_r, frac_r) = (self.alloc_reg(), self.alloc_reg(), self.alloc_reg());
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI64, dst: int_r, src: mag_r }));
        let buf_slot = self.alloc_agg(12);
        self.emit_rt(RtEmitOp::PushInt { dest_slot: slot, val_reg: int_r, buf_slot });
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::I64ToF64, dst: tr_r, src: int_r }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Sub, is_f64: true, dst: frac_r, lhs: mag_r, rhs: tr_r }));
        let (scale_f, half_f) = (self.alloc_reg(), self.alloc_reg());
        let k_scale = self.imm64(1_000_000);
        let k_half = self.imm64(0x3FE0_0000_0000_0000);
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::I64ToF64, dst: scale_f, src: k_scale }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64FromBits, dst: half_f, src: k_half }));
        let (sf_r, rf_r, dec_r) = (self.alloc_reg(), self.alloc_reg(), self.alloc_reg());
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64: true, dst: sf_r, lhs: frac_r, rhs: scale_f }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Add, is_f64: true, dst: rf_r, lhs: sf_r, rhs: half_f }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI64, dst: dec_r, src: rf_r }));
        let c0 = self.imm32(0);
        let has_dec = self.bin32(BinaryOp::Gt, dec_r, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: has_dec, target_label: l_done });
        let dot_ch = self.imm32(b'.' as i32);
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte { base_slot: slot, byte_reg: dot_ch }));
        let div_r = self.alloc_reg();
        let k_100k = self.imm32(100_000);
        let k_zero_ch = self.imm32(b'0' as i32);
        let k10 = self.imm32(10);
        self.insts.push(MirInst::MoveReg { dst: div_r, src: k_100k });
        self.insts.push(MirInst::Label(l_frac));
        let keep = self.bin32(BinaryOp::Gt, dec_r, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: keep, target_label: l_done });
        let d_pos = self.bin32(BinaryOp::Gt, div_r, c0);
        self.insts.push(MirInst::JumpIfZero { cond_reg: d_pos, target_label: l_done });
        let dig = self.bin32(BinaryOp::Div, dec_r, div_r);
        let ch = self.bin32(BinaryOp::Add, dig, k_zero_ch);
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte { base_slot: slot, byte_reg: ch }));
        let rem = self.bin32(BinaryOp::Rem, dec_r, div_r);
        self.insts.push(MirInst::MoveReg { dst: dec_r, src: rem });
        let ndiv = self.bin32(BinaryOp::Div, div_r, k10);
        self.insts.push(MirInst::MoveReg { dst: div_r, src: ndiv });
        self.insts.push(MirInst::Jump(l_frac));
        self.insts.push(MirInst::Label(l_done));
        if dest_base.is_some() { 0 } else { slot }
    }

    /// Lowers `Vec::swap_remove(index)` by swapping the tail element into `index` and decrementing `len`.
    pub(super) fn lower_vec_swap_remove(&mut self, args: &[ExprId], dest_base: Option<u16>) -> u16 {
        let (vslot, ety, wb) = if let Some((slot, vty, w)) = self.resolve_mut_agg_target(args[0]) {
            let e = match vty.classify() {
                TypeKind::Vec(inner) => inner,
                _ => self.resolve_vec_slot_and_elem(args[0]).1,
            };
            (slot, e, w)
        } else {
            let (s, e) = self.resolve_vec_slot_and_elem(args[0]);
            (s, e, None)
        };
        let idx_r = (self.eval_expr_cb)(self, args[1]);
        let stride = self.vec_elem_stride(ety).max(1);
        let len_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad { dst: len_r, base_slot: vslot + 2, index_reg: 0, has_index: false });
        let out_r = if let Some(db) = dest_base {
            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                dst_slot: db, base_slot: vslot, index_reg: idx_r, stride_slots: stride,
            }));
            0
        } else {
            let r = self.alloc_reg();
            if stride == 1 {
                self.insts.push(MirInst::VecOp(MirVecOp::Get { dst: r, base_slot: vslot, index_reg: idx_r }));
            } else {
                let tmp = self.alloc_agg(stride);
                self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                    dst_slot: tmp, base_slot: vslot, index_reg: idx_r, stride_slots: stride,
                }));
                self.insts.push(MirInst::StackLoad64 { dst: r, base_slot: tmp, index_reg: 0, has_index: false });
            }
            r
        };
        let c1 = self.imm32(1);
        let last_r = self.bin32(BinaryOp::Sub, len_r, c1);
        let need_swap = self.bin32(BinaryOp::ULt, idx_r, last_r);
        let l_shrink = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero { cond_reg: need_swap, target_label: l_shrink });
        if stride == 1 && dest_base.is_none() {
            let tail_r = self.alloc_reg();
            self.insts.push(MirInst::VecOp(MirVecOp::Get { dst: tail_r, base_slot: vslot, index_reg: last_r }));
            self.insts.push(MirInst::VecOp(MirVecOp::Set { base_slot: vslot, index_reg: idx_r, val_reg: tail_r }));
        } else {
            let tmp_mv = self.alloc_agg(stride);
            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                dst_slot: tmp_mv, base_slot: vslot, index_reg: last_r, stride_slots: stride,
            }));
            self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
                base_slot: vslot, index_reg: idx_r, src_slot: tmp_mv, stride_slots: stride,
            }));
        }
        self.insts.push(MirInst::Label(l_shrink));
        self.insts.push(MirInst::StackStore { base_slot: vslot + 2, index_reg: 0, has_index: false, src: last_r });
        if let Some(w) = wb {
            self.emit_indirect_or_elem_writeback(&w);
        }
        out_r
    }

    /// Lowers `Vec::swap(i, j)` in place via raw element-slot swap without moving elements.
    pub(super) fn lower_vec_swap(&mut self, args: &[ExprId]) -> u16 {
        let (vslot, ety, wb) = if let Some((slot, vty, w)) = self.resolve_mut_agg_target(args[0]) {
            let e = match vty.classify() {
                TypeKind::Vec(inner) => inner,
                _ => self.resolve_vec_slot_and_elem(args[0]).1,
            };
            (slot, e, w)
        } else {
            let (s, e) = self.resolve_vec_slot_and_elem(args[0]);
            (s, e, None)
        };
        let i_r = (self.eval_expr_cb)(self, args[1]);
        let j_r = (self.eval_expr_cb)(self, args[2]);
        let stride = self.vec_elem_stride(ety).max(1);
        let ne_r = self.bin32(BinaryOp::Ne, i_r, j_r);
        let l_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero { cond_reg: ne_r, target_label: l_done });
        if stride == 1 {
            let a_r = self.alloc_reg();
            let b_r = self.alloc_reg();
            self.insts.push(MirInst::VecOp(MirVecOp::Get { dst: a_r, base_slot: vslot, index_reg: i_r }));
            self.insts.push(MirInst::VecOp(MirVecOp::Get { dst: b_r, base_slot: vslot, index_reg: j_r }));
            self.insts.push(MirInst::VecOp(MirVecOp::Set { base_slot: vslot, index_reg: i_r, val_reg: b_r }));
            self.insts.push(MirInst::VecOp(MirVecOp::Set { base_slot: vslot, index_reg: j_r, val_reg: a_r }));
        } else {
            let tmp_a = self.alloc_agg(stride);
            let tmp_b = self.alloc_agg(stride);
            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                dst_slot: tmp_a, base_slot: vslot, index_reg: i_r, stride_slots: stride,
            }));
            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                dst_slot: tmp_b, base_slot: vslot, index_reg: j_r, stride_slots: stride,
            }));
            self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
                base_slot: vslot, index_reg: i_r, src_slot: tmp_b, stride_slots: stride,
            }));
            self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
                base_slot: vslot, index_reg: j_r, src_slot: tmp_a, stride_slots: stride,
            }));
        }
        if let Some(w) = wb {
            self.emit_indirect_or_elem_writeback(&w);
        }
        self.insts.push(MirInst::Label(l_done));
        self.imm32(0)
    }

    /// Pushes a byte or UTF-8 char onto a `String` buffer.
    pub(in crate::mir::lower) fn emit_string_push_byte_or_char(
        &mut self,
        base_slot: u16,
        arg: ExprId,
        val_reg: u16,
    ) {
        if self
            .infer_expr_scalar_ty(arg, 0)
            .is_some_and(|t| t.strip_ref() == TypeId::CHAR)
        {
            self.emit_push_utf8_char(base_slot, val_reg);
        } else {
            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                base_slot,
                byte_reg: val_reg,
            }));
        }
    }

    /// Lowers element-wise equality (`==` / `!=`) for fixed-size arrays `[T; N]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_fixed_array_eq(
        &mut self,
        is_ne: bool,
        lhs: ExprId,
        rhs: ExprId,
        arr_ty: TypeId,
        elem_ty: TypeId,
        n: usize,
        slots: u16,
    ) -> u16 {
        let s1 = self.alloc_agg(slots.max(1));
        let s2 = self.alloc_agg(slots.max(1));
        let _ = (self.eval_agg_cb)(self, lhs, s1, arr_ty);
        let _ = (self.eval_agg_cb)(self, rhs, s2, arr_ty);
        let res = self.alloc_reg();
        let l_diff = self.alloc_label();
        let l_done = self.alloc_label();
        if let Some((w, _)) = crate::mir::agg_help::subword_array_elem_bytes(elem_ty) {
            let p1 = self.alloc_agg(2);
            let p2 = self.alloc_agg(2);
            self.emit_addr_of_slot(p1, s1);
            self.emit_addr_of_slot(p2, s2);
            for k in 0..n {
                let idx_r = self.imm32(k as i32);
                let a = self.emit_subword_array_load_from_ptr(p1, idx_r, w, false);
                let b = self.emit_subword_array_load_from_ptr(p2, idx_r, w, false);
                let eq_r = self.bin32(BinaryOp::Eq, a, b);
                self.insts.push(MirInst::JumpIfZero { cond_reg: eq_r, target_label: l_diff });
            }
        } else {
            for k in 0..slots.max(1) {
                let a = self.alloc_reg();
                let b = self.alloc_reg();
                self.insts.push(MirInst::StackLoad { dst: a, base_slot: s1 + k, index_reg: 0, has_index: false });
                self.insts.push(MirInst::StackLoad { dst: b, base_slot: s2 + k, index_reg: 0, has_index: false });
                let eq_r = self.bin32(BinaryOp::Eq, a, b);
                self.insts.push(MirInst::JumpIfZero { cond_reg: eq_r, target_label: l_diff });
            }
        }
        self.insts.push(MirInst::LoadImm { dst: res, imm: if is_ne { 0 } else { 1 } });
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_diff));
        self.insts.push(MirInst::LoadImm { dst: res, imm: if is_ne { 1 } else { 0 } });
        self.insts.push(MirInst::Label(l_done));
        res
    }

    /// Lowers `ExprView::ByteStrLit` into `&[u8]`/`&str`, `String`, or `[u8; N]` stack slots.
    pub(in crate::mir::lower) fn lower_byte_str_lit_into_slots(
        &mut self,
        sym: crate::core::SymbolId,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        if matches!(dest_ty, TypeId::STR | TypeId::BYTES) {
            let sidx = self.intern_str(self.table.symbols.resolve(sym));
            self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: dest_base,
                str_idx: sidx,
            }));
        } else if dest_ty == TypeId::STRING {
            self.insts.push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
            self.lower_string_push_str(dest_base, expr_id);
        } else if let TypeKind::Array(TypeId::U8, n) = dest_ty.strip_ref().classify() {
            let bytes = self.table.symbols.resolve(sym).as_bytes().to_vec();
            let slots = n.div_ceil(4).max(1);
            for k in 0..slots {
                let mut word = 0u32;
                for b in 0..4 {
                    let idx = k * 4 + b;
                    if idx < bytes.len() && idx < n {
                        word |= (bytes[idx] as u32) << (b * 8);
                    }
                }
                let r = self.imm32(word as i32);
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base + k as u16,
                    index_reg: 0,
                    has_index: false,
                    src: r,
                });
            }
        }
        0
    }

    pub(super) fn imm32(&mut self, v: i32) -> u16 {
        let r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: r, imm: v });
        r
    }

    pub(super) fn imm64(&mut self, v: u64) -> u16 {
        let r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm64 {
            dst: r,
            lo: v as u32,
            hi: (v >> 32) as u32,
        });
        r
    }

    pub(super) fn bin32(&mut self, op: BinaryOp, lhs: u16, rhs: u16) -> u16 {
        let dst = self.alloc_reg();
        self.insts.push(MirInst::BinOp { op, dst, lhs, rhs });
        dst
    }

    pub(super) fn bin64(&mut self, op: BinaryOp, lhs: u16, rhs: u16) -> u16 {
        let dst = self.alloc_reg();
        self.insts.push(MirInst::BinOp64 { op, dst, lhs, rhs });
        dst
    }

    pub(in crate::mir::lower) fn emit_push_utf8_char(&mut self, base_slot: u16, ch_reg: u16) {
        let c80 = self.imm32(0x80);
        let c800 = self.imm32(0x800);
        let c10000 = self.imm32(0x10000);
        let c3f = self.imm32(0x3F);
        let c1f = self.imm32(0x1F);
        let c0f = self.imm32(0x0F);
        let c07 = self.imm32(0x07);
        let cc0 = self.imm32(0xC0);
        let ce0 = self.imm32(0xE0);
        let cf0 = self.imm32(0xF0);
        let c6 = self.imm32(6);
        let c12 = self.imm32(12);
        let c18 = self.imm32(18);
        let c0 = self.imm32(0);

        let l_chk2 = self.alloc_label();
        let l_chk3 = self.alloc_label();
        let l_4 = self.alloc_label();
        let l_done = self.alloc_label();

        // Treat negative u32 (invalid >= 0x80000000) as non-ASCII by checking >= 0 && < 0x80.
        let non_neg = self.bin32(BinaryOp::Ge, ch_reg, c0);
        let lt_80 = self.bin32(BinaryOp::Lt, ch_reg, c80);
        let is_1 = self.bin32(BinaryOp::BitAnd, non_neg, lt_80);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_1,
            target_label: l_chk2,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot,
            byte_reg: ch_reg,
        }));
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_chk2));
        let lt_800 = self.bin32(BinaryOp::Lt, ch_reg, c800);
        let is_2 = self.bin32(BinaryOp::BitAnd, non_neg, lt_800);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_2,
            target_label: l_chk3,
        });
        let s6 = self.bin32(BinaryOp::Shr, ch_reg, c6);
        let m1 = self.bin32(BinaryOp::BitAnd, s6, c1f);
        let b1 = self.bin32(BinaryOp::BitOr, cc0, m1);
        let m2 = self.bin32(BinaryOp::BitAnd, ch_reg, c3f);
        let b2 = self.bin32(BinaryOp::BitOr, c80, m2);
        for b in [b1, b2] {
            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                base_slot,
                byte_reg: b,
            }));
        }
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_chk3));
        let lt_10000 = self.bin32(BinaryOp::Lt, ch_reg, c10000);
        let is_3 = self.bin32(BinaryOp::BitAnd, non_neg, lt_10000);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_3,
            target_label: l_4,
        });
        let s12 = self.bin32(BinaryOp::Shr, ch_reg, c12);
        let m31 = self.bin32(BinaryOp::BitAnd, s12, c0f);
        let b31 = self.bin32(BinaryOp::BitOr, ce0, m31);
        let s6_3 = self.bin32(BinaryOp::Shr, ch_reg, c6);
        let m32 = self.bin32(BinaryOp::BitAnd, s6_3, c3f);
        let b32 = self.bin32(BinaryOp::BitOr, c80, m32);
        let m33 = self.bin32(BinaryOp::BitAnd, ch_reg, c3f);
        let b33 = self.bin32(BinaryOp::BitOr, c80, m33);
        for b in [b31, b32, b33] {
            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                base_slot,
                byte_reg: b,
            }));
        }
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_4));
        let s18 = self.bin32(BinaryOp::Shr, ch_reg, c18);
        let m41 = self.bin32(BinaryOp::BitAnd, s18, c07);
        let b41 = self.bin32(BinaryOp::BitOr, cf0, m41);
        let s12_4 = self.bin32(BinaryOp::Shr, ch_reg, c12);
        let m42 = self.bin32(BinaryOp::BitAnd, s12_4, c3f);
        let b42 = self.bin32(BinaryOp::BitOr, c80, m42);
        let s6_4 = self.bin32(BinaryOp::Shr, ch_reg, c6);
        let m43 = self.bin32(BinaryOp::BitAnd, s6_4, c3f);
        let b43 = self.bin32(BinaryOp::BitOr, c80, m43);
        let m44 = self.bin32(BinaryOp::BitAnd, ch_reg, c3f);
        let b44 = self.bin32(BinaryOp::BitOr, c80, m44);
        for b in [b41, b42, b43, b44] {
            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                base_slot,
                byte_reg: b,
            }));
        }

        self.insts.push(MirInst::Label(l_done));
    }
}
