//! Wave D5 MIR built-in lowering (`char::from_u32`, `u64::from_str_radix`,
//! `String::push(char)`, `String::write_str`/`write_char`, `__rux_write_fmt`, `Reverse::new`).

use crate::core::{BinaryOp, ExprId, TypeId};
use crate::mir::fn_ctx::{
    is_char_from_u32_name, is_reverse_new_name, parse_from_str_radix_spec, radix_result_enum_name,
    FnLowerer,
};
use crate::mir::ir::{MirInst, MirVecOp};
use crate::mir::rt::RtEmitOp;

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn emit_write_result_ok_zero(&mut self, dest_base: Option<u16>) -> u16 {
        let (_, ok_disc, _) = self.find_result_enum_meta();
        let tr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: tr,
            imm: ok_disc,
        });
        if let Some(db) = dest_base {
            self.insts.push(MirInst::StackStore {
                base_slot: db,
                index_reg: 0,
                has_index: false,
                src: tr,
            });
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            self.insts.push(MirInst::StackStore {
                base_slot: db + 1,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
            0
        } else {
            tr
        }
    }

    fn lower_char_from_u32(&mut self, arg: ExprId, dest_base: Option<u16>) -> u16 {
        let (_, some_disc, none_disc) = self.find_named_option_meta("__Option_char");
        let val_reg = (self.eval_expr_cb)(self, arg);
        let c0 = self.imm32(0);
        let c_max = self.imm32(0x10_FFFF);
        let c_sur_lo = self.imm32(0xD800);
        let c_sur_hi = self.imm32(0xDFFF);

        let ge0 = self.bin32(BinaryOp::Ge, val_reg, c0);
        let le_max = self.bin32(BinaryOp::Le, val_reg, c_max);
        let in_range = self.bin32(BinaryOp::BitAnd, ge0, le_max);
        let lt_sur = self.bin32(BinaryOp::Lt, val_reg, c_sur_lo);
        let gt_sur = self.bin32(BinaryOp::Gt, val_reg, c_sur_hi);
        let not_sur = self.bin32(BinaryOp::BitOr, lt_sur, gt_sur);
        let valid = self.bin32(BinaryOp::BitAnd, in_range, not_sur);

        let tag_reg = self.alloc_reg();
        let out_val = self.alloc_reg();
        let l_none = self.alloc_label();
        let l_done = self.alloc_label();

        self.insts.push(MirInst::JumpIfZero {
            cond_reg: valid,
            target_label: l_none,
        });
        let some_r = self.imm32(some_disc);
        self.insts.push(MirInst::MoveReg {
            dst: tag_reg,
            src: some_r,
        });
        self.insts.push(MirInst::MoveReg {
            dst: out_val,
            src: val_reg,
        });
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_none));
        let none_r = self.imm32(none_disc);
        self.insts.push(MirInst::MoveReg {
            dst: tag_reg,
            src: none_r,
        });
        self.insts.push(MirInst::MoveReg {
            dst: out_val,
            src: c0,
        });

        self.insts.push(MirInst::Label(l_done));
        if let Some(db) = dest_base {
            self.insts.push(MirInst::StackStore {
                base_slot: db,
                index_reg: 0,
                has_index: false,
                src: tag_reg,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: db + 1,
                index_reg: 0,
                has_index: false,
                src: out_val,
            });
            0
        } else {
            tag_reg
        }
    }

    fn lower_from_str_radix(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
        bits: u8,
        signed: bool,
        dest_base: Option<u16>,
    ) -> u16 {
        let (_, ok_disc, err_disc) = radix_result_enum_name(callee_name)
            .map_or_else(|| self.find_result_enum_meta(), |rn| self.find_named_result_meta(rn));
        let (src, tmp) = self.prepare_str_input(args[0]);
        let radix32 = (self.eval_expr_cb)(self, args[1]);
        let len_r = self.emit_str_src_len(src);

        let c0 = self.imm32(0);
        let c1 = self.imm32(1);
        let c2 = self.imm32(2);
        let c36 = self.imm32(36);
        let c43 = self.imm32(43);
        let c45 = self.imm32(45);
        let c48 = self.imm32(48);
        let c57 = self.imm32(57);
        let c65 = self.imm32(65);
        let c90 = self.imm32(90);
        let c97 = self.imm32(97);
        let c122 = self.imm32(122);
        let c55 = self.imm32(55);
        let c87 = self.imm32(87);

        let k0_64 = self.imm64(0);
        let k32_64 = self.imm64(32);
        let k_u32max_64 = self.imm64(0xFFFF_FFFF);

        let radix_64 = self.alloc_reg();
        self.insts.push(MirInst::IntCvt {
            dst: radix_64,
            src: radix32,
            src_bits: 32,
            dst_bits: 64,
            signed: false,
        });

        let tag_reg = self.imm32(err_disc);
        let idx = self.imm32(0);
        let is_neg = self.imm32(0);
        let acc_hi = self.imm64(0);
        let acc_lo = self.imm64(0);
        let out_val64 = self.imm64(0);

        let l_chk_plus = self.alloc_label();
        let l_after_sign = self.alloc_label();
        let l_loop = self.alloc_label();
        let l_chk_upper = self.alloc_label();
        let l_chk_lower = self.alloc_label();
        let l_have_digit = self.alloc_label();
        let l_finish = self.alloc_label();
        let l_check_neg_bound = self.alloc_label();
        let l_bound_ready = self.alloc_label();
        let l_ok = self.alloc_label();
        let l_err = self.alloc_label();
        let l_store = self.alloc_label();

        // Validate 2 <= radix <= 36 and len > 0.
        let r_ge2 = self.bin32(BinaryOp::Ge, radix32, c2);
        let r_le36 = self.bin32(BinaryOp::Le, radix32, c36);
        let r_ok = self.bin32(BinaryOp::BitAnd, r_ge2, r_le36);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: r_ok,
            target_label: l_err,
        });
        let non_empty = self.bin32(BinaryOp::Gt, len_r, c0);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: non_empty,
            target_label: l_err,
        });

        // Leading sign check.
        let b0 = self.emit_str_src_byte(src, idx);
        let is_minus = self.bin32(BinaryOp::Eq, b0, c45);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_minus,
            target_label: l_chk_plus,
        });
        if !signed {
            self.insts.push(MirInst::Jump(l_err));
        } else {
            self.insts.push(MirInst::MoveReg {
                dst: is_neg,
                src: c1,
            });
            self.insts.push(MirInst::MoveReg { dst: idx, src: c1 });
            self.insts.push(MirInst::Jump(l_after_sign));
        }

        self.insts.push(MirInst::Label(l_chk_plus));
        let is_plus = self.bin32(BinaryOp::Eq, b0, c43);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_plus,
            target_label: l_after_sign,
        });
        self.insts.push(MirInst::MoveReg { dst: idx, src: c1 });

        self.insts.push(MirInst::Label(l_after_sign));
        let has_digits = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: has_digits,
            target_label: l_err,
        });

        // Digit loop.
        self.insts.push(MirInst::Label(l_loop));
        let more = self.bin32(BinaryOp::Lt, idx, len_r);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: more,
            target_label: l_finish,
        });
        let ch = self.emit_str_src_byte(src, idx);
        let digit32 = self.imm32(0);

        let ge0 = self.bin32(BinaryOp::Ge, ch, c48);
        let le9 = self.bin32(BinaryOp::Le, ch, c57);
        let is_dec = self.bin32(BinaryOp::BitAnd, ge0, le9);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_dec,
            target_label: l_chk_upper,
        });
        let d_dec = self.bin32(BinaryOp::Sub, ch, c48);
        self.insts.push(MirInst::MoveReg {
            dst: digit32,
            src: d_dec,
        });
        self.insts.push(MirInst::Jump(l_have_digit));

        self.insts.push(MirInst::Label(l_chk_upper));
        let ge_a = self.bin32(BinaryOp::Ge, ch, c65);
        let le_z = self.bin32(BinaryOp::Le, ch, c90);
        let is_up = self.bin32(BinaryOp::BitAnd, ge_a, le_z);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_up,
            target_label: l_chk_lower,
        });
        let d_up = self.bin32(BinaryOp::Sub, ch, c55);
        self.insts.push(MirInst::MoveReg {
            dst: digit32,
            src: d_up,
        });
        self.insts.push(MirInst::Jump(l_have_digit));

        self.insts.push(MirInst::Label(l_chk_lower));
        let ge_la = self.bin32(BinaryOp::Ge, ch, c97);
        let le_lz = self.bin32(BinaryOp::Le, ch, c122);
        let is_lo = self.bin32(BinaryOp::BitAnd, ge_la, le_lz);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_lo,
            target_label: l_err,
        });
        let d_lo = self.bin32(BinaryOp::Sub, ch, c87);
        self.insts.push(MirInst::MoveReg {
            dst: digit32,
            src: d_lo,
        });

        self.insts.push(MirInst::Label(l_have_digit));
        let d_lt_rad = self.bin32(BinaryOp::Lt, digit32, radix32);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: d_lt_rad,
            target_label: l_err,
        });

        // 64-bit split multiply-add:
        // lo_next = acc_lo * radix + d
        // carry = lo_next >> 32
        // hi_next = acc_hi * radix + carry
        let d_64 = self.alloc_reg();
        self.insts.push(MirInst::IntCvt {
            dst: d_64,
            src: digit32,
            src_bits: 32,
            dst_bits: 64,
            signed: false,
        });
        let lo_mul = self.bin64(BinaryOp::Mul, acc_lo, radix_64);
        let lo_next = self.bin64(BinaryOp::Add, lo_mul, d_64);
        let carry = self.bin64(BinaryOp::Shr, lo_next, k32_64);
        let lo_masked = self.bin64(BinaryOp::BitAnd, lo_next, k_u32max_64);
        let hi_mul = self.bin64(BinaryOp::Mul, acc_hi, radix_64);
        let hi_next = self.bin64(BinaryOp::Add, hi_mul, carry);

        let hi_ok = self.bin64(BinaryOp::Le, hi_next, k_u32max_64);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: hi_ok,
            target_label: l_err,
        });
        self.insts.push(MirInst::MoveReg {
            dst: acc_lo,
            src: lo_masked,
        });
        self.insts.push(MirInst::MoveReg {
            dst: acc_hi,
            src: hi_next,
        });
        let next_idx = self.bin32(BinaryOp::Add, idx, c1);
        self.insts.push(MirInst::MoveReg {
            dst: idx,
            src: next_idx,
        });
        self.insts.push(MirInst::Jump(l_loop));

        // Range check using non-negative (hi32, lo32) parts.
        self.insts.push(MirInst::Label(l_finish));
        let (pos_max, neg_max): (u64, u64) = match (bits, signed) {
            (8, false) => (0xFF, 0xFF),
            (16, false) => (0xFFFF, 0xFFFF),
            (32, false) => (0xFFFF_FFFF, 0xFFFF_FFFF),
            (64, false) => (u64::MAX, u64::MAX),
            (8, true) => (0x7F, 0x80),
            (16, true) => (0x7FFF, 0x8000),
            (32, true) => (0x7FFF_FFFF, 0x8000_0000),
            (_, true) => (i64::MAX as u64, 0x8000_0000_0000_0000),
            (_, false) => (u64::MAX, u64::MAX),
        };
        let max_hi = self.imm64(pos_max >> 32);
        let max_lo = self.imm64(pos_max & 0xFFFF_FFFF);
        if signed {
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: is_neg,
                target_label: l_bound_ready,
            });
            self.insts.push(MirInst::Jump(l_check_neg_bound));
            self.insts.push(MirInst::Label(l_check_neg_bound));
            let nhi = self.imm64(neg_max >> 32);
            let nlo = self.imm64(neg_max & 0xFFFF_FFFF);
            self.insts.push(MirInst::MoveReg {
                dst: max_hi,
                src: nhi,
            });
            self.insts.push(MirInst::MoveReg {
                dst: max_lo,
                src: nlo,
            });
        }
        self.insts.push(MirInst::Label(l_bound_ready));
        let hi_gt = self.bin64(BinaryOp::Gt, acc_hi, max_hi);
        let hi_eq = self.bin64(BinaryOp::Eq, acc_hi, max_hi);
        let lo_gt = self.bin64(BinaryOp::Gt, acc_lo, max_lo);
        let eq_and_lo = self.bin32(BinaryOp::BitAnd, hi_eq, lo_gt);
        let overflow = self.bin32(BinaryOp::BitOr, hi_gt, eq_and_lo);
        let not_ovf = self.bin32(BinaryOp::Eq, overflow, c0);
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: not_ovf,
            target_label: l_err,
        });

        let hi_shl = self.bin64(BinaryOp::Shl, acc_hi, k32_64);
        let mag64 = self.bin64(BinaryOp::BitOr, hi_shl, acc_lo);
        self.insts.push(MirInst::MoveReg {
            dst: out_val64,
            src: mag64,
        });
        if signed {
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: is_neg,
                target_label: l_ok,
            });
            let neg64 = self.bin64(BinaryOp::Sub, k0_64, mag64);
            self.insts.push(MirInst::MoveReg {
                dst: out_val64,
                src: neg64,
            });
        }

        self.insts.push(MirInst::Label(l_ok));
        let ok_r = self.imm32(ok_disc);
        self.insts.push(MirInst::MoveReg {
            dst: tag_reg,
            src: ok_r,
        });
        self.insts.push(MirInst::Jump(l_store));

        self.insts.push(MirInst::Label(l_err));
        let err_r = self.imm32(err_disc);
        self.insts.push(MirInst::MoveReg {
            dst: tag_reg,
            src: err_r,
        });
        self.insts.push(MirInst::MoveReg {
            dst: out_val64,
            src: k0_64,
        });

        self.insts.push(MirInst::Label(l_store));
        self.free_temp_str(tmp);
        if let Some(db) = dest_base {
            self.insts.push(MirInst::StackStore {
                base_slot: db,
                index_reg: 0,
                has_index: false,
                src: tag_reg,
            });
            if bits == 64 {
                self.insts.push(MirInst::StackStore64 {
                    base_slot: db + 1,
                    index_reg: 0,
                    has_index: false,
                    src: out_val64,
                });
            } else {
                let out32 = self.alloc_reg();
                self.insts.push(MirInst::IntCvt {
                    dst: out32,
                    src: out_val64,
                    src_bits: 64,
                    dst_bits: 32,
                    signed,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: db + 1,
                    index_reg: 0,
                    has_index: false,
                    src: out32,
                });
            }
            0
        } else {
            tag_reg
        }
    }

    pub(in crate::mir::lower) fn try_lower_d5_builtin_call(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if is_char_from_u32_name(callee_name) && !args.is_empty() {
            return Some(self.lower_char_from_u32(args[0], dest_base));
        }
        if callee_name == "__rux_eprint" && !args.is_empty() {
            return Some(self.lower_eprint_call(args));
        }
        if let Some((bits, signed)) = parse_from_str_radix_spec(callee_name) {
            if args.len() >= 2 {
                return Some(self.lower_from_str_radix(callee_name, args, bits, signed, dest_base));
            }
        }
        if callee_name == "String::push" && args.len() >= 2 {
            let (dest_slot, wb) =
                if let Some((slot, _, w)) = self.resolve_mut_agg_target(args[0]) {
                    (slot, w)
                } else {
                    (self.resolve_vec_slot(args[0]), None)
                };
            let ch_reg = (self.eval_expr_cb)(self, args[1]);
            self.emit_push_utf8_char(dest_slot, ch_reg);
            if let Some(w) = wb {
                self.emit_indirect_or_elem_writeback(&w);
            }
            return Some(0);
        }
        if callee_name == "String::write_char" && args.len() >= 2 {
            let (dest_slot, wb) =
                if let Some((slot, _, w)) = self.resolve_mut_agg_target(args[0]) {
                    (slot, w)
                } else {
                    (self.resolve_vec_slot(args[0]), None)
                };
            let ch_reg = (self.eval_expr_cb)(self, args[1]);
            self.emit_push_utf8_char(dest_slot, ch_reg);
            if let Some(w) = wb {
                self.emit_indirect_or_elem_writeback(&w);
            }
            return Some(self.emit_write_result_ok_zero(dest_base));
        }
        if callee_name == "String::write_str" && args.len() >= 2 {
            let (dest_slot, wb) =
                if let Some((slot, _, w)) = self.resolve_mut_agg_target(args[0]) {
                    (slot, w)
                } else {
                    (self.resolve_vec_slot(args[0]), None)
                };
            if !self.append_str_arg_with_arr(dest_slot, args[1]) {
                self.lower_string_push_str(dest_slot, args[1]);
            }
            if let Some(w) = wb {
                self.emit_indirect_or_elem_writeback(&w);
            }
            return Some(self.emit_write_result_ok_zero(dest_base));
        }
        if is_reverse_new_name(callee_name) && !args.is_empty() {
            if let Some(db) = dest_base {
                if let Some((inner_ty, _)) = self.infer_d5_or_base_agg_info(args[0]) {
                    let _ = self.lower_temp_agg_with_ownership(args[0], db, inner_ty, true);
                } else {
                    let val_ty = self.infer_expr_scalar_ty(args[0], 0).unwrap_or(TypeId::I32);
                    let r = (self.eval_expr_cb)(self, args[0]);
                    self.emit_scalar_stack_store(db, 0, false, r, val_ty);
                }
                return Some(0);
            }
        }
        if callee_name == "__rux_str_repeat_char" && args.len() >= 2 {
            return Some(self.lower_str_repeat_char(args, dest_base));
        }
        if callee_name == "__rux_str_is_char_boundary" && args.len() >= 2 {
            return Some(self.lower_str_is_char_boundary(args));
        }
        if callee_name == "__rux_f64_is_finite" && !args.is_empty() {
            return Some(self.lower_f64_is_finite(args[0]));
        }
        if callee_name == "__rux_f64_fract" && !args.is_empty() {
            return Some(self.lower_f64_fract(args[0]));
        }
        if callee_name == "__rux_f64_to_string" && !args.is_empty() {
            return Some(self.lower_f64_to_string(args[0], dest_base));
        }
        if callee_name == "__rux_vec_swap_remove" && args.len() >= 2 {
            return Some(self.lower_vec_swap_remove(args, dest_base));
        }
        if callee_name == "__rux_vec_swap" && args.len() >= 3 {
            return Some(self.lower_vec_swap(args));
        }
        if callee_name == "__rux_ptr_eq" && args.len() >= 2 {
            let r0 = (self.eval_expr_cb)(self, args[0]);
            let r1 = (self.eval_expr_cb)(self, args[1]);
            return Some(self.bin64(BinaryOp::Eq, r0, r1));
        }
        if callee_name == "__rux_vec_pop_front_char" && !args.is_empty() {
            return Some(self.lower_vec_pop_front_char(args));
        }
        if callee_name == "__rux_str_parse_f64" && !args.is_empty() {
            return Some(self.lower_str_parse_float(args[0], true, dest_base));
        }
        if callee_name == "__rux_str_parse_f32" && !args.is_empty() {
            return Some(self.lower_str_parse_float(args[0], false, dest_base));
        }
        if callee_name == "Vec::set_len" && args.len() >= 2 {
            let (bslot, writeback) =
                if let Some((slot, _, wb)) = self.resolve_mut_agg_target(args[0]) {
                    (slot, wb)
                } else {
                    (self.resolve_vec_slot(args[0]), None)
                };
            let new_len_r = (self.eval_expr_cb)(self, args[1]);
            self.insts.push(MirInst::StackStore {
                base_slot: bslot + 2,
                index_reg: 0,
                has_index: false,
                src: new_len_r,
            });
            if let Some(wb) = writeback {
                self.emit_indirect_or_elem_writeback(&wb);
            }
            return Some(new_len_r);
        }
        if callee_name == "__rux_int_to_string" && !args.is_empty() {
            let slot = dest_base.unwrap_or_else(|| self.alloc_agg(4));
            self.insts.push(MirInst::VecOp(MirVecOp::Init { base_slot: slot }));
            let val_r = (self.eval_expr_cb)(self, args[0]);
            let buf_slot = self.alloc_agg(12);
            self.emit_rt(RtEmitOp::PushInt { dest_slot: slot, val_reg: val_r, buf_slot });
            return Some(if dest_base.is_some() { 0 } else { slot });
        }
        None
    }

}
