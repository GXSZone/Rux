//! Wave D5 MIR built-in lowering (`char::from_u32`, `u64::from_str_radix`,
//! `String::push(char)`, `String::write_str`/`write_char`, `__rux_write_fmt`, `Reverse::new`).

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::{is_str_like_ty, resolve_struct_field_layout};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{MirInst, MirVecOp};

fn strip_num_prefix(cname: &str) -> &str {
    cname
        .strip_prefix("core::num::")
        .or_else(|| cname.strip_prefix("std::num::"))
        .unwrap_or(cname)
}

pub(in crate::mir::lower) fn parse_from_str_radix_spec(cname: &str) -> Option<(u8, bool)> {
    let bare = strip_num_prefix(cname);
    match bare {
        "u8::from_str_radix" => Some((8, false)),
        "i8::from_str_radix" => Some((8, true)),
        "u16::from_str_radix" => Some((16, false)),
        "i16::from_str_radix" => Some((16, true)),
        "u32::from_str_radix" => Some((32, false)),
        "i32::from_str_radix" => Some((32, true)),
        "u64::from_str_radix" => Some((64, false)),
        "i64::from_str_radix" => Some((64, true)),
        "usize::from_str_radix" => Some((64, false)),
        "isize::from_str_radix" => Some((64, true)),
        _ => None,
    }
}

pub(in crate::mir::lower) fn is_char_from_u32_name(cname: &str) -> bool {
    matches!(
        cname,
        "char::from_u32" | "core::char::from_u32" | "std::char::from_u32"
    )
}

pub(in crate::mir::lower) fn is_char_replacement_name(name: &str) -> bool {
    matches!(
        name,
        "char::REPLACEMENT_CHARACTER"
            | "core::char::REPLACEMENT_CHARACTER"
            | "std::char::REPLACEMENT_CHARACTER"
    )
}

pub(in crate::mir::lower) fn is_reverse_new_name(cname: &str) -> bool {
    matches!(
        cname,
        "Reverse::new" | "std::cmp::Reverse::new" | "core::cmp::Reverse::new" | "Reverse"
    )
}

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn find_option_enum_meta(&self) -> (u32, i32, i32) {
        for (i, edef) in self.table.enums.iter().enumerate() {
            let nm = self.table.symbols.resolve(edef.name);
            let short = nm.rsplit("::").next().unwrap_or(nm);
            if short == "Option" || short.starts_with("__Option_") || short.starts_with("Option__") {
                let some_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Some")
                    .map(|v| v.discriminant);
                let none_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "None")
                    .map(|v| v.discriminant);
                if let (Some(sd), Some(nd)) = (some_d, none_d) {
                    return (i as u32, sd, nd);
                }
            }
        }
        (0, 1, 0)
    }

    pub(in crate::mir::lower) fn find_result_enum_meta(&self) -> (u32, i32, i32) {
        for (i, edef) in self.table.enums.iter().enumerate() {
            let nm = self.table.symbols.resolve(edef.name);
            let short = nm.rsplit("::").next().unwrap_or(nm);
            if short == "Result" || short.starts_with("__Result_") || short.starts_with("Result__") {
                let ok_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                    .map(|v| v.discriminant);
                let err_d = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == "Err")
                    .map(|v| v.discriminant);
                if let (Some(od), Some(ed)) = (ok_d, err_d) {
                    return (i as u32, od, ed);
                }
            }
        }
        (0, 1, 0)
    }

    fn emit_write_result_ok_zero(&mut self, dest_base: Option<u16>) -> u16 {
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

    fn imm32(&mut self, v: i32) -> u16 {
        let r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: r, imm: v });
        r
    }

    fn imm64(&mut self, v: u64) -> u16 {
        let r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm64 {
            dst: r,
            lo: v as u32,
            hi: (v >> 32) as u32,
        });
        r
    }

    fn bin32(&mut self, op: BinaryOp, lhs: u16, rhs: u16) -> u16 {
        let dst = self.alloc_reg();
        self.insts.push(MirInst::BinOp { op, dst, lhs, rhs });
        dst
    }

    fn bin64(&mut self, op: BinaryOp, lhs: u16, rhs: u16) -> u16 {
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

    fn lower_char_from_u32(&mut self, arg: ExprId, dest_base: Option<u16>) -> u16 {
        let (_, some_disc, none_disc) = self.find_option_enum_meta();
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
        args: &[ExprId],
        bits: u8,
        signed: bool,
        dest_base: Option<u16>,
    ) -> u16 {
        let (_, ok_disc, err_disc) = self.find_result_enum_meta();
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

    fn lower_write_fmt_call(
        &mut self,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if args.len() < 2 {
            return None;
        }
        // 1. Mutable String target (including &mut String).
        if let Some((dest_slot, ty, wb)) = self.resolve_mut_agg_target(args[0]) {
            let bare = ty.strip_ref();
            if is_str_like_ty(bare) {
                if !self.append_str_arg_with_arr(dest_slot, args[1]) {
                    self.lower_string_push_str(dest_slot, args[1]);
                }
                if let Some(w) = wb {
                    self.emit_indirect_or_elem_writeback(&w);
                }
                return Some(self.emit_write_result_ok_zero(dest_base));
            }
            // 2. Struct target (e.g. fmt::Formatter or custom fmt::Write impl).
            if let TypeKind::Struct(sidx) = bare.classify() {
                let sname = self.table.symbols.resolve(self.table.structs[sidx].name).to_string();
                let short_sname = sname.rsplit("::").next().unwrap_or(&sname);
                let write_fn = self
                    .table
                    .functions
                    .iter()
                    .find(|f| {
                        let fnm = self.table.symbols.resolve(f.name);
                        fnm == format!("{sname}::write_str")
                            || fnm == format!("{short_sname}::write_str")
                            || (fnm.ends_with("::write_str")
                                && f.receiver_struct == Some(sidx))
                    })
                    .map(|f| f.name);
                if let Some(fn_sym) = write_fn {
                    let fn_cname = self.table.symbols.resolve(fn_sym).to_string();
                    let dest_agg = dest_base.map(|db| {
                        let (eidx, _, _) = self.find_result_enum_meta();
                        (db, TypeId::enum_type(eidx))
                    });
                    if let Some((ctable, cprefix, fdef)) = self.resolve_ast_callee(fn_sym) {
                        if self.can_inline_callee(ctable, fdef) {
                            let r = self.lower_inline_fn_call(
                                ctable,
                                cprefix,
                                fdef,
                                args,
                                dest_agg,
                            );
                            if let Some(w) = wb {
                                self.emit_indirect_or_elem_writeback(&w);
                            }
                            return Some(r);
                        }
                    }
                    let r = self.lower_noninline_call(&fn_cname, fn_sym, args, dest_base);
                    if let Some(w) = wb {
                        self.emit_indirect_or_elem_writeback(&w);
                    }
                    return Some(r);
                }
                // Fallback for Formatter-like struct with `buf: String` when method was pruned.
                let buf_sym_opt = self.table.structs.get(sidx).and_then(|sd| {
                    sd.fields
                        .iter()
                        .find(|f| self.table.symbols.resolve(f.name) == "buf")
                        .map(|f| f.name)
                });
                if let Some(buf_sym) = buf_sym_opt {
                    let (fslot, fty) =
                        resolve_struct_field_layout(self.table, self.all_modules, bare, buf_sym);
                    if is_str_like_ty(fty.strip_ref()) {
                        let bslot = dest_slot + fslot;
                        if !self.append_str_arg_with_arr(bslot, args[1]) {
                            self.lower_string_push_str(bslot, args[1]);
                        }
                        if let Some(w) = wb {
                            self.emit_indirect_or_elem_writeback(&w);
                        }
                        return Some(self.emit_write_result_ok_zero(dest_base));
                    }
                }
            }
        }
        // Direct String fallback if resolve_mut_agg_target didn't match.
        let dest_slot = self.resolve_vec_slot(args[0]);
        if !self.append_str_arg_with_arr(dest_slot, args[1]) {
            self.lower_string_push_str(dest_slot, args[1]);
        }
        Some(self.emit_write_result_ok_zero(dest_base))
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
        if let Some((bits, signed)) = parse_from_str_radix_spec(callee_name) {
            if args.len() >= 2 {
                return Some(self.lower_from_str_radix(args, bits, signed, dest_base));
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
        if callee_name == "__rux_write_fmt" {
            return self.lower_write_fmt_call(args, dest_base);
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
        None
    }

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

    pub(in crate::mir::lower) fn infer_d5_or_base_enum_payload_ty(
        &self,
        eid: ExprId,
    ) -> Option<TypeId> {
        if let Some((ExprView::Call { callee, .. }, _)) = self.table.pod.expr_node(eid) {
            let cname = self.table.symbols.resolve(callee);
            if is_char_from_u32_name(cname) {
                return Some(TypeId::CHAR);
            }
            if let Some((bits, signed)) = parse_from_str_radix_spec(cname) {
                let ty = match (bits, signed) {
                    (8, false) => TypeId::U8,
                    (8, true) => TypeId::I8,
                    (16, false) => TypeId::U16,
                    (16, true) => TypeId::I16,
                    (32, false) => TypeId::U32,
                    (32, true) => TypeId::I32,
                    (64, false) => TypeId::U64,
                    (_, true) => TypeId::I64,
                    _ => TypeId::U64,
                };
                return Some(ty);
            }
        }
        self.infer_scrutinee_payload_agg_ty(eid)
            .or_else(|| self.infer_init_enum_payload_ty(eid))
    }

    /// Supplements `infer_expr_agg_info` for D5 built-ins, unit/tuple structs,
    /// and local static variables without touching frozen `src/mir/fn_ctx/`.
    pub(in crate::mir::lower) fn infer_d5_or_base_agg_info(
        &self,
        expr_id: ExprId,
    ) -> Option<(TypeId, u16)> {
        if let Some(base) = self.infer_expr_agg_info(expr_id) {
            return Some(base);
        }
        let view = self.table.pod.expr_node(expr_id).map(|(v, _)| v)?;
        match view {
            ExprView::Call { callee, .. } => {
                let cname = self.table.symbols.resolve(callee);
                if is_char_from_u32_name(cname) {
                    let (eidx, _, _) = self.find_option_enum_meta();
                    return Some((TypeId::enum_type(eidx), 2));
                }
                if let Some((bits, _)) = parse_from_str_radix_spec(cname) {
                    let (eidx, _, _) = self.find_result_enum_meta();
                    let slots = if bits == 64 { 3 } else { 2 };
                    return Some((TypeId::enum_type(eidx), slots));
                }
                if matches!(
                    cname,
                    "__rux_write_fmt" | "String::write_str" | "String::write_char"
                ) {
                    let (eidx, _, _) = self.find_result_enum_meta();
                    return Some((TypeId::enum_type(eidx), 2));
                }
                if self.resolve_ast_callee(callee).is_none() {
                    if let Some((sidx, _)) = self.find_struct_by_name(callee) {
                        let sty = TypeId::struct_type(sidx as u32);
                        return Some((sty, self.agg_type_slots(sty).max(1)));
                    }
                    if let Some((eidx, _, _)) = self.resolve_enum_variant_call(cname) {
                        let ety = TypeId::enum_type(eidx as u32);
                        return Some((ety, self.agg_type_slots(ety).max(2)));
                    }
                }
                None
            }
            ExprView::Var(sym) => {
                if let Some(ty) = self.find_local_static_ty(sym) {
                    if self.is_agg_ty(ty) {
                        return Some((ty, self.agg_type_slots(ty).max(1)));
                    }
                }
                if !self.var_regs.contains_key(&sym)
                    && !self.agg_vars.contains_key(&sym)
                    && !self.scalar_addr_slots.contains_key(&sym)
                    && !self.mut_ptr_vars.contains_key(&sym)
                {
                    if let Some((sidx, sdef)) = self.find_struct_by_name(sym) {
                        if sdef.fields.is_empty() {
                            let sty = TypeId::struct_type(sidx as u32);
                            return Some((sty, self.agg_type_slots(sty).max(1)));
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }
}
