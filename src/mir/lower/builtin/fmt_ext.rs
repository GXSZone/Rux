//! Format specifier MIR lowering (`{:x}`, `{:X}`, `{:b}`, `{:o}`, `{:p}`, `{:.N}`, `{:?}`)
//! for `FnLowerer`.

use crate::core::ext_meta::ExternAbi;
use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use crate::mir::agg_help::{
    is_str_like_ty, resolve_mir_type, resolve_nested_agg_slot, resolve_struct_field_layout,
    resolve_type_layout_mir,
};
use crate::mir::b2_meta::ext_extern_fns;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{CallArgEntry, FloatCvtKind, MirFloatOp, MirInst, MirPtrOp, MirVecOp};
use crate::mir::rt::RtEmitOp;
use crate::mir::sret_scan::{fn_uses_agg_sret, ret_ty_uses_agg_sret};

enum DebugFmtTarget<'a> {
    Ast {
        ctable: &'a AstTable,
        cfunc: &'a FunctionDef,
        callee_sym: String,
    },
    Extern {
        link_name: String,
        param_len: usize,
        return_ty: TypeId,
    },
}

impl<'a> FnLowerer<'a> {
    pub(super) fn try_lower_fmt_spec_builtin(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
    ) -> Option<u16> {
        if args.len() < 2 {
            return None;
        }
        let (dest_slot, writeback) =
            if let Some((slot, _, wb)) = self.resolve_mut_agg_target(args[0]) {
                (slot, wb)
            } else {
                (self.resolve_vec_slot(args[0]), None)
            };

        match callee_name {
            "__rux_push_hex_lower" => self.emit_push_radix(dest_slot, args[1], 16, false),
            "__rux_push_hex_upper" => self.emit_push_radix(dest_slot, args[1], 16, true),
            "__rux_push_oct" => self.emit_push_radix(dest_slot, args[1], 8, false),
            "__rux_push_bin" => self.emit_push_radix(dest_slot, args[1], 2, false),
            "__rux_push_ptr" => {
                self.emit_push_byte_imm(dest_slot, b'0');
                self.emit_push_byte_imm(dest_slot, b'x');
                self.emit_push_ptr_hex(dest_slot, args[1]);
            }
            "__rux_push_fmt_prec" => self.emit_push_fmt_prec(dest_slot, args),
            "__rux_push_debug" => self.emit_push_debug_val(dest_slot, args[1]),
            _ => return None,
        }

        if let Some(wb) = writeback {
            self.emit_elem_borrow_writeback(&wb);
        }
        Some(0)
    }

    fn emit_push_radix(&mut self, dest_slot: u16, val_expr: ExprId, radix: u32, uppercase: bool) {
        let val_ty = self
            .infer_expr_scalar_ty(val_expr, 0)
            .map(|t| t.strip_ref())
            .unwrap_or(TypeId::I32);
        let is_64 = val_ty.is_64bit_int();
        let val_reg = if is_64 {
            self.coerce_reg_for_64(val_expr, val_ty)
        } else {
            (self.eval_expr_cb)(self, val_expr)
        };
        let max_bits: u32 = match val_ty {
            TypeId::I8 | TypeId::U8 => 8,
            TypeId::I16 | TypeId::U16 => 16,
            TypeId::I64 | TypeId::U64 | TypeId::ISIZE | TypeId::USIZE => 64,
            _ => 32,
        };
        let shift = match radix {
            16 => 4u32,
            8 => 3u32,
            _ => 1u32,
        };
        let max_digits = max_bits.div_ceil(shift) as i32;
        self.emit_radix_from_reg(dest_slot, val_reg, radix, uppercase, is_64, max_bits, max_digits);
    }

    fn emit_push_ptr_hex(&mut self, dest_slot: u16, val_expr: ExprId) {
        let ptr_slot = self.alloc_agg(2);
        let addr = if self.lower_raw_ptr_into_slot(val_expr, ptr_slot).is_some() {
            let r = self.alloc_reg();
            self.insts
                .push(MirInst::PtrOp(MirPtrOp::PtrToInt { dst: r, ptr_slot }));
            r
        } else {
            self.coerce_reg_for_64(val_expr, TypeId::USIZE)
        };
        self.emit_radix_from_reg(dest_slot, addr, 16, false, true, 64, 16);
    }

    fn emit_bin_w(&mut self, is_64: bool, op: BinaryOp, dst: u16, lhs: u16, rhs: u16) {
        if is_64 {
            self.insts.push(MirInst::BinOp64 { op, dst, lhs, rhs });
        } else {
            self.insts.push(MirInst::BinOp { op, dst, lhs, rhs });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_radix_from_reg(
        &mut self,
        dest_slot: u16,
        val_reg: u16,
        radix: u32,
        uppercase: bool,
        is_64: bool,
        max_bits: u32,
        max_digits: i32,
    ) {
        let zero = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zero, imm: 0 });
        let one = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
        let mask_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: mask_reg,
            imm: (radix - 1) as i32,
        });
        let shift_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: shift_reg,
            imm: match radix {
                16 => 4,
                8 => 3,
                _ => 1,
            },
        });
        let ten = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: ten, imm: 10 });
        let c48 = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: c48, imm: 48 });
        let alpha_base = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: alpha_base,
            imm: if uppercase { b'A' as i32 - 10 } else { b'a' as i32 - 10 },
        });
        let max_d_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: max_d_reg,
            imm: max_digits,
        });

        let cur = self.alloc_reg();
        if max_bits < 32 {
            let bit_mask = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: bit_mask,
                imm: ((1u32 << max_bits) - 1) as i32,
            });
            self.emit_bin_w(is_64, BinaryOp::BitAnd, cur, val_reg, bit_mask);
        } else {
            self.insts
                .push(MirInst::MoveReg { dst: cur, src: val_reg });
        }

        let is_zero = self.alloc_reg();
        self.emit_bin_w(is_64, BinaryOp::Eq, is_zero, cur, zero);
        let l_nonzero = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_zero,
            target_label: l_nonzero,
        });
        self.emit_push_byte_imm(dest_slot, b'0');
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_nonzero));
        let buf_slot = self.alloc_agg(64);
        let cnt = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: cnt, imm: 0 });
        let l_loop = self.alloc_label();
        let l_emit = self.alloc_label();

        self.insts.push(MirInst::Label(l_loop));
        let has_val = self.alloc_reg();
        self.emit_bin_w(is_64, BinaryOp::Ne, has_val, cur, zero);
        let under_cap = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: under_cap,
            lhs: cnt,
            rhs: max_d_reg,
        });
        let keep_going = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: keep_going,
            lhs: has_val,
            rhs: under_cap,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: keep_going,
            target_label: l_emit,
        });

        let nib = self.alloc_reg();
        self.emit_bin_w(is_64, BinaryOp::BitAnd, nib, cur, mask_reg);
        let is_dec = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: is_dec,
            lhs: nib,
            rhs: ten,
        });
        let ch = self.alloc_reg();
        let l_alpha = self.alloc_label();
        let l_store = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_dec,
            target_label: l_alpha,
        });
        let d_ch = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: d_ch,
            lhs: nib,
            rhs: c48,
        });
        self.insts.push(MirInst::MoveReg { dst: ch, src: d_ch });
        self.insts.push(MirInst::Jump(l_store));

        self.insts.push(MirInst::Label(l_alpha));
        let a_ch = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: a_ch,
            lhs: nib,
            rhs: alpha_base,
        });
        self.insts.push(MirInst::MoveReg { dst: ch, src: a_ch });

        self.insts.push(MirInst::Label(l_store));
        self.insts.push(MirInst::StackStore {
            base_slot: buf_slot,
            index_reg: cnt,
            has_index: true,
            src: ch,
        });
        let next_cnt = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: next_cnt,
            lhs: cnt,
            rhs: one,
        });
        self.insts.push(MirInst::MoveReg {
            dst: cnt,
            src: next_cnt,
        });
        let shifted = self.alloc_reg();
        self.emit_bin_w(is_64, BinaryOp::UShr, shifted, cur, shift_reg);
        self.insts.push(MirInst::MoveReg {
            dst: cur,
            src: shifted,
        });
        self.insts.push(MirInst::Jump(l_loop));

        self.insts.push(MirInst::Label(l_emit));
        let l_rev = self.alloc_label();
        self.insts.push(MirInst::Label(l_rev));
        let rem = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Gt,
            dst: rem,
            lhs: cnt,
            rhs: zero,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: rem,
            target_label: l_done,
        });
        let dec_cnt = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Sub,
            dst: dec_cnt,
            lhs: cnt,
            rhs: one,
        });
        self.insts.push(MirInst::MoveReg {
            dst: cnt,
            src: dec_cnt,
        });
        let out_b = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: out_b,
            base_slot: buf_slot,
            index_reg: cnt,
            has_index: true,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: out_b,
        }));
        self.insts.push(MirInst::Jump(l_rev));

        self.insts.push(MirInst::Label(l_done));
    }

    fn emit_push_fmt_prec(&mut self, dest_slot: u16, args: &[ExprId]) {
        let val_ty = self
            .infer_expr_scalar_ty(args[1], 0)
            .map(|t| t.strip_ref())
            .unwrap_or(TypeId::I32);
        if val_ty.is_float() {
            let is_f64 = val_ty == TypeId::F64;
            let fval = (self.eval_expr_cb)(self, args[1]);
            let tmp_str = self.alloc_agg(4);
            self.insts.push(MirInst::VecOp(MirVecOp::Init {
                base_slot: tmp_str,
            }));
            let int_part = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                kind: if is_f64 {
                    FloatCvtKind::F64ToI32
                } else {
                    FloatCvtKind::F32ToI32
                },
                dst: int_part,
                src: fval,
            }));
            let buf_slot = self.alloc_agg(12);
            self.emit_rt(RtEmitOp::PushInt {
                dest_slot,
                val_reg: int_part,
                buf_slot,
            });
            self.free_temp_str(Some(tmp_str));
            return;
        }
        let val_reg = (self.eval_expr_cb)(self, args[1]);
        let buf_slot = self.alloc_agg(12);
        self.emit_push_int_for_expr(dest_slot, args[1], val_reg, buf_slot);
    }

    fn emit_push_debug_val(&mut self, dest_slot: u16, val_expr: ExprId) {
        let agg_info = self.infer_expr_agg_info(val_expr);
        if agg_info.is_some_and(|(ty, _)| is_str_like_ty(ty.strip_ref()))
            || self.is_slice_handle_expr(val_expr)
        {
            self.emit_push_debug_string(dest_slot, val_expr);
            return;
        }

        if let Some((raw_ty, raw_slots)) = agg_info {
            let bare_ty = raw_ty.strip_ref();
            if self.try_emit_debug_trait_call(dest_slot, val_expr, raw_ty, bare_ty, raw_slots) {
                return;
            }
        }

        let scalar_ty = self
            .infer_expr_scalar_ty(val_expr, 0)
            .map(|t| t.strip_ref())
            .unwrap_or(TypeId::I32);
        if scalar_ty == TypeId::BOOL {
            let breg = (self.eval_expr_cb)(self, val_expr);
            let l_false = self.alloc_label();
            let l_done = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: breg,
                target_label: l_false,
            });
            self.emit_push_lit_str_bytes(dest_slot, "true");
            self.insts.push(MirInst::Jump(l_done));
            self.insts.push(MirInst::Label(l_false));
            self.emit_push_lit_str_bytes(dest_slot, "false");
            self.insts.push(MirInst::Label(l_done));
            return;
        }
        if scalar_ty == TypeId::CHAR {
            let creg = (self.eval_expr_cb)(self, val_expr);
            self.emit_push_byte_imm(dest_slot, b'\'');
            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                base_slot: dest_slot,
                byte_reg: creg,
            }));
            self.emit_push_byte_imm(dest_slot, b'\'');
            return;
        }
        let val_reg = (self.eval_expr_cb)(self, val_expr);
        let buf_slot = self.alloc_agg(12);
        self.emit_push_int_for_expr(dest_slot, val_expr, val_reg, buf_slot);
    }

    fn emit_push_debug_string(&mut self, dest_slot: u16, arg_expr: ExprId) {
        let tmp_str = self.alloc_agg(4);
        self.insts.push(MirInst::VecOp(MirVecOp::Init {
            base_slot: tmp_str,
        }));
        self.lower_string_push_str(tmp_str, arg_expr);

        let len_reg = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: len_reg,
            base_slot: tmp_str + 2,
            index_reg: 0,
            has_index: false,
        });
        let idx = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: idx, imm: 0 });
        let one = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
        let quote_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: quote_r,
            imm: b'"' as i32,
        });
        let slash_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: slash_r,
            imm: b'\\' as i32,
        });
        let nl_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: nl_r,
            imm: b'\n' as i32,
        });
        let cr_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: cr_r,
            imm: b'\r' as i32,
        });
        let tab_r = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: tab_r,
            imm: b'\t' as i32,
        });

        self.emit_push_byte_imm(dest_slot, b'"');
        let l_loop = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::Label(l_loop));
        let cond = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: cond,
            lhs: idx,
            rhs: len_reg,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: l_done,
        });

        let byte_r = self.alloc_reg();
        self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
            dst: byte_r,
            base_slot: tmp_str,
            index_reg: idx,
        }));

        let l_next = self.alloc_label();
        let escapes = [
            (quote_r, b'"'),
            (slash_r, b'\\'),
            (nl_r, b'n'),
            (cr_r, b'r'),
            (tab_r, b't'),
        ];
        for (cmp_r, esc_ch) in escapes {
            let l_skip = self.alloc_label();
            let is_eq = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: is_eq,
                lhs: byte_r,
                rhs: cmp_r,
            });
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: is_eq,
                target_label: l_skip,
            });
            self.emit_push_byte_imm(dest_slot, b'\\');
            self.emit_push_byte_imm(dest_slot, esc_ch);
            self.insts.push(MirInst::Jump(l_next));
            self.insts.push(MirInst::Label(l_skip));
        }

        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: byte_r,
        }));

        self.insts.push(MirInst::Label(l_next));
        let next_idx = self.alloc_reg();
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
        self.insts.push(MirInst::Jump(l_loop));

        self.insts.push(MirInst::Label(l_done));
        self.emit_push_byte_imm(dest_slot, b'"');
        self.free_temp_str(Some(tmp_str));
    }

    fn find_debug_fmt_callee(&self, bare_ty: TypeId) -> Option<DebugFmtTarget<'a>> {
        let type_name = match bare_ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| self.table.symbols.resolve(s.name).to_string()),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| self.table.symbols.resolve(e.name).to_string()),
            _ => None,
        }?;
        let short = type_name.rsplit("::").next().unwrap_or(&type_name);
        let full_cand = format!("{}::fmt", type_name);
        let short_cand = format!("{}::fmt", short);

        for f in &self.table.functions {
            let fname = self.table.symbols.resolve(f.name);
            if fname == full_cand || fname == short_cand {
                return Some(DebugFmtTarget::Ast {
                    ctable: self.table,
                    cfunc: f,
                    callee_sym: fname.to_string(),
                });
            }
        }
        for (mname, mtable) in self.all_modules {
            for f in &mtable.functions {
                let fname = mtable.symbols.resolve(f.name);
                if fname == full_cand || fname == short_cand {
                    let prefix = (mname != "__entry__").then_some(mname.as_str());
                    let sym = match prefix {
                        Some(p) if !fname.contains("::") => format!("{p}::{fname}"),
                        _ => fname.to_string(),
                    };
                    return Some(DebugFmtTarget::Ast {
                        ctable: mtable,
                        cfunc: f,
                        callee_sym: sym,
                    });
                }
            }
        }
        let suffix_cand = format!("::{}", short_cand);
        let externs = ext_extern_fns(self.table);
        let ext_match = externs
            .iter()
            .find(|decl| {
                decl.abi == ExternAbi::Rust
                    && decl.params.len() == 2
                    && self.table.symbols.resolve(decl.local_name) == full_cand
            })
            .or_else(|| {
                externs.iter().find(|decl| {
                    if decl.abi != ExternAbi::Rust || decl.params.len() != 2 {
                        return false;
                    }
                    let lname = self.table.symbols.resolve(decl.local_name);
                    lname == short_cand || lname.ends_with(&suffix_cand)
                })
            });
        ext_match.map(|decl| DebugFmtTarget::Extern {
            link_name: decl.link_name.clone(),
            param_len: decl.params.len(),
            return_ty: decl.return_ty,
        })
    }

    fn find_formatter_layout(&self) -> Option<(u16, u16)> {
        for (sidx, sd) in self.table.structs.iter().enumerate() {
            let name = self.table.symbols.resolve(sd.name);
            if name == "std::fmt::Formatter" || name == "Formatter" {
                let fty = TypeId::struct_type(sidx as u32);
                let total_slots = (sd.total_slots as u16).max(4);
                let buf_off = sd
                    .fields
                    .iter()
                    .find(|f| self.table.symbols.resolve(f.name) == "buf")
                    .map(|f| resolve_struct_field_layout(self.table, self.all_modules, fty, f.name).0)
                    .unwrap_or(total_slots.saturating_sub(4));
                return Some((total_slots, buf_off));
            }
        }
        None
    }

    fn try_emit_debug_trait_call(
        &mut self,
        dest_slot: u16,
        val_expr: ExprId,
        raw_ty: TypeId,
        bare_ty: TypeId,
        raw_slots: u16,
    ) -> bool {
        let Some(target) = self.find_debug_fmt_callee(bare_ty) else {
            return false;
        };
        let Some((fmt_slots, buf_off)) = self.find_formatter_layout() else {
            return false;
        };

        let self_entry = if let Some((ptr_slot, _)) = self.resolve_indirect_target(val_expr) {
            CallArgEntry::new(
                ptr_slot,
                CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                CallArgEntry::KIND_PTR,
            )
        } else if let Some((slot, slot_ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, val_expr)
        {
            if slot_ty.borrow_kind() == Some(crate::core::BorrowKind::Mutable) {
                CallArgEntry::new(
                    slot,
                    CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                    CallArgEntry::KIND_PTR,
                )
            } else {
                CallArgEntry::new(slot, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR)
            }
        } else {
            let eff_ty = if raw_ty.is_explicit_ref() {
                bare_ty
            } else {
                raw_ty
            };
            let slots = resolve_type_layout_mir(self.table, self.all_modules, eff_ty)
                .0
                .div_ceil(4)
                .max(raw_slots as u32)
                .max(1) as u16;
            let tmp_val = self.alloc_agg(slots);
            let prev_own = self.own_agg_dest;
            self.own_agg_dest = false;
            let _ = (self.eval_agg_cb)(self, val_expr, tmp_val, eff_ty);
            self.own_agg_dest = prev_own;
            CallArgEntry::new(tmp_val, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR)
        };

        let fmt_slot = self.alloc_agg(fmt_slots);
        let z = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
        for off in 0..buf_off {
            self.insts.push(MirInst::StackStore {
                base_slot: fmt_slot + off,
                index_reg: 0,
                has_index: false,
                src: z,
            });
        }
        let buf_slot = fmt_slot + buf_off;
        self.insts
            .push(MirInst::VecOp(MirVecOp::Init { base_slot: buf_slot }));

        let mut entries = vec![
            self_entry,
            CallArgEntry::new(fmt_slot, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
        ];
        let (callee_sym, sret_slots) = match target {
            DebugFmtTarget::Ast {
                ctable,
                cfunc,
                callee_sym,
            } => (
                callee_sym,
                fn_uses_agg_sret(ctable, self.all_modules, cfunc).map(|(_, s)| s),
            ),
            DebugFmtTarget::Extern {
                link_name,
                param_len,
                return_ty,
            } => {
                let eff_ret = resolve_mir_type(self.table, return_ty);
                (
                    link_name,
                    ret_ty_uses_agg_sret(self.table, param_len, eff_ret).map(|(_, s)| s),
                )
            }
        };
        if let Some(ret_slots) = sret_slots {
            let sret_tmp = self.alloc_agg(ret_slots.max(1));
            entries.push(CallArgEntry::new(
                sret_tmp,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
        }

        let callee_idx = self.intern_callee(&callee_sym);
        let ret_reg = self.alloc_reg();
        self.emit_call_with_entries(ret_reg, callee_idx, &entries, 0);

        let len_reg = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: len_reg,
            base_slot: buf_slot + 2,
            index_reg: 0,
            has_index: false,
        });
        self.emit_rt(RtEmitOp::StringAppend {
            dest_slot,
            is_lit: false,
            src_id: buf_slot,
            len_reg,
        });
        self.free_temp_str(Some(buf_slot));
        true
    }
}
