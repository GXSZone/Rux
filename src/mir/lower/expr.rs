//! Scalar expression lowering methods for [super::super::fn_ctx::FnLowerer].

use crate::core::cold_meta::AsmDir;
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use super::super::agg_help::{
    call_exprs_pass_agg, fn_effective_return_ty, fn_uses_str_sret, is_str_like_ty,
    resolve_composite_field_layout, resolve_nested_agg_slot, subword_array_elem_bytes,
};
use super::super::drop_lower::DropScopeTracker;
use super::super::fn_ctx::{strip_ptr_callee_prefix, FnLowerer, PtrOrigin};
use super::super::ir::{
    FloatBinOp, FloatCmpOp, MirAsmOperand, MirAsmSpec, MirFloatOp, MirInst, MirPtrOp, MirVecOp,
};
use std::collections::HashMap;

impl<'a> FnLowerer<'a> {
    fn emit_subword_array_load_from_ptr(
        &mut self,
        base_p: u16,
        index_reg: u16,
        width_bytes: u8,
        signed: bool,
    ) -> u16 {
        let elem_p = self.alloc_agg(2);
        self.emit_offset_bytes(elem_p, base_p, 0, index_reg, width_bytes as u32, true);
        let d = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: d,
            ptr_slot: elem_p,
            byte_offset: 0,
            width_bytes,
            signed,
        }));
        d
    }

    pub(super) fn lower_expr(&mut self, expr_id: ExprId) -> u16 {
        let Some((expr, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        match expr {
            ExprView::IntLit(v) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: v });
                d
            }
            ExprView::Int64Lit { pool_idx, .. } => self.lower_int64_lit(pool_idx),
            ExprView::InlineAsm(asm_idx) => self.lower_inline_asm(asm_idx),
            ExprView::FloatLit { is_f64, pool_idx } => {
                let bits = self.table.cold.float_bits(pool_idx).unwrap_or(0);
                self.emit_float_const(bits, is_f64)
            }
            ExprView::UnaryNeg(inner) => {
                let inner_ty = self.infer_expr_scalar_ty(inner, 0).map(|t| t.strip_ref());
                if let Some(ft) = inner_ty.filter(|t| t.is_float()) {
                    let src = self.lower_expr(inner);
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::FloatOp(MirFloatOp::Neg {
                        is_f64: ft == TypeId::F64,
                        dst,
                        src,
                    }));
                    dst
                } else if inner_ty.is_some_and(|t| t.is_64bit_int()) {
                    let z = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm64 { dst: z, lo: 0, hi: 0 });
                    let src = self.lower_expr(inner);
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::BinOp64 {
                        op: BinaryOp::Sub,
                        dst,
                        lhs: z,
                        rhs: src,
                    });
                    dst
                } else {
                    let z = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                    let src = self.lower_expr(inner);
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::BinOp {
                        op: BinaryOp::Sub,
                        dst,
                        lhs: z,
                        rhs: src,
                    });
                    dst
                }
            }
            ExprView::BoolLit(b) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: i32::from(b),
                });
                d
            }
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadByteSlice {
                    dst: d,
                    str_idx: sidx,
                });
                d
            }
            ExprView::SliceLen(inner) => {
                if let Some((bslot, bty)) = self.eval_temp_agg_borrowed_slot_arr(inner) {
                    if is_str_like_ty(bty) || matches!(bty.classify(), TypeKind::Vec(_)) {
                        let d = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: d,
                            base_slot: bslot + 2,
                            index_reg: 0,
                            has_index: false,
                        });
                        return d;
                    }
                    if let TypeKind::ArrayI32(n) | TypeKind::Array(_, n) = bty.classify() {
                        let d = self.alloc_reg();
                        self.insts.push(MirInst::LoadImm {
                            dst: d,
                            imm: n as i32,
                        });
                        return d;
                    }
                }
                let s = self.lower_expr(inner);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLen { dst: d, src: s });
                d
            }
            ExprView::SliceIndex { base, index } => {
                let ir = self.lower_expr(index);
                if let Some((bty, _)) = self.infer_expr_agg_info(base) {
                    if let TypeKind::Array(elem, _) = bty.classify() {
                        if let Some((w, signed)) = subword_array_elem_bytes(elem) {
                            let base_p = self.alloc_agg(2);
                            if self.lower_lvalue_addr_into_slot(base, base_p).is_some() {
                                return self.emit_subword_array_load_from_ptr(base_p, ir, w, signed);
                            }
                        }
                    }
                }
                if let Some((bslot, bty)) = self.eval_temp_agg_borrowed_slot_arr(base) {
                    if let TypeKind::Vec(elem) = bty.classify() {
                        if elem.strip_ref().is_float() || elem.strip_ref().is_64bit_int() {
                            let stride = self.vec_elem_stride(elem);
                            let tmp = self.alloc_agg(stride);
                            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                                dst_slot: tmp,
                                base_slot: bslot,
                                index_reg: ir,
                                stride_slots: stride,
                            }));
                            return self.emit_scalar_stack_load(tmp, 0, false, elem);
                        }
                        let d = self.alloc_reg();
                        if elem == TypeId::U8 {
                            self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                                dst: d,
                                base_slot: bslot,
                                index_reg: ir,
                            }));
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::Get {
                                dst: d,
                                base_slot: bslot,
                                index_reg: ir,
                            }));
                        }
                        return d;
                    }
                    if let TypeKind::Array(elem, _) = bty.classify() {
                        if let Some((w, signed)) = subword_array_elem_bytes(elem) {
                            let base_p = self.alloc_agg(2);
                            self.emit_addr_of_slot(base_p, bslot);
                            return self.emit_subword_array_load_from_ptr(base_p, ir, w, signed);
                        }
                        if elem.strip_ref().is_float() || elem.strip_ref().is_64bit_int() {
                            let stride = self.vec_elem_stride(elem);
                            let slot_off = self.compute_stack_array_slot_off(ir, stride);
                            return self.emit_scalar_stack_load(bslot, slot_off, true, elem);
                        }
                    }
                    let d = self.alloc_reg();
                    if matches!(bty.classify(), TypeKind::ArrayI32(_) | TypeKind::Array(_, _)) {
                        self.insts.push(MirInst::StackLoad {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                            has_index: true,
                        });
                        return d;
                    }
                    if is_str_like_ty(bty) {
                        self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                        }));
                        return d;
                    }
                    let sr = self.lower_expr(base);
                    self.insts.push(MirInst::SliceLoadByte {
                        dst: d,
                        slice: sr,
                        index: ir,
                    });
                    return d;
                }
                let sr = self.lower_expr(base);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLoadByte {
                    dst: d,
                    slice: sr,
                    index: ir,
                });
                d
            }
            ExprView::SubSlice { base, start, end } => self.lower_subslice_expr(base, start, end),
            ExprView::Try(inner) => self.lower_try_expr(inner),
            ExprView::EnumInit {
                enum_name, variant, ..
            } => {
                let discr = self.resolve_enum_discriminant(enum_name, variant);
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: discr,
                });
                d
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match(scrutinee, arm_start, arm_count),
            ExprView::Var(s) => {
                if let Some(sslot) = self.scalar_addr_slots.get(&s).copied() {
                    let vty = self.var_tys.get(&s).copied().unwrap_or(TypeId::I32);
                    self.emit_scalar_stack_load(sslot, 0, false, vty)
                } else {
                    self.var_regs.get(&s).copied().unwrap_or(0)
                }
            }
            ExprView::Borrow { target: s, .. } => {
                self.var_regs.get(&s).copied().unwrap_or(0)
            }
            ExprView::BorrowField { base, field, .. } => {
                if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                    let layout =
                        resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                    self.emit_stack_load_bytes_exact(
                        bslot,
                        layout.offset_bytes,
                        layout.ty,
                        layout.is_packed_or_union,
                    )
                } else {
                    0
                }
            }
            ExprView::SizeOf(ty) => {
                let (sz, _) = self.resolve_type_layout(ty);
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: sz as i32,
                });
                d
            }
            ExprView::AlignOf(ty) => {
                let (_, al) = self.resolve_type_layout(ty);
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: al as i32,
                });
                d
            }
            ExprView::Deref(t) => {
                if self
                    .infer_expr_agg_info(t)
                    .is_some_and(|(pty, _)| pty.is_raw_ptr())
                {
                    let ptr_slot = self.alloc_agg(2);
                    let pty = self.lower_raw_ptr_into_slot(t, ptr_slot);
                    let elem_ty = pty
                        .and_then(|pt| pt.strip_one_raw_ptr())
                        .map(|(et, _)| et)
                        .unwrap_or(TypeId::I32);
                    return self.emit_ptr_load_bytes_exact(ptr_slot, 0, elem_ty);
                }
                if let Some(d) = self.lower_indirect_scalar_deref(t) {
                    return d;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(t) {
                    match self.ptr_origins.get(&sym).copied() {
                        Some(PtrOrigin::AggSlot(slot)) => {
                            let dty = self.infer_expr_scalar_ty(expr_id, 0).unwrap_or(TypeId::I32);
                            return self.emit_scalar_stack_load(slot, 0, false, dty);
                        }
                        Some(PtrOrigin::VReg(r)) => return r,
                        None => {}
                    }
                }
                self.lower_expr(t)
            }
            ExprView::FieldAccess { base, field } => {
                if let Some(d) = self.lower_indirect_scalar_field(base, field) {
                    return d;
                }
                let mut chain = vec![field];
                let mut root = base;
                for _ in 0..16 {
                    match self.table.pod.expr_node(root).map(|(v, _)| v) {
                        Some(ExprView::FieldAccess { base: inner, field: f }) => {
                            chain.push(f);
                            root = inner;
                        }
                        _ => break,
                    }
                }
                if let Some((ptr_slot, mut cur_ty)) = self.resolve_raw_deref_base_ptr(root) {
                    let mut total_bytes = 0u32;
                    for &fname in chain.iter().rev() {
                        let layout = resolve_composite_field_layout(
                            self.table,
                            self.all_modules,
                            cur_ty,
                            fname,
                        );
                        total_bytes = total_bytes.saturating_add(layout.offset_bytes);
                        cur_ty = layout.ty;
                    }
                    return self.emit_ptr_load_bytes_exact(ptr_slot, total_bytes, cur_ty);
                }
                if let Some((bslot, mut cur_ty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, root)
                {
                    let mut total_bytes = 0u32;
                    let mut force_bytes = false;
                    for &fname in chain.iter().rev() {
                        let layout = resolve_composite_field_layout(
                            self.table,
                            self.all_modules,
                            cur_ty,
                            fname,
                        );
                        total_bytes = total_bytes.saturating_add(layout.offset_bytes);
                        force_bytes |= layout.is_packed_or_union;
                        cur_ty = layout.ty;
                    }
                    return self.emit_stack_load_bytes_exact(bslot, total_bytes, cur_ty, force_bytes);
                }
                if let Some((bslot, sty)) = self.eval_temp_agg_borrowed_slot_arr(base) {
                    let layout =
                        resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                    return self.emit_stack_load_bytes_exact(
                        bslot,
                        layout.offset_bytes,
                        layout.ty,
                        layout.is_packed_or_union,
                    );
                }
                if let Some((sty, slots)) = self.infer_expr_agg_info(base) {
                    let tmp = self.alloc_agg(slots);
                    let owned = self.expr_owns_temp_agg(base);
                    let _ = self.lower_temp_agg_with_ownership(base, tmp, sty, owned);
                    let layout =
                        resolve_composite_field_layout(self.table, self.all_modules, sty, field);
                    return self.emit_stack_load_bytes_exact(
                        tmp,
                        layout.offset_bytes,
                        layout.ty,
                        layout.is_packed_or_union,
                    );
                }
                self.lower_expr(base)
            }
            ExprView::ArrayIndex { base, index } => {
                if !self.agg_vars.contains_key(&base) {
                    if let Some(d) = self.lower_indirect_scalar_index(base, index) {
                        return d;
                    }
                }
                let ir = self.lower_expr(index);
                let (bslot, vec_elem, arr_elem) = self
                    .agg_vars
                    .get(&base)
                    .map(|&(s, ty)| match ty.classify() {
                        TypeKind::Vec(elem) => (s, Some(elem), None),
                        TypeKind::Array(elem, _) => (s, None, Some(elem)),
                        _ => (s, None, None),
                    })
                    .unwrap_or((0, None, None));
                if let Some(elem) = vec_elem {
                    if elem.strip_ref().is_float() || elem.strip_ref().is_64bit_int() {
                        let stride = self.vec_elem_stride(elem);
                        let tmp = self.alloc_agg(stride);
                        self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                            dst_slot: tmp,
                            base_slot: bslot,
                            index_reg: ir,
                            stride_slots: stride,
                        }));
                        return self.emit_scalar_stack_load(tmp, 0, false, elem);
                    }
                    let d = self.alloc_reg();
                    if elem == TypeId::U8 {
                        self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                        }));
                    } else {
                        self.insts.push(MirInst::VecOp(MirVecOp::Get {
                            dst: d,
                            base_slot: bslot,
                            index_reg: ir,
                        }));
                    }
                    d
                } else if let Some(elem) =
                    arr_elem.filter(|e| e.strip_ref().is_float() || e.strip_ref().is_64bit_int())
                {
                    let stride = self.vec_elem_stride(elem);
                    let slot_off = self.compute_stack_array_slot_off(ir, stride);
                    self.emit_scalar_stack_load(bslot, slot_off, true, elem)
                } else if let Some((w, signed)) = arr_elem.and_then(subword_array_elem_bytes) {
                    let base_p = self.alloc_agg(2);
                    self.emit_addr_of_slot(base_p, bslot);
                    self.emit_subword_array_load_from_ptr(base_p, ir, w, signed)
                } else {
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                        has_index: true,
                    });
                    d
                }
            }
            ExprView::Cast { expr, ty } => self.lower_cast_expr(expr, ty),
            ExprView::Transmute { expr, target_ty } => self.lower_transmute_scalar(expr, target_ty),
            ExprView::Binary { op, lhs, rhs } => {
                if matches!(op, BinaryOp::Eq | BinaryOp::Ne)
                    && (self
                        .infer_expr_agg_info(lhs)
                        .is_some_and(|(t, _)| t.is_raw_ptr())
                        || self
                            .infer_expr_agg_info(rhs)
                            .is_some_and(|(t, _)| t.is_raw_ptr()))
                {
                    let p1 = self.alloc_agg(2);
                    let p2 = self.alloc_agg(2);
                    let _ = self.lower_raw_ptr_into_slot(lhs, p1);
                    let _ = self.lower_raw_ptr_into_slot(rhs, p2);
                    let lo1 = self.alloc_reg();
                    let hi1 = self.alloc_reg();
                    let lo2 = self.alloc_reg();
                    let hi2 = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad { dst: lo1, base_slot: p1, index_reg: 0, has_index: false });
                    self.insts.push(MirInst::StackLoad { dst: hi1, base_slot: p1 + 1, index_reg: 0, has_index: false });
                    self.insts.push(MirInst::StackLoad { dst: lo2, base_slot: p2, index_reg: 0, has_index: false });
                    self.insts.push(MirInst::StackLoad { dst: hi2, base_slot: p2 + 1, index_reg: 0, has_index: false });
                    let c_lo = self.alloc_reg();
                    let c_hi = self.alloc_reg();
                    self.insts.push(MirInst::BinOp { op, dst: c_lo, lhs: lo1, rhs: lo2 });
                    self.insts.push(MirInst::BinOp { op, dst: c_hi, lhs: hi1, rhs: hi2 });
                    let res = self.alloc_reg();
                    let comb_op = if op == BinaryOp::Eq { BinaryOp::BitAnd } else { BinaryOp::BitOr };
                    self.insts.push(MirInst::BinOp { op: comb_op, dst: res, lhs: c_lo, rhs: c_hi });
                    return res;
                }
                let float_ty = self
                    .infer_expr_scalar_ty(lhs, 0)
                    .or_else(|| self.infer_expr_scalar_ty(rhs, 0))
                    .map(|t| t.strip_ref())
                    .filter(|t| t.is_float());
                if let Some(ft) = float_ty {
                    let is_f64 = ft == TypeId::F64;
                    let lr = self.lower_expr(lhs);
                    let rr = self.lower_expr(rhs);
                    let d = self.alloc_reg();
                    let f_inst = match op {
                        BinaryOp::Add => Some(MirFloatOp::Bin { op: FloatBinOp::Add, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Sub => Some(MirFloatOp::Bin { op: FloatBinOp::Sub, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Mul => Some(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Div => Some(MirFloatOp::Bin { op: FloatBinOp::Div, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Rem => Some(MirFloatOp::Bin { op: FloatBinOp::Rem, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Eq => Some(MirFloatOp::Cmp { op: FloatCmpOp::Eq, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Ne => Some(MirFloatOp::Cmp { op: FloatCmpOp::Ne, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Lt | BinaryOp::ULt => Some(MirFloatOp::Cmp { op: FloatCmpOp::Lt, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Le | BinaryOp::ULe => Some(MirFloatOp::Cmp { op: FloatCmpOp::Le, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Gt | BinaryOp::UGt => Some(MirFloatOp::Cmp { op: FloatCmpOp::Gt, is_f64, dst: d, lhs: lr, rhs: rr }),
                        BinaryOp::Ge | BinaryOp::UGe => Some(MirFloatOp::Cmp { op: FloatCmpOp::Ge, is_f64, dst: d, lhs: lr, rhs: rr }),
                        _ => None,
                    };
                    if let Some(fi) = f_inst {
                        self.insts.push(MirInst::FloatOp(fi));
                        return d;
                    }
                }
                if let Some(d64) = self.try_lower_int64_binary(op, lhs, rhs) {
                    return d64;
                }
                let op = self.resolve_binop_unsigned(op, lhs, rhs);
                let lr = self.lower_expr(lhs);
                let rr = self.lower_expr(rhs);
                let d = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op,
                    dst: d,
                    lhs: lr,
                    rhs: rr,
                });
                d
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let callee_name = self.table.symbols.resolve(callee);
                if callee_name == "__elem_borrow" {
                    if let Some(&last_arg) = exprs.last() {
                        return self.lower_expr(last_arg);
                    }
                    return 0;
                }
                if callee_name == "Vec::push" && exprs.len() >= 2 {
                    let (bslot, elem_ty, writeback) =
                        if let Some((slot, vty, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            let ety = match vty.classify() {
                                TypeKind::Vec(e) => e,
                                _ => TypeId::I32,
                            };
                            (slot, ety, wb)
                        } else {
                            let (s, e) = self.resolve_vec_slot_and_elem(exprs[0]);
                            (s, e, None)
                        };
                    let inferred = self.infer_expr_agg_info(exprs[1]);
                    let eff_ty =
                        if elem_ty.is_explicit_ref()
                            || matches!(elem_ty.classify(), TypeKind::Struct(_) | TypeKind::Enum(_))
                        {
                            elem_ty
                        } else if let Some((inf_ty, _)) = inferred {
                            inf_ty
                        } else {
                            elem_ty
                        };
                    let stride = self.vec_elem_stride(eff_ty);
                    if eff_ty.strip_ref().is_float() || eff_ty.strip_ref().is_64bit_int() {
                        let tmp = self.alloc_agg(stride);
                        let vr = self.lower_expr(exprs[1]);
                        self.emit_scalar_stack_store(tmp, 0, false, vr, eff_ty);
                        self.insts.push(MirInst::VecOp(MirVecOp::PushSlots {
                            base_slot: bslot,
                            src_slot: tmp,
                            stride_slots: stride,
                        }));
                    } else if stride > 1 || self.is_agg_ty(eff_ty) {
                        let tmp = self.alloc_agg(stride);
                        if eff_ty.borrow_kind() == Some(BorrowKind::Mutable) {
                            let _ = self.emit_store_mut_ptr(exprs[1], tmp);
                        } else {
                            let own_elem = !eff_ty.is_explicit_ref();
                            let _ = self.lower_temp_agg_with_ownership(exprs[1], tmp, eff_ty, own_elem);
                        }
                        self.insts.push(MirInst::VecOp(MirVecOp::PushSlots {
                            base_slot: bslot,
                            src_slot: tmp,
                            stride_slots: stride,
                        }));
                    } else {
                        let vr = self.lower_expr(exprs[1]);
                        if eff_ty == TypeId::U8 {
                            self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                                base_slot: bslot,
                                byte_reg: vr,
                            }));
                        } else {
                            self.insts.push(MirInst::VecOp(MirVecOp::Push {
                                base_slot: bslot,
                                val_reg: vr,
                            }));
                        }
                    }
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return 0;
                }
                if callee_name == "String::push_str" && exprs.len() >= 2 {
                    let (bslot, writeback) =
                        if let Some((slot, _, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            (slot, wb)
                        } else {
                            (self.resolve_vec_slot(exprs[0]), None)
                        };
                    if !self.append_str_arg_with_arr(bslot, exprs[1]) {
                        self.lower_string_push_str(bslot, exprs[1]);
                    }
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return 0;
                }
                if callee_name == "String::push_byte" && exprs.len() >= 2 {
                    let (bslot, writeback) =
                        if let Some((slot, _, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            (slot, wb)
                        } else {
                            (self.resolve_vec_slot(exprs[0]), None)
                        };
                    let br = self.lower_expr(exprs[1]);
                    self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                        base_slot: bslot,
                        byte_reg: br,
                    }));
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return 0;
                }
                if matches!(callee_name, "String::as_bytes" | "String::as_str") {
                    return 0;
                }
                if callee_name == "String::byte_at" && exprs.len() >= 2 {
                    let (bslot, tmp_agg) = self.resolve_or_eval_vec_slot(exprs[0]);
                    let ir = self.lower_expr(exprs[1]);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                    }));
                    if let Some((tmp_ty, tmp_slot)) = tmp_agg {
                        if let Some(res) = self.drop_resource_for_ty(tmp_slot, tmp_ty) {
                            self.emit_drop_resource(res, 0);
                        }
                    }
                    return d;
                }
                if matches!(callee_name, "Vec::len" | "String::len") && !exprs.is_empty() {
                    if let Some((_, bty)) = resolve_nested_agg_slot(
                        self.table,
                        self.all_modules,
                        &self.agg_vars,
                        exprs[0],
                    ) {
                        if let TypeKind::ArrayI32(n) | TypeKind::Array(_, n) = bty.classify() {
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::LoadImm {
                                dst: d,
                                imm: n as i32,
                            });
                            return d;
                        }
                    }
                    let (bslot, tmp_agg) = self.resolve_or_eval_vec_slot(exprs[0]);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + 2,
                        index_reg: 0,
                        has_index: false,
                    });
                    if let Some((tmp_ty, tmp_slot)) = tmp_agg {
                        if let Some(res) = self.drop_resource_for_ty(tmp_slot, tmp_ty) {
                            self.emit_drop_resource(res, 0);
                        }
                    }
                    return d;
                }
                if matches!(callee_name, "Vec::clear" | "String::clear") && !exprs.is_empty() {
                    let (bslot, elem_ty, writeback) =
                        if let Some((slot, vty, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            let ety = match vty.classify() {
                                TypeKind::Vec(e) => e,
                                _ => TypeId::I32,
                            };
                            (slot, ety, wb)
                        } else {
                            let (s, e) = self.resolve_vec_slot_and_elem(exprs[0]);
                            (s, e, None)
                        };
                    if callee_name == "Vec::clear"
                        && self.drop_resource_for_ty(0, elem_ty).is_some()
                    {
                        let stride = self.vec_elem_stride(elem_ty);
                        self.emit_drop_vec_elements(bslot, elem_ty, stride, 0);
                    }
                    let z = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: bslot + 2,
                        index_reg: 0,
                        has_index: false,
                        src: z,
                    });
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    return z;
                }
                if callee_name == "Vec::pop" && !exprs.is_empty() {
                    let (bslot, elem_ty, writeback) =
                        if let Some((slot, vty, wb)) = self.resolve_mut_agg_target(exprs[0]) {
                            let ety = match vty.classify() {
                                TypeKind::Vec(e) => e,
                                _ => TypeId::I32,
                            };
                            (slot, ety, wb)
                        } else {
                            let (s, e) = self.resolve_vec_slot_and_elem(exprs[0]);
                            (s, e, None)
                        };
                    let stride = self.vec_elem_stride(elem_ty);
                    let tmp = self.alloc_agg(1 + stride);
                    self.lower_dyn_pop(bslot, tmp, stride);
                    if let Some(wb) = writeback {
                        self.emit_indirect_or_elem_writeback(&wb);
                    }
                    if let Some(vres) = self.drop_resource_for_ty(tmp + 1, elem_ty) {
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: tmp,
                            index_reg: 0,
                            has_index: false,
                        });
                        let lskip = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: lskip,
                        });
                        self.emit_drop_resource(vres, 0);
                        self.insts.push(MirInst::Label(lskip));
                    }
                    return 0;
                }
                if let Some(pm) = strip_ptr_callee_prefix(callee_name) {
                    match pm {
                        "is_null" if !exprs.is_empty() => {
                            let ptr_slot = self.alloc_agg(2);
                            let _ = self.lower_raw_ptr_into_slot(exprs[0], ptr_slot);
                            return self.emit_ptr_is_null_64(ptr_slot);
                        }
                        "read" if !exprs.is_empty() => {
                            let ptr_slot = self.alloc_agg(2);
                            let pty = self.lower_raw_ptr_into_slot(exprs[0], ptr_slot);
                            let elem_ty = pty
                                .and_then(|t| t.strip_one_raw_ptr())
                                .map(|(et, _)| et)
                                .unwrap_or(TypeId::I32);
                            return self.emit_ptr_load_bytes_exact(ptr_slot, 0, elem_ty);
                        }
                        "write" if exprs.len() >= 2 => {
                            let ptr_slot = self.alloc_agg(2);
                            let pty = self.lower_raw_ptr_into_slot(exprs[0], ptr_slot);
                            let elem_ty = pty
                                .and_then(|t| t.strip_one_raw_ptr())
                                .map(|(et, _)| et)
                                .unwrap_or(TypeId::I32);
                            return self.assign_indirect_slot_at_offset(
                                ptr_slot, 0, elem_ty, exprs[1],
                            );
                        }
                        _ => {}
                    }
                }
                if callee_name.starts_with("HashMap::") {
                    if let Some(r) = self.lower_hashmap_call(callee_name, &exprs, None) {
                        return r;
                    }
                }
                if let Some(adst) = self.try_lower_atomic_scalar_call(callee_name, &exprs) {
                    return adst;
                }
                if let Some(fdst) = self.try_lower_float_call(callee_name, &exprs) {
                    return fdst;
                }
                if let Some(idst) = self.try_lower_intrinsic_call(callee_name, &exprs) {
                    return idst;
                }
                if let Some(sys_dst) = self.try_lower_sys_intrinsic(callee_name, &exprs) {
                    return sys_dst;
                }
                if let Some(arr_dst) = self.try_lower_str_builtin_with_arr(callee_name, &exprs, None)
                {
                    return arr_dst;
                }
                if let Some(builtin_dst) = self.try_lower_builtin_call(callee_name, &exprs, None) {
                    return builtin_dst;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(callee) {
                        let eff_ret = fn_effective_return_ty(ctable, f);
                        let inline_agg_ret = if eff_ret == TypeId::MUT_REF_I32 {
                            Some((TypeId::MUT_REF_I32, 2))
                        } else {
                            self.map_callee_agg_type(ctable, eff_ret).or_else(|| {
                                if fn_uses_str_sret(ctable, self.all_modules, f) {
                                    Some((TypeId::STR, 4))
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some((ret_ty, ret_slots)) = inline_agg_ret {
                            let tmp = self.alloc_agg(ret_slots);
                            let r = self.lower_inline_fn_call(
                                ctable,
                                cprefix,
                                f,
                                &exprs,
                                Some((tmp, ret_ty)),
                            );
                            self.push_stmt_temp_drop(tmp, ret_ty, None);
                            return r;
                        }
                        let needs_agg_inline = f.receiver_struct.is_some()
                            || f.params.iter().any(|&(_, pty)| {
                                self.map_callee_agg_type(ctable, pty).is_some()
                                    || self.is_agg_ty(pty)
                                    || pty.borrow_kind() == Some(BorrowKind::Mutable)
                            })
                            || call_exprs_pass_agg(
                                self.table,
                                self.all_modules,
                                &self.agg_vars,
                                &exprs,
                            )
                            || exprs
                                .iter()
                                .any(|&eid| self.infer_expr_agg_info(eid).is_some());
                        if needs_agg_inline {
                            return self.lower_inline_fn_call(ctable, cprefix, f, &exprs, None);
                        }
                    }
                }
                return self.lower_noninline_call(callee_name, callee, &exprs, None);
            }
            ExprView::UnsafeBlock(inner) => self.lower_expr(inner),
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                let saved_shadowed_regs_len = self.shadowed_regs.len();
                let mut shadowed_syms = HashMap::new();
                self.drop_tracker.push_frame();
                self.stmt_temp_drop_frames.push(Vec::new());
                let mut last = (self.eval_stmts_tracked_cb)(
                    self,
                    stmt_start as usize,
                    stmt_len as usize,
                    Some(&mut shadowed_syms),
                );
                if tail != ExprId::NONE {
                    last = self.lower_expr(tail);
                }
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.pop_drops();
                self.restore_shadowed_syms(shadowed_syms, saved_shadowed_regs_len);
                last
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let float_res_ty = self
                    .infer_expr_scalar_ty(expr_id, 0)
                    .map(|t| t.strip_ref())
                    .filter(|t| t.is_float());
                if let Some(ft) = float_res_ty {
                    let is_f64 = ft == TypeId::F64;
                    let res_slot = self.alloc_agg(if is_f64 { 2 } else { 1 });
                    let le = self.alloc_label();
                    let ld = self.alloc_label();
                    self.stmt_temp_drop_frames.push(Vec::new());
                    let cr = self.lower_expr(cond);
                    self.flush_top_stmt_temp_drops();
                    self.stmt_temp_drop_frames.pop();
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: if has_else { le } else { ld },
                    });
                    let snap_before = self.drop_tracker.clone();
                    let tr = self.lower_expr(then_expr);
                    self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                        base_slot: res_slot,
                        index_reg: 0,
                        has_index: false,
                        src: tr,
                        is_f64,
                    }));
                    let snap_after_then = self.drop_tracker.clone();
                    let snap_after_else = if has_else && else_expr != ExprId::NONE {
                        self.insts.push(MirInst::Jump(ld));
                        self.insts.push(MirInst::Label(le));
                        self.drop_tracker = snap_before.clone();
                        let er = self.lower_expr(else_expr);
                        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                            base_slot: res_slot,
                            index_reg: 0,
                            has_index: false,
                            src: er,
                            is_f64,
                        }));
                        self.drop_tracker.clone()
                    } else {
                        snap_before.clone()
                    };
                    self.drop_tracker = DropScopeTracker::reconcile_branch(
                        snap_before,
                        snap_after_then,
                        snap_after_else,
                    );
                    self.insts.push(MirInst::Label(ld));
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
                        dst,
                        base_slot: res_slot,
                        index_reg: 0,
                        has_index: false,
                        is_f64,
                    }));
                    return dst;
                }
                let d = self.alloc_reg();
                let le = self.alloc_label();
                let ld = self.alloc_label();
                self.stmt_temp_drop_frames.push(Vec::new());
                let cr = self.lower_expr(cond);
                self.flush_top_stmt_temp_drops();
                self.stmt_temp_drop_frames.pop();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let snap_before = self.drop_tracker.clone();
                let tr = self.lower_expr(then_expr);
                self.insts.push(MirInst::MoveReg { dst: d, src: tr });
                let snap_after_then = self.drop_tracker.clone();
                let snap_after_else = if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    self.drop_tracker = snap_before.clone();
                    let er = self.lower_expr(else_expr);
                    self.insts.push(MirInst::MoveReg { dst: d, src: er });
                    self.drop_tracker.clone()
                } else {
                    snap_before.clone()
                };
                self.drop_tracker =
                    DropScopeTracker::reconcile_branch(snap_before, snap_after_then, snap_after_else);
                self.insts.push(MirInst::Label(ld));
                d
            }
            _ => 0,
        }
    }

    fn lower_int64_lit(&mut self, pool_idx: u32) -> u16 {
        let bits = self.table.cold.int64_bits(pool_idx).unwrap_or(0);
        let dst = self.alloc_reg();
        self.insts.push(MirInst::LoadImm64 {
            dst,
            lo: bits as u32,
            hi: (bits >> 32) as u32,
        });
        dst
    }

    fn try_lower_int64_binary(&mut self, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> Option<u16> {
        let lt = self.infer_expr_scalar_ty(lhs, 0).map(|t| t.strip_ref());
        let rt = self.infer_expr_scalar_ty(rhs, 0).map(|t| t.strip_ref());
        let wide_ty = lt
            .filter(|t| t.is_64bit_int())
            .or_else(|| rt.filter(|t| t.is_64bit_int()))?;
        let resolved_op = self.resolve_binop_unsigned(op, lhs, rhs);
        let lr = self.coerce_reg_for_64(lhs, wide_ty);
        let rr = if matches!(op, BinaryOp::Shl | BinaryOp::Shr | BinaryOp::UShr) {
            self.coerce_reg_for_64(rhs, TypeId::U64)
        } else {
            self.coerce_reg_for_64(rhs, wide_ty)
        };
        let dst = self.alloc_reg();
        self.insts.push(MirInst::BinOp64 {
            op: resolved_op,
            dst,
            lhs: lr,
            rhs: rr,
        });
        Some(dst)
    }

    fn lower_inline_asm(&mut self, asm_idx: u32) -> u16 {
        let Some(spec) = self.table.cold.inline_asm(asm_idx).cloned() else {
            return 0;
        };
        let mut mir_operands = Vec::with_capacity(spec.operands.len());
        let mut writebacks: Vec<(Option<SymbolId>, ExprId, u16)> = Vec::new();

        for op in &spec.operands {
            let vreg = match op.dir {
                AsmDir::In => {
                    if op.expr != ExprId::NONE
                        && self
                            .infer_expr_agg_info(op.expr)
                            .is_some_and(|(t, _)| t.is_raw_ptr())
                    {
                        let tmp_ptr = self.alloc_agg(2);
                        let _ = self.lower_raw_ptr_into_slot(op.expr, tmp_ptr);
                        let dst = self.alloc_reg();
                        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                            dst,
                            ptr_slot: tmp_ptr,
                        }));
                        dst
                    } else if op.expr != ExprId::NONE {
                        (self.eval_expr_cb)(self, op.expr)
                    } else {
                        self.alloc_reg()
                    }
                }
                AsmDir::InOut => {
                    let in_reg = if op.expr != ExprId::NONE
                        && self
                            .infer_expr_agg_info(op.expr)
                            .is_some_and(|(t, _)| t.is_raw_ptr())
                    {
                        let tmp_ptr = self.alloc_agg(2);
                        let _ = self.lower_raw_ptr_into_slot(op.expr, tmp_ptr);
                        let dst = self.alloc_reg();
                        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                            dst,
                            ptr_slot: tmp_ptr,
                        }));
                        dst
                    } else if op.expr != ExprId::NONE {
                        (self.eval_expr_cb)(self, op.expr)
                    } else if let Some(sym) = op.out_target {
                        if let Some(&sslot) = self.scalar_addr_slots.get(&sym) {
                            let tty = self.var_tys.get(&sym).copied().unwrap_or(TypeId::I32);
                            self.emit_scalar_stack_load(sslot, 0, false, tty)
                        } else {
                            self.var_regs.get(&sym).copied().unwrap_or(0)
                        }
                    } else {
                        0
                    };
                    let io_reg = self.alloc_reg();
                    self.insts.push(MirInst::MoveReg {
                        dst: io_reg,
                        src: in_reg,
                    });
                    writebacks.push((op.out_target, op.expr, io_reg));
                    io_reg
                }
                AsmDir::Out | AsmDir::LateOut => {
                    let out_reg = self.alloc_reg();
                    writebacks.push((op.out_target, op.expr, out_reg));
                    out_reg
                }
            };
            mir_operands.push(MirAsmOperand {
                dir: op.dir,
                fixed_reg: op.fixed_reg.clone(),
                vreg,
            });
        }

        let spec_idx = self.inline_asms.len() as u32;
        self.inline_asms.push(MirAsmSpec {
            template: spec.template,
            operands: mir_operands,
            options: spec.options,
        });
        self.insts.push(MirInst::InlineAsm { spec_idx });

        for (out_target, expr, out_reg) in writebacks {
            let target_sym = out_target.or_else(|| {
                if expr != ExprId::NONE {
                    match self.table.pod.expr_node(expr).map(|(v, _)| v) {
                        Some(ExprView::Var(sym)) => Some(sym),
                        _ => None,
                    }
                } else {
                    None
                }
            });
            let Some(sym) = target_sym else {
                continue;
            };
            if let Some(&(pslot, pty)) = self.agg_vars.get(&sym) {
                if pty.is_raw_ptr() {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: pslot,
                        addr_reg: out_reg,
                    }));
                    continue;
                }
            }
            let tty = self.var_tys.get(&sym).copied().unwrap_or(TypeId::I32);
            if let Some(&sslot) = self.scalar_addr_slots.get(&sym) {
                self.emit_scalar_stack_store(sslot, 0, false, out_reg, tty);
            } else if tty.strip_ref().is_64bit_int() {
                let sslot = self.alloc_agg(2);
                self.emit_scalar_stack_store(sslot, 0, false, out_reg, tty);
                self.scalar_addr_slots.insert(sym, sslot);
                self.var_regs.remove(&sym);
            } else if let Some(&vr) = self.var_regs.get(&sym) {
                self.insts.push(MirInst::MoveReg {
                    dst: vr,
                    src: out_reg,
                });
            } else {
                self.var_regs.insert(sym, out_reg);
            }
        }
        0
    }
}
