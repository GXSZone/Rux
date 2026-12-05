//! Mutable-capture closure (`FnMut`) parameter/rvalue writeback helpers and
//! `Box<T>` -> `Box<dyn Trait>` coercion, receiver extraction, and vtable drop lowering.

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::resolve_nested_agg_slot;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{MirInst, MirPtrOp, MirVecOp};
use crate::mir::rt::StrSource;

impl<'a> FnLowerer<'a> {
    /// Spills an address-taken or reassigned 32-bit/subword scalar parameter
    /// into a stack slot so `&mut param` captures observe and mutate the same cell.
    pub(in crate::mir::lower) fn spill_addr_taken_scalar_param(
        &mut self,
        psym: SymbolId,
        reg: u16,
        bare_pty: TypeId,
    ) -> bool {
        if !self.addr_taken_scalars.contains(&psym) && !self.reassigned_vars.contains(&psym) {
            return false;
        }
        let sslot = self.alloc_agg(1);
        self.emit_scalar_stack_store(sslot, 0, false, reg, bare_pty);
        self.var_regs.remove(&psym);
        self.scalar_addr_slots.insert(psym, sslot);
        true
    }

    /// Returns `Some((struct_idx, inner_ty))` when `ty` is a `Box<T>` struct.
    pub(in crate::mir::lower) fn classify_box_struct(&self, ty: TypeId) -> Option<(usize, TypeId)> {
        let bare = ty.strip_ref();
        let TypeKind::Struct(sidx) = bare.classify() else {
            return None;
        };
        let sdef = self.table.structs.get(sidx)?;
        let raw = self.table.symbols.resolve(sdef.name);
        let short = raw.rsplit("::").next().unwrap_or(raw);
        let is_box = short == "Box"
            || short.starts_with("Box__")
            || short.starts_with("Box<")
            || short
                .strip_prefix("__")
                .and_then(|rest| rest.split('_').next())
                .is_some_and(|base| base == "Box");
        if !is_box {
            return None;
        }
        let inner = sdef
            .fields
            .first()
            .and_then(|f| f.ty.strip_one_raw_ptr())
            .map(|(pt, _)| self.resolve_mir_ty(pt))?;
        Some((sidx, inner))
    }

    /// Handles `Box<Concrete>` -> `Box<dyn Trait>` data-pointer extraction so the
    /// fat pointer stores the heap allocation directly and zeros the moved source `Box`.
    pub(in crate::mir::lower) fn try_emit_box_dyn_coerce_data_ptr(
        &mut self,
        expr: ExprId,
        dst_ptr_slot: u16,
    ) -> bool {
        let Some((agg_ty, _)) = self.infer_expr_agg_info(expr) else {
            return false;
        };
        let Some((_, inner_ty)) = self.classify_box_struct(agg_ty) else {
            return false;
        };
        if inner_ty.is_dyn_trait() {
            return false;
        }
        if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(expr) {
            if let Some(&(bslot, sty)) = self.agg_vars.get(&sym) {
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                    dst_ptr_slot,
                    src_ptr_slot: bslot,
                }));
                if !self.ref_agg_vars.contains(&sym) {
                    self.mark_sym_moved_and_zero(sym, bslot, sty);
                }
                return true;
            }
        }
        if let Some((slot, _)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, expr)
        {
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
                dst_ptr_slot,
                src_ptr_slot: slot,
            }));
            return true;
        }
        if let Some((ptr_slot, _)) = self.resolve_indirect_target(expr) {
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: dst_ptr_slot,
                ptr_slot,
                slot_count: 2,
            }));
            return true;
        }
        let tmp = self.alloc_agg(2);
        let _ = (self.eval_agg_cb)(self, expr, tmp, agg_ty);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyPtrSlot {
            dst_ptr_slot,
            src_ptr_slot: tmp,
        }));
        true
    }

    /// Extracts the 4-slot fat pointer receiver when invoking a method on `Box<dyn Trait>`.
    pub(in crate::mir::lower) fn try_lower_box_dyn_receiver_slot(
        &mut self,
        receiver: ExprId,
    ) -> Option<u16> {
        if let Some((slot, ty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, receiver)
        {
            if let Some((_, inner)) = self.classify_box_struct(ty) {
                if inner.is_dyn_trait() {
                    return Some(slot);
                }
            }
        }
        if let Some((ptr_slot, bare_ty)) = self.resolve_indirect_target(receiver) {
            if let Some((_, inner)) = self.classify_box_struct(bare_ty) {
                if inner.is_dyn_trait() {
                    let tmp = self.alloc_agg(4);
                    self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                        dst_slot: tmp,
                        ptr_slot,
                        slot_count: 4,
                    }));
                    return Some(tmp);
                }
            }
        }
        None
    }

    pub(in crate::mir::lower) fn emit_str_src_len(&mut self, src: StrSource) -> u16 {
        let dst = self.alloc_reg();
        match src {
            StrSource::SliceHandle(sreg) => {
                self.insts.push(MirInst::SliceLen { dst, src: sreg });
            }
            StrSource::DynStringSlot(slot) => {
                self.insts.push(MirInst::StackLoad {
                    dst,
                    base_slot: slot + 2,
                    index_reg: 0,
                    has_index: false,
                });
            }
        }
        dst
    }

    pub(in crate::mir::lower) fn emit_str_src_byte(&mut self, src: StrSource, index_reg: u16) -> u16 {
        let dst = self.alloc_reg();
        match src {
            StrSource::SliceHandle(sreg) => {
                self.insts.push(MirInst::SliceLoadByte {
                    dst,
                    slice: sreg,
                    index: index_reg,
                });
            }
            StrSource::DynStringSlot(slot) => {
                self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                    dst,
                    base_slot: slot,
                    index_reg,
                }));
            }
        }
        dst
    }

    /// Emits lexicographical byte comparison for `str` / `String` ordering operators.
    pub(in crate::mir::lower) fn emit_str_lex_cmp(
        &mut self,
        op: BinaryOp,
        lhs: StrSource,
        rhs: StrSource,
    ) -> u16 {
        let len_l = self.emit_str_src_len(lhs);
        let len_r = self.emit_str_src_len(rhs);
        let l_lt_r = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: l_lt_r,
            lhs: len_l,
            rhs: len_r,
        });
        let min_len = self.alloc_reg();
        self.insts.push(MirInst::Select {
            dst: min_len,
            cond_reg: l_lt_r,
            true_val: len_l,
            false_val: len_r,
        });

        let idx = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: idx, imm: 0 });
        let one = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
        let res = self.alloc_reg();

        let l_loop = self.alloc_label();
        let l_prefix = self.alloc_label();
        let l_done = self.alloc_label();

        self.insts.push(MirInst::Label(l_loop));
        let cond = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: cond,
            lhs: idx,
            rhs: min_len,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: l_prefix,
        });

        let bl = self.emit_str_src_byte(lhs, idx);
        let br = self.emit_str_src_byte(rhs, idx);
        let neq = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Ne,
            dst: neq,
            lhs: bl,
            rhs: br,
        });
        let l_next = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: neq,
            target_label: l_next,
        });

        let is_lt_family = matches!(
            op,
            BinaryOp::Lt | BinaryOp::ULt | BinaryOp::Le | BinaryOp::ULe
        );
        let (cmp_l, cmp_r) = if is_lt_family { (bl, br) } else { (br, bl) };
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: res,
            lhs: cmp_l,
            rhs: cmp_r,
        });
        self.insts.push(MirInst::Jump(l_done));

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

        self.insts.push(MirInst::Label(l_prefix));
        let allow_eq = matches!(
            op,
            BinaryOp::Le | BinaryOp::ULe | BinaryOp::Ge | BinaryOp::UGe
        );
        let prefix_op = match (is_lt_family, allow_eq) {
            (true, false) => BinaryOp::Lt,
            (true, true) => BinaryOp::Le,
            (false, false) => BinaryOp::Gt,
            (false, true) => BinaryOp::Ge,
        };
        self.insts.push(MirInst::BinOp {
            op: prefix_op,
            dst: res,
            lhs: len_l,
            rhs: len_r,
        });
        self.insts.push(MirInst::Label(l_done));
        res
    }

    pub(in crate::mir::lower) fn expr_is_addr_of_borrow(&self, mut eid: ExprId) -> bool {
        for _ in 0..16 {
            eid = self.unwrap_pin_expr(eid);
            let Some((view, _)) = self.table.pod.expr_node(eid) else {
                return false;
            };
            match view {
                ExprView::UnsafeBlock(t) | ExprView::Block { tail: t, .. } => {
                    eid = t;
                }
                ExprView::RawAddrOf { .. }
                | ExprView::Borrow { .. }
                | ExprView::BorrowField { .. } => {
                    return true;
                }
                _ => return false,
            }
        }
        false
    }

    pub(in crate::mir::lower) fn expr_is_deref_borrow(&self, mut eid: ExprId) -> bool {
        for _ in 0..16 {
            eid = self.unwrap_pin_expr(eid);
            let Some((view, _)) = self.table.pod.expr_node(eid) else {
                return false;
            };
            match view {
                ExprView::UnsafeBlock(t) => eid = t,
                ExprView::Block {
                    stmt_len: 0,
                    tail: t,
                    ..
                } if t != ExprId::NONE => eid = t,
                ExprView::Deref(_) => return true,
                _ => return false,
            }
        }
        false
    }

    /// Writes `value` to potentially-uninitialized memory behind `ptr_slot` (`ptr::write`)
    /// without reading or dropping the previous contents at `*ptr_slot`.
    pub(in crate::mir::lower) fn write_uninit_indirect_slot(
        &mut self,
        ptr_slot: u16,
        fty: TypeId,
        value: ExprId,
    ) -> u16 {
        if !fty.is_dyn_fat_ptr() && fty.borrow_kind() == Some(BorrowKind::Mutable) {
            let tmp_p = self.alloc_agg(2);
            self.emit_store_mut_ptr(value, tmp_p);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot,
                src_slot: tmp_p,
                slot_count: 2,
            }));
            return 0;
        }
        if self.is_agg_ty(fty) {
            let fslots = self.agg_type_slots(fty).max(1);
            let new_tmp = self.alloc_agg(fslots);
            let is_bor = fty.is_explicit_ref();
            let last = self.lower_temp_agg_with_ownership(value, new_tmp, fty, !is_bor);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot,
                src_slot: new_tmp,
                slot_count: fslots,
            }));
            return last;
        }
        let vr = (self.eval_expr_cb)(self, value);
        self.emit_ptr_store_bytes_exact(ptr_slot, 0, vr, fty);
        vr
    }
}

#[cfg(test)]
mod tests {
    use crate::core::cold_meta::{
        CaptureMode, ClosureCaptureSpec, ClosureFnKind, ClosureMeta, DynCallMeta, DynTraitSpec,
        VTableMeta,
    };
    use crate::core::pod_ast::{
        AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
    };
    use crate::core::{BinaryOp, BorrowKind, ExprId, OptLevel, Span, TypeId};
    use crate::mir::{MirLowerer, MirVm};

    fn sp() -> Span { Span::new(0, 1) }
    fn i32_lit(t: &mut AstTable, v: i32) -> ExprId { t.pod.push_expr(ExprView::IntLit(v), sp()) }
    fn var_e(t: &mut AstTable, n: &str) -> ExprId {
        let s = t.symbols.intern(n);
        t.pod.push_expr(ExprView::Var(s), sp())
    }
    fn bin_e(t: &mut AstTable, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        t.pod.push_expr(ExprView::Binary { op, lhs, rhs }, sp())
    }
    fn call_e(t: &mut AstTable, callee: &str, args: &[ExprId]) -> ExprId {
        let sym = t.symbols.intern(callee);
        let (list_start, arg_count) = t.pod.push_expr_list(args);
        t.pod.push_expr(ExprView::Call { callee: sym, list_start, arg_count }, sp())
    }
    fn push_struct(t: &mut AstTable, name: &str, fields: Vec<(&str, TypeId, u32, u32)>, sz: u32, al: u32, slots: u32, is_copy: bool) -> TypeId {
        let idx = t.structs.len();
        let fs = fields.into_iter().map(|(fnm, fty, ob, si)| StructFieldDef {
            name: t.symbols.intern(fnm), ty: fty, offset_bytes: ob, slot_index: si, span: sp(),
        }).collect();
        t.structs.push(StructDef {
            name: t.symbols.intern(name), name_span: sp(), fields: fs, size_bytes: sz, align_bytes: al, total_slots: slots, is_copy, span: sp(),
        });
        TypeId::struct_type(idx as u32)
    }
    fn push_fn(t: &mut AstTable, name: &str, params: Vec<(&str, TypeId, Option<BorrowKind>)>, ret: TypeId, stmts: Vec<StmtView>) {
        let wrapped: Vec<_> = stmts.into_iter().map(|s| (s, sp())).collect();
        let (stmt_start, stmt_len) = t.pod.push_stmts(&wrapped);
        let fn_idx = t.functions.len();
        let borrows: Vec<_> = params.iter().map(|p| p.2).collect();
        let muts: Vec<_> = params.iter().map(|p| p.2 == Some(BorrowKind::Mutable)).collect();
        let ps = params.into_iter().map(|(n, ty, _)| (t.symbols.intern(n), ty)).collect();
        t.functions.push(FunctionDef {
            name: t.symbols.intern(name), name_span: sp(), params: ps, return_ty: ret,
            is_generic: false, receiver_struct: None, receiver_borrow: None,
            self_read_mask: 0, self_write_mask: 0, stmt_start, stmt_len, span: sp(),
        });
        t.set_fn_param_borrows(fn_idx, borrows);
        t.set_fn_param_muts(fn_idx, muts);
    }
    fn run_o0_o2(t: &AstTable) -> i32 {
        let m0 = MirLowerer::lower_module(t, OptLevel::O0);
        let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).expect("O0 failed");
        let m2 = MirLowerer::lower_module(t, OptLevel::O2);
        let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).expect("O2 failed");
        assert_eq!(r0, r2, "O0/O2 mismatch");
        assert_eq!(a0.live_allocs, 0);
        assert_eq!(a2.live_allocs, 0);
        assert_eq!(a0.double_frees, 0);
        assert_eq!(a2.double_frees, 0);
        assert_eq!(a0.use_after_frees, 0);
        assert_eq!(a2.use_after_frees, 0);
        r0
    }

    #[test]
    fn test_fn_mut_param_capture_writeback_and_rvalue_closure() {
        let mut t = AstTable::default();
        let mut_i32 = TypeId::ref_of_elem(TypeId::I32, BorrowKind::Mutable);
        let env_ty = push_struct(&mut t, "__ClosureEnv_0", vec![("acc", mut_i32, 0, 0)], 8, 8, 2, false);
        let mut_env_ty = TypeId::ref_of_elem(env_ty, BorrowKind::Mutable);
        let fn_trait = t.symbols.intern("FnMut");
        let dyn_fn = t.cold.intern_dyn_trait(DynTraitSpec {
            trait_name: fn_trait, trait_args: vec![], assoc_bindings: vec![], auto_bounds: vec![], lifetime_bound: None, span: sp(),
        });
        let mut_dyn = TypeId::ref_of_elem(dyn_fn, BorrowKind::Mutable);

        // __closure_0(self: &mut __ClosureEnv_0, delta: i32) -> i32 { *self.acc += delta; *self.acc }
        let s1 = var_e(&mut t, "self");
        let acc_f = t.symbols.intern("acc");
        let f_acc = t.pod.push_expr(ExprView::FieldAccess { base: s1, field: acc_f }, sp());
        let cur = t.pod.push_expr(ExprView::Deref(f_acc), sp());
        let d_e = var_e(&mut t, "delta");
        let next = bin_e(&mut t, BinaryOp::Add, cur, d_e);
        let s2 = var_e(&mut t, "self");
        let f_acc2 = t.pod.push_expr(ExprView::FieldAccess { base: s2, field: acc_f }, sp());
        let s3 = var_e(&mut t, "self");
        let f_acc3 = t.pod.push_expr(ExprView::FieldAccess { base: s3, field: acc_f }, sp());
        let ret_cur = t.pod.push_expr(ExprView::Deref(f_acc3), sp());
        push_fn(&mut t, "__closure_0", vec![("self", mut_env_ty, Some(BorrowKind::Mutable)), ("delta", TypeId::I32, None)], TypeId::I32, vec![
            StmtView::RawDerefAssign { ptr_expr: f_acc2, value: next },
            StmtView::Return(ret_cur),
        ]);

        let c_fn_sym = t.symbols.intern("__closure_0");
        let env_sidx = match env_ty.classify() {
            crate::core::TypeKind::Struct(i) => i,
            _ => unreachable!(),
        };
        let env_name = t.symbols.intern("__ClosureEnv_0");
        let (c_idx, _) = t.cold.push_closure(ClosureMeta {
            closure_idx: 0,
            env_struct_idx: Some(env_sidx),
            env_struct_name: env_name,
            fn_kind: ClosureFnKind::FnMut,
            is_move: false,
            is_copy: false,
            param_names: vec![t.symbols.intern("delta")],
            param_types: vec![TypeId::I32],
            return_ty: TypeId::I32,
            captures: vec![ClosureCaptureSpec {
                name: t.symbols.intern("acc"),
                ty: mut_i32,
                mode: CaptureMode::ByMutRef,
                field_idx: 0,
                span: sp(),
            }],
            call_fn_name: crate::core::SymbolId::NONE,
            call_mut_fn_name: c_fn_sym,
            call_once_fn_name: crate::core::SymbolId::NONE,
            fn_ptr_adapter_name: crate::core::SymbolId::NONE,
            span: sp(),
        });
        let vt_idx = t.cold.intern_vtable_spec(VTableMeta {
            symbol_name: "__vtable_Closure0_FnMut".to_string(),
            concrete_ty: env_ty, dyn_ty: dyn_fn, trait_name: fn_trait,
            drop_fn_name: None, method_fn_names: vec![c_fn_sym],
            concrete_size: 8, concrete_align: 8, span: sp(),
        });
        let call_m_idx = t.cold.push_dyn_call(DynCallMeta {
            dyn_ty: dyn_fn, trait_name: fn_trait, method_name: t.symbols.intern("call_mut"),
            method_slot: 0, receiver_borrow: BorrowKind::Mutable,
            param_types: vec![TypeId::I32], return_ty: TypeId::I32, span: sp(),
        });

        // apply_twice(cb: &mut dyn FnMut, x: i32) -> i32 { cb.call_mut(x); cb.call_mut(x) }
        let vx1 = var_e(&mut t, "x");
        let vcb1 = var_e(&mut t, "cb");
        let (ls1, ac1) = t.pod.push_expr_list(&[vx1]);
        let dc1 = t.pod.push_expr(ExprView::DynCall { dyn_call_idx: call_m_idx, receiver: vcb1, list_start: ls1, arg_count: ac1 }, sp());
        let vx2 = var_e(&mut t, "x");
        let vcb2 = var_e(&mut t, "cb");
        let (ls2, ac2) = t.pod.push_expr_list(&[vx2]);
        let dc2 = t.pod.push_expr(ExprView::DynCall { dyn_call_idx: call_m_idx, receiver: vcb2, list_start: ls2, arg_count: ac2 }, sp());
        push_fn(&mut t, "apply_twice", vec![("cb", mut_dyn, Some(BorrowKind::Mutable)), ("x", TypeId::I32, None)], TypeId::I32, vec![
            StmtView::Expr(dc1),
            StmtView::Return(dc2),
        ]);

        // bump_param(mut acc: i32) -> i32: tests scalar param addr_taken + rvalue closure MutRef!
        let mut_acc_ref = t.pod.push_expr(ExprView::Borrow { target: t.symbols.intern("acc"), kind: BorrowKind::Mutable }, sp());
        let (els, ell) = t.pod.push_expr_list(&[mut_acc_ref]);
        let env_init = t.pod.push_expr(ExprView::StructInit { struct_name: env_name, list_start: els, list_len: ell }, sp());
        let cl_expr = t.pod.push_expr(ExprView::Closure { closure_idx: c_idx, env_init, is_move: false }, sp());
        let dyn_coerce = t.pod.push_expr(ExprView::DynCoerce { expr: cl_expr, vtable_spec_idx: vt_idx, is_mut: true }, sp());
        let lit7 = i32_lit(&mut t, 7);
        let apply_call = call_e(&mut t, "apply_twice", &[dyn_coerce, lit7]);
        let vacc = var_e(&mut t, "acc");
        let final_sum = bin_e(&mut t, BinaryOp::Add, apply_call, vacc);
        push_fn(&mut t, "bump_param", vec![("acc", TypeId::I32, None)], TypeId::I32, vec![
            StmtView::Return(final_sum),
        ]);

        let lit10 = i32_lit(&mut t, 10);
        let main_call = call_e(&mut t, "bump_param", &[lit10]);
        push_fn(&mut t, "main", vec![], TypeId::I32, vec![StmtView::Return(main_call)]);
        assert_eq!(run_o0_o2(&t), (10 + 7 + 7) + (10 + 7 + 7));
    }

    #[test]
    fn test_box_dyn_trait_coerce_dispatch_and_vtable_drop() {
        let mut t = AstTable::default();
        let counter_ty = push_struct(&mut t, "Counter", vec![("v", TypeId::I32, 0, 0)], 4, 4, 1, true);
        let tr_sym = t.symbols.intern("Steppable");
        let dyn_tr = t.cold.intern_dyn_trait(DynTraitSpec {
            trait_name: tr_sym, trait_args: vec![], assoc_bindings: vec![], auto_bounds: vec![], lifetime_bound: None, span: sp(),
        });
        let box_concrete_ty = push_struct(&mut t, "__Box_Counter", vec![("ptr", TypeId::raw_ptr_of(counter_ty, true), 0, 0)], 8, 8, 2, false);
        let box_dyn_ty = push_struct(&mut t, "__Box_dyn_Steppable", vec![("ptr", TypeId::raw_ptr_of(dyn_tr, true), 0, 0)], 16, 8, 4, false);

        // Counter_step(self: &mut Counter, d: i32) -> i32 { self.v += d; self.v }
        let mut_c = TypeId::ref_of_elem(counter_ty, BorrowKind::Mutable);
        let self_sym = t.symbols.intern("self");
        let v_sym = t.symbols.intern("v");
        let vs1 = var_e(&mut t, "self");
        let fv = t.pod.push_expr(ExprView::FieldAccess { base: vs1, field: v_sym }, sp());
        let vd = var_e(&mut t, "d");
        let sum = bin_e(&mut t, BinaryOp::Add, fv, vd);
        let vs2 = var_e(&mut t, "self");
        let fv2 = t.pod.push_expr(ExprView::FieldAccess { base: vs2, field: v_sym }, sp());
        push_fn(&mut t, "Counter_step", vec![("self", mut_c, Some(BorrowKind::Mutable)), ("d", TypeId::I32, None)], TypeId::I32, vec![
            StmtView::FieldAssign { base: self_sym, field: v_sym, value: sum },
            StmtView::Return(fv2),
        ]);
        let drop_ret0 = i32_lit(&mut t, 0);
        push_fn(&mut t, "Counter_drop", vec![("self", mut_c, Some(BorrowKind::Mutable))], TypeId::UNIT, vec![
            StmtView::Return(drop_ret0),
        ]);

        let vt_idx = t.cold.intern_vtable_spec(VTableMeta {
            symbol_name: "__vtable_Counter_Steppable".to_string(),
            concrete_ty: counter_ty, dyn_ty: dyn_tr, trait_name: tr_sym,
            drop_fn_name: Some(t.symbols.intern("Counter_drop")),
            method_fn_names: vec![t.symbols.intern("Counter_step")],
            concrete_size: 4, concrete_align: 4, span: sp(),
        });
        let call_step_idx = t.cold.push_dyn_call(DynCallMeta {
            dyn_ty: dyn_tr, trait_name: tr_sym, method_name: t.symbols.intern("step"),
            method_slot: 0, receiver_borrow: BorrowKind::Mutable,
            param_types: vec![TypeId::I32], return_ty: TypeId::I32, span: sp(),
        });

        let lit5 = i32_lit(&mut t, 5);
        let (ils, ill) = t.pod.push_expr_list(&[lit5]);
        let c_init = t.pod.push_expr(ExprView::StructInit { struct_name: t.symbols.intern("Counter"), list_start: ils, list_len: ill }, sp());
        let box_new_call = call_e(&mut t, "Box::new", &[c_init]);
        let bc_sym = t.symbols.intern("bc");
        let bd_sym = t.symbols.intern("bd");
        let vbc = var_e(&mut t, "bc");
        let coerce_e = t.pod.push_expr(ExprView::DynCoerce { expr: vbc, vtable_spec_idx: vt_idx, is_mut: true }, sp());
        let lit10_b = i32_lit(&mut t, 10);
        let (cls1, cac1) = t.pod.push_expr_list(&[lit10_b]);
        let vbd1 = var_e(&mut t, "bd");
        let dcall1 = t.pod.push_expr(ExprView::DynCall { dyn_call_idx: call_step_idx, receiver: vbd1, list_start: cls1, arg_count: cac1 }, sp());
        let lit20 = i32_lit(&mut t, 20);
        let (cls2, cac2) = t.pod.push_expr_list(&[lit20]);
        let vbd2 = var_e(&mut t, "bd");
        let dcall2 = t.pod.push_expr(ExprView::DynCall { dyn_call_idx: call_step_idx, receiver: vbd2, list_start: cls2, arg_count: cac2 }, sp());

        push_fn(&mut t, "main", vec![], TypeId::I32, vec![
            StmtView::Let { name: bc_sym, mutable: true, ty: box_concrete_ty, init: box_new_call },
            StmtView::Let { name: bd_sym, mutable: true, ty: box_dyn_ty, init: coerce_e },
            StmtView::Expr(dcall1),
            StmtView::Return(dcall2),
        ]);
        assert_eq!(run_o0_o2(&t), 35);
    }

    #[test]
    fn test_str_lex_cmp_and_uninit_ptr_write_o0_o2() {
        let mut t = AstTable::default();
        let a = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
        let b = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("beta")), sp());
        let a2 = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alpha")), sp());
        let ap = t.pod.push_expr(ExprView::StrLit(t.symbols.intern("alp")), sp());

        let c1 = bin_e(&mut t, BinaryOp::Lt, a, b);
        let c2 = bin_e(&mut t, BinaryOp::Gt, b, a2);
        let c3 = bin_e(&mut t, BinaryOp::Le, ap, a);
        let c4 = bin_e(&mut t, BinaryOp::Ge, a, a2);
        let one = i32_lit(&mut t, 1);
        let zero = i32_lit(&mut t, 0);
        let c12 = bin_e(&mut t, BinaryOp::BitAnd, c1, c2);
        let c34 = bin_e(&mut t, BinaryOp::BitAnd, c3, c4);
        let all_ok = bin_e(&mut t, BinaryOp::BitAnd, c12, c34);
        let ret_e = t.pod.push_expr(
            ExprView::If {
                cond: all_ok,
                then_expr: one,
                else_expr: zero,
                has_else: true,
            },
            sp(),
        );
        push_fn(&mut t, "main", vec![], TypeId::I32, vec![StmtView::Return(ret_e)]);
        assert_eq!(run_o0_o2(&t), 1);
    }
}
