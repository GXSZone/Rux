//! C-ABI argument/return marshaling and `CallExtern` / `CallIndirect` emission.

use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::ext_meta::{ExternAbi, ExternFnDecl};
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::{BorrowKind, ExprId, SymbolId, TargetTriple, TypeId};
use crate::mir::agg_help::resolve_mir_type;
use crate::mir::b2_meta::find_extern_fn_decl;
use crate::mir::fn_ctx::{ElemBorrowOrigin, FnLowerer, PtrOrigin};
use crate::mir::ir::{CallArgEntry, FloatCvtKind, MirFloatOp, MirInst, MirPtrOp};
use crate::mir::lower::sret::CallArgSpec;
use crate::mir::sret_scan::compute_scalar_ret_flags;
use crate::mir::sret_scan::ret_ty_uses_agg_sret;

use super::{
    classify_fn_ptr_call_in, classify_fn_signature, ensure_extern_import_in, find_fn_export_meta,
    CAbiLowerCtx,
};

enum CCallKind {
    Extern { ext_idx: u16 },
    Indirect { fn_ptr_slot: u16, c_sig_idx: u32 },
}

impl<'a> FnLowerer<'a> {
    #[inline]
    fn c_abi_target(&self) -> TargetTriple {
        self.c_abi_target
    }

    fn alloc_aligned_agg(&mut self, slots: u16, align_bytes: u32) -> u16 {
        if align_bytes >= 8 && (self.next_agg & 1) != 0 {
            let _ = self.alloc_agg(1);
        }
        let base = self.alloc_agg(slots.max(1));
        self.zero_agg_slots(base, slots.max(1));
        base
    }

    fn zero_agg_slots(&mut self, base_slot: u16, slot_count: u16) {
        let z = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
        for offset in 0..slot_count {
            self.insts.push(MirInst::StackStore {
                base_slot: base_slot.saturating_add(offset),
                index_reg: 0,
                has_index: false,
                src: z,
            });
        }
    }

    fn record_c_call_metas(&mut self, arg_start: usize, classes: &[CAbiArgClass]) {
        if classes.is_empty() {
            return;
        }
        if self.c_call_metas.len() < arg_start {
            self.c_call_metas.resize(arg_start, CAbiArgClass::Ignore);
        }
        self.c_call_metas.extend_from_slice(classes);
    }

    fn marshal_raw_or_fn_ptr_arg(&mut self, arg_eid: ExprId, ptr_ty: TypeId) -> CallArgEntry {
        let is_fn_ptr = ptr_ty.strip_ref().is_fn_ptr();
        let existing = match self.table.pod.expr_node(arg_eid).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => self.agg_vars.get(&sym).and_then(|&(s, st)| {
                let matches = if is_fn_ptr {
                    st.is_fn_ptr()
                } else {
                    st.is_raw_ptr()
                };
                matches.then_some(s)
            }),
            _ => None,
        };
        let ptr_slot = existing.unwrap_or_else(|| {
            let p = self.alloc_agg(2);
            if is_fn_ptr {
                let _ = self.lower_owned_agg_into_slots(arg_eid, p, ptr_ty.strip_ref());
            } else {
                let _ = self.lower_raw_ptr_into_slot(arg_eid, p);
            }
            p
        });
        CallArgEntry::new(
            ptr_slot,
            CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
            CallArgEntry::KIND_PTR,
        )
    }

    fn marshal_single_c_arg(
        &mut self,
        arg_eid: ExprId,
        arg_ty: TypeId,
        class: CAbiArgClass,
        promote_f32_to_f64: bool,
    ) -> (CallArgEntry, CAbiArgClass) {
        let bare = resolve_mir_type(self.table, arg_ty).strip_ref();
        if promote_f32_to_f64 && bare == TypeId::F32 {
            let raw_r = (self.eval_expr_cb)(self, arg_eid);
            let f64_r = self.alloc_reg();
            self.insts.push(MirInst::FloatOp(MirFloatOp::Cvt {
                dst: f64_r,
                src: raw_r,
                kind: FloatCvtKind::F32ToF64,
            }));
            return (
                CallArgEntry::new(
                    f64_r,
                    CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
                    CallArgEntry::KIND_F64,
                ),
                CAbiArgClass::DirectFp { is_f64: true },
            );
        }

        match class {
            CAbiArgClass::Ignore => {
                let _ = (self.eval_expr_cb)(self, arg_eid);
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                (
                    CallArgEntry::new(zr, 0, CallArgEntry::KIND_GP32),
                    CAbiArgClass::Ignore,
                )
            }
            CAbiArgClass::DirectGp { bytes } => {
                if (bare.is_raw_ptr() && !bare.is_dyn_fat_ptr()) || bare.is_fn_ptr() {
                    return (self.marshal_raw_or_fn_ptr_arg(arg_eid, arg_ty), class);
                }
                if arg_ty.is_explicit_ref() && !arg_ty.is_dyn_fat_ptr() {
                    return (self.marshal_ref_arg_as_ptr(arg_eid, arg_ty), class);
                }
                if self.is_agg_ty(arg_ty) {
                    let tmp = self.alloc_aligned_agg(2, 8);
                    let owns = self.expr_owns_temp_agg(arg_eid);
                    let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, arg_ty, owns);
                    let reg = self.alloc_reg();
                    if bytes > 4 {
                        self.insts.push(MirInst::StackLoad64 {
                            dst: reg,
                            base_slot: tmp,
                            index_reg: 0,
                            has_index: false,
                        });
                        return (
                            CallArgEntry::new(reg, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
                            class,
                        );
                    }
                    self.insts.push(MirInst::StackLoad {
                        dst: reg,
                        base_slot: tmp,
                        index_reg: 0,
                        has_index: false,
                    });
                    return (CallArgEntry::new(reg, 0, CallArgEntry::KIND_GP32), class);
                }
                let reg = (self.eval_expr_cb)(self, arg_eid);
                let eff_class = if promote_f32_to_f64 && bytes < 4 {
                    CAbiArgClass::DirectGp { bytes: 4 }
                } else {
                    class
                };
                if bytes > 4 || bare.is_64bit_int() {
                    (
                        CallArgEntry::new(reg, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
                        eff_class,
                    )
                } else {
                    (CallArgEntry::new(reg, 0, CallArgEntry::KIND_GP32), eff_class)
                }
            }
            CAbiArgClass::DirectFp { is_f64 } => {
                let reg = if self.is_agg_ty(arg_ty) {
                    let tmp = self.alloc_aligned_agg(2, 8);
                    let owns = self.expr_owns_temp_agg(arg_eid);
                    let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, arg_ty, owns);
                    let r = self.alloc_reg();
                    self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
                        dst: r,
                        base_slot: tmp,
                        index_reg: 0,
                        has_index: false,
                        is_f64,
                    }));
                    r
                } else {
                    (self.eval_expr_cb)(self, arg_eid)
                };
                let (flags, kind) = if is_f64 {
                    (
                        CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
                        CallArgEntry::KIND_F64,
                    )
                } else {
                    (CallArgEntry::IS_FP, CallArgEntry::KIND_F32)
                };
                (CallArgEntry::new(reg, flags, kind), class)
            }
            CAbiArgClass::PairGp { .. }
            | CAbiArgClass::MixedGpFp { .. }
            | CAbiArgClass::Hfa { .. }
            | CAbiArgClass::IndirectByVal { .. }
            | CAbiArgClass::IndirectSret { .. } => {
                let (byte_sz, align) = match class {
                    CAbiArgClass::IndirectByVal { size, align }
                    | CAbiArgClass::IndirectSret { size, align } => (size, align.max(8)),
                    CAbiArgClass::Hfa { is_f64, count } => {
                        ((count as u32) * if is_f64 { 8 } else { 4 }, 8)
                    }
                    _ => (16, 8),
                };
                let slots = self
                    .agg_type_slots(arg_ty)
                    .max(byte_sz.div_ceil(4) as u16)
                    .max(2);
                let tmp = self.alloc_aligned_agg(slots, align);
                let owns = self.expr_owns_temp_agg(arg_eid);
                let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, arg_ty, owns);
                if owns {
                    self.push_stmt_temp_drop(tmp, arg_ty, Some(arg_eid));
                }
                (
                    CallArgEntry::new(
                        tmp,
                        CallArgEntry::IS_PTR,
                        CallArgEntry::KIND_C_BYVAL_COPY,
                    ),
                    class,
                )
            }
        }
    }

    fn marshal_ref_arg_as_ptr(&mut self, arg_eid: ExprId, ref_ty: TypeId) -> CallArgEntry {
        if let Some((ptr_slot, _)) = self.resolve_indirect_target(arg_eid) {
            return CallArgEntry::new(
                ptr_slot,
                CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                CallArgEntry::KIND_PTR,
            );
        }
        let inner = ref_ty.strip_one_ref();
        if self.is_agg_ty(inner) {
            let slots = self.agg_type_slots(inner).max(1);
            let tmp = self.alloc_agg(slots);
            let _ = self.lower_temp_agg_with_ownership(arg_eid, tmp, inner, false);
            return CallArgEntry::new(tmp, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR);
        }
        let val_reg = (self.eval_expr_cb)(self, arg_eid);
        let tmp = self.alloc_agg(self.scalar_slot_count(inner));
        self.emit_scalar_stack_store(tmp, 0, false, val_reg, inner);
        CallArgEntry::new(tmp, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR)
    }

    fn lower_c_call_common(
        &mut self,
        target: CCallKind,
        sig: &CAbiSignature,
        fixed_param_tys: &[TypeId],
        ret_ty: TypeId,
        exprs: &[ExprId],
        sret_dest: Option<u16>,
    ) -> u16 {
        let abi_target = self.c_abi_target();
        let mut entries = Vec::with_capacity(exprs.len() + 2);
        let mut classes = Vec::with_capacity(exprs.len() + 2);

        for (i, &arg_eid) in exprs.iter().enumerate() {
            if i < sig.fixed_param_count as usize {
                let param_ty = fixed_param_tys.get(i).copied().unwrap_or(TypeId::I32);
                let class = sig.params.get(i).copied().unwrap_or(CAbiArgClass::Ignore);
                let (entry, recorded) = self.marshal_single_c_arg(arg_eid, param_ty, class, false);
                entries.push(entry);
                classes.push(recorded);
            } else {
                let var_ty = self.infer_any_expr_ty(arg_eid, 0);
                let v_class = CAbiLowerCtx::classify_variadic_arg(
                    abi_target,
                    self.table,
                    self.all_modules,
                    sig.abi,
                    var_ty,
                );
                let (entry, recorded) =
                    self.marshal_single_c_arg(arg_eid, var_ty, v_class, sig.is_variadic);
                entries.push(entry);
                classes.push(recorded);
            }
        }

        let resolved_ret = resolve_mir_type(self.table, ret_ty);
        let bare_ret = resolved_ret.strip_ref();
        let ret_is_ptr_like =
            (bare_ret.is_raw_ptr() && !bare_ret.is_dyn_fat_ptr()) || bare_ret.is_fn_ptr();
        let ret_is_void = matches!(bare_ret, TypeId::UNIT | TypeId::NEVER | TypeId::UNKNOWN)
            || matches!(sig.ret, CAbiArgClass::Ignore);
        let ret_is_agg = !ret_is_void && !ret_is_ptr_like && (sig.has_sret() || self.is_agg_ty(resolved_ret));

        let sret_call = if ret_is_agg {
            let (sret_bytes, sret_align) = match sig.ret {
                CAbiArgClass::IndirectSret { size, align } => (size, align.max(8)),
                CAbiArgClass::Hfa { is_f64, count } => {
                    ((count as u32) * if is_f64 { 8 } else { 4 }, 8)
                }
                _ => (16, 8),
            };
            let ret_slots = self
                .agg_type_slots(resolved_ret)
                .max(sret_bytes.div_ceil(4) as u16)
                .max(2);
            let sret_tmp = self.alloc_aligned_agg(ret_slots, sret_align);
            entries.push(CallArgEntry::new(
                sret_tmp,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_C_SRET,
            ));
            classes.push(sig.ret);
            Some((sret_tmp, resolved_ret, ret_slots))
        } else {
            None
        };

        if let CCallKind::Indirect { c_sig_idx, .. } = target {
            entries.push(CallArgEntry::new(
                (c_sig_idx & 0xFFFF) as u16,
                ((c_sig_idx >> 16) & 0xFF) as u8,
                CallArgEntry::KIND_C_ABI_SIG,
            ));
            classes.push(CAbiArgClass::Ignore);
        }

        let ret_flags = if ret_is_agg {
            0
        } else {
            CAbiLowerCtx::ret_flags(self.table, resolved_ret, sig.ret)
        };

        let dst = self.alloc_reg();
        let arg_start = self.call_args_pool.len() as u32;
        self.call_args_pool.extend_from_slice(&entries);
        self.record_c_call_metas(arg_start as usize, &classes);

        match target {
            CCallKind::Extern { ext_idx } => {
                self.insts.push(MirInst::CallExtern {
                    dst,
                    ext_idx,
                    arg_start,
                    arg_count: entries.len() as u16,
                    ret_flags,
                });
            }
            CCallKind::Indirect { fn_ptr_slot, .. } => {
                self.insts.push(MirInst::CallIndirect {
                    dst,
                    fn_ptr_slot,
                    arg_start,
                    arg_count: entries.len() as u16,
                    ret_flags,
                });
            }
        }

        if let Some((sret_tmp, local_ty, ret_slots)) = sret_call {
            if let Some(db) = sret_dest {
                let _ = self.copy_agg_slots(sret_tmp, db, ret_slots);
            } else if let Some(res) = self.drop_resource_for_ty(sret_tmp, local_ty) {
                self.emit_drop_resource(res, 0);
            }
            return dst;
        }
        if ret_is_ptr_like {
            if let Some(db) = sret_dest {
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: db,
                    addr_reg: dst,
                }));
            }
        }
        dst
    }

    pub(in crate::mir::lower) fn try_lower_extern_or_c_call(
        &mut self,
        callee: SymbolId,
        callee_name: &str,
        exprs: &[ExprId],
        sret_dest: Option<u16>,
    ) -> Option<u16> {
        if let Some((decl_table, decl)) = find_extern_fn_decl(
            self.table,
            self.all_modules,
            &self.import_aliases,
            callee,
            callee_name,
        ) {
            return Some(self.lower_extern_decl_call(decl_table, decl, exprs, sret_dest));
        }
        if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(callee) {
            if let Some(fn_idx) = ctable
                .functions
                .iter()
                .position(|cand| std::ptr::eq(cand, f))
            {
                if let Some(meta) = find_fn_export_meta(ctable, fn_idx) {
                    if meta.abi.is_c_abi() {
                        let raw = ctable.symbols.resolve(f.name);
                        let sym_name = match cprefix {
                            Some(pfx) if !raw.contains("::") => format!("{pfx}::{raw}"),
                            _ => raw.to_string(),
                        };
                        let param_tys: Vec<TypeId> = f.params.iter().map(|&(_, ty)| ty).collect();
                        let ret_ty = crate::mir::sret_scan::fn_effective_return_ty(ctable, f);
                        let abi = meta.abi;
                        if let Some(&(_, c_sig_idx)) = self
                            .local_c_fns
                            .iter()
                            .find(|(name, _)| name == &sym_name)
                        {
                            let c_sig = self
                                .c_abi_sigs
                                .as_deref()
                                .and_then(|sigs| sigs.get(c_sig_idx as usize).cloned())
                                .unwrap_or_else(|| {
                                    classify_fn_signature(
                                        self.c_abi_target(),
                                        ctable,
                                        self.all_modules,
                                        abi,
                                        &param_tys,
                                        ret_ty,
                                        false,
                                    )
                                });
                            let callee_sym_idx = self.intern_callee(&sym_name) as u32;
                            let fn_ptr_slot = self.alloc_agg(2);
                            self.insts.push(MirInst::FnAddr {
                                dst_slot: fn_ptr_slot,
                                fn_idx: callee_sym_idx,
                            });
                            return Some(self.lower_c_call_common(
                                CCallKind::Indirect {
                                    fn_ptr_slot,
                                    c_sig_idx,
                                },
                                &c_sig,
                                &param_tys,
                                ret_ty,
                                exprs,
                                sret_dest,
                            ));
                        }
                    }
                }
            }
        }
        None
    }

    fn rust_extern_needs_internal_abi(&self, decl_table: &AstTable, decl: &ExternFnDecl) -> bool {
        if decl.abi != ExternAbi::Rust {
            return false;
        }
        let ret_ty = resolve_mir_type(decl_table, decl.return_ty);
        if self.is_agg_ty(ret_ty) || matches!(ret_ty.strip_ref(), TypeId::STR | TypeId::BYTES) {
            return true;
        }
        decl.params.iter().any(|&raw_pty| {
            let pty = resolve_mir_type(decl_table, raw_pty);
            self.is_agg_ty(pty)
                || pty.is_explicit_ref()
                || matches!(pty, TypeId::STR | TypeId::BYTES)
        })
    }

    fn lower_rust_extern_call(
        &mut self,
        decl_table: &AstTable,
        decl: &ExternFnDecl,
        exprs: &[ExprId],
        sret_dest: Option<u16>,
    ) -> u16 {
        let cnt = exprs.len().min(255);
        let mut entries = vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32); cnt];
        let mut call_writebacks: Vec<ElemBorrowOrigin> = Vec::new();
        let mut scalar_mut_writebacks: Vec<(SymbolId, u16, Option<PtrOrigin>, TypeId)> = Vec::new();

        for i in 0..cnt {
            let spec = decl.params.get(i).map(|&raw_pty| {
                let raw_pty = resolve_mir_type(decl_table, raw_pty);
                let pty = self
                    .map_callee_agg_type(decl_table, raw_pty)
                    .map(|(t, _)| t)
                    .unwrap_or(raw_pty);
                let param_is_mut_borrow =
                    !pty.is_dyn_fat_ptr() && pty.borrow_kind() == Some(BorrowKind::Mutable);
                let param_is_borrowed = !pty.is_dyn_fat_ptr()
                    && (pty.is_explicit_ref() || matches!(pty, TypeId::STR | TypeId::BYTES));
                let param_is_agg = self.is_agg_ty(pty);
                CallArgSpec {
                    raw_pty,
                    pty,
                    param_is_mut_borrow,
                    param_is_borrowed,
                    param_is_agg,
                }
            });
            entries[i] = self.marshal_call_arg_with_spec(
                exprs[i],
                spec,
                Some(decl_table),
                &mut call_writebacks,
                &mut scalar_mut_writebacks,
            );
        }

        let eff_ret = resolve_mir_type(decl_table, decl.return_ty);
        let sret_call = ret_ty_uses_agg_sret(decl_table, decl.params.len(), eff_ret).map(
            |(callee_ret_ty, ret_slots)| {
                let sret_idx = decl.params.len();
                let sret_tmp = self.alloc_agg(ret_slots);
                if entries.len() <= sret_idx {
                    entries.resize(sret_idx + 1, CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32));
                }
                entries[sret_idx] = CallArgEntry::new(
                    sret_tmp,
                    CallArgEntry::IS_PTR,
                    CallArgEntry::KIND_PTR,
                );
                let local_ty = self
                    .map_callee_agg_type(decl_table, callee_ret_ty)
                    .map(|(t, _)| t)
                    .unwrap_or(callee_ret_ty);
                (sret_tmp, local_ty, ret_slots)
            },
        );
        let ret_flags = compute_scalar_ret_flags(eff_ret);
        let callee_idx = self.intern_callee(&decl.link_name);
        let d = self.alloc_reg();
        self.emit_call_with_entries(d, callee_idx, &entries, ret_flags);
        self.finish_call_writebacks_and_ret(
            d,
            Some(eff_ret),
            sret_call,
            sret_dest,
            scalar_mut_writebacks,
            &call_writebacks,
        )
    }

    fn lower_extern_decl_call(
        &mut self,
        decl_table: &AstTable,
        decl: &ExternFnDecl,
        exprs: &[ExprId],
        sret_dest: Option<u16>,
    ) -> u16 {
        if self.rust_extern_needs_internal_abi(decl_table, decl) {
            return self.lower_rust_extern_call(decl_table, decl, exprs, sret_dest);
        }
        let param_tys = decl.params.clone();
        let ret_ty = decl.return_ty;
        let target = self.c_abi_target();
        let (ext_idx, sig) = match (self.c_abi_imports.as_deref_mut(), self.c_abi_sigs.as_deref_mut()) {
            (Some(imports), Some(sigs)) => {
                let (eidx, sidx) = ensure_extern_import_in(
                    target,
                    imports,
                    sigs,
                    decl_table,
                    self.all_modules,
                    decl,
                );
                (eidx, sigs[sidx as usize].clone())
            }
            _ => {
                let sig = classify_fn_signature(
                    target,
                    decl_table,
                    self.all_modules,
                    decl.abi,
                    &param_tys,
                    ret_ty,
                    decl.is_variadic,
                );
                (0, sig)
            }
        };
        self.lower_c_call_common(
            CCallKind::Extern { ext_idx },
            &sig,
            &param_tys,
            ret_ty,
            exprs,
            sret_dest,
        )
    }

    pub(in crate::mir::lower) fn try_lower_c_fn_ptr_call(
        &mut self,
        fn_ptr_ty: TypeId,
        fn_ptr_slot: u16,
        exprs: &[ExprId],
        sret_dest: Option<u16>,
    ) -> Option<u16> {
        let target = self.c_abi_target();
        let sigs = self.c_abi_sigs.as_deref_mut()?;
        let (_, param_tys, ret_ty, sig, c_sig_idx) =
            classify_fn_ptr_call_in(target, sigs, self.table, self.all_modules, fn_ptr_ty)?;
        Some(self.lower_c_call_common(
            CCallKind::Indirect {
                fn_ptr_slot,
                c_sig_idx,
            },
            &sig,
            &param_tys,
            ret_ty,
            exprs,
            sret_dest,
        ))
    }
}
