//! Wave A3 atomic MIR lowering methods (`core::sync::atomic`) for
//! [super::super::super::fn_ctx::FnLowerer].

use crate::core::{ExprId, TypeId};
use crate::mir::fn_ctx::a3_meta::{
    extract_ordering_mir, find_cas_result_enum_mir, parse_atomic_callee_mir,
};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{AtomicOrdering, AtomicRmwOp, MirAtomicOp, MirInst, MirPtrOp};

impl<'a> FnLowerer<'a> {
    fn lower_atomic_val_arg(&mut self, arg: ExprId, inner_ty: TypeId) -> u16 {
        if inner_ty.is_raw_ptr() {
            let tmp_ptr = self.alloc_agg(2);
            let _ = self.lower_raw_ptr_into_slot(arg, tmp_ptr);
            let dst = self.alloc_reg();
            self.insts
                .push(MirInst::PtrOp(MirPtrOp::PtrToInt { dst, ptr_slot: tmp_ptr }));
            return dst;
        }
        if inner_ty.is_64bit_int() {
            return self.coerce_reg_for_64(arg, inner_ty);
        }
        (self.eval_expr_cb)(self, arg)
    }

    fn resolve_explicit_or_arg_atomic_ty(
        &self,
        explicit_ty: Option<TypeId>,
        args: &[ExprId],
    ) -> TypeId {
        if let Some(ty) = explicit_ty {
            if ty == TypeId::atomic_ptr_of(TypeId::UNKNOWN) {
                if let Some(&arg0) = args.first() {
                    if let Some((pty, _)) = self.infer_expr_agg_info(arg0) {
                        if let Some((inner, _)) = pty.strip_one_raw_ptr() {
                            return TypeId::atomic_ptr_of(inner);
                        }
                    }
                }
            }
            return ty;
        }
        let Some(&arg0) = args.first() else {
            return TypeId::ATOMIC_I32;
        };
        if let Some((pty, _)) = self.infer_expr_agg_info(arg0) {
            if let Some((inner, _)) = pty.strip_one_raw_ptr() {
                return TypeId::atomic_ptr_of(inner);
            }
        }
        match self
            .infer_expr_scalar_ty(arg0, 0)
            .map(|t| t.strip_ref())
            .unwrap_or(TypeId::I32)
        {
            TypeId::BOOL => TypeId::ATOMIC_BOOL,
            TypeId::U32 => TypeId::ATOMIC_U32,
            TypeId::I64 => TypeId::ATOMIC_I64,
            TypeId::U64 => TypeId::ATOMIC_U64,
            TypeId::ISIZE => TypeId::ATOMIC_ISIZE,
            TypeId::USIZE => TypeId::ATOMIC_USIZE,
            _ => TypeId::ATOMIC_I32,
        }
    }

    pub(in crate::mir) fn try_lower_atomic_agg_call(
        &mut self,
        cname: &str,
        args: &[ExprId],
        dest_slot: u16,
    ) -> Option<u16> {
        let (explicit_ty, method) = parse_atomic_callee_mir(cname)?;
        if method == "new" || method.starts_with("new_") {
            let atomic_ty = self.resolve_explicit_or_arg_atomic_ty(explicit_ty, args);
            let (inner_ty, width_bytes) = atomic_ty.atomic_info()?;
            let Some(&val_expr) = args.first() else {
                return Some(0);
            };
            if inner_ty.is_raw_ptr() {
                let vr = self.lower_atomic_val_arg(val_expr, inner_ty);
                self.insts.push(MirInst::StackStore64 {
                    base_slot: dest_slot,
                    index_reg: 0,
                    has_index: false,
                    src: vr,
                });
            } else if width_bytes == 8 {
                let vr = self.coerce_reg_for_64(val_expr, inner_ty);
                self.insts.push(MirInst::StackStore64 {
                    base_slot: dest_slot,
                    index_reg: 0,
                    has_index: false,
                    src: vr,
                });
            } else if width_bytes == 1 {
                let vr = (self.eval_expr_cb)(self, val_expr);
                self.insts.push(MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                    base_slot: dest_slot,
                    byte_offset: 0,
                    src: vr,
                    width_bytes: 1,
                }));
            } else {
                let vr = (self.eval_expr_cb)(self, val_expr);
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_slot,
                    index_reg: 0,
                    has_index: false,
                    src: vr,
                });
            }
            return Some(0);
        }

        if let Some(res) = self.try_lower_atomic_raw_ptr_call(cname, args, dest_slot) {
            return Some(res);
        }

        if matches!(method, "compare_exchange" | "compare_exchange_weak") && args.len() >= 5 {
            let (ptr_slot, atomic_ty) = self.resolve_atomic_ptr_slot(args[0])?;
            let (inner_ty, width_bytes) = atomic_ty.atomic_info()?;
            let expected_reg = self.lower_atomic_val_arg(args[1], inner_ty);
            let new_reg = self.lower_atomic_val_arg(args[2], inner_ty);
            let success_ord = extract_ordering_mir(self.table, args[3]);
            let failure_ord = extract_ordering_mir(self.table, args[4]);
            let dst_old = self.alloc_reg();
            let dst_ok = self.alloc_reg();
            self.insts.push(MirInst::AtomicOp(MirAtomicOp::Cas {
                dst_old,
                dst_ok,
                ptr_slot,
                expected_reg,
                new_reg,
                width_bytes,
                ord_pair: MirAtomicOp::pack_cas_ord(success_ord, failure_ord),
            }));
            self.write_cas_result_slots(dest_slot, inner_ty, width_bytes, dst_old, dst_ok);
            return Some(dst_ok);
        }

        None
    }

    fn write_cas_result_slots(
        &mut self,
        dest_slot: u16,
        inner_ty: TypeId,
        width_bytes: u8,
        dst_old: u16,
        dst_ok: u16,
    ) {
        let eidx = find_cas_result_enum_mir(self.table, inner_ty) as usize;
        let (ok_disc, err_disc) = if let Some(edef) = self.table.enums.get(eidx) {
            let ok = edef
                .variants
                .iter()
                .find(|v| self.table.symbols.resolve(v.name) == "Ok")
                .map(|v| v.discriminant)
                .unwrap_or(1);
            let err = edef
                .variants
                .iter()
                .find(|v| self.table.symbols.resolve(v.name) == "Err")
                .map(|v| v.discriminant)
                .unwrap_or(0);
            (ok, err)
        } else {
            (1, 0)
        };
        let tag_reg = if ok_disc == 1 && err_disc == 0 {
            dst_ok
        } else {
            let t = self.alloc_reg();
            let l_err = self.alloc_label();
            let l_done = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: dst_ok,
                target_label: l_err,
            });
            self.insts
                .push(MirInst::LoadImm { dst: t, imm: ok_disc });
            self.insts.push(MirInst::Jump(l_done));
            self.insts.push(MirInst::Label(l_err));
            self.insts
                .push(MirInst::LoadImm { dst: t, imm: err_disc });
            self.insts.push(MirInst::Label(l_done));
            t
        };
        self.insts.push(MirInst::StackStore {
            base_slot: dest_slot,
            index_reg: 0,
            has_index: false,
            src: tag_reg,
        });
        if inner_ty.is_raw_ptr() {
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                dst_ptr_slot: dest_slot + 1,
                addr_reg: dst_old,
            }));
        } else if width_bytes == 8 {
            self.insts.push(MirInst::StackStore64 {
                base_slot: dest_slot + 1,
                index_reg: 0,
                has_index: false,
                src: dst_old,
            });
        } else {
            self.insts.push(MirInst::StackStore {
                base_slot: dest_slot + 1,
                index_reg: 0,
                has_index: false,
                src: dst_old,
            });
        }
    }

    pub(in crate::mir) fn try_lower_atomic_scalar_call(
        &mut self,
        cname: &str,
        args: &[ExprId],
    ) -> Option<u16> {
        let (explicit_ty, method) = parse_atomic_callee_mir(cname)?;
        if matches!(method, "fence" | "compiler_fence") {
            let ordering = args
                .first()
                .map(|&a| extract_ordering_mir(self.table, a))
                .unwrap_or(AtomicOrdering::SeqCst);
            self.insts.push(MirInst::AtomicOp(MirAtomicOp::Fence {
                ordering,
                compiler_only: method == "compiler_fence",
            }));
            return Some(0);
        }
        if method == "new" || method.starts_with("new_") {
            let atomic_ty = self.resolve_explicit_or_arg_atomic_ty(explicit_ty, args);
            let slots = atomic_ty
                .atomic_info()
                .map(|(_, w)| if w == 8 { 2 } else { 1 })
                .unwrap_or(1);
            let tmp = self.alloc_agg(slots);
            let _ = self.try_lower_atomic_agg_call(cname, args, tmp);
            return Some(0);
        }
        let recv = *args.first()?;
        let (ptr_slot, atomic_ty) = self.resolve_atomic_ptr_slot(recv)?;
        let (inner_ty, width_bytes) = atomic_ty.atomic_info()?;
        match method {
            "load" => {
                let ordering = args
                    .get(1)
                    .map(|&a| extract_ordering_mir(self.table, a))
                    .unwrap_or(AtomicOrdering::SeqCst);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::AtomicOp(MirAtomicOp::Load {
                    dst,
                    ptr_slot,
                    width_bytes,
                    ordering,
                }));
                Some(dst)
            }
            "store" => {
                let val_reg = args
                    .get(1)
                    .map(|&a| self.lower_atomic_val_arg(a, inner_ty))
                    .unwrap_or(0);
                let ordering = args
                    .get(2)
                    .map(|&a| extract_ordering_mir(self.table, a))
                    .unwrap_or(AtomicOrdering::SeqCst);
                self.insts.push(MirInst::AtomicOp(MirAtomicOp::Store {
                    ptr_slot,
                    val_reg,
                    width_bytes,
                    ordering,
                }));
                Some(0)
            }
            "swap" => {
                let val_reg = args
                    .get(1)
                    .map(|&a| self.lower_atomic_val_arg(a, inner_ty))
                    .unwrap_or(0);
                let ordering = args
                    .get(2)
                    .map(|&a| extract_ordering_mir(self.table, a))
                    .unwrap_or(AtomicOrdering::SeqCst);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::AtomicOp(MirAtomicOp::Swap {
                    dst,
                    ptr_slot,
                    val_reg,
                    width_bytes,
                    ordering,
                }));
                Some(dst)
            }
            "fetch_add" | "fetch_sub" | "fetch_and" | "fetch_or" | "fetch_xor" => {
                let rmw_op = match method {
                    "fetch_add" => AtomicRmwOp::Add,
                    "fetch_sub" => AtomicRmwOp::Sub,
                    "fetch_and" => AtomicRmwOp::And,
                    "fetch_or" => AtomicRmwOp::Or,
                    _ => AtomicRmwOp::Xor,
                };
                let val_reg = args
                    .get(1)
                    .map(|&a| self.lower_atomic_val_arg(a, inner_ty))
                    .unwrap_or(0);
                let ordering = args
                    .get(2)
                    .map(|&a| extract_ordering_mir(self.table, a))
                    .unwrap_or(AtomicOrdering::SeqCst);
                let dst_old = self.alloc_reg();
                self.insts.push(MirInst::AtomicOp(MirAtomicOp::Rmw {
                    op: rmw_op,
                    dst_old,
                    ptr_slot,
                    val_reg,
                    width_bytes,
                    ordering,
                }));
                Some(dst_old)
            }
            "compare_exchange" | "compare_exchange_weak" => {
                let expected_reg = args
                    .get(1)
                    .map(|&a| self.lower_atomic_val_arg(a, inner_ty))
                    .unwrap_or(0);
                let new_reg = args
                    .get(2)
                    .map(|&a| self.lower_atomic_val_arg(a, inner_ty))
                    .unwrap_or(0);
                let success_ord = args
                    .get(3)
                    .map(|&a| extract_ordering_mir(self.table, a))
                    .unwrap_or(AtomicOrdering::SeqCst);
                let failure_ord = args
                    .get(4)
                    .map(|&a| extract_ordering_mir(self.table, a))
                    .unwrap_or(AtomicOrdering::SeqCst);
                let dst_old = self.alloc_reg();
                let dst_ok = self.alloc_reg();
                self.insts.push(MirInst::AtomicOp(MirAtomicOp::Cas {
                    dst_old,
                    dst_ok,
                    ptr_slot,
                    expected_reg,
                    new_reg,
                    width_bytes,
                    ord_pair: MirAtomicOp::pack_cas_ord(success_ord, failure_ord),
                }));
                let tmp = self.alloc_agg(if width_bytes == 8 { 3 } else { 2 });
                self.write_cas_result_slots(tmp, inner_ty, width_bytes, dst_old, dst_ok);
                Some(dst_ok)
            }
            _ => None,
        }
    }
}
