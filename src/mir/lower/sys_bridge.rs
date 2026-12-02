//! M2-B lowering bridge for `ExprView::Cast`, unsigned binary op promotion,
//! and `SysIntrinsic` (`FsReadAll`, `CliArgCount`, `CliArgAt`, `AssertFail`).

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId, TypeKind};
use super::super::agg_help::{
    fn_effective_return_ty, is_str_like_ty, resolve_struct_field_layout,
};
use super::super::fn_ctx::FnLowerer;
use super::super::ir::{MirInst, MirVecOp, SysIntrinsic};
use super::super::vec_str::MirEmitView;

impl<'a> FnLowerer<'a> {
    /// Lowers `ExprView::Cast` by masking `U8`/`U16` and passing through wider/signed integers.
    pub(super) fn lower_cast_expr(&mut self, expr: ExprId, ty: TypeId) -> u16 {
        let src = (self.eval_expr_cb)(self, expr);
        let mask_imm = if ty == TypeId::U8 {
            Some(0xFF)
        } else if ty == TypeId::U16 {
            Some(0xFFFF)
        } else {
            None
        };
        let Some(imm) = mask_imm else {
            return src;
        };
        let mask_reg = self.alloc_reg();
        let dst = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: mask_reg, imm });
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst,
            lhs: src,
            rhs: mask_reg,
        });
        dst
    }

    /// Emits `PrintInt` for `value`, handling unsigned 32-bit values `>= 2^31` via `UDiv`/`URem` by 10.
    pub(super) fn emit_print_int_for_expr(&mut self, value: ExprId, vr: u16, newline: bool) {
        let is_wide_unsigned = self
            .infer_expr_scalar_ty(value, 0)
            .map(|t| t.strip_ref())
            .is_some_and(|t| matches!(t, TypeId::U32 | TypeId::U64 | TypeId::USIZE));
        if !is_wide_unsigned {
            self.insts.push(MirInst::PrintInt { src: vr, newline });
            return;
        }
        let zero = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zero, imm: 0 });
        let is_neg = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: is_neg,
            lhs: vr,
            rhs: zero,
        });
        let l_signed = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_neg,
            target_label: l_signed,
        });
        let ten = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: ten, imm: 10 });
        let hi = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::UDiv,
            dst: hi,
            lhs: vr,
            rhs: ten,
        });
        let lo = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::URem,
            dst: lo,
            lhs: vr,
            rhs: ten,
        });
        self.insts.push(MirInst::PrintInt {
            src: hi,
            newline: false,
        });
        self.insts.push(MirInst::PrintInt { src: lo, newline });
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_signed));
        self.insts.push(MirInst::PrintInt { src: vr, newline });
        self.insts.push(MirInst::Label(l_done));
    }

    /// Emits `__rux_push_int` for `format!`, handling unsigned 32-bit values `>= 2^31` via `UDiv`/`URem` by 10.
    pub(super) fn emit_push_int_for_expr(
        &mut self,
        dest_slot: u16,
        val_expr: ExprId,
        val_reg: u16,
        buf_slot: u16,
    ) {
        let is_wide_unsigned = self
            .infer_expr_scalar_ty(val_expr, 0)
            .map(|t| t.strip_ref())
            .is_some_and(|t| matches!(t, TypeId::U32 | TypeId::U64 | TypeId::USIZE));
        if !is_wide_unsigned {
            MirEmitView {
                insts: &mut self.insts,
                next_reg: &mut self.next_reg,
                next_lbl: &mut self.next_lbl,
            }
            .emit_push_int(dest_slot, val_reg, buf_slot);
            return;
        }
        let zero = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zero, imm: 0 });
        let is_neg = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: is_neg,
            lhs: val_reg,
            rhs: zero,
        });
        let l_signed = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_neg,
            target_label: l_signed,
        });
        let ten = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: ten, imm: 10 });
        let hi = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::UDiv,
            dst: hi,
            lhs: val_reg,
            rhs: ten,
        });
        let lo = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::URem,
            dst: lo,
            lhs: val_reg,
            rhs: ten,
        });
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_push_int(dest_slot, hi, buf_slot);
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_push_int(dest_slot, lo, buf_slot);
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_signed));
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_push_int(dest_slot, val_reg, buf_slot);
        self.insts.push(MirInst::Label(l_done));
    }

    /// Promotes signed `Div/Rem/Lt/Le/Gt/Ge/Shr` to unsigned variants when either operand is unsigned.
    pub(super) fn resolve_binop_unsigned(
        &self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> BinaryOp {
        let needs_check = matches!(
            op,
            BinaryOp::Div
                | BinaryOp::Rem
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Shr
        );
        if !needs_check {
            return op;
        }
        let lhs_unsigned = self
            .infer_expr_scalar_ty(lhs, 0)
            .is_some_and(|t| t.strip_ref().is_unsigned());
        let rhs_unsigned = self
            .infer_expr_scalar_ty(rhs, 0)
            .is_some_and(|t| t.strip_ref().is_unsigned());
        if !lhs_unsigned && !rhs_unsigned {
            return op;
        }
        match op {
            BinaryOp::Div => BinaryOp::UDiv,
            BinaryOp::Rem => BinaryOp::URem,
            BinaryOp::Lt => BinaryOp::ULt,
            BinaryOp::Le => BinaryOp::ULe,
            BinaryOp::Gt => BinaryOp::UGt,
            BinaryOp::Ge => BinaryOp::UGe,
            BinaryOp::Shr => BinaryOp::UShr,
            other => other,
        }
    }

    pub(super) fn infer_expr_scalar_ty(&self, eid: ExprId, depth: usize) -> Option<TypeId> {
        if eid == ExprId::NONE || depth >= 16 {
            return None;
        }
        let (view, _) = self.table.pod.expr_node(eid)?;
        match view {
            ExprView::Cast { ty, .. } => Some(ty),
            ExprView::Var(sym) => self
                .var_tys
                .get(&sym)
                .copied()
                .or_else(|| self.agg_vars.get(&sym).map(|&(_, t)| t))
                .or_else(|| self.enum_payload_tys.get(&sym).copied()),
            ExprView::Deref(inner) => self
                .infer_expr_scalar_ty(inner, depth + 1)
                .map(|t| t.strip_ref()),
            ExprView::FieldAccess { base, field } => {
                let bty = self.infer_expr_scalar_ty(base, depth + 1)?.strip_ref();
                Some(resolve_struct_field_layout(self.table, self.all_modules, bty, field).1)
            }
            ExprView::BorrowField { base, field, .. } => {
                let bty = self
                    .var_tys
                    .get(&base)
                    .copied()
                    .or_else(|| self.agg_vars.get(&base).map(|&(_, t)| t))?
                    .strip_ref();
                Some(resolve_struct_field_layout(self.table, self.all_modules, bty, field).1)
            }
            ExprView::ArrayIndex { base, .. } => {
                let bty = self
                    .var_tys
                    .get(&base)
                    .copied()
                    .or_else(|| self.agg_vars.get(&base).map(|&(_, t)| t))?
                    .strip_ref();
                match bty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                    TypeKind::ArrayI32(_) => Some(TypeId::I32),
                    _ => None,
                }
            }
            ExprView::SliceIndex { base, .. } => {
                let bty = self.infer_expr_scalar_ty(base, depth + 1)?.strip_ref();
                match bty.classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => Some(e),
                    TypeKind::ArrayI32(_) => Some(TypeId::I32),
                    _ => None,
                }
            }
            ExprView::Call { callee, .. } => self
                .resolve_ast_callee(callee)
                .map(|(ctable, _, f)| fn_effective_return_ty(ctable, f)),
            ExprView::Binary { op, lhs, .. } => {
                if matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::ULt
                        | BinaryOp::ULe
                        | BinaryOp::UGt
                        | BinaryOp::UGe
                ) {
                    Some(TypeId::BOOL)
                } else {
                    self.infer_expr_scalar_ty(lhs, depth + 1)
                }
            }
            ExprView::Block { tail, .. } => self.infer_expr_scalar_ty(tail, depth + 1),
            ExprView::If { then_expr, .. } => self.infer_expr_scalar_ty(then_expr, depth + 1),
            _ => None,
        }
    }

    fn prepare_path_slot(&mut self, arg_expr: ExprId) -> (u16, Option<u16>) {
        match self.table.pod.expr_node(arg_expr).map(|(v, _)| v) {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let tmp = self.alloc_agg(4);
                self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                    base_slot: tmp,
                    str_idx: sidx,
                }));
                (tmp, None)
            }
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. })
                if self
                    .agg_vars
                    .get(&sym)
                    .is_some_and(|&(_, ty)| is_str_like_ty(ty)) =>
            {
                (self.agg_vars[&sym].0, None)
            }
            _ => {
                if let Some((ty, _)) = self.infer_expr_agg_info(arg_expr) {
                    if is_str_like_ty(ty.strip_ref()) {
                        let tmp = self.alloc_agg(4);
                        self.insts
                            .push(MirInst::VecOp(MirVecOp::Init { base_slot: tmp }));
                        let _ = (self.eval_agg_cb)(self, arg_expr, tmp, ty.strip_ref());
                        return (tmp, Some(tmp));
                    }
                }
                let h = (self.eval_expr_cb)(self, arg_expr);
                let tmp_slot = self.alloc_agg(4);
                self.insts
                    .push(MirInst::VecOp(MirVecOp::Init { base_slot: tmp_slot }));
                let lreg = self.alloc_reg();
                self.insts.push(MirInst::SliceLen { dst: lreg, src: h });
                MirEmitView {
                    insts: &mut self.insts,
                    next_reg: &mut self.next_reg,
                    next_lbl: &mut self.next_lbl,
                }
                .emit_string_append(tmp_slot, true, h, lreg);
                (tmp_slot, Some(tmp_slot))
            }
        }
    }

    fn extract_const_line(&self, eid: ExprId) -> Option<u32> {
        match self.table.pod.expr_node(eid).map(|(v, _)| v) {
            Some(ExprView::IntLit(v)) => Some(v.max(0) as u32),
            Some(ExprView::Cast { expr, .. }) => self.extract_const_line(expr),
            _ => None,
        }
    }

    /// Lowers M2-B `SysIntrinsic` builtins (`__rux_fs_read*`, `__rux_cli_arg*`, `__rux_assert_fail`).
    pub(super) fn try_lower_sys_bridge(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        match callee_name {
            "__rux_fs_read_to_string" | "__rux_fs_read" if !args.is_empty() => {
                let is_string = callee_name == "__rux_fs_read_to_string";
                let (path_slot, temp_to_free) = self.prepare_path_slot(args[0]);
                let res_slot = dest_base.unwrap_or_else(|| self.alloc_agg(5));
                self.insts.push(MirInst::VecOp(MirVecOp::Init {
                    base_slot: res_slot + 1,
                }));
                let rc_reg = self.alloc_reg();
                self.insts.push(MirInst::SysCall {
                    dst: rc_reg,
                    op: SysIntrinsic::FsReadAll {
                        path_slot,
                        dst_vec_slot: res_slot + 1,
                        is_string,
                    },
                });
                if let Some(base_slot) = temp_to_free {
                    self.insts.push(MirInst::VecOp(MirVecOp::Free {
                        base_slot,
                        elem_bytes: 1,
                    }));
                }

                let zero = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zero, imm: 0 });
                let is_err = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op: BinaryOp::Lt,
                    dst: is_err,
                    lhs: rc_reg,
                    rhs: zero,
                });
                let l_ok = self.alloc_label();
                let l_done = self.alloc_label();
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: is_err,
                    target_label: l_ok,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: res_slot,
                    index_reg: 0,
                    has_index: false,
                    src: zero,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: res_slot + 1,
                    index_reg: 0,
                    has_index: false,
                    src: rc_reg,
                });
                self.insts.push(MirInst::Jump(l_done));
                self.insts.push(MirInst::Label(l_ok));
                let one = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
                self.insts.push(MirInst::StackStore {
                    base_slot: res_slot,
                    index_reg: 0,
                    has_index: false,
                    src: one,
                });
                self.insts.push(MirInst::Label(l_done));

                if dest_base.is_none() {
                    let tag_reg = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: tag_reg,
                        base_slot: res_slot,
                        index_reg: 0,
                        has_index: false,
                    });
                    let l_skip = self.alloc_label();
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: tag_reg,
                        target_label: l_skip,
                    });
                    self.insts.push(MirInst::VecOp(MirVecOp::Free {
                        base_slot: res_slot + 1,
                        elem_bytes: 1,
                    }));
                    self.insts.push(MirInst::Label(l_skip));
                    return Some(tag_reg);
                }
                Some(0)
            }
            "__rux_cli_argc" => {
                let dst = self.alloc_reg();
                self.insts.push(MirInst::SysCall {
                    dst,
                    op: SysIntrinsic::CliArgCount { dst },
                });
                Some(dst)
            }
            "__rux_cli_arg" if !args.is_empty() => {
                let idx_reg = (self.eval_expr_cb)(self, args[0]);
                let dst_str_slot = dest_base.unwrap_or_else(|| self.alloc_agg(4));
                self.insts.push(MirInst::VecOp(MirVecOp::Init {
                    base_slot: dst_str_slot,
                }));
                let dst = self.alloc_reg();
                self.insts.push(MirInst::SysCall {
                    dst,
                    op: SysIntrinsic::CliArgAt {
                        idx_reg,
                        dst_str_slot,
                    },
                });
                if dest_base.is_none() {
                    self.insts.push(MirInst::VecOp(MirVecOp::Free {
                        base_slot: dst_str_slot,
                        elem_bytes: 1,
                    }));
                }
                Some(dst)
            }
            "__rux_assert_fail" => {
                let line = args
                    .first()
                    .and_then(|&eid| self.extract_const_line(eid))
                    .unwrap_or(0);
                if let Some(&inline_target) = self.inline_ret_stack.last() {
                    self.emit_drops_from_excluding(0, None);
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::SysCall {
                        dst,
                        op: SysIntrinsic::AssertFail { line },
                    });
                    self.insts.push(MirInst::LoadImm {
                        dst: inline_target.ret_reg,
                        imm: 101,
                    });
                    self.insts.push(MirInst::Jump(inline_target.exit_label));
                    Some(inline_target.ret_reg)
                } else {
                    self.emit_drops_from(0);
                    let dst = self.alloc_reg();
                    self.insts.push(MirInst::SysCall {
                        dst,
                        op: SysIntrinsic::AssertFail { line },
                    });
                    let exit_reg = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm {
                        dst: exit_reg,
                        imm: 101,
                    });
                    self.insts.push(MirInst::Ret { src: exit_reg });
                    Some(exit_reg)
                }
            }
            _ => None,
        }
    }
}
