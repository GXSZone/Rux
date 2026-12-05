//! 64-bit integer, inline assembly, and indirect/dyn-dispatch expression lowering helpers
//! for [`crate::mir::fn_ctx::FnLowerer`].

pub(in crate::mir::lower) mod d5_lower;
mod indirect;

use crate::core::cold_meta::{AsmDir, Const64Kind};
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, SymbolId, TypeId};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{MirAsmOperand, MirAsmSpec, MirInst, MirPtrOp};

impl<'a> FnLowerer<'a> {
    pub(super) fn lower_int64_lit(&mut self, pool_idx: u32) -> u16 {
        let bits = self.table.cold.const64_bits(Const64Kind::Int, pool_idx).unwrap_or(0);
        let dst = self.alloc_reg();
        self.insts.push(MirInst::LoadImm64 {
            dst,
            lo: bits as u32,
            hi: (bits >> 32) as u32,
        });
        dst
    }

    pub(super) fn try_lower_int64_binary(
        &mut self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Option<u16> {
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

    pub(super) fn lower_inline_asm(&mut self, asm_idx: u32) -> u16 {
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

#[cfg(test)]
mod d5_tests;
