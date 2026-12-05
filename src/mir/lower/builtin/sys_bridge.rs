//! M2-B lowering bridge for `ExprView::Cast`, unsigned binary op promotion,
//! and `SysIntrinsic` (`FsReadAll`, `CliArgCount`, `CliArgAt`, `AssertFail`).

use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, TypeId};
use crate::mir::agg_help::{is_str_like_ty, ty_byte_width_and_signed};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp, MirInst, MirPtrOp, MirVecOp, SysIntrinsic,
};
use crate::mir::rt::RtEmitOp;

impl<'a> FnLowerer<'a> {
    pub(super) fn emit_push_byte_imm(&mut self, dest_slot: u16, b: u8) {
        let br = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: br,
            imm: b as i32,
        });
        self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
            base_slot: dest_slot,
            byte_reg: br,
        }));
    }

    pub(super) fn emit_push_lit_str_bytes(&mut self, dest_slot: u16, s: &str) {
        for &b in s.as_bytes() {
            self.emit_push_byte_imm(dest_slot, b);
        }
    }

    #[inline]
    fn float_const_bits(val: f64, is_f64: bool) -> u64 {
        if is_f64 {
            val.to_bits()
        } else {
            (val as f32).to_bits() as u64
        }
    }

    #[inline]
    pub(in crate::mir::lower) fn emit_float_const(&mut self, bits: u64, is_f64: bool) -> u16 {
        let pool_idx = self.intern_float_bits(bits);
        let dst = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::LoadConst {
            dst,
            pool_idx,
            is_f64,
        }));
        dst
    }

    fn emit_float_var_init(&mut self, bits: u64, is_f64: bool) -> u16 {
        let slot = self.alloc_agg(if is_f64 { 2 } else { 1 });
        let r = self.emit_float_const(bits, is_f64);
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: slot,
            index_reg: 0,
            has_index: false,
            src: r,
            is_f64,
        }));
        slot
    }

    fn emit_float_scale_loop(
        &mut self,
        v_slot: u16,
        s_slot: u16,
        is_f64: bool,
        ge_cmp: bool,
        thresh: f64,
        v_mul: f64,
        s_mul: f64,
    ) {
        let l_head = self.alloc_label();
        let l_exit = self.alloc_label();
        let thresh_r = self.emit_float_const(Self::float_const_bits(thresh, is_f64), is_f64);
        let v_mul_r = self.emit_float_const(Self::float_const_bits(v_mul, is_f64), is_f64);
        let s_mul_r = self.emit_float_const(Self::float_const_bits(s_mul, is_f64), is_f64);
        let cmp_op = if ge_cmp { FloatCmpOp::Ge } else { FloatCmpOp::Lt };
        self.insts.push(MirInst::Label(l_head));
        let cur_v = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst: cur_v,
            base_slot: v_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        let cond = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cmp {
            op: cmp_op,
            is_f64,
            dst: cond,
            lhs: cur_v,
            rhs: thresh_r,
        }));
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cond,
            target_label: l_exit,
        });
        let next_v = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Mul,
            is_f64,
            dst: next_v,
            lhs: cur_v,
            rhs: v_mul_r,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: v_slot,
            index_reg: 0,
            has_index: false,
            src: next_v,
            is_f64,
        }));
        let cur_s = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst: cur_s,
            base_slot: s_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        let next_s = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Mul,
            is_f64,
            dst: next_s,
            lhs: cur_s,
            rhs: s_mul_r,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: s_slot,
            index_reg: 0,
            has_index: false,
            src: next_s,
            is_f64,
        }));
        self.insts.push(MirInst::Jump(l_head));
        self.insts.push(MirInst::Label(l_exit));
    }

    fn lower_float_abs(&mut self, src: u16, is_f64: bool) -> u16 {
        let z = self.emit_float_const(0u64, is_f64);
        let is_neg = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cmp {
            op: FloatCmpOp::Lt,
            is_f64,
            dst: is_neg,
            lhs: src,
            rhs: z,
        }));
        let slot = self.alloc_agg(if is_f64 { 2 } else { 1 });
        let l_nonneg = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_neg,
            target_label: l_nonneg,
        });
        let neg_r = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Neg {
            is_f64,
            dst: neg_r,
            src,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: slot,
            index_reg: 0,
            has_index: false,
            src: neg_r,
            is_f64,
        }));
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_nonneg));
        // Adding +0.0 converts -0.0 to +0.0 while preserving +inf and NaN.
        let pos_r = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Add,
            is_f64,
            dst: pos_r,
            lhs: src,
            rhs: z,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: slot,
            index_reg: 0,
            has_index: false,
            src: pos_r,
            is_f64,
        }));
        self.insts.push(MirInst::Label(l_done));
        let dst = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst,
            base_slot: slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        dst
    }

    fn lower_float_sqrt(&mut self, src: u16, is_f64: bool) -> u16 {
        let z = self.emit_float_const(0u64, is_f64);
        let res_slot = self.alloc_agg(if is_f64 { 2 } else { 1 });
        let l_check_pos = self.alloc_label();
        let l_nan = self.alloc_label();
        let l_ret_src = self.alloc_label();
        let l_done = self.alloc_label();

        let is_zero = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cmp {
            op: FloatCmpOp::Eq,
            is_f64,
            dst: is_zero,
            lhs: src,
            rhs: z,
        }));
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_zero,
            target_label: l_check_pos,
        });
        self.insts.push(MirInst::Jump(l_ret_src));

        self.insts.push(MirInst::Label(l_check_pos));
        let is_pos = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cmp {
            op: FloatCmpOp::Gt,
            is_f64,
            dst: is_pos,
            lhs: src,
            rhs: z,
        }));
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_pos,
            target_label: l_nan,
        });

        let diff = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Sub,
            is_f64,
            dst: diff,
            lhs: src,
            rhs: src,
        }));
        let is_fin = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Cmp {
            op: FloatCmpOp::Eq,
            is_f64,
            dst: is_fin,
            lhs: diff,
            rhs: z,
        }));
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_fin,
            target_label: l_ret_src,
        });

        let v_slot = self.alloc_agg(if is_f64 { 2 } else { 1 });
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: v_slot,
            index_reg: 0,
            has_index: false,
            src,
            is_f64,
        }));
        let s_slot = self.emit_float_var_init(Self::float_const_bits(1.0, is_f64), is_f64);

        const BIG: f64 = 16777216.0;
        const INV_BIG: f64 = 1.0 / 16777216.0;
        const BIG_ROOT: f64 = 4096.0;
        const INV_BIG_ROOT: f64 = 1.0 / 4096.0;
        self.emit_float_scale_loop(v_slot, s_slot, is_f64, true, BIG, INV_BIG, BIG_ROOT);
        self.emit_float_scale_loop(v_slot, s_slot, is_f64, true, 4.0, 0.25, 2.0);
        self.emit_float_scale_loop(v_slot, s_slot, is_f64, false, INV_BIG, BIG, INV_BIG_ROOT);
        self.emit_float_scale_loop(v_slot, s_slot, is_f64, false, 1.0, 4.0, 0.5);

        let v_norm = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst: v_norm,
            base_slot: v_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        let half = self.emit_float_const(Self::float_const_bits(0.5, is_f64), is_f64);
        let one = self.emit_float_const(Self::float_const_bits(1.0, is_f64), is_f64);
        let v_plus_1 = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Add,
            is_f64,
            dst: v_plus_1,
            lhs: v_norm,
            rhs: one,
        }));
        let g0 = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Mul,
            is_f64,
            dst: g0,
            lhs: half,
            rhs: v_plus_1,
        }));
        let g_slot = self.alloc_agg(if is_f64 { 2 } else { 1 });
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: g_slot,
            index_reg: 0,
            has_index: false,
            src: g0,
            is_f64,
        }));

        let cnt_slot = self.alloc_agg(1);
        let eight = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: eight, imm: 8 });
        self.insts.push(MirInst::StackStore {
            base_slot: cnt_slot,
            index_reg: 0,
            has_index: false,
            src: eight,
        });
        let one_i = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: one_i, imm: 1 });
        let l_iter = self.alloc_label();
        let l_iter_done = self.alloc_label();
        self.insts.push(MirInst::Label(l_iter));
        let cur_cnt = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: cur_cnt,
            base_slot: cnt_slot,
            index_reg: 0,
            has_index: false,
        });
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: cur_cnt,
            target_label: l_iter_done,
        });
        let cur_g = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst: cur_g,
            base_slot: g_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        let q = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Div,
            is_f64,
            dst: q,
            lhs: v_norm,
            rhs: cur_g,
        }));
        let sum = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Add,
            is_f64,
            dst: sum,
            lhs: cur_g,
            rhs: q,
        }));
        let next_g = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Mul,
            is_f64,
            dst: next_g,
            lhs: half,
            rhs: sum,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: g_slot,
            index_reg: 0,
            has_index: false,
            src: next_g,
            is_f64,
        }));
        let next_cnt = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Sub,
            dst: next_cnt,
            lhs: cur_cnt,
            rhs: one_i,
        });
        self.insts.push(MirInst::StackStore {
            base_slot: cnt_slot,
            index_reg: 0,
            has_index: false,
            src: next_cnt,
        });
        self.insts.push(MirInst::Jump(l_iter));
        self.insts.push(MirInst::Label(l_iter_done));

        let g_fin = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst: g_fin,
            base_slot: g_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        let s_fin = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst: s_fin,
            base_slot: s_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        let scaled = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Mul,
            is_f64,
            dst: scaled,
            lhs: g_fin,
            rhs: s_fin,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: res_slot,
            index_reg: 0,
            has_index: false,
            src: scaled,
            is_f64,
        }));
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_nan));
        let nan_r = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Div,
            is_f64,
            dst: nan_r,
            lhs: z,
            rhs: z,
        }));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: res_slot,
            index_reg: 0,
            has_index: false,
            src: nan_r,
            is_f64,
        }));
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_ret_src));
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: res_slot,
            index_reg: 0,
            has_index: false,
            src,
            is_f64,
        }));

        self.insts.push(MirInst::Label(l_done));
        let dst = self.alloc_reg();
        self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
            dst,
            base_slot: res_slot,
            index_reg: 0,
            has_index: false,
            is_f64,
        }));
        dst
    }

    pub(in crate::mir::lower) fn try_lower_float_call(
        &mut self,
        callee_name: &str,
        args: &[ExprId],
    ) -> Option<u16> {
        if args.is_empty() {
            return None;
        }
        match callee_name {
            "f32::abs" | "f64::abs" => {
                let is_f64 = callee_name.starts_with("f64");
                let src = (self.eval_expr_cb)(self, args[0]);
                Some(self.lower_float_abs(src, is_f64))
            }
            "f32::sqrt" | "f64::sqrt" => {
                let is_f64 = callee_name.starts_with("f64");
                let src = (self.eval_expr_cb)(self, args[0]);
                Some(self.lower_float_sqrt(src, is_f64))
            }
            "f32::to_bits" | "f64::to_bits" | "f32::from_bits" | "f64::from_bits" => {
                let kind = match callee_name {
                    "f32::to_bits" => FloatCvtKind::F32ToBits,
                    "f64::to_bits" => FloatCvtKind::F64ToBits,
                    "f32::from_bits" => FloatCvtKind::F32FromBits,
                    _ => FloatCvtKind::F64FromBits,
                };
                let src = (self.eval_expr_cb)(self, args[0]);
                let dst = self.alloc_reg();
                self.insts
                    .push(MirInst::FloatOp(MirFloatOp::Cvt { kind, dst, src }));
                Some(dst)
            }
            _ => None,
        }
    }

    /// Lowers `ExprView::Cast`, covering scalar integer/float conversions and `U8`/`U16` masks.
    fn try_lower_int64_cast_local(&mut self, expr: ExprId, ty: TypeId) -> Option<u16> {
        if ty == TypeId::ORDERING {
            return Some((self.eval_expr_cb)(self, expr));
        }
        let src_ty = self
            .infer_expr_scalar_ty(expr, 0)
            .map(|t| t.strip_ref())
            .unwrap_or(TypeId::I32);
        if !src_ty.is_64bit_int() && !ty.is_64bit_int() {
            return None;
        }
        if src_ty.is_float() || ty.is_float() || src_ty.is_raw_ptr() || ty.is_raw_ptr() {
            return None;
        }
        let src = (self.eval_expr_cb)(self, expr);
        let int_bits_and_sign = |t: TypeId| -> (u8, bool) {
            if t == TypeId::BOOL {
                (1, false)
            } else if let Some((w, s)) = ty_byte_width_and_signed(t) {
                (w * 8, s)
            } else {
                (32, true)
            }
        };
        let (src_bits, src_signed) = int_bits_and_sign(src_ty);
        let (dst_bits, dst_signed) = int_bits_and_sign(ty);
        let signed = if dst_bits > src_bits {
            src_signed
        } else {
            dst_signed
        };
        let dst = self.alloc_reg();
        self.insts.push(MirInst::IntCvt {
            dst,
            src,
            src_bits,
            dst_bits,
            signed,
        });
        Some(dst)
    }

    pub(in crate::mir::lower) fn lower_cast_expr(&mut self, expr: ExprId, ty: TypeId) -> u16 {
        if let Some((src_agg_ty, _)) = self
            .infer_expr_agg_info(expr)
            .filter(|(st, _)| st.is_raw_ptr() || st.strip_ref().is_fn_ptr())
        {
            if ty.is_raw_ptr() || ty.is_fn_ptr() {
                return 0;
            }
            let ptr_slot = self.alloc_agg(2);
            if src_agg_ty.is_raw_ptr() {
                let _ = self.lower_raw_ptr_into_slot(expr, ptr_slot);
            } else {
                let _ = self.lower_owned_agg_into_slots(expr, ptr_slot, src_agg_ty);
            }
            let dst = self.alloc_reg();
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst,
                ptr_slot,
            }));
            if let Some(imm) = if ty == TypeId::U8 {
                Some(0xFF)
            } else if ty == TypeId::U16 {
                Some(0xFFFF)
            } else {
                None
            } {
                let mask_reg = self.alloc_reg();
                let masked = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: mask_reg, imm });
                self.insts.push(MirInst::BinOp {
                    op: BinaryOp::BitAnd,
                    dst: masked,
                    lhs: dst,
                    rhs: mask_reg,
                });
                return masked;
            }
            return dst;
        }
        let src_ty = self.infer_expr_scalar_ty(expr, 0).map(|t| t.strip_ref());
        if let Some(d64) = self.try_lower_int64_cast_local(expr, ty) {
            return d64;
        }
        let src = (self.eval_expr_cb)(self, expr);
        if ty.is_float() || src_ty.is_some_and(|t| t.is_float()) {
            let st = src_ty.unwrap_or(TypeId::I32);
            if st == ty {
                return src;
            }
            let kind = match (st, ty) {
                (TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::ISIZE, TypeId::F32) => {
                    Some(FloatCvtKind::I32ToF32)
                }
                (TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::ISIZE, TypeId::F64) => {
                    Some(FloatCvtKind::I32ToF64)
                }
                (
                    TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::USIZE | TypeId::BOOL | TypeId::CHAR,
                    TypeId::F32,
                ) => Some(FloatCvtKind::U32ToF32),
                (
                    TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::USIZE | TypeId::BOOL | TypeId::CHAR,
                    TypeId::F64,
                ) => Some(FloatCvtKind::U32ToF64),
                (TypeId::I64, TypeId::F32) => Some(FloatCvtKind::I64ToF32),
                (TypeId::I64, TypeId::F64) => Some(FloatCvtKind::I64ToF64),
                (TypeId::U64, TypeId::F32) => Some(FloatCvtKind::U64ToF32),
                (TypeId::U64, TypeId::F64) => Some(FloatCvtKind::U64ToF64),
                (TypeId::F32, TypeId::F64) => Some(FloatCvtKind::F32ToF64),
                (TypeId::F64, TypeId::F32) => Some(FloatCvtKind::F64ToF32),
                (TypeId::F32, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::ISIZE) => {
                    Some(FloatCvtKind::F32ToI32)
                }
                (TypeId::F64, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::ISIZE) => {
                    Some(FloatCvtKind::F64ToI32)
                }
                (TypeId::F32, TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::USIZE) => {
                    Some(FloatCvtKind::F32ToU32)
                }
                (TypeId::F64, TypeId::U8 | TypeId::U16 | TypeId::U32 | TypeId::USIZE) => {
                    Some(FloatCvtKind::F64ToU32)
                }
                (TypeId::F32, TypeId::I64) => Some(FloatCvtKind::F32ToI64),
                (TypeId::F64, TypeId::I64) => Some(FloatCvtKind::F64ToI64),
                (TypeId::F32, TypeId::U64) => Some(FloatCvtKind::F32ToU64),
                (TypeId::F64, TypeId::U64) => Some(FloatCvtKind::F64ToU64),
                _ => None,
            };
            if let Some(kind) = kind {
                let dst = self.alloc_reg();
                self.insts
                    .push(MirInst::FloatOp(MirFloatOp::Cvt { kind, dst, src }));
                return dst;
            }
        }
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
    pub(in crate::mir::lower) fn emit_print_int_for_expr(&mut self, value: ExprId, vr: u16, newline: bool) {
        if self
            .infer_expr_scalar_ty(value, 0)
            .is_some_and(|t| t.strip_ref() == TypeId::BOOL)
        {
            let l_false = self.alloc_label();
            let l_done = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: vr,
                target_label: l_false,
            });
            let t_idx = self.intern_str("true");
            self.insts.push(MirInst::PrintStr { str_idx: t_idx, newline });
            self.insts.push(MirInst::Jump(l_done));
            self.insts.push(MirInst::Label(l_false));
            let f_idx = self.intern_str("false");
            self.insts.push(MirInst::PrintStr { str_idx: f_idx, newline });
            self.insts.push(MirInst::Label(l_done));
            return;
        }
        if let Some(int64_ty) = self
            .infer_expr_scalar_ty(value, 0)
            .map(|t| t.strip_ref())
            .filter(|t| t.is_64bit_int())
        {
            self.insts.push(MirInst::PrintInt64 {
                src: vr,
                signed: !int64_ty.is_unsigned(),
                newline,
            });
            return;
        }
        let is_wide_unsigned = self
            .infer_expr_scalar_ty(value, 0)
            .map(|t| t.strip_ref())
            .is_some_and(|t| matches!(t, TypeId::U32));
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
    pub(in crate::mir::lower) fn emit_push_int_for_expr(
        &mut self,
        dest_slot: u16,
        val_expr: ExprId,
        val_reg: u16,
        buf_slot: u16,
    ) {
        if self
            .infer_expr_scalar_ty(val_expr, 0)
            .is_some_and(|t| t.strip_ref() == TypeId::BOOL)
        {
            let l_false = self.alloc_label();
            let l_done = self.alloc_label();
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: val_reg,
                target_label: l_false,
            });
            self.emit_push_lit_str_bytes(dest_slot, "true");
            self.insts.push(MirInst::Jump(l_done));
            self.insts.push(MirInst::Label(l_false));
            self.emit_push_lit_str_bytes(dest_slot, "false");
            self.insts.push(MirInst::Label(l_done));
            return;
        }
        let is_wide_unsigned = self
            .infer_expr_scalar_ty(val_expr, 0)
            .map(|t| t.strip_ref())
            .is_some_and(|t| matches!(t, TypeId::U32 | TypeId::U64 | TypeId::USIZE));
        if !is_wide_unsigned {
            self.emit_rt(RtEmitOp::PushInt {
                dest_slot,
                val_reg,
                buf_slot,
            });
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
        self.emit_rt(RtEmitOp::PushInt {
            dest_slot,
            val_reg: hi,
            buf_slot,
        });
        self.emit_rt(RtEmitOp::PushInt {
            dest_slot,
            val_reg: lo,
            buf_slot,
        });
        self.insts.push(MirInst::Jump(l_done));
        self.insts.push(MirInst::Label(l_signed));
        self.emit_rt(RtEmitOp::PushInt {
            dest_slot,
            val_reg,
            buf_slot,
        });
        self.insts.push(MirInst::Label(l_done));
    }

    /// Promotes signed `Div/Rem/Lt/Le/Gt/Ge/Shr` to unsigned variants when either operand is unsigned.
    pub(in crate::mir) fn resolve_binop_unsigned(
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
                self.emit_rt(RtEmitOp::StringAppend {
                    dest_slot: tmp_slot,
                    is_lit: true,
                    src_id: h,
                    len_reg: lreg,
                });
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
    pub(in crate::mir::lower) fn try_lower_sys_bridge(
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
