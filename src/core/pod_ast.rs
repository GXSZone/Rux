//! # DP1 `core::pod_ast` — Module Interface Contract (`AstTable`) and Deep 16B POD Pool (`PodPool`)
//!
//! Adheres to MIT Axioms 1 & 2 and Ousterhout's Deep Module principle:
//! - Strict layer separation: `AstTable` exposes the module-level declaration contract (`imports`,
//!   `structs`, `enums`, `functions`, `symbols`, and `pod`), whereas `PodPool` hides 100% of the
//!   contiguous 16B SoA backing arrays with zero field pass-through leaks.
//! - Zero-deserialization isomorphism: `PodExpr` (16B) and `PodStmt` (16B) match `.ruxast` OS `mmap` pages bit-for-bit.

pub use crate::core::cold_meta::{
    AsmDir, AsmOperand, AsmOptions, AssocBindingSpec, AssocProjMeta, AssocTypeSpec,
    AsyncMachineMeta, AsyncSuspendVarSpec, CaptureMode, ClosureCaptureSpec, ClosureFnKind,
    ClosureMeta, DynCallMeta, DynTraitSpec, FnPtrSig, FnTraitBoundsMeta, GenericParamKind,
    GenericParamSpec, ImplTraitBoundsMeta, InlineAsmSpec, InlineHint, LangItem, ProcMacroKind,
    ProcMacroMeta, TraitBoundSpec, TraitDefExt, TraitImplExt, TraitMethodSig, TupleMeta, UnionDef,
    VTableMeta, WherePredicateSpec,
};
pub use crate::core::pod_pool::{validate_ruxast_bytes, AstTable, PodPool};
pub(in crate::core) use crate::core::pod_pool::{read_mapped_expr, read_mapped_stmt};
pub use crate::core::StructFieldDef;
use crate::core::{BinaryOp, BorrowKind, ExprId, Span, SymbolId, TypeId};

#[inline(always)]
const fn decode_binop(v: u8) -> BinaryOp {
    match v {
        0 => BinaryOp::Add,
        1 => BinaryOp::Sub,
        2 => BinaryOp::Mul,
        3 => BinaryOp::Div,
        4 => BinaryOp::Eq,
        5 => BinaryOp::Ne,
        6 => BinaryOp::Lt,
        7 => BinaryOp::Le,
        8 => BinaryOp::Gt,
        9 => BinaryOp::Ge,
        10 => BinaryOp::Rem,
        11 => BinaryOp::BitAnd,
        12 => BinaryOp::BitOr,
        13 => BinaryOp::BitXor,
        14 => BinaryOp::Shl,
        15 => BinaryOp::Shr,
        16 => BinaryOp::UDiv,
        17 => BinaryOp::URem,
        18 => BinaryOp::ULt,
        19 => BinaryOp::ULe,
        20 => BinaryOp::UGt,
        21 => BinaryOp::UGe,
        22 => BinaryOp::UShr,
        _ => BinaryOp::Shr,
    }
}

#[inline(always)]
const fn decode_borrow(v: u8) -> BorrowKind {
    if v == 0 {
        BorrowKind::Shared
    } else {
        BorrowKind::Mutable
    }
}

/// Strictly 16-byte `#[repr(C)]` flat expression node (private bitfields, zero uninitialized padding).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PodExpr {
    tag: u8,
    sub: u8,
    aux: u16,
    a: u32,
    b: u32,
    c: u32,
}

/// Zero-overhead logical expression view mapped losslessly into a 16-byte `PodExpr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprView {
    Tombstone,
    IntLit(i32),
    BoolLit(bool),
    StrLit(SymbolId),
    ByteStrLit(SymbolId),
    Var(SymbolId),
    Binary {
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    Borrow {
        kind: BorrowKind,
        target: SymbolId,
    },
    BorrowField {
        kind: BorrowKind,
        base: SymbolId,
        field: SymbolId,
    },
    Deref(ExprId),
    FieldAccess {
        base: ExprId,
        field: SymbolId,
    },
    ArrayIndex {
        base: SymbolId,
        index: ExprId,
    },
    SliceLen(ExprId),
    SliceIndex {
        base: ExprId,
        index: ExprId,
    },
    StructInit {
        struct_name: SymbolId,
        list_start: u32,
        list_len: u16,
    },
    EnumInit {
        enum_name: SymbolId,
        variant: SymbolId,
        list_start: u32,
        payload_len: u8,
    },
    ArrayLit {
        list_start: u32,
        list_len: u16,
    },
    Call {
        callee: SymbolId,
        list_start: u32,
        arg_count: u16,
    },
    If {
        cond: ExprId,
        then_expr: ExprId,
        else_expr: ExprId,
        has_else: bool,
    },
    Match {
        scrutinee: ExprId,
        arm_start: u32,
        arm_count: u16,
    },
    SubSlice {
        base: ExprId,
        start: ExprId,
        end: ExprId,
    },
    Try(ExprId),
    Block {
        stmt_start: u32,
        stmt_len: u16,
        tail: ExprId,
    },
    Cast {
        expr: ExprId,
        ty: TypeId,
    },
    FloatLit {
        is_f64: bool,
        pool_idx: u32,
    },
    UnaryNeg(ExprId),
    UnsafeBlock(ExprId),
    RawAddrOf { is_mut: bool, target: ExprId },
    SizeOf(TypeId),
    AlignOf(TypeId),
    UnionInit { union_name: SymbolId, field: SymbolId, value: ExprId },
    InlineAsm(u32),
    Int64Lit {
        is_unsigned: bool,
        pool_idx: u32,
    },
    Transmute {
        expr: ExprId,
        target_ty: TypeId,
    },
    Closure {
        closure_idx: u32,
        env_init: ExprId,
        is_move: bool,
    },
    DynCoerce {
        expr: ExprId,
        vtable_spec_idx: u32,
        is_mut: bool,
    },
    DynCall {
        dyn_call_idx: u32,
        receiver: ExprId,
        list_start: u32,
        arg_count: u16,
    },
    AsyncBlock {
        machine_idx: u32,
        env_init: ExprId,
        is_move: bool,
    },
    Await {
        future_expr: ExprId,
        suspend_id: u16,
    },
    TupleLit {
        list_start: u32,
        list_len: u16,
    },
    FnPtrCall {
        fn_expr: ExprId,
        list_start: u32,
        arg_count: u16,
    },
}

impl PodExpr {
    #[inline(always)]
    pub(in crate::core) const fn encode(view: ExprView) -> Self {
        match view {
            ExprView::Tombstone => Self { tag: 0, sub: 0, aux: 0, a: 0, b: 0, c: 0 },
            ExprView::IntLit(v) => Self { tag: 1, sub: 0, aux: 0, a: v as u32, b: 0, c: 0 },
            ExprView::BoolLit(v) => Self { tag: 2, sub: v as u8, aux: 0, a: 0, b: 0, c: 0 },
            ExprView::StrLit(s) => Self { tag: 3, sub: 0, aux: 0, a: s.0, b: 0, c: 0 },
            ExprView::Var(s) => Self { tag: 4, sub: 0, aux: 0, a: s.0, b: 0, c: 0 },
            ExprView::Binary { op, lhs, rhs } => Self { tag: 5, sub: op as u8, aux: 0, a: lhs.0, b: rhs.0, c: 0 },
            ExprView::Borrow { kind, target } => Self { tag: 6, sub: kind as u8, aux: 0, a: target.0, b: 0, c: 0 },
            ExprView::BorrowField { kind, base, field } => Self { tag: 7, sub: kind as u8, aux: 0, a: base.0, b: field.0, c: 0 },
            ExprView::Deref(t) => Self { tag: 8, sub: 0, aux: 0, a: t.0, b: 0, c: 0 },
            ExprView::FieldAccess { base, field } => Self { tag: 9, sub: 0, aux: 0, a: base.0, b: field.0, c: 0 },
            ExprView::ArrayIndex { base, index } => Self { tag: 10, sub: 0, aux: 0, a: base.0, b: index.0, c: 0 },
            ExprView::StructInit { struct_name, list_start, list_len } => Self { tag: 11, sub: 0, aux: list_len, a: struct_name.0, b: list_start, c: 0 },
            ExprView::ArrayLit { list_start, list_len } => Self { tag: 12, sub: 0, aux: list_len, a: list_start, b: 0, c: 0 },
            ExprView::Call { callee, list_start, arg_count } => Self { tag: 13, sub: 0, aux: arg_count, a: callee.0, b: list_start, c: 0 },
            ExprView::If { cond, then_expr, else_expr, has_else } => Self { tag: 14, sub: has_else as u8, aux: 0, a: cond.0, b: then_expr.0, c: else_expr.0 },
            ExprView::ByteStrLit(s) => Self { tag: 15, sub: 0, aux: 0, a: s.0, b: 0, c: 0 },
            ExprView::SliceLen(e) => Self { tag: 16, sub: 0, aux: 0, a: e.0, b: 0, c: 0 },
            ExprView::SliceIndex { base, index } => Self { tag: 17, sub: 0, aux: 0, a: base.0, b: index.0, c: 0 },
            ExprView::EnumInit { enum_name, variant, list_start, payload_len } => Self { tag: 18, sub: payload_len, aux: 0, a: enum_name.0, b: variant.0, c: list_start },
            ExprView::Match { scrutinee, arm_start, arm_count } => Self { tag: 19, sub: 0, aux: arm_count, a: scrutinee.0, b: arm_start, c: 0 },
            ExprView::SubSlice { base, start, end } => Self { tag: 20, sub: 0, aux: 0, a: base.0, b: start.0, c: end.0 },
            ExprView::Try(inner) => Self { tag: 21, sub: 0, aux: 0, a: inner.0, b: 0, c: 0 },
            ExprView::Block { stmt_start, stmt_len, tail } => Self { tag: 22, sub: 0, aux: stmt_len, a: stmt_start, b: tail.0, c: 0 },
            ExprView::Cast { expr, ty } => Self { tag: 23, sub: 0, aux: 0, a: expr.0, b: ty.0, c: 0 },
            ExprView::FloatLit { is_f64, pool_idx } => Self { tag: 24, sub: is_f64 as u8, aux: 0, a: pool_idx, b: 0, c: 0 },
            ExprView::UnaryNeg(expr) => Self { tag: 30, sub: 0, aux: 0, a: expr.0, b: 0, c: 0 },
            ExprView::UnsafeBlock(b) => Self { tag: 25, sub: 0, aux: 0, a: b.0, b: 0, c: 0 },
            ExprView::RawAddrOf { is_mut, target } => Self { tag: 26, sub: is_mut as u8, aux: 0, a: target.0, b: 0, c: 0 },
            ExprView::SizeOf(ty) => Self { tag: 28, sub: 0, aux: 0, a: ty.0, b: 0, c: 0 },
            ExprView::AlignOf(ty) => Self { tag: 28, sub: 1, aux: 0, a: ty.0, b: 0, c: 0 },
            ExprView::UnionInit { union_name, field, value } => Self { tag: 31, sub: 0, aux: 0, a: union_name.0, b: field.0, c: value.0 },
            ExprView::InlineAsm(asm_idx) => Self { tag: 27, sub: 0, aux: 0, a: asm_idx, b: 0, c: 0 },
            ExprView::Int64Lit { is_unsigned, pool_idx } => Self { tag: 32, sub: is_unsigned as u8, aux: 0, a: pool_idx, b: 0, c: 0 },
            ExprView::Transmute { expr, target_ty } => Self { tag: 29, sub: 0, aux: 0, a: expr.0, b: target_ty.0, c: 0 },
            ExprView::Closure { closure_idx, env_init, is_move } => Self {
                tag: 33,
                sub: is_move as u8,
                aux: 0,
                a: closure_idx,
                b: env_init.0,
                c: 0,
            },
            ExprView::DynCoerce { expr, vtable_spec_idx, is_mut } => Self {
                tag: 34,
                sub: is_mut as u8,
                aux: 0,
                a: expr.0,
                b: vtable_spec_idx,
                c: 0,
            },
            ExprView::DynCall { dyn_call_idx, receiver, list_start, arg_count } => Self {
                tag: 35,
                sub: 0,
                aux: arg_count,
                a: dyn_call_idx,
                b: receiver.0,
                c: list_start,
            },
            ExprView::AsyncBlock { machine_idx, env_init, is_move } => Self {
                tag: 36,
                sub: is_move as u8,
                aux: 0,
                a: machine_idx,
                b: env_init.0,
                c: 0,
            },
            ExprView::Await { future_expr, suspend_id } => Self {
                tag: 37,
                sub: 0,
                aux: suspend_id,
                a: future_expr.0,
                b: 0,
                c: 0,
            },
            ExprView::TupleLit { list_start, list_len } => Self {
                tag: 38,
                sub: 0,
                aux: list_len,
                a: list_start,
                b: 0,
                c: 0,
            },
            ExprView::FnPtrCall { fn_expr, list_start, arg_count } => Self {
                tag: 39,
                sub: 0,
                aux: arg_count,
                a: fn_expr.0,
                b: list_start,
                c: 0,
            },
        }
    }

    #[inline(always)]
    pub(in crate::core) const fn decode(self) -> ExprView {
        match self.tag {
            1 => ExprView::IntLit(self.a as i32),
            2 => ExprView::BoolLit(self.sub != 0),
            3 => ExprView::StrLit(SymbolId(self.a)),
            4 => ExprView::Var(SymbolId(self.a)),
            5 => ExprView::Binary {
                op: decode_binop(self.sub),
                lhs: ExprId(self.a),
                rhs: ExprId(self.b),
            },
            6 => ExprView::Borrow {
                kind: decode_borrow(self.sub),
                target: SymbolId(self.a),
            },
            7 => ExprView::BorrowField {
                kind: decode_borrow(self.sub),
                base: SymbolId(self.a),
                field: SymbolId(self.b),
            },
            8 => ExprView::Deref(ExprId(self.a)),
            9 => ExprView::FieldAccess {
                base: ExprId(self.a),
                field: SymbolId(self.b),
            },
            10 => ExprView::ArrayIndex {
                base: SymbolId(self.a),
                index: ExprId(self.b),
            },
            11 => ExprView::StructInit {
                struct_name: SymbolId(self.a),
                list_start: self.b,
                list_len: self.aux,
            },
            12 => ExprView::ArrayLit {
                list_start: self.a,
                list_len: self.aux,
            },
            13 => ExprView::Call {
                callee: SymbolId(self.a),
                list_start: self.b,
                arg_count: self.aux,
            },
            14 => ExprView::If {
                cond: ExprId(self.a),
                then_expr: ExprId(self.b),
                else_expr: ExprId(self.c),
                has_else: self.sub != 0,
            },
            15 => ExprView::ByteStrLit(SymbolId(self.a)),
            16 => ExprView::SliceLen(ExprId(self.a)),
            17 => ExprView::SliceIndex {
                base: ExprId(self.a),
                index: ExprId(self.b),
            },
            18 => ExprView::EnumInit {
                enum_name: SymbolId(self.a),
                variant: SymbolId(self.b),
                list_start: self.c,
                payload_len: self.sub,
            },
            19 => ExprView::Match {
                scrutinee: ExprId(self.a),
                arm_start: self.b,
                arm_count: self.aux,
            },
            20 => ExprView::SubSlice {
                base: ExprId(self.a),
                start: ExprId(self.a.wrapping_sub(self.a).wrapping_add(self.b)),
                end: ExprId(self.c),
            },
            21 => ExprView::Try(ExprId(self.a)),
            22 => ExprView::Block {
                stmt_start: self.a,
                stmt_len: self.aux,
                tail: ExprId(self.b),
            },
            23 => ExprView::Cast {
                expr: ExprId(self.a),
                ty: TypeId(self.b),
            },
            24 => ExprView::FloatLit {
                is_f64: self.sub != 0,
                pool_idx: self.a,
            },
            25 => ExprView::UnsafeBlock(ExprId(self.a)),
            26 => ExprView::RawAddrOf { is_mut: self.sub != 0, target: ExprId(self.a) },
            27 => ExprView::InlineAsm(self.a),
            28 => {
                if self.sub == 0 { ExprView::SizeOf(TypeId(self.a)) } else { ExprView::AlignOf(TypeId(self.a)) }
            }
            29 => ExprView::Transmute {
                expr: ExprId(self.a),
                target_ty: TypeId(self.b),
            },
            30 => ExprView::UnaryNeg(ExprId(self.a)),
            31 => ExprView::UnionInit {
                union_name: SymbolId(self.a), field: SymbolId(self.b), value: ExprId(self.c),
            },
            32 => ExprView::Int64Lit {
                is_unsigned: self.sub != 0,
                pool_idx: self.a,
            },
            33 => ExprView::Closure {
                closure_idx: self.a,
                env_init: ExprId(self.b),
                is_move: self.sub != 0,
            },
            34 => ExprView::DynCoerce {
                expr: ExprId(self.a),
                vtable_spec_idx: self.b,
                is_mut: self.sub != 0,
            },
            35 => ExprView::DynCall {
                dyn_call_idx: self.a,
                receiver: ExprId(self.b),
                list_start: self.c,
                arg_count: self.aux,
            },
            36 => ExprView::AsyncBlock {
                machine_idx: self.a,
                env_init: ExprId(self.b),
                is_move: self.sub != 0,
            },
            37 => ExprView::Await {
                future_expr: ExprId(self.a),
                suspend_id: self.aux,
            },
            38 => ExprView::TupleLit {
                list_start: self.a,
                list_len: self.aux,
            },
            39 => ExprView::FnPtrCall {
                fn_expr: ExprId(self.a),
                list_start: self.b,
                arg_count: self.aux,
            },
            _ => ExprView::Tombstone,
        }
    }

    #[inline(always)]
    pub(in crate::core) fn write_semantic_bytes(self, out: &mut Vec<u8>) {
        out.push(self.tag);
        out.push(self.sub);
        out.extend_from_slice(&self.aux.to_le_bytes());
        out.extend_from_slice(&self.a.to_le_bytes());
        out.extend_from_slice(&self.b.to_le_bytes());
        out.extend_from_slice(&self.c.to_le_bytes());
    }
}

/// Strictly 16-byte `#[repr(C)]` flat statement node (`else` block allocated contiguously right after `then`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PodStmt {
    tag: u8,
    flags: u8,
    aux: u16,
    a: u32,
    b: u32,
    c: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StmtView {
    Let {
        name: SymbolId,
        mutable: bool,
        ty: TypeId,
        init: ExprId,
    },
    Assign {
        target: SymbolId,
        value: ExprId,
    },
    FieldAssign {
        base: SymbolId,
        field: SymbolId,
        value: ExprId,
    },
    IndexAssign {
        base: SymbolId,
        index: ExprId,
        value: ExprId,
    },
    DerefAssign {
        target: SymbolId,
        value: ExprId,
    },
    Move {
        source: SymbolId,
        dest: SymbolId,
    },
    While {
        cond: ExprId,
        body_start: u32,
        body_len: u32,
    },
    IfStmt {
        cond: ExprId,
        then_start: u32,
        then_len: u16,
        else_len: u16,
    },
    Print {
        value: ExprId,
        newline: bool,
    },
    Break,
    Continue,
    Return(ExprId),
    Expr(ExprId),
    PathFieldAssign {
        target_expr: ExprId,
        value: ExprId,
    },
    RawDerefAssign {
        ptr_expr: ExprId,
        value: ExprId,
    },
    LetElse(u32),
}

impl PodStmt {
    #[inline(always)]
    pub(in crate::core) const fn encode(view: StmtView) -> Self {
        match view {
            StmtView::Let {
                name,
                mutable,
                ty,
                init,
            } => Self {
                tag: 1,
                flags: mutable as u8,
                aux: 0,
                a: name.0,
                b: init.0,
                c: ty.0,
            },
            StmtView::Assign { target, value } => Self {
                tag: 2,
                flags: 0,
                aux: 0,
                a: target.0,
                b: value.0,
                c: 0,
            },
            StmtView::FieldAssign { base, field, value } => Self {
                tag: 3,
                flags: 0,
                aux: 0,
                a: base.0,
                b: field.0,
                c: value.0,
            },
            StmtView::IndexAssign { base, index, value } => Self {
                tag: 4,
                flags: 0,
                aux: 0,
                a: base.0,
                b: index.0,
                c: value.0,
            },
            StmtView::DerefAssign { target, value } => Self {
                tag: 5,
                flags: 0,
                aux: 0,
                a: target.0,
                b: value.0,
                c: 0,
            },
            StmtView::Move { source, dest } => Self {
                tag: 6,
                flags: 0,
                aux: 0,
                a: source.0,
                b: dest.0,
                c: 0,
            },
            StmtView::While {
                cond,
                body_start,
                body_len,
            } => Self {
                tag: 7,
                flags: 0,
                aux: 0,
                a: cond.0,
                b: body_start,
                c: body_len,
            },
            StmtView::IfStmt {
                cond,
                then_start,
                then_len,
                else_len,
            } => Self {
                tag: 8,
                flags: 0,
                aux: then_len,
                a: cond.0,
                b: then_start,
                c: else_len as u32,
            },
            StmtView::Print { value, newline } => Self {
                tag: 9,
                flags: newline as u8,
                aux: 0,
                a: value.0,
                b: 0,
                c: 0,
            },
            StmtView::Return(e) => Self {
                tag: 10,
                flags: 0,
                aux: 0,
                a: e.0,
                b: 0,
                c: 0,
            },
            StmtView::Expr(e) => Self {
                tag: 11,
                flags: 0,
                aux: 0,
                a: e.0,
                b: 0,
                c: 0,
            },
            StmtView::Break => Self {
                tag: 12,
                flags: 0,
                aux: 0,
                a: 0,
                b: 0,
                c: 0,
            },
            StmtView::Continue => Self {
                tag: 13,
                flags: 0,
                aux: 0,
                a: 0,
                b: 0,
                c: 0,
            },
            StmtView::PathFieldAssign { target_expr, value } => Self {
                tag: 14, flags: 0, aux: 0, a: target_expr.0, b: value.0, c: 0,
            },
            StmtView::RawDerefAssign { ptr_expr, value } => Self {
                tag: 15, flags: 0, aux: 0, a: ptr_expr.0, b: value.0, c: 0,
            },
            StmtView::LetElse(idx) => Self { tag: 16, flags: 0, aux: 0, a: idx, b: 0, c: 0 },
        }
    }

    #[inline(always)]
    pub(in crate::core) const fn decode(self) -> StmtView {
        match self.tag {
            1 => StmtView::Let {
                name: SymbolId(self.a),
                mutable: self.flags != 0,
                init: ExprId(self.b),
                ty: TypeId(self.c),
            },
            2 => StmtView::Assign {
                target: SymbolId(self.a),
                value: ExprId(self.b),
            },
            3 => StmtView::FieldAssign {
                base: SymbolId(self.a),
                field: SymbolId(self.b),
                value: ExprId(self.c),
            },
            4 => StmtView::IndexAssign {
                base: SymbolId(self.a),
                index: ExprId(self.b),
                value: ExprId(self.c),
            },
            5 => StmtView::DerefAssign {
                target: SymbolId(self.a),
                value: ExprId(self.b),
            },
            6 => StmtView::Move {
                source: SymbolId(self.a),
                dest: SymbolId(self.b),
            },
            7 => StmtView::While {
                cond: ExprId(self.a),
                body_start: self.b,
                body_len: self.c,
            },
            8 => StmtView::IfStmt {
                cond: ExprId(self.a),
                then_start: self.b,
                then_len: self.aux,
                else_len: self.c as u16,
            },
            9 => StmtView::Print {
                value: ExprId(self.a),
                newline: self.flags != 0,
            },
            10 => StmtView::Return(ExprId(self.a)),
            12 => StmtView::Break,
            13 => StmtView::Continue,
            14 => StmtView::PathFieldAssign {
                target_expr: ExprId(self.a),
                value: ExprId(self.b),
            },
            15 => StmtView::RawDerefAssign { ptr_expr: ExprId(self.a), value: ExprId(self.b) },
            16 => StmtView::LetElse(self.a),
            _ => StmtView::Expr(ExprId(self.a)),
        }
    }

    #[inline(always)]
    pub(in crate::core) fn write_semantic_bytes(self, out: &mut Vec<u8>) {
        out.push(self.tag);
        out.push(self.flags);
        out.extend_from_slice(&self.aux.to_le_bytes());
        out.extend_from_slice(&self.a.to_le_bytes());
        out.extend_from_slice(&self.b.to_le_bytes());
        out.extend_from_slice(&self.c.to_le_bytes());
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportDecl {
    pub module_name: SymbolId,
    pub item_name: Option<SymbolId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstDef {
    pub name: SymbolId,
    pub value: i32,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub fields: Vec<StructFieldDef>,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub total_slots: u32,
    pub is_copy: bool,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumVariantDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub discriminant: i32,
    pub payload_types: Vec<TypeId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub variants: Vec<EnumVariantDef>,
    pub max_payload_slots: u32,
    pub total_slots: u32,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub required_methods: Vec<SymbolId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraitImplDef {
    pub trait_name: SymbolId,
    pub struct_name: SymbolId,
    pub implemented_methods: Vec<SymbolId>,
    pub span: Span,
}

pub const MAX_MATCH_BINDINGS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchArm {
    pub enum_name: SymbolId,
    pub variant_name: SymbolId,
    pub is_wildcard: bool,
    pub bindings: [SymbolId; MAX_MATCH_BINDINGS],
    pub binding_count: u8,
    pub body: ExprId,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionDef {
    pub name: SymbolId,
    pub name_span: Span,
    pub params: Vec<(SymbolId, TypeId)>,
    pub return_ty: TypeId,
    pub is_generic: bool,
    pub receiver_struct: Option<usize>,
    pub receiver_borrow: Option<BorrowKind>,
    pub self_read_mask: u16,
    pub self_write_mask: u16,
    pub stmt_start: u32,
    pub stmt_len: u32,
    pub span: Span,
}

/// Side-table attribute flags for functions (avoids breaking external `FunctionDef` struct literals).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FnAttrFlags {
    pub is_test: bool,
    pub is_cfg_test: bool,
}

/// Compact 64-byte resident function signature digest (fits exactly one 64B cache line).
/// Embeds 16-bit `self_read_mask`, `self_write_mask`, and function flags in `_reserved` with zero uninitialized padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct FunctionSignature {
    pub name_hash: u64,
    pub semantic_hash: u64,
    pub return_ty: u32,
    pub param_types: [u32; 4],
    pub expr_count: u32,
    pub stmt_count: u32,
    pub span_start: u32,
    pub span_end: u32,
    pub extra_param_digest: u32,
    pub self_read_mask: u16,
    pub self_write_mask: u16,
    pub param_count: u8,
    pub is_generic: u8,
    pub _reserved: u16,
}

impl FunctionSignature {
    pub const FN_FLAG_TEST: u16 = 1 << 0;
    pub const FN_FLAG_CFG_TEST: u16 = 1 << 1;
    pub const FN_FLAG_UNSAFE: u16 = 1 << 2;
    pub const FN_FLAG_VIEW_MASK_OVERFLOW: u16 = 1 << 3;
    pub const FN_FLAG_INLINE_ALWAYS: u16 = 1 << 4;
    pub const FN_FLAG_INLINE_NEVER: u16 = 1 << 5;
    pub const FN_FLAG_COLD: u16 = 1 << 6;
    pub const FN_FLAG_LANG_OR_INTRINSIC: u16 = 1 << 7;
    #[allow(dead_code)]
    pub const FN_FLAG_ASYNC: u16 = crate::core::FN_FLAG_ASYNC;
    #[allow(dead_code)]
    pub const FN_FLAG_HAS_TRAIT_BOUNDS: u16 = crate::core::FN_FLAG_HAS_TRAIT_BOUNDS;
    #[allow(dead_code)]
    pub const FN_FLAG_VTABLE_THUNK: u16 = crate::core::FN_FLAG_VTABLE_THUNK;
    #[allow(dead_code)]
    pub const FN_FLAG_PROC_MACRO: u16 = crate::core::FN_FLAG_PROC_MACRO;
    #[allow(dead_code)]
    pub const FN_FLAG_EXTERN: u16 = crate::core::FN_FLAG_EXTERN;
    #[allow(dead_code)]
    pub const FN_FLAG_VARIADIC: u16 = crate::core::FN_FLAG_VARIADIC;
    #[allow(dead_code)]
    pub const FN_FLAG_NO_MANGLE: u16 = crate::core::FN_FLAG_NO_MANGLE;
    #[allow(dead_code)]
    pub const FN_FLAG_EXPORTED: u16 = crate::core::FN_FLAG_EXPORTED;

    #[inline(always)]
    pub const fn fn_flags(self) -> u16 {
        self._reserved
    }

    #[inline(always)]
    pub const fn is_test_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_TEST) != 0
    }

    #[inline(always)]
    pub const fn is_cfg_test_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_CFG_TEST) != 0
    }

    #[inline(always)]
    pub const fn is_unsafe_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_UNSAFE) != 0
    }

    #[inline(always)]
    pub const fn is_inline_always(self) -> bool {
        (self._reserved & Self::FN_FLAG_INLINE_ALWAYS) != 0
    }

    #[inline(always)]
    pub const fn is_inline_never(self) -> bool {
        (self._reserved & Self::FN_FLAG_INLINE_NEVER) != 0
    }

    #[inline(always)]
    pub const fn is_cold_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_COLD) != 0
    }

    #[inline(always)]
    pub const fn is_lang_or_intrinsic(self) -> bool {
        (self._reserved & Self::FN_FLAG_LANG_OR_INTRINSIC) != 0
    }

    #[inline(always)]
    pub const fn has_trait_bounds(self) -> bool {
        (self._reserved & Self::FN_FLAG_HAS_TRAIT_BOUNDS) != 0
    }

    #[inline(always)]
    pub fn set_has_trait_bounds(&mut self, enabled: bool) {
        if enabled {
            self._reserved |= Self::FN_FLAG_HAS_TRAIT_BOUNDS;
        } else {
            self._reserved &= !Self::FN_FLAG_HAS_TRAIT_BOUNDS;
        }
    }

    #[inline(always)]
    pub const fn with_trait_bounds(mut self, enabled: bool) -> Self {
        if enabled {
            self._reserved |= Self::FN_FLAG_HAS_TRAIT_BOUNDS;
        } else {
            self._reserved &= !Self::FN_FLAG_HAS_TRAIT_BOUNDS;
        }
        self
    }

    #[inline(always)]
    pub const fn is_vtable_thunk(self) -> bool {
        (self._reserved & Self::FN_FLAG_VTABLE_THUNK) != 0
    }

    #[inline(always)]
    pub fn set_vtable_thunk(&mut self, enabled: bool) {
        if enabled {
            self._reserved |= Self::FN_FLAG_VTABLE_THUNK;
        } else {
            self._reserved &= !Self::FN_FLAG_VTABLE_THUNK;
        }
    }

    #[inline(always)]
    pub const fn with_vtable_thunk(mut self, enabled: bool) -> Self {
        if enabled {
            self._reserved |= Self::FN_FLAG_VTABLE_THUNK;
        } else {
            self._reserved &= !Self::FN_FLAG_VTABLE_THUNK;
        }
        self
    }

    #[inline(always)]
    pub const fn is_async(self) -> bool {
        (self._reserved & Self::FN_FLAG_ASYNC) != 0
    }

    #[inline(always)]
    pub fn set_async(&mut self, enabled: bool) {
        if enabled {
            self._reserved |= Self::FN_FLAG_ASYNC;
        } else {
            self._reserved &= !Self::FN_FLAG_ASYNC;
        }
    }

    #[inline(always)]
    pub const fn with_async(mut self, enabled: bool) -> Self {
        if enabled {
            self._reserved |= Self::FN_FLAG_ASYNC;
        } else {
            self._reserved &= !Self::FN_FLAG_ASYNC;
        }
        self
    }

    #[inline(always)]
    pub const fn is_proc_macro(self) -> bool {
        (self._reserved & Self::FN_FLAG_PROC_MACRO) != 0
    }

    #[inline(always)]
    pub fn set_proc_macro(&mut self, enabled: bool) {
        self.set_fn_flag(Self::FN_FLAG_PROC_MACRO, enabled);
    }

    #[inline(always)]
    pub const fn is_extern_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_EXTERN) != 0
    }

    #[inline(always)]
    pub const fn is_variadic_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_VARIADIC) != 0
    }

    #[inline(always)]
    pub const fn is_no_mangle_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_NO_MANGLE) != 0
    }

    #[inline(always)]
    pub const fn is_exported_fn(self) -> bool {
        (self._reserved & Self::FN_FLAG_EXPORTED) != 0
    }

    #[inline(always)]
    pub fn set_fn_flag(&mut self, flag: u16, enabled: bool) {
        if enabled {
            self._reserved |= flag;
        } else {
            self._reserved &= !flag;
        }
    }

    #[inline(always)]
    pub const fn with_fn_flag(mut self, flag: u16, enabled: bool) -> Self {
        if enabled {
            self._reserved |= flag;
        } else {
            self._reserved &= !flag;
        }
        self
    }
}

const _: () = assert!(std::mem::size_of::<PodExpr>() == 16);
const _: () = assert!(std::mem::size_of::<PodStmt>() == 16);
const _: () = assert!(std::mem::size_of::<Span>() == 8);
const _: () = assert!(std::mem::size_of::<FunctionSignature>() == 64);

#[cfg(test)]
#[path = "tests/pod_ast_tests.rs"]
mod tests;
