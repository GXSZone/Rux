//! # DP1 `core::pod_ast` — Module Interface Contract (`AstTable`) and Deep 16B POD Pool (`PodPool`)
//!
//! Adheres to MIT Axioms 1 & 2 and Ousterhout's Deep Module principle:
//! - Strict layer separation: `AstTable` exposes the module-level declaration contract (`imports`,
//!   `structs`, `enums`, `functions`, `symbols`, and `pod`), whereas `PodPool` hides 100% of the
//!   contiguous 16B SoA backing arrays with zero field pass-through leaks.
//! - Zero-deserialization isomorphism: `PodExpr` (16B) and `PodStmt` (16B) match `.ruxast` OS `mmap` pages bit-for-bit.

use crate::core::cold_meta::AstColdMeta;
pub use crate::core::cold_meta::UnionDef;
pub use crate::core::StructFieldDef;
use crate::core::{
    BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, SymbolInterner, TypeId, TypeKind,
};

const RUXAST_MAGIC: [u8; 8] = *b"RUXAST01";
const RUXAST_HDR_ALIGNED: usize = 48;

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct PodAstHeader {
    magic: [u8; 8],
    expr_count: u32,
    stmt_count: u32,
    exprs_offset: u64,
    stmts_offset: u64,
    spans_offset: u64,
}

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
            ExprView::Binary { op, lhs, rhs } => Self {
                tag: 5,
                sub: op as u8,
                aux: 0,
                a: lhs.0,
                b: rhs.0,
                c: 0,
            },
            ExprView::Borrow { kind, target } => Self {
                tag: 6,
                sub: kind as u8,
                aux: 0,
                a: target.0,
                b: 0,
                c: 0,
            },
            ExprView::BorrowField { kind, base, field } => Self {
                tag: 7,
                sub: kind as u8,
                aux: 0,
                a: base.0,
                b: field.0,
                c: 0,
            },
            ExprView::Deref(t) => Self { tag: 8, sub: 0, aux: 0, a: t.0, b: 0, c: 0 },
            ExprView::FieldAccess { base, field } => {
                Self { tag: 9, sub: 0, aux: 0, a: base.0, b: field.0, c: 0 }
            }
            ExprView::ArrayIndex { base, index } => {
                Self { tag: 10, sub: 0, aux: 0, a: base.0, b: index.0, c: 0 }
            }
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => Self {
                tag: 11,
                sub: 0,
                aux: list_len,
                a: struct_name.0,
                b: list_start,
                c: 0,
            },
            ExprView::ArrayLit {
                list_start,
                list_len,
            } => Self {
                tag: 12,
                sub: 0,
                aux: list_len,
                a: list_start,
                b: 0,
                c: 0,
            },
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => Self {
                tag: 13,
                sub: 0,
                aux: arg_count,
                a: callee.0,
                b: list_start,
                c: 0,
            },
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => Self {
                tag: 14,
                sub: has_else as u8,
                aux: 0,
                a: cond.0,
                b: then_expr.0,
                c: else_expr.0,
            },
            ExprView::ByteStrLit(s) => Self { tag: 15, sub: 0, aux: 0, a: s.0, b: 0, c: 0 },
            ExprView::SliceLen(e) => Self { tag: 16, sub: 0, aux: 0, a: e.0, b: 0, c: 0 },
            ExprView::SliceIndex { base, index } => {
                Self { tag: 17, sub: 0, aux: 0, a: base.0, b: index.0, c: 0 }
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } => Self {
                tag: 18,
                sub: payload_len,
                aux: 0,
                a: enum_name.0,
                b: variant.0,
                c: list_start,
            },
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => Self {
                tag: 19,
                sub: 0,
                aux: arm_count,
                a: scrutinee.0,
                b: arm_start,
                c: 0,
            },
            ExprView::SubSlice { base, start, end } => Self {
                tag: 20,
                sub: 0,
                aux: 0,
                a: base.0,
                b: start.0,
                c: end.0,
            },
            ExprView::Try(inner) => Self {
                tag: 21,
                sub: 0,
                aux: 0,
                a: inner.0,
                b: 0,
                c: 0,
            },
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => Self {
                tag: 22,
                sub: 0,
                aux: stmt_len,
                a: stmt_start,
                b: tail.0,
                c: 0,
            },
            ExprView::Cast { expr, ty } => Self {
                tag: 23,
                sub: 0,
                aux: 0,
                a: expr.0,
                b: ty.0,
                c: 0,
            },
            ExprView::FloatLit { is_f64, pool_idx } => Self {
                tag: 24,
                sub: is_f64 as u8,
                aux: 0,
                a: pool_idx,
                b: 0,
                c: 0,
            },
            ExprView::UnaryNeg(expr) => Self { tag: 30, sub: 0, aux: 0, a: expr.0, b: 0, c: 0 },
            ExprView::UnsafeBlock(b) => Self { tag: 25, sub: 0, aux: 0, a: b.0, b: 0, c: 0 },
            ExprView::RawAddrOf { is_mut, target } => Self {
                tag: 26, sub: is_mut as u8, aux: 0, a: target.0, b: 0, c: 0,
            },
            ExprView::SizeOf(ty) => Self { tag: 28, sub: 0, aux: 0, a: ty.0, b: 0, c: 0 },
            ExprView::AlignOf(ty) => Self { tag: 28, sub: 1, aux: 0, a: ty.0, b: 0, c: 0 },
            ExprView::UnionInit { union_name, field, value } => Self {
                tag: 31, sub: 0, aux: 0, a: union_name.0, b: field.0, c: value.0,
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
            28 => {
                if self.sub == 0 { ExprView::SizeOf(TypeId(self.a)) } else { ExprView::AlignOf(TypeId(self.a)) }
            }
            30 => ExprView::UnaryNeg(ExprId(self.a)),
            31 => ExprView::UnionInit {
                union_name: SymbolId(self.a), field: SymbolId(self.b), value: ExprId(self.c),
            },
            _ => ExprView::Tombstone,
        }
    }

    #[inline(always)]
    fn write_semantic_bytes(self, out: &mut Vec<u8>) {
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
}

impl PodStmt {
    #[inline(always)]
    const fn encode(view: StmtView) -> Self {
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
        }
    }

    #[inline(always)]
    const fn decode(self) -> StmtView {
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
            _ => StmtView::Expr(ExprId(self.a)),
        }
    }

    #[inline(always)]
    fn write_semantic_bytes(self, out: &mut Vec<u8>) {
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
}

/// Deeply encapsulated 16B SoA node pool hiding all backing vectors behind narrow semantic queries.
#[derive(Debug, Clone)]
pub struct PodPool {
    exprs: Vec<PodExpr>,
    expr_spans: Vec<Span>,
    stmts: Vec<PodStmt>,
    stmt_spans: Vec<Span>,
    expr_lists: Vec<ExprId>,
    match_arms: Vec<MatchArm>,
    arm_mut_masks: Vec<u8>,
    arm_ref_masks: Vec<u8>,
}

impl Default for PodPool {
    fn default() -> Self {
        Self {
            exprs: Vec::with_capacity(128),
            expr_spans: Vec::with_capacity(128),
            stmts: Vec::with_capacity(64),
            stmt_spans: Vec::with_capacity(64),
            expr_lists: Vec::with_capacity(32),
            match_arms: Vec::with_capacity(16),
            arm_mut_masks: Vec::with_capacity(16),
            arm_ref_masks: Vec::with_capacity(16),
        }
    }
}

impl PodPool {
    #[inline(always)]
    pub fn push_expr(&mut self, view: ExprView, span: Span) -> ExprId {
        let id = self.exprs.len() as u32;
        self.exprs.push(PodExpr::encode(view));
        self.expr_spans.push(span);
        ExprId(id)
    }

    pub fn push_expr_list(&mut self, items: &[ExprId]) -> (u32, u16) {
        let start = self.expr_lists.len() as u32;
        self.expr_lists.extend_from_slice(items);
        (start, items.len().min(u16::MAX as usize) as u16)
    }

    pub fn push_match_arms(&mut self, arms: &[MatchArm]) -> (u32, u16) {
        let start = self.match_arms.len() as u32;
        self.match_arms.extend_from_slice(arms);
        self.arm_mut_masks.resize(self.match_arms.len(), 0);
        self.arm_ref_masks.resize(self.match_arms.len(), 0);
        (start, arms.len().min(u16::MAX as usize) as u16)
    }

    pub fn push_match_arms_with_muts(&mut self, arms: &[MatchArm], mut_masks: &[u8]) -> (u32, u16) {
        let start = self.match_arms.len() as u32;
        self.match_arms.extend_from_slice(arms);
        for i in 0..arms.len() {
            self.arm_mut_masks.push(mut_masks.get(i).copied().unwrap_or(0));
        }
        self.arm_ref_masks.resize(self.match_arms.len(), 0);
        (start, arms.len().min(u16::MAX as usize) as u16)
    }

    pub fn push_match_arms_with_muts_and_refs(
        &mut self,
        arms: &[MatchArm],
        mut_masks: &[u8],
        ref_masks: &[u8],
    ) -> (u32, u16) {
        let start = self.match_arms.len() as u32;
        self.match_arms.extend_from_slice(arms);
        for i in 0..arms.len() {
            self.arm_mut_masks.push(mut_masks.get(i).copied().unwrap_or(0));
            self.arm_ref_masks.push(ref_masks.get(i).copied().unwrap_or(0));
        }
        (start, arms.len().min(u16::MAX as usize) as u16)
    }

    pub fn push_stmts(&mut self, items: &[(StmtView, Span)]) -> (u32, u32) {
        let start = self.stmts.len() as u32;
        let len = items.len() as u32;
        for &(view, span) in items {
            self.stmts.push(PodStmt::encode(view));
            self.stmt_spans.push(span);
        }
        (start, len)
    }

    #[inline(always)]
    pub fn expr_node(&self, id: ExprId) -> Option<(ExprView, Span)> {
        let idx = id.0 as usize;
        let pod = *self.exprs.get(idx)?;
        Some((pod.decode(), self.expr_spans[idx]))
    }

    #[inline(always)]
    pub fn expr_list(&self, start: u32, len: u16) -> &[ExprId] {
        let s = start as usize;
        let e = (s + len as usize).min(self.expr_lists.len());
        &self.expr_lists[s..e]
    }

    #[inline(always)]
    pub fn match_arms(&self, start: u32, len: u16) -> &[MatchArm] {
        let s = start as usize;
        let e = (s + len as usize).min(self.match_arms.len());
        &self.match_arms[s..e]
    }

    #[inline(always)]
    pub fn match_arm_mut_masks(&self, start: u32, len: u16) -> &[u8] {
        let s = start as usize;
        let e = (s + len as usize).min(self.arm_mut_masks.len());
        if s >= e {
            &[]
        } else {
            &self.arm_mut_masks[s..e]
        }
    }

    #[inline(always)]
    pub fn match_arm_ref_masks(&self, start: u32, len: u16) -> &[u8] {
        let s = start as usize;
        let e = (s + len as usize).min(self.arm_ref_masks.len());
        if s >= e {
            &[]
        } else {
            &self.arm_ref_masks[s..e]
        }
    }

    #[inline(always)]
    pub fn stmt_node(&self, id: StmtId) -> Option<(StmtView, Span)> {
        let idx = id.0 as usize;
        let pod = *self.stmts.get(idx)?;
        Some((pod.decode(), self.stmt_spans[idx]))
    }

    /// Returns `(expr_count, stmt_count, pod_heap_bytes)`; shrinks and reclaims body buffers when `reclaim_bodies` is true.
    pub fn govern_memory(&mut self, reclaim_bodies: bool) -> (usize, usize, usize) {
        let before = self.heap_bytes();
        if reclaim_bodies {
            self.exprs.clear();
            self.exprs.shrink_to_fit();
            self.expr_spans.clear();
            self.expr_spans.shrink_to_fit();
            self.stmts.clear();
            self.stmts.shrink_to_fit();
            self.stmt_spans.clear();
            self.stmt_spans.shrink_to_fit();
            self.expr_lists.clear();
            self.expr_lists.shrink_to_fit();
            self.match_arms.clear();
            self.match_arms.shrink_to_fit();
            self.arm_mut_masks.clear();
            self.arm_mut_masks.shrink_to_fit();
            self.arm_ref_masks.clear();
            self.arm_ref_masks.shrink_to_fit();
            let after = self.heap_bytes();
            return (0, 0, before.saturating_sub(after));
        }
        (self.exprs.len(), self.stmts.len(), before)
    }

    #[inline]
    pub fn footprint(&self) -> (usize, usize, usize) {
        (self.exprs.len(), self.stmts.len(), self.heap_bytes())
    }

    fn heap_bytes(&self) -> usize {
        self.exprs.capacity() * std::mem::size_of::<PodExpr>()
            + self.expr_spans.capacity() * std::mem::size_of::<Span>()
            + self.stmts.capacity() * std::mem::size_of::<PodStmt>()
            + self.stmt_spans.capacity() * std::mem::size_of::<Span>()
            + self.expr_lists.capacity() * std::mem::size_of::<ExprId>()
            + self.match_arms.capacity() * std::mem::size_of::<MatchArm>()
            + self.arm_mut_masks.capacity()
            + self.arm_ref_masks.capacity()
    }

    pub(super) fn append_semantic_stream(&self, out: &mut Vec<u8>) {
        for &pod in &self.exprs {
            pod.write_semantic_bytes(out);
        }
        for &st in &self.stmts {
            st.write_semantic_bytes(out);
        }
        for (idx, arm) in self.match_arms.iter().enumerate() {
            out.extend_from_slice(&arm.enum_name.0.to_le_bytes());
            out.extend_from_slice(&arm.variant_name.0.to_le_bytes());
            out.push(u8::from(arm.is_wildcard));
            out.push(self.arm_mut_masks.get(idx).copied().unwrap_or(0));
            out.push(self.arm_ref_masks.get(idx).copied().unwrap_or(0));
            out.extend_from_slice(&arm.body.0.to_le_bytes());
        }
    }

    pub(in crate::core) fn encode_ruxast_snapshot(&self) -> Vec<u8> {
        let expr_bytes_len = self.exprs.len() * std::mem::size_of::<PodExpr>();
        let stmt_bytes_len = self.stmts.len() * std::mem::size_of::<PodStmt>();
        let span_bytes_len = self.expr_spans.len() * std::mem::size_of::<Span>();

        let exprs_offset = RUXAST_HDR_ALIGNED as u64;
        let stmts_offset = exprs_offset + expr_bytes_len as u64;
        let spans_offset = stmts_offset + stmt_bytes_len as u64;
        let total_len = spans_offset as usize + span_bytes_len;

        let header = PodAstHeader {
            magic: RUXAST_MAGIC,
            expr_count: self.exprs.len() as u32,
            stmt_count: self.stmts.len() as u32,
            exprs_offset,
            stmts_offset,
            spans_offset,
        };

        let mut buf = vec![0u8; total_len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&header as *const PodAstHeader) as *const u8,
                buf.as_mut_ptr(),
                std::mem::size_of::<PodAstHeader>(),
            );
            if expr_bytes_len > 0 {
                std::ptr::copy_nonoverlapping(
                    self.exprs.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(exprs_offset as usize),
                    expr_bytes_len,
                );
            }
            if stmt_bytes_len > 0 {
                std::ptr::copy_nonoverlapping(
                    self.stmts.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(stmts_offset as usize),
                    stmt_bytes_len,
                );
            }
            if span_bytes_len > 0 {
                std::ptr::copy_nonoverlapping(
                    self.expr_spans.as_ptr() as *const u8,
                    buf.as_mut_ptr().add(spans_offset as usize),
                    span_bytes_len,
                );
            }
        }
        buf
    }
}

pub fn validate_ruxast_bytes(raw: &[u8]) -> Result<(), String> {
    if raw.len() < RUXAST_HDR_ALIGNED {
        return Err("Truncated .ruxast header".into());
    }
    let header: PodAstHeader =
        unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const PodAstHeader) };
    if header.magic != RUXAST_MAGIC {
        return Err("Invalid .ruxast magic".into());
    }
    let min_off = RUXAST_HDR_ALIGNED as u64;
    if header.exprs_offset < min_off
        || header.stmts_offset < header.exprs_offset
        || header.spans_offset < header.stmts_offset
    {
        return Err("Non-monotonic .ruxast section offsets".into());
    }
    let raw_len = raw.len() as u64;
    let expr_bytes = (header.expr_count as u64)
        .checked_mul(std::mem::size_of::<PodExpr>() as u64)
        .ok_or_else(|| "Overflow in .ruxast expr section size".to_string())?;
    let stmt_bytes = (header.stmt_count as u64)
        .checked_mul(std::mem::size_of::<PodStmt>() as u64)
        .ok_or_else(|| "Overflow in .ruxast stmt section size".to_string())?;
    let span_bytes = (header.expr_count as u64)
        .checked_mul(std::mem::size_of::<Span>() as u64)
        .ok_or_else(|| "Overflow in .ruxast span section size".to_string())?;

    let exprs_end = header
        .exprs_offset
        .checked_add(expr_bytes)
        .ok_or_else(|| "Overflow in .ruxast exprs_end".to_string())?;
    let stmts_end = header
        .stmts_offset
        .checked_add(stmt_bytes)
        .ok_or_else(|| "Overflow in .ruxast stmts_end".to_string())?;
    let spans_end = header
        .spans_offset
        .checked_add(span_bytes)
        .ok_or_else(|| "Overflow in .ruxast spans_end".to_string())?;

    if exprs_end > header.stmts_offset
        || stmts_end > header.spans_offset
        || exprs_end > raw_len
        || stmts_end > raw_len
        || spans_end > raw_len
    {
        return Err("Out-of-bounds .ruxast section extent".into());
    }
    Ok(())
}

pub(in crate::core) fn read_mapped_expr(raw: &[u8], id: ExprId) -> Option<(ExprView, Span)> {
    if raw.len() < std::mem::size_of::<PodAstHeader>() {
        return None;
    }
    let header: PodAstHeader =
        unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const PodAstHeader) };
    let idx = usize::try_from(id.0).ok()?;
    let expr_count = usize::try_from(header.expr_count).ok()?;
    if idx >= expr_count {
        return None;
    }
    let exprs_offset = usize::try_from(header.exprs_offset).ok()?;
    let spans_offset = usize::try_from(header.spans_offset).ok()?;
    let expr_off = exprs_offset.checked_add(idx.checked_mul(std::mem::size_of::<PodExpr>())?)?;
    let span_off = spans_offset.checked_add(idx.checked_mul(std::mem::size_of::<Span>())?)?;
    if expr_off.checked_add(std::mem::size_of::<PodExpr>())? > raw.len()
        || span_off.checked_add(std::mem::size_of::<Span>())? > raw.len()
    {
        return None;
    }
    unsafe {
        let pod = std::ptr::read_unaligned(raw.as_ptr().add(expr_off) as *const PodExpr);
        let span = std::ptr::read_unaligned(raw.as_ptr().add(span_off) as *const Span);
        Some((pod.decode(), span))
    }
}

pub(in crate::core) fn read_mapped_stmt(raw: &[u8], id: StmtId) -> Option<StmtView> {
    if raw.len() < std::mem::size_of::<PodAstHeader>() {
        return None;
    }
    let header: PodAstHeader =
        unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const PodAstHeader) };
    let idx = usize::try_from(id.0).ok()?;
    let stmt_count = usize::try_from(header.stmt_count).ok()?;
    if idx >= stmt_count {
        return None;
    }
    let stmts_offset = usize::try_from(header.stmts_offset).ok()?;
    let off = stmts_offset.checked_add(idx.checked_mul(std::mem::size_of::<PodStmt>())?)?;
    if off.checked_add(std::mem::size_of::<PodStmt>())? > raw.len() {
        return None;
    }
    let pod: PodStmt = unsafe { std::ptr::read_unaligned(raw.as_ptr().add(off) as *const PodStmt) };
    Some(pod.decode())
}

/// Module-level compilation unit holding public declaration contracts (`imports`, `structs`, `enums`, `functions`, `symbols`) and deep body storage (`pod`).
#[derive(Debug, Default, Clone)]
pub struct AstTable {
    pub imports: Vec<ImportDecl>,
    pub constants: Vec<ConstDef>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub traits: Vec<TraitDef>,
    pub trait_impls: Vec<TraitImplDef>,
    pub functions: Vec<FunctionDef>,
    pub symbols: SymbolInterner,
    pub pod: PodPool,
    pub fn_attrs: Vec<FnAttrFlags>,
    pub struct_has_drop: Vec<bool>,
    pub struct_field_borrows: Vec<Vec<Option<BorrowKind>>>,
    pub fn_param_borrows: Vec<Vec<Option<BorrowKind>>>,
    pub fn_param_muts: Vec<Vec<bool>>,
    pub fn_ret_borrows: Vec<Option<BorrowKind>>,
    pub cold: AstColdMeta,
}

impl AstTable {
    #[inline]
    pub fn intern_float_const(&mut self, bits: u64) -> u32 {
        self.cold.intern_float(bits)
    }

    #[inline]
    pub fn float_const_bits(&self, pool_idx: u32) -> Option<u64> {
        self.cold.float_bits(pool_idx)
    }

    #[inline]
    pub fn fn_attrs(&self, fn_idx: usize) -> FnAttrFlags {
        self.fn_attrs.get(fn_idx).copied().unwrap_or_default()
    }

    #[inline]
    pub fn is_test_fn(&self, fn_idx: usize) -> bool {
        self.fn_attrs(fn_idx).is_test
    }

    #[inline]
    pub fn is_cfg_test_fn(&self, fn_idx: usize) -> bool {
        self.fn_attrs(fn_idx).is_cfg_test
    }

    pub fn set_fn_attrs(&mut self, fn_idx: usize, attrs: FnAttrFlags) {
        if self.fn_attrs.len() <= fn_idx {
            self.fn_attrs.resize(fn_idx + 1, FnAttrFlags::default());
        }
        self.fn_attrs[fn_idx] = attrs;
    }

    #[inline]
    pub fn param_borrow(&self, fn_idx: usize, param_idx: usize) -> Option<BorrowKind> {
        self.fn_param_borrows
            .get(fn_idx)
            .and_then(|v| v.get(param_idx))
            .copied()
            .flatten()
    }

    pub fn set_fn_param_borrows(&mut self, fn_idx: usize, borrows: Vec<Option<BorrowKind>>) {
        if self.fn_param_borrows.len() <= fn_idx {
            self.fn_param_borrows.resize_with(fn_idx + 1, Vec::new);
        }
        self.fn_param_borrows[fn_idx] = borrows;
    }

    #[inline]
    pub fn param_is_mut(&self, fn_idx: usize, param_idx: usize) -> Option<bool> {
        self.fn_param_muts
            .get(fn_idx)
            .and_then(|v| v.get(param_idx))
            .copied()
    }

    pub fn set_fn_param_muts(&mut self, fn_idx: usize, muts: Vec<bool>) {
        if self.fn_param_muts.len() <= fn_idx {
            self.fn_param_muts.resize_with(fn_idx + 1, Vec::new);
        }
        self.fn_param_muts[fn_idx] = muts;
    }

    #[inline]
    pub fn ret_borrow(&self, fn_idx: usize) -> Option<BorrowKind> {
        self.fn_ret_borrows.get(fn_idx).copied().flatten()
    }

    pub fn set_fn_ret_borrow(&mut self, fn_idx: usize, borrow: Option<BorrowKind>) {
        if self.fn_ret_borrows.len() <= fn_idx {
            self.fn_ret_borrows.resize(fn_idx + 1, None);
        }
        self.fn_ret_borrows[fn_idx] = borrow;
    }

    #[inline]
    pub fn struct_has_drop(&self, struct_idx: usize) -> bool {
        self.struct_has_drop.get(struct_idx).copied().unwrap_or(false)
    }

    pub fn set_struct_has_drop(&mut self, struct_idx: usize, has_drop: bool) {
        if self.struct_has_drop.len() <= struct_idx {
            self.struct_has_drop.resize(struct_idx + 1, false);
        }
        self.struct_has_drop[struct_idx] = has_drop;
    }

    #[inline]
    pub fn struct_field_borrow(&self, struct_idx: usize, field_idx: usize) -> Option<BorrowKind> {
        self.struct_field_borrows
            .get(struct_idx)
            .and_then(|v| v.get(field_idx))
            .copied()
            .flatten()
    }

    pub fn set_struct_field_borrows(
        &mut self,
        struct_idx: usize,
        borrows: Vec<Option<BorrowKind>>,
    ) {
        if self.struct_field_borrows.len() <= struct_idx {
            self.struct_field_borrows.resize_with(struct_idx + 1, Vec::new);
        }
        self.struct_field_borrows[struct_idx] = borrows;
    }

    #[inline]
    pub fn struct_repr(&self, struct_idx: usize) -> crate::core::layout::ReprSpec {
        self.cold.struct_repr(struct_idx)
    }

    #[inline]
    pub fn set_struct_repr(&mut self, struct_idx: usize, repr: crate::core::layout::ReprSpec) {
        self.cold.set_struct_repr(struct_idx, repr);
    }

    #[inline]
    pub fn enum_repr(&self, enum_idx: usize) -> crate::core::layout::ReprSpec {
        self.cold.enum_repr(enum_idx)
    }

    #[inline]
    pub fn set_enum_repr(&mut self, enum_idx: usize, repr: crate::core::layout::ReprSpec) {
        self.cold.set_enum_repr(enum_idx, repr);
    }

    #[inline]
    pub fn fn_is_unsafe(&self, fn_idx: usize) -> bool {
        self.cold.fn_is_unsafe(fn_idx)
    }

    #[inline]
    pub fn set_fn_unsafe(&mut self, fn_idx: usize, is_unsafe: bool) {
        self.cold.set_fn_unsafe(fn_idx, is_unsafe);
    }

    #[inline]
    pub fn union_def(&self, union_idx: usize) -> Option<&UnionDef> {
        self.cold.union_def(union_idx)
    }

    #[inline]
    pub fn push_union(&mut self, def: UnionDef) -> usize {
        self.cold.push_union(def)
    }

    #[inline]
    pub fn find_union_by_name(&self, name: SymbolId) -> Option<usize> {
        self.cold.find_union_index(name)
    }

    pub fn format_type(&self, ty: TypeId) -> String {
        let stripped = ty.strip_ref();
        if stripped != ty {
            let pfx = match ty.borrow_kind() {
                Some(BorrowKind::Mutable) => "&mut ",
                _ => "&",
            };
            return format!("{}{}", pfx, self.format_type(stripped));
        }
        match ty.classify() {
            TypeKind::Struct(idx) => self
                .structs
                .get(idx)
                .map(|def| self.symbols.resolve(def.name).to_string())
                .unwrap_or_else(|| "Struct".to_string()),
            TypeKind::Enum(idx) => self
                .enums
                .get(idx)
                .map(|def| self.symbols.resolve(def.name).to_string())
                .unwrap_or_else(|| "Enum".to_string()),
            TypeKind::Union(idx) => self
                .union_def(idx)
                .map(|def| self.symbols.resolve(def.name).to_string())
                .unwrap_or_else(|| "Union".to_string()),
            TypeKind::ArrayI32(len) => format!("[i32; {}]", len),
            TypeKind::Array(elem, len) => format!("[{}; {}]", self.format_type(elem), len),
            TypeKind::Vec(elem) => format!("Vec<{}>", self.format_type(elem)),
            TypeKind::Map(k, v) => format!("HashMap<{}, {}>", self.format_type(k), self.format_type(v)),
            TypeKind::RawPtr { inner, mutable } => format!(
                "{}{}",
                if mutable { "*mut " } else { "*const " },
                self.format_type(inner)
            ),
            TypeKind::Primitive(label) => label.to_string(),
        }
    }
}

#[cfg(test)]
#[path = "pod_ast_tests.rs"]
mod tests;
