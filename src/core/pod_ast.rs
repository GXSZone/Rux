//! # DP1 `core::pod_ast` — Module Interface Contract (`AstTable`) and Deep 16B POD Pool (`PodPool`)
//!
//! Adheres to MIT Axioms 1 & 2 and Ousterhout's Deep Module principle:
//! - Strict layer separation: `AstTable` exposes the module-level declaration contract (`imports`,
//!   `structs`, `enums`, `functions`, `symbols`, and `pod`), whereas `PodPool` hides 100% of the
//!   contiguous 16B SoA backing arrays with zero field pass-through leaks.
//! - Zero-deserialization isomorphism: `PodExpr` (16B) and `PodStmt` (16B) match `.ruxast` OS `mmap` pages bit-for-bit.

use crate::core::hash::fnv1a_64;
use crate::core::{
    BinaryOp, BorrowKind, ExprId, Span, StmtId, SymbolId, SymbolInterner, TypeId, TypeKind,
};
use std::collections::HashSet;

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
                tag: 14,
                flags: 0,
                aux: 0,
                a: target_expr.0,
                b: value.0,
                c: 0,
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
pub struct StructFieldDef {
    pub name: SymbolId,
    pub ty: TypeId,
    pub offset_bytes: u32,
    pub slot_index: u32,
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

    fn append_semantic_stream(&self, out: &mut Vec<u8>) {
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
}

impl AstTable {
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
            TypeKind::ArrayI32(len) => format!("[i32; {}]", len),
            TypeKind::Array(elem, len) => format!("[{}; {}]", self.format_type(elem), len),
            TypeKind::Vec(elem) => format!("Vec<{}>", self.format_type(elem)),
            TypeKind::Map(k, v) => format!("HashMap<{}, {}>", self.format_type(k), self.format_type(v)),
            TypeKind::Primitive(label) => label.to_string(),
        }
    }

    #[inline]
    fn write_sym_bytes(&self, buf: &mut Vec<u8>, sym: SymbolId) {
        let s = self.symbols.resolve(sym).as_bytes();
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s);
    }

    fn write_import_bytes(&self, buf: &mut Vec<u8>, imp: &ImportDecl) {
        self.write_sym_bytes(buf, imp.module_name);
        if let Some(item) = imp.item_name {
            buf.push(1);
            self.write_sym_bytes(buf, item);
        } else {
            buf.push(0);
        }
    }

    fn write_trait_bytes(&self, buf: &mut Vec<u8>, tdef: &TraitDef) {
        self.write_sym_bytes(buf, tdef.name);
        buf.extend_from_slice(&(tdef.required_methods.len() as u32).to_le_bytes());
        for &m in &tdef.required_methods {
            self.write_sym_bytes(buf, m);
        }
    }

    fn write_trait_impl_bytes(&self, buf: &mut Vec<u8>, impl_def: &TraitImplDef) {
        self.write_sym_bytes(buf, impl_def.trait_name);
        self.write_sym_bytes(buf, impl_def.struct_name);
        buf.extend_from_slice(&(impl_def.implemented_methods.len() as u32).to_le_bytes());
        for &m in &impl_def.implemented_methods {
            self.write_sym_bytes(buf, m);
        }
    }

    /// Computes a 64-bit fingerprint of exported declarations (excluding function bodies) for cross-module Salsa early cutoff.
    pub fn interface_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(256);
        buf.push(b'I');
        for imp in &self.imports {
            self.write_import_bytes(&mut buf, imp);
        }
        buf.push(b'C');
        for cdef in &self.constants {
            self.write_sym_bytes(&mut buf, cdef.name);
            buf.extend_from_slice(&cdef.value.to_le_bytes());
        }
        buf.push(b'S');
        for (idx, sdef) in self.structs.iter().enumerate() {
            self.write_struct_bytes(&mut buf, sdef);
            buf.push(u8::from(self.struct_has_drop(idx)));
            for fi in 0..sdef.fields.len() {
                let bcode = match self.struct_field_borrow(idx, fi) {
                    Some(BorrowKind::Shared) => 1u8,
                    Some(BorrowKind::Mutable) => 2u8,
                    None => 0u8,
                };
                buf.push(bcode);
            }
        }
        buf.push(b'E');
        for edef in &self.enums {
            self.write_enum_bytes(&mut buf, edef);
        }
        buf.push(b'T');
        for tdef in &self.traits {
            self.write_trait_bytes(&mut buf, tdef);
        }
        buf.push(b'P');
        for impl_def in &self.trait_impls {
            self.write_trait_impl_bytes(&mut buf, impl_def);
        }
        buf.push(b'F');
        for (idx, func) in self.functions.iter().enumerate() {
            self.write_fn_header_bytes(&mut buf, idx, func, self.fn_attrs(idx));
        }
        fnv1a_64(&buf)
    }

    /// Computes a position-independent 64B cache-line `FunctionSignature` for single-function or whole-module early cutoff.
    pub fn signature(&self, scope_name: &str, target_fn: Option<&FunctionDef>) -> FunctionSignature {
        if let Some(func) = target_fn {
            return self.compute_single_fn_signature(func);
        }
        if self.functions.is_empty() {
            self.compute_scope_signature(scope_name)
        } else {
            self.compute_module_signature()
        }
    }

    fn compute_module_signature(&self) -> FunctionSignature {
        let first_fn = &self.functions[0];
        let mut sig = self.compute_single_fn_signature(first_fn);
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(&self.interface_hash().to_le_bytes());

        let mut all_stmts = HashSet::new();
        let mut all_exprs = HashSet::new();
        let mut max_span_end = first_fn.span.end;
        for (idx, func) in self.functions.iter().enumerate() {
            max_span_end = max_span_end.max(func.span.end);
            self.write_fn_header_bytes(&mut buf, idx, func, self.fn_attrs(idx));
            let mut fn_stmts = HashSet::new();
            let mut fn_exprs = HashSet::new();
            self.hash_fn_stmts(
                func.stmt_start,
                func.stmt_len,
                &mut fn_stmts,
                &mut fn_exprs,
                &mut buf,
            );
            all_stmts.extend(fn_stmts);
            all_exprs.extend(fn_exprs);
        }

        sig.semantic_hash = fnv1a_64(&buf);
        sig.expr_count = all_exprs.len() as u32;
        sig.stmt_count = all_stmts.len() as u32;
        sig.span_end = max_span_end;
        sig
    }

    fn compute_scope_signature(&self, scope_name: &str) -> FunctionSignature {
        let mut sig = FunctionSignature {
            name_hash: fnv1a_64(scope_name.as_bytes()),
            semantic_hash: 0,
            return_ty: 0,
            param_types: [0; 4],
            expr_count: 0,
            stmt_count: 0,
            span_start: 0,
            span_end: 0,
            param_count: 0,
            is_generic: 0,
            self_read_mask: 0,
            self_write_mask: 0,
            extra_param_digest: 0,
            _reserved: 0,
        };
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(scope_name.as_bytes());
        buf.extend_from_slice(&self.interface_hash().to_le_bytes());
        self.pod.append_semantic_stream(&mut buf);
        let (expr_cnt, stmt_cnt, _) = self.pod.footprint();
        let span_end = self
            .structs
            .last()
            .map(|s| s.span.end)
            .or_else(|| self.enums.last().map(|e| e.span.end))
            .unwrap_or(0);
        sig.semantic_hash = fnv1a_64(&buf);
        sig.expr_count = expr_cnt as u32;
        sig.stmt_count = stmt_cnt as u32;
        sig.span_end = span_end;
        sig
    }

    fn hash_fn_expr(
        &self,
        root_expr: ExprId,
        visited_stmts: &mut HashSet<u32>,
        visited_exprs: &mut HashSet<u32>,
        out: &mut Vec<u8>,
    ) {
        enum HashWork {
            Expr(ExprId),
            MatchArmMeta {
                enum_name: SymbolId,
                variant_name: SymbolId,
                is_wildcard: bool,
                binding_count: u8,
                mut_mask: u8,
                ref_mask: u8,
                bindings: [SymbolId; MAX_MATCH_BINDINGS],
                body: ExprId,
            },
        }

        let mut stack = Vec::with_capacity(16);
        stack.push(HashWork::Expr(root_expr));
        while let Some(item) = stack.pop() {
            let expr_id = match item {
                HashWork::Expr(eid) => eid,
                HashWork::MatchArmMeta {
                    enum_name,
                    variant_name,
                    is_wildcard,
                    binding_count,
                    mut_mask,
                    ref_mask,
                    bindings,
                    body,
                } => {
                    self.write_sym_bytes(out, enum_name);
                    self.write_sym_bytes(out, variant_name);
                    out.push(u8::from(is_wildcard));
                    out.push(binding_count);
                    out.push(mut_mask);
                    out.push(ref_mask);
                    for i in 0..(binding_count as usize).min(MAX_MATCH_BINDINGS) {
                        if bindings[i] == SymbolId::NONE {
                            out.push(0);
                        } else {
                            out.push(1);
                            self.write_sym_bytes(out, bindings[i]);
                        }
                    }
                    stack.push(HashWork::Expr(body));
                    continue;
                }
            };
            if expr_id == ExprId::NONE {
                out.push(0xFF);
                continue;
            }
            let Some((view, _)) = self.pod.expr_node(expr_id) else {
                out.push(0xFE);
                continue;
            };
            visited_exprs.insert(expr_id.0);
            match view {
                ExprView::Tombstone => out.push(0),
                ExprView::IntLit(v) => {
                    out.push(1);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                ExprView::BoolLit(v) => {
                    out.push(2);
                    out.push(u8::from(v));
                }
                ExprView::StrLit(s) => {
                    out.push(3);
                    self.write_sym_bytes(out, s);
                }
                ExprView::Var(s) => {
                    out.push(4);
                    self.write_sym_bytes(out, s);
                }
                ExprView::Binary { op, lhs, rhs } => {
                    out.push(5);
                    out.push(op as u8);
                    stack.push(HashWork::Expr(rhs));
                    stack.push(HashWork::Expr(lhs));
                }
                ExprView::Borrow { kind, target } => {
                    out.push(6);
                    out.push(kind as u8);
                    self.write_sym_bytes(out, target);
                }
                ExprView::BorrowField { kind, base, field } => {
                    out.push(7);
                    out.push(kind as u8);
                    self.write_sym_bytes(out, base);
                    self.write_sym_bytes(out, field);
                }
                ExprView::Deref(inner) => {
                    out.push(8);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::FieldAccess { base, field } => {
                    out.push(9);
                    self.write_sym_bytes(out, field);
                    stack.push(HashWork::Expr(base));
                }
                ExprView::ArrayIndex { base, index } => {
                    out.push(10);
                    self.write_sym_bytes(out, base);
                    stack.push(HashWork::Expr(index));
                }
                ExprView::StructInit {
                    struct_name,
                    list_start,
                    list_len,
                } => {
                    out.push(11);
                    self.write_sym_bytes(out, struct_name);
                    let items = self.pod.expr_list(list_start, list_len);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::ArrayLit {
                    list_start,
                    list_len,
                } => {
                    out.push(12);
                    let items = self.pod.expr_list(list_start, list_len);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                } => {
                    out.push(13);
                    self.write_sym_bytes(out, callee);
                    let items = self.pod.expr_list(list_start, arg_count);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::If {
                    cond,
                    then_expr,
                    else_expr,
                    has_else,
                } => {
                    out.push(14);
                    out.push(u8::from(has_else));
                    if has_else {
                        stack.push(HashWork::Expr(else_expr));
                    }
                    stack.push(HashWork::Expr(then_expr));
                    stack.push(HashWork::Expr(cond));
                }
                ExprView::ByteStrLit(s) => {
                    out.push(15);
                    self.write_sym_bytes(out, s);
                }
                ExprView::SliceLen(inner) => {
                    out.push(16);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::SliceIndex { base, index } => {
                    out.push(17);
                    stack.push(HashWork::Expr(index));
                    stack.push(HashWork::Expr(base));
                }
                ExprView::EnumInit {
                    enum_name,
                    variant,
                    list_start,
                    payload_len,
                } => {
                    out.push(18);
                    self.write_sym_bytes(out, enum_name);
                    self.write_sym_bytes(out, variant);
                    let items = self.pod.expr_list(list_start, payload_len as u16);
                    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                    for &sub in items.iter().rev() {
                        stack.push(HashWork::Expr(sub));
                    }
                }
                ExprView::Match {
                    scrutinee,
                    arm_start,
                    arm_count,
                } => {
                    out.push(19);
                    let arms = self.pod.match_arms(arm_start, arm_count);
                    let arm_muts = self.pod.match_arm_mut_masks(arm_start, arm_count);
                    let arm_refs = self.pod.match_arm_ref_masks(arm_start, arm_count);
                    out.extend_from_slice(&(arms.len() as u32).to_le_bytes());
                    for (idx, arm) in arms.iter().enumerate().rev() {
                        stack.push(HashWork::MatchArmMeta {
                            enum_name: arm.enum_name,
                            variant_name: arm.variant_name,
                            is_wildcard: arm.is_wildcard,
                            binding_count: arm.binding_count,
                            mut_mask: arm_muts.get(idx).copied().unwrap_or(0),
                            ref_mask: arm_refs.get(idx).copied().unwrap_or(0),
                            bindings: arm.bindings,
                            body: arm.body,
                        });
                    }
                    stack.push(HashWork::Expr(scrutinee));
                }
                ExprView::SubSlice { base, start, end } => {
                    out.push(20);
                    stack.push(HashWork::Expr(end));
                    stack.push(HashWork::Expr(start));
                    stack.push(HashWork::Expr(base));
                }
                ExprView::Try(inner) => {
                    out.push(21);
                    stack.push(HashWork::Expr(inner));
                }
                ExprView::Block {
                    stmt_start,
                    stmt_len,
                    tail,
                } => {
                    out.push(22);
                    self.hash_fn_stmts(
                        stmt_start,
                        stmt_len as u32,
                        visited_stmts,
                        visited_exprs,
                        out,
                    );
                    stack.push(HashWork::Expr(tail));
                }
            }
        }
    }

    fn hash_fn_stmts(
        &self,
        start: u32,
        len: u32,
        visited_stmts: &mut HashSet<u32>,
        visited_exprs: &mut HashSet<u32>,
        out: &mut Vec<u8>,
    ) {
        enum StmtHashWork {
            Slice { start: u32, len: u32 },
            SliceIter { cur: u32, remaining: u32 },
        }

        let mut stack = vec![StmtHashWork::Slice { start, len }];
        while let Some(work) = stack.pop() {
            match work {
                StmtHashWork::Slice { start, len } => {
                    out.extend_from_slice(&len.to_le_bytes());
                    if len > 0 {
                        stack.push(StmtHashWork::SliceIter {
                            cur: start,
                            remaining: len,
                        });
                    }
                }
                StmtHashWork::SliceIter { cur, remaining } => {
                    let Some((stmt, _)) = self.pod.stmt_node(StmtId(cur)) else {
                        continue;
                    };
                    if remaining > 1 {
                        stack.push(StmtHashWork::SliceIter {
                            cur: cur.saturating_add(1),
                            remaining: remaining - 1,
                        });
                    }
                    if !visited_stmts.insert(cur) {
                        continue;
                    }
                    match stmt {
                        StmtView::Let { name, mutable, ty, init } => {
                            out.push(1);
                            out.push(u8::from(mutable));
                            out.extend_from_slice(&ty.0.to_le_bytes());
                            self.write_sym_bytes(out, name);
                            self.hash_fn_expr(init, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Assign { target, value } => {
                            out.push(2);
                            self.write_sym_bytes(out, target);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::FieldAssign { base, field, value } => {
                            out.push(3);
                            self.write_sym_bytes(out, base);
                            self.write_sym_bytes(out, field);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::IndexAssign { base, index, value } => {
                            out.push(4);
                            self.write_sym_bytes(out, base);
                            self.hash_fn_expr(index, visited_stmts, visited_exprs, out);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::DerefAssign { target, value } => {
                            out.push(5);
                            self.write_sym_bytes(out, target);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Move { source, dest } => {
                            out.push(6);
                            self.write_sym_bytes(out, source);
                            self.write_sym_bytes(out, dest);
                        }
                        StmtView::While { cond, body_start, body_len } => {
                            out.push(7);
                            self.hash_fn_expr(cond, visited_stmts, visited_exprs, out);
                            stack.push(StmtHashWork::Slice {
                                start: body_start,
                                len: body_len,
                            });
                        }
                        StmtView::IfStmt { cond, then_start, then_len, else_len } => {
                            out.push(8);
                            self.hash_fn_expr(cond, visited_stmts, visited_exprs, out);
                            if else_len > 0 {
                                stack.push(StmtHashWork::Slice {
                                    start: then_start.saturating_add(then_len as u32),
                                    len: else_len as u32,
                                });
                            }
                            stack.push(StmtHashWork::Slice {
                                start: then_start,
                                len: then_len as u32,
                            });
                        }
                        StmtView::Print { value, newline } => {
                            out.push(9);
                            out.push(u8::from(newline));
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Return(e) => {
                            out.push(10);
                            self.hash_fn_expr(e, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Expr(e) => {
                            out.push(11);
                            self.hash_fn_expr(e, visited_stmts, visited_exprs, out);
                        }
                        StmtView::Break => out.push(12),
                        StmtView::Continue => out.push(13),
                        StmtView::PathFieldAssign { target_expr, value } => {
                            out.push(14);
                            self.hash_fn_expr(target_expr, visited_stmts, visited_exprs, out);
                            self.hash_fn_expr(value, visited_stmts, visited_exprs, out);
                        }
                    }
                }
            }
        }
    }

    fn compute_single_fn_signature(&self, func: &FunctionDef) -> FunctionSignature {
        let name_str = self.symbols.resolve(func.name);
        let fn_idx = self
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .or_else(|| {
                self.functions.iter().position(|f| {
                    f.name == func.name
                        && f.stmt_start == func.stmt_start
                        && f.stmt_len == func.stmt_len
                })
            });
        let attrs = fn_idx.map(|i| self.fn_attrs(i)).unwrap_or_default();

        let mut buf = Vec::with_capacity((func.stmt_len as usize) * 32 + 64);
        self.write_fn_header_bytes(&mut buf, fn_idx.unwrap_or(usize::MAX), func, attrs);
        let mut visited_stmts = HashSet::new();
        let mut visited_exprs = HashSet::new();
        self.hash_fn_stmts(
            func.stmt_start,
            func.stmt_len,
            &mut visited_stmts,
            &mut visited_exprs,
            &mut buf,
        );

        let mut param_types = [0u32; 4];
        for (i, &(_, ty)) in func.params.iter().take(4).enumerate() {
            param_types[i] = ty.0;
        }
        let mut extra_hash = 0x811c_9dc5u32;
        for &(_, ty) in func.params.iter().skip(4) {
            extra_hash = extra_hash.wrapping_mul(16777619) ^ ty.0;
        }
        let fn_flags = u16::from(attrs.is_test) | (u16::from(attrs.is_cfg_test) << 1);
        FunctionSignature {
            name_hash: fnv1a_64(name_str.as_bytes()),
            semantic_hash: fnv1a_64(&buf),
            return_ty: func.return_ty.0,
            param_types,
            expr_count: visited_exprs.len() as u32,
            stmt_count: visited_stmts.len() as u32,
            span_start: func.span.start,
            span_end: func.span.end,
            param_count: func.params.len().min(255) as u8,
            is_generic: u8::from(func.is_generic),
            self_read_mask: func.self_read_mask,
            self_write_mask: func.self_write_mask,
            extra_param_digest: if func.params.len() > 4 { extra_hash } else { 0 },
            _reserved: fn_flags,
        }
    }

    fn write_fn_header_bytes(
        &self,
        out: &mut Vec<u8>,
        fn_idx: usize,
        func: &FunctionDef,
        attrs: FnAttrFlags,
    ) {
        self.write_sym_bytes(out, func.name);
        out.extend_from_slice(&func.return_ty.0.to_le_bytes());
        out.push(u8::from(func.is_generic));
        out.push(u8::from(attrs.is_test));
        out.push(u8::from(attrs.is_cfg_test));
        match func.receiver_struct {
            Some(rs) => {
                out.push(1);
                out.extend_from_slice(&(rs as u64).to_le_bytes());
            }
            None => out.push(0),
        }
        match func.receiver_borrow {
            Some(BorrowKind::Shared) => out.push(1),
            Some(BorrowKind::Mutable) => out.push(2),
            None => out.push(0),
        }
        out.extend_from_slice(&func.self_read_mask.to_le_bytes());
        out.extend_from_slice(&func.self_write_mask.to_le_bytes());
        for (p_idx, &(psym, pty)) in func.params.iter().enumerate() {
            self.write_sym_bytes(out, psym);
            out.extend_from_slice(&pty.0.to_le_bytes());
            let bcode = match self.param_borrow(fn_idx, p_idx) {
                Some(BorrowKind::Shared) => 1u8,
                Some(BorrowKind::Mutable) => 2u8,
                None => 0u8,
            };
            out.push(bcode);
            out.push(u8::from(self.param_is_mut(fn_idx, p_idx).unwrap_or(false)));
        }
    }

    fn write_struct_bytes(&self, out: &mut Vec<u8>, sdef: &StructDef) {
        self.write_sym_bytes(out, sdef.name);
        out.extend_from_slice(&sdef.size_bytes.to_le_bytes());
        out.push(u8::from(sdef.is_copy));
        for field in &sdef.fields {
            self.write_sym_bytes(out, field.name);
            out.extend_from_slice(&field.ty.0.to_le_bytes());
            out.extend_from_slice(&field.offset_bytes.to_le_bytes());
        }
    }

    fn write_enum_bytes(&self, out: &mut Vec<u8>, edef: &EnumDef) {
        self.write_sym_bytes(out, edef.name);
        out.extend_from_slice(&edef.total_slots.to_le_bytes());
        for var in &edef.variants {
            self.write_sym_bytes(out, var.name);
            out.extend_from_slice(&var.discriminant.to_le_bytes());
            for &pty in &var.payload_types {
                out.extend_from_slice(&pty.0.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
#[path = "pod_ast_tests.rs"]
mod tests;
