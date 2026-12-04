use crate::core::cold_meta::{ColdReprTarget};
use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
use crate::core::pod_ast::{ExprView, FunctionSignature, StmtView};
use crate::core::{StmtId, TypeId, TypeKind};
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::PodParser;

#[test]
fn test_wave_a2_lexer_keywords_raw_contextual_and_i8_i16() {
    let lex_src = "unsafe union raw 10i8 20i16 30u8 40u16";
    let toks = SwarLexer::tokenize(lex_src);
    assert_eq!(toks[0].kind, TokenKind::KwUnsafe);
    assert_eq!(toks[1].kind, TokenKind::KwUnion);
    assert_eq!(toks[2].kind, TokenKind::Ident);
    assert_eq!(toks[2].lexeme(lex_src), "raw");
    assert_eq!(toks[3].kind, TokenKind::TypedIntLit(10, TypeId::I8));
    assert_eq!(toks[4].kind, TokenKind::TypedIntLit(20, TypeId::I16));
    assert_eq!(toks[5].kind, TokenKind::TypedIntLit(30, TypeId::U8));
    assert_eq!(toks[6].kind, TokenKind::TypedIntLit(40, TypeId::U16));

    let soft_kw_src = r#"
struct Holder {
    union: i32,
}

fn use_soft_and_raw() -> i32 {
    let raw: i8 = 5i8;
    let mut union: i16 = 7i16;
    union = 9i16;
    let h = Holder { union: union as i32 };
    let p_raw = &raw const raw;
    let _p2 = p_raw;
    h.union + (raw as i32)
}
"#;
    let table = PodParser::parse_module(soft_kw_src).expect("soft keywords `union` and `raw` must parse");
    assert_eq!(table.functions.len(), 1);
    let f = &table.functions[0];
    let stmts: Vec<StmtView> = (f.stmt_start..f.stmt_start + f.stmt_len)
        .filter_map(|i| table.pod.stmt_node(StmtId(i)).map(|(s, _)| s))
        .collect();
    assert!(matches!(stmts[0], StmtView::Let { ty: TypeId::I8, .. }));
    assert!(matches!(stmts[1], StmtView::Let { ty: TypeId::I16, .. }));
    assert!(stmts.iter().any(|st| matches!(
        st,
        StmtView::Let { init, .. }
            if matches!(
                table.pod.expr_node(*init).map(|(v, _)| v),
                Some(ExprView::RawAddrOf { is_mut: false, .. })
            )
    )));
}

#[test]
fn test_wave_a2_repr_attributes_and_layout_engine_structs() {
    let src = r#"
#[repr(C)]
struct MixedC {
    a: u8,
    b: u32,
    c: u16,
}

#[repr(C, packed)]
struct PackedC {
    a: u8,
    b: u32,
    c: u16,
}

#[repr(C)]
#[repr(align(16))]
struct AlignedC {
    x: u8,
    y: u64,
}

#[repr(transparent)]
struct TransparentWrap {
    pad: (),
    val: i64,
}

#[repr(u8)]
enum SmallTag {
    Zero,
    One(u16),
}

#[repr(C, packed(2))]
struct PackedTwo {
    a: u8,
    b: u32,
}
"#;
    let table = PodParser::parse_module(src).expect("valid repr structs and enums must parse");

    let mixed = table
        .structs
        .iter()
        .enumerate()
        .find(|(_, s)| table.symbols.resolve(s.name) == "MixedC")
        .expect("MixedC");
    assert_eq!(table.cold.repr(ColdReprTarget::Struct(mixed.0)), ReprSpec::of(ReprKind::C));
    assert_eq!(mixed.1.fields[0].offset_bytes, 0);
    assert_eq!(mixed.1.fields[1].offset_bytes, 4);
    assert_eq!(mixed.1.fields[2].offset_bytes, 8);
    assert_eq!(mixed.1.fields[2].slot_index, 2);
    assert_eq!(mixed.1.size_bytes, 12);
    assert_eq!(mixed.1.align_bytes, 4);
    assert_eq!(mixed.1.total_slots, 3);

    let packed = table
        .structs
        .iter()
        .enumerate()
        .find(|(_, s)| table.symbols.resolve(s.name) == "PackedC")
        .expect("PackedC");
    assert_eq!(
        table.cold.repr(ColdReprTarget::Struct(packed.0)),
        ReprSpec {
            kind: ReprKind::C,
            packed: Some(1),
            align: None,
            int_repr: None,
        }
    );
    assert_eq!(packed.1.fields[0].offset_bytes, 0);
    assert_eq!(packed.1.fields[1].offset_bytes, 1);
    assert_eq!(packed.1.fields[1].slot_index, 0);
    assert_eq!(packed.1.fields[2].offset_bytes, 5);
    assert_eq!(packed.1.fields[2].slot_index, 1);
    assert_eq!(packed.1.size_bytes, 7);
    assert_eq!(packed.1.align_bytes, 1);
    assert_eq!(packed.1.total_slots, 2);

    let aligned = table
        .structs
        .iter()
        .enumerate()
        .find(|(_, s)| table.symbols.resolve(s.name) == "AlignedC")
        .expect("AlignedC");
    assert_eq!(
        table.cold.repr(ColdReprTarget::Struct(aligned.0)),
        ReprSpec {
            kind: ReprKind::C,
            packed: None,
            align: Some(16),
            int_repr: None,
        }
    );
    assert_eq!(aligned.1.fields[0].offset_bytes, 0);
    assert_eq!(aligned.1.fields[1].offset_bytes, 8);
    assert_eq!(aligned.1.size_bytes, 16);
    assert_eq!(aligned.1.align_bytes, 16);

    let trans = table
        .structs
        .iter()
        .enumerate()
        .find(|(_, s)| table.symbols.resolve(s.name) == "TransparentWrap")
        .expect("TransparentWrap");
    assert_eq!(
        table.cold.repr(ColdReprTarget::Struct(trans.0)),
        ReprSpec::of(ReprKind::Transparent)
    );
    assert_eq!(trans.1.size_bytes, 8);
    assert_eq!(trans.1.align_bytes, 8);
    assert_eq!(trans.1.fields[1].offset_bytes, 0);

    let p2 = table
        .structs
        .iter()
        .enumerate()
        .find(|(_, s)| table.symbols.resolve(s.name) == "PackedTwo")
        .expect("PackedTwo");
    assert_eq!(p2.1.fields[1].offset_bytes, 2);
    assert_eq!(p2.1.size_bytes, 6);
    assert_eq!(p2.1.align_bytes, 2);

    let eidx = table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == "SmallTag")
        .expect("SmallTag");
    assert_eq!(table.cold.repr(ColdReprTarget::Enum(eidx)).int_repr, Some(ReprInt::U8));
    assert_eq!(table.enums[eidx].total_slots, 1);

    let bad_conflict = "#[repr(packed, align(4))] struct Bad { x: u8 }";
    assert!(PodParser::parse_module(bad_conflict).is_err());

    let bad_transparent = "#[repr(transparent)] struct BadTrans { a: i32, b: i32 }";
    assert!(PodParser::parse_module(bad_transparent).is_err());

    let bad_pow2 = "#[repr(align(3))] struct BadPow2 { a: i32 }";
    assert!(PodParser::parse_module(bad_pow2).is_err());
}

#[test]
fn test_wave_a2_union_layout_and_union_init() {
    let src = r#"
#[repr(C)]
union IntOrFloat {
    i: i32,
    f: f32,
    bytes: [u8; 4],
}

union BigUnion {
    tag: u8,
    wide: u64,
}

fn make_union() -> i32 {
    let u = IntOrFloat { f: 1.5 };
    let b: BigUnion = BigUnion { tag: 7u8 };
    unsafe {
        let _x = b.tag;
        u.i
    }
}
"#;
    let table = PodParser::parse_module(src).expect("union decl and init must parse");
    assert!(table.cold.union_def(1).is_some());
    assert!(table.cold.union_def(2).is_none());

    let u0 = table.cold.union_def(0).expect("IntOrFloat");
    assert_eq!(u0.size_bytes, 4);
    assert_eq!(u0.align_bytes, 4);
    assert_eq!(u0.total_slots, 1);
    assert_eq!(u0.repr, ReprSpec::of(ReprKind::C));
    assert!(u0.fields.iter().all(|f| f.offset_bytes == 0 && f.slot_index == 0));

    let u1 = table.cold.union_def(1).expect("BigUnion");
    assert_eq!(u1.size_bytes, 8);
    assert_eq!(u1.align_bytes, 8);
    assert_eq!(u1.total_slots, 2);

    let f = &table.functions[0];
    let stmts: Vec<StmtView> = (f.stmt_start..f.stmt_start + f.stmt_len)
        .filter_map(|i| table.pod.stmt_node(StmtId(i)).map(|(s, _)| s))
        .collect();
    let StmtView::Let { ty, init, .. } = stmts[0] else {
        panic!("expected Let for u");
    };
    assert_eq!(ty, TypeId::union_type(0));
    let Some((ExprView::UnionInit { union_name, field, value }, _)) = table.pod.expr_node(init) else {
        panic!("expected UnionInit for IntOrFloat");
    };
    assert_eq!(table.symbols.resolve(union_name), "IntOrFloat");
    assert_eq!(table.symbols.resolve(field), "f");
    assert!(matches!(
        table.pod.expr_node(value).map(|(v, _)| v),
        Some(ExprView::FloatLit { is_f64: false, .. })
    ));
}

#[test]
fn test_wave_a2_unsafe_fn_blocks_raw_ptrs_and_size_align() {
    let src = r#"
#[repr(C)]
struct PairBytes {
    a: u8,
    b: u64,
}

unsafe fn raw_read(p: *const i16) -> i16 {
    *p
}

pub unsafe fn raw_write(p: *mut u8, v: u8) {
    *p = v;
}

fn safe_driver() -> usize {
    let mut x: i32 = 42;
    let p_const: *const i32 = &raw const x;
    let p_mut: *mut i32 = &raw mut x;
    let _addr = (&raw const x) as *const u8;
    let s1 = core::mem::size_of::<PairBytes>();
    let s2 = mem::size_of::<(u8, i64)>();
    let s3 = size_of::<*const i32>();
    let a1 = core::mem::align_of::<PairBytes>();
    let a2 = align_of::<*mut u8>();
    let v = unsafe {
        *p_mut = 99;
        *p_const
    };
    s1 + s2 + s3 + a1 + a2 + (v as usize)
}
"#;
    let table = PodParser::parse_module(src).expect("unsafe fn, blocks, raw ptrs, size_of must parse");

    assert!(table.cold.fn_attrs(0).is_unsafe);
    assert!(table.cold.fn_attrs(1).is_unsafe);
    assert!(!table.cold.fn_attrs(2).is_unsafe);
    assert_eq!(
        table.functions[0].params[0].1.classify(),
        TypeKind::RawPtr {
            inner: TypeId::I16,
            mutable: false,
        }
    );
    assert_eq!(table.functions[0].return_ty, TypeId::I16);
    assert_eq!(
        table.functions[1].params[0].1.classify(),
        TypeKind::RawPtr {
            inner: TypeId::U8,
            mutable: true,
        }
    );

    let sig0 = table.signature("m", Some(&table.functions[0]));
    let sig1 = table.signature("m", Some(&table.functions[1]));
    let sig2 = table.signature("m", Some(&table.functions[2]));
    assert!(sig0.is_unsafe_fn());
    assert_ne!(sig0.fn_flags() & FunctionSignature::FN_FLAG_UNSAFE, 0);
    assert!(sig1.is_unsafe_fn());
    assert!(!sig2.is_unsafe_fn());

    let drv = &table.functions[2];
    let stmts: Vec<StmtView> = (drv.stmt_start..drv.stmt_start + drv.stmt_len)
        .filter_map(|i| table.pod.stmt_node(StmtId(i)).map(|(s, _)| s))
        .collect();

    let mut saw_size_of = 0usize;
    let mut saw_align_of = 0usize;
    let mut saw_unsafe_block = false;
    for st in &stmts {
        if let StmtView::Let { init, .. } = st {
            match table.pod.expr_node(*init).map(|(v, _)| v) {
                Some(ExprView::SizeOf(_)) => saw_size_of += 1,
                Some(ExprView::AlignOf(_)) => saw_align_of += 1,
                Some(ExprView::UnsafeBlock(blk)) => {
                    saw_unsafe_block = true;
                    assert!(matches!(
                        table.pod.expr_node(blk).map(|(v, _)| v),
                        Some(ExprView::Block { .. })
                    ));
                }
                _ => {}
            }
        }
    }
    assert_eq!(saw_size_of, 3);
    assert_eq!(saw_align_of, 2);
    assert!(saw_unsafe_block);
}

#[test]
fn test_wave_a2_raw_deref_assign_vs_safe_deref_assign_and_ptr_methods() {
    let src = r#"
struct Node {
    val: i32,
}

unsafe fn test_ops(
    safe_r: &mut i32,
    safe_s: &mut Node,
    raw_p: *mut i32,
    raw_s: *mut Node,
) -> bool {
    *safe_r = 1;
    (*safe_s).val = 2;
    *raw_p = 3;
    (*raw_s).val = 4;
    *(raw_p.add(1)) = 5;
    *raw_p.add(2) = 6;
    let n1: *const i32 = core::ptr::null();
    let n2 = core::ptr::null_mut::<u8>();
    let n3 = ptr::null::<i32>();
    let c = raw_p.cast::<u8>();
    let q = raw_p.sub(1).offset(2).byte_add(4).byte_sub(4);
    let r = q.read();
    q.write(r + 1);
    let _ok = n1.is_null() && n2.is_null() && n3.is_null();
    c.is_null()
}
"#;
    let table = PodParser::parse_module(src).expect("raw deref assign and ptr methods must parse");
    let f = &table.functions[0];
    let stmts: Vec<StmtView> = (f.stmt_start..f.stmt_start + f.stmt_len)
        .filter_map(|i| table.pod.stmt_node(StmtId(i)).map(|(s, _)| s))
        .collect();

    assert!(matches!(stmts[0], StmtView::DerefAssign { .. }));
    assert!(matches!(stmts[1], StmtView::PathFieldAssign { .. }));
    assert!(matches!(stmts[2], StmtView::RawDerefAssign { .. }));
    assert!(matches!(stmts[3], StmtView::RawDerefAssign { .. }));
    assert!(matches!(stmts[4], StmtView::RawDerefAssign { .. }));
    assert!(matches!(stmts[5], StmtView::RawDerefAssign { .. }));

    let StmtView::RawDerefAssign { ptr_expr: p3, .. } = stmts[2] else {
        unreachable!();
    };
    assert!(matches!(
        table.pod.expr_node(p3).map(|(v, _)| v),
        Some(ExprView::Deref(_))
    ));
    let StmtView::RawDerefAssign { ptr_expr: p4, .. } = stmts[3] else {
        unreachable!();
    };
    assert!(matches!(
        table.pod.expr_node(p4).map(|(v, _)| v),
        Some(ExprView::FieldAccess { .. })
    ));

    let StmtView::Let { init: n1_init, .. } = stmts[6] else {
        panic!("expected Let for n1");
    };
    assert!(matches!(
        table.pod.expr_node(n1_init).map(|(v, _)| v),
        Some(ExprView::Cast { ty, .. }) if ty == TypeId::raw_ptr_of(TypeId::I32, false)
    ));

    let StmtView::Let { init: c_init, .. } = stmts[9] else {
        panic!("expected Let for c");
    };
    assert!(matches!(
        table.pod.expr_node(c_init).map(|(v, _)| v),
        Some(ExprView::Cast { ty, .. }) if ty == TypeId::raw_ptr_of(TypeId::U8, true)
    ));

    let mut callees = Vec::new();
    let mut dummy = false;
    super::super::collect_stmt_calls_and_vars(
        &table,
        f.stmt_start as usize,
        f.stmt_len as usize,
        &mut callees,
        &mut dummy,
    );
    for expected in [
        "ptr::add",
        "ptr::sub",
        "ptr::offset",
        "ptr::byte_add",
        "ptr::byte_sub",
        "ptr::read",
        "ptr::write",
        "ptr::is_null",
    ] {
        assert!(
            callees.iter().any(|c| c == expected),
            "missing lowered raw pointer method `{}` in {:?}",
            expected,
            callees
        );
    }
}

#[test]
fn test_wave_a2_macros_with_unsafe_and_raw_ptrs() {
    let src = r#"
macro_rules! read_ptr {
    ($p:expr) => {
        unsafe { *($p) }
    };
}

macro_rules! decl_c_union {
    ($name:ident, $a:ty, $b:ty) => {
        #[repr(C)]
        union $name {
            first: $a,
            second: $b,
        }
    };
}

decl_c_union!(PairU, i32, f32);

fn run() -> i32 {
    let x: i32 = 123;
    let p: *const i32 = &raw const x;
    read_ptr!(p)
}
"#;
    let table = PodParser::parse_module(src).expect("macros with unsafe, raw ptrs and union must expand");
    assert!(table.cold.union_def(0).is_some());
    assert!(table.cold.union_def(1).is_none());
    assert_eq!(table.functions.len(), 1);
}
