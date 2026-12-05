use crate::core::cold_meta::{Const64Kind, LetElseMeta, MatchArmExtMeta, MatchPatKind};
use crate::core::ext_meta::ExternStaticDecl;
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef,
    StructFieldDef,
};
use crate::core::{BinaryOp, OptLevel, Span, SymbolId, TargetTriple, TypeId};
use crate::emit::JitExecutor;
use crate::link::StaticLinker;
use crate::mir::MirLowerer;
use crate::syntax::PodParser;

fn sp() -> Span {
    Span::new(0, 1)
}

fn run_rux_jit(src: &str) -> i32 {
    let table = PodParser::parse_module(src).expect("parse_module failed");
    let mir = MirLowerer::lower_module(&table, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks())
        .expect("link_host_jit failed");
    let rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("JitExecutor failed");
    assert_eq!(rep.live_allocs, 0, "expected zero heap leaks");
    rep.exit_code
}

fn push_fn_simple(t: &mut AstTable, name: &str, return_ty: TypeId, stmts: &[(StmtView, Span)]) {
    let (stmt_start, stmt_len) = t.pod.push_stmts(stmts);
    let fname = t.symbols.intern(name);
    t.functions.push(FunctionDef {
        name: fname,
        name_span: sp(),
        params: Vec::new(),
        return_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start,
        stmt_len,
        span: sp(),
    });
}

#[test]
fn test_d5_oncelock_set_immut_get_or_init_and_std_types() {
    let src = r#"
use std::sync::OnceLock;
use std::collections::{BTreeSet, HashSet};
use std::cmp::{PartialEq, PartialOrd, Reverse};
use std::borrow::Cow;
use std::fmt::{Formatter, Write};

fn main() -> i32 {
    let lock: OnceLock<i32> = OnceLock::new();
    let sres = lock.set(19);
    let mut sum: i32 = match sres {
        Result::Ok(_) => lock.get().unwrap_or(0),
        Result::Err(_) => -1,
    };

    let lock2: OnceLock<i32> = OnceLock::new();
    let vref: &i32 = lock2.get_or_init(|| 23);
    sum += *vref;

    let mut set: HashSet<i32> = HashSet::new();
    let _b: BTreeSet<i32> = BTreeSet::new();
    set.insert(10);
    set.insert(10);
    set.insert(20);
    if set.contains(&10) && set.len() == 2usize {
        sum += 5;
    }
    if set.remove(&10) && !set.contains(&10) {
        sum += 3;
    }

    let r1 = Reverse::new(10);
    let r2 = Reverse::new(20);
    if r2 < r1 && !(r1 == r2) {
        sum += 7;
    }

    let c: Cow<i32> = Cow::Borrowed(4);
    if c.is_borrowed() {
        sum += c.into_owned();
    }

    let mut fmt = Formatter::new();
    let _ = fmt.write_str("ab");
    let _ = fmt.write_char('c');
    let out = fmt.finish();
    sum += out.len() as i32;
    sum
}
"#;
    assert_eq!(run_rux_jit(src), 19 + 23 + 5 + 3 + 7 + 4 + 3);
}

#[test]
fn test_d5_char_from_u32_radix_push_char_and_write_fmt() {
    let src = r#"
fn main() -> i32 {
    let mut score: i32 = 0;

    let c_ok: Option<char> = char::from_u32(0x41u32);
    match c_ok {
        Option::Some(ch) => {
            if (ch as u32) == 0x41u32 {
                score += 10;
            }
        }
        Option::None => {}
    }
    match char::from_u32(0xD800u32) {
        Option::Some(_) => {}
        Option::None => {
            score += 5;
        }
    }
    match char::from_u32(0x110000u32) {
        Option::Some(_) => {}
        Option::None => {
            score += 5;
        }
    }
    if (char::REPLACEMENT_CHARACTER as u32) == 0xFFFDu32 {
        score += 4;
    }

    let u_ok = u64::from_str_radix("ff", 16u32);
    match u_ok {
        Result::Ok(v) => {
            if v == 255u64 {
                score += 11;
            }
        }
        Result::Err(_) => {}
    }
    let i_ok = i64::from_str_radix("-1010", 2u32);
    match i_ok {
        Result::Ok(v) => {
            if v == -10i64 {
                score += 12;
            }
        }
        Result::Err(_) => {}
    }
    match u64::from_str_radix("10000000000000000", 16u32) {
        Result::Ok(_) => {}
        Result::Err(_) => {
            score += 6;
        }
    }

    let mut s = String::new();
    s.push('A');
    match char::from_u32(0x1F600u32) {
        Option::Some(emoji) => {
            s.push(emoji);
        }
        Option::None => {}
    }
    if s.len() == 5usize {
        score += 7;
    }

    let sref: &mut String = &mut s;
    let _ = write!(sref, ":{}", 42);
    if s.len() == 8usize {
        score += 8;
    }
    score
}
"#;
    assert_eq!(run_rux_jit(src), 10 + 5 + 5 + 4 + 11 + 12 + 6 + 7 + 8);
}

#[test]
fn test_d5_unit_and_tuple_struct_numeric_field_and_enum_variant_call() {
    let mut t = AstTable::default();
    let unit_sym = t.symbols.intern("Marker");
    t.structs.push(StructDef {
        name: unit_sym,
        name_span: sp(),
        fields: Vec::new(),
        size_bytes: 0,
        align_bytes: 1,
        total_slots: 0,
        is_copy: true,
        span: sp(),
    });
    let pair_sym = t.symbols.intern("Pair");
    let f0 = t.symbols.intern("_0");
    let f1 = t.symbols.intern("_1");
    t.structs.push(StructDef {
        name: pair_sym,
        name_span: sp(),
        fields: vec![
            StructFieldDef {
                name: f0,
                ty: TypeId::I32,
                slot_index: 0,
                offset_bytes: 0,
                span: sp(),
            },
            StructFieldDef {
                name: f1,
                ty: TypeId::I64,
                slot_index: 1,
                offset_bytes: 4,
                span: sp(),
            },
        ],
        size_bytes: 12,
        align_bytes: 4,
        total_slots: 3,
        is_copy: true,
        span: sp(),
    });
    let pair_ty = TypeId::struct_type(1);

    let ev_sym = t.symbols.intern("Packet");
    let v_kv = t.symbols.intern("Kv");
    t.enums.push(EnumDef {
        name: ev_sym,
        name_span: sp(),
        variants: vec![EnumVariantDef {
            name: v_kv,
            name_span: sp(),
            discriminant: 1,
            payload_types: vec![TypeId::I32, TypeId::I64],
            span: sp(),
        }],
        max_payload_slots: 3,
        total_slots: 4,
        span: sp(),
    });
    let pkt_ty = TypeId::enum_type(0);

    let m_var = t.symbols.intern("m");
    let p_var = t.symbols.intern("p");
    let pk_var = t.symbols.intern("pk");
    let c7 = t.pod.push_expr(ExprView::IntLit(7), sp());
    let c13_idx = t.cold.intern_const64(Const64Kind::Int, 13u64);
    let c13 = t.pod.push_expr(
        ExprView::Int64Lit {
            is_unsigned: false,
            pool_idx: c13_idx,
        },
        sp(),
    );
    let marker_expr = t.pod.push_expr(ExprView::Var(unit_sym), sp());
    let (pls, plc) = t.pod.push_expr_list(&[c7, c13]);
    let pair_call = t.pod.push_expr(
        ExprView::Call {
            callee: pair_sym,
            list_start: pls,
            arg_count: plc,
        },
        sp(),
    );

    let pkt_call_sym = t.symbols.intern("Packet::Kv");
    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    let c20_idx = t.cold.intern_const64(Const64Kind::Int, 20u64);
    let c20 = t.pod.push_expr(
        ExprView::Int64Lit {
            is_unsigned: false,
            pool_idx: c20_idx,
        },
        sp(),
    );
    let (els, elc) = t.pod.push_expr_list(&[c10, c20]);
    let pkt_call = t.pod.push_expr(
        ExprView::Call {
            callee: pkt_call_sym,
            list_start: els,
            arg_count: elc,
        },
        sp(),
    );

    // Access tuple struct with numeric field names `"0"` and `"1"`.
    let p_ref = t.pod.push_expr(ExprView::Var(p_var), sp());
    let num0 = t.symbols.intern("0");
    let num1 = t.symbols.intern("1");
    let acc0 = t.pod.push_expr(
        ExprView::FieldAccess {
            base: p_ref,
            field: num0,
        },
        sp(),
    );
    let acc1 = t.pod.push_expr(
        ExprView::FieldAccess {
            base: p_ref,
            field: num1,
        },
        sp(),
    );
    let acc1_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: acc1,
            ty: TypeId::I32,
        },
        sp(),
    );

    let pk_ref = t.pod.push_expr(ExprView::Var(pk_var), sp());
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let a_expr = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let b_expr = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let b_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: b_expr,
            ty: TypeId::I32,
        },
        sp(),
    );
    let ab_sum = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: a_expr,
            rhs: b_i32,
        },
        sp(),
    );
    let arm_sp = Span::new(10, 20);
    t.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: arm_sp,
        guard: None,
        pat: MatchPatKind::Variant {
            enum_name: ev_sym,
            variant_name: v_kv,
            subpats: vec![MatchPatKind::Binding(a_sym), MatchPatKind::Binding(b_sym)],
        },
    });
    let (arms_start, arm_count) = t.pod.push_match_arms(&[MatchArm {
        enum_name: ev_sym,
        variant_name: v_kv,
        is_wildcard: false,
        bindings: [
            a_sym,
            b_sym,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
            SymbolId::NONE,
        ],
        binding_count: 2,
        body: ab_sum,
        span: arm_sp,
    }]);
    let match_pkt = t.pod.push_expr(
        ExprView::Match {
            scrutinee: pk_ref,
            arm_start: arms_start,
            arm_count,
        },
        sp(),
    );

    let sum_p = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: acc0,
            rhs: acc1_i32,
        },
        sp(),
    );
    let total = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: sum_p,
            rhs: match_pkt,
        },
        sp(),
    );

    push_fn_simple(
        &mut t,
        "main",
        TypeId::I32,
        &[
            (
                StmtView::Let {
                    name: m_var,
                    mutable: false,
                    ty: TypeId::struct_type(0),
                    init: marker_expr,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: p_var,
                    mutable: false,
                    ty: pair_ty,
                    init: pair_call,
                },
                sp(),
            ),
            (
                StmtView::Let {
                    name: pk_var,
                    mutable: false,
                    ty: pkt_ty,
                    init: pkt_call,
                },
                sp(),
            ),
            (StmtView::Return(total), sp()),
        ],
    );

    let mir = MirLowerer::lower_module(&t, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks())
        .expect("link_host_jit failed");
    let rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("JitExecutor failed");
    assert_eq!(rep.live_allocs, 0);
    assert_eq!(rep.exit_code, 7 + 13 + 10 + 20);
}

#[test]
fn test_d5_array_destructuring_subword_and_reassigned_mut() {
    let mut t = AstTable::default();
    let arr_ty = TypeId::array_of(TypeId::U8, 3);
    let arr_sym = t.symbols.intern("arr");
    let a_sym = t.symbols.intern("a");
    let b_sym = t.symbols.intern("b");
    let c_sym = t.symbols.intern("c");

    let u1 = t.pod.push_expr(ExprView::IntLit(3), sp());
    let u2 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let u3 = t.pod.push_expr(ExprView::IntLit(9), sp());
    let (als, alc) = t.pod.push_expr_list(&[u1, u2, u3]);
    let arr_lit = t.pod.push_expr(
        ExprView::ArrayLit {
            list_start: als,
            list_len: alc as u16,
        },
        sp(),
    );
    let arr_var = t.pod.push_expr(ExprView::Var(arr_sym), sp());
    let le_meta = LetElseMeta {
        pat: MatchPatKind::Tuple(vec![
            MatchPatKind::Binding(a_sym),
            MatchPatKind::Binding(b_sym),
            MatchPatKind::Binding(c_sym),
        ]),
        init: arr_var,
        else_start: 0,
        else_len: 0,
        span: sp(),
    };
    let le_idx = t.cold.push_let_else(le_meta);

    let a_v = t.pod.push_expr(ExprView::Var(a_sym), sp());
    let c4 = t.pod.push_expr(ExprView::IntLit(4), sp());
    let a_plus4 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: a_v,
            rhs: c4,
        },
        sp(),
    );
    let b_v = t.pod.push_expr(ExprView::Var(b_sym), sp());
    let c_v = t.pod.push_expr(ExprView::Var(c_sym), sp());
    let a_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: a_v,
            ty: TypeId::I32,
        },
        sp(),
    );
    let b_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: b_v,
            ty: TypeId::I32,
        },
        sp(),
    );
    let c_i32 = t.pod.push_expr(
        ExprView::Cast {
            expr: c_v,
            ty: TypeId::I32,
        },
        sp(),
    );
    let ab = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: a_i32,
            rhs: b_i32,
        },
        sp(),
    );
    let abc = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: ab,
            rhs: c_i32,
        },
        sp(),
    );

    push_fn_simple(
        &mut t,
        "main",
        TypeId::I32,
        &[
            (
                StmtView::Let {
                    name: arr_sym,
                    mutable: false,
                    ty: arr_ty,
                    init: arr_lit,
                },
                sp(),
            ),
            (StmtView::LetElse(le_idx), sp()),
            (
                StmtView::Assign {
                    target: a_sym,
                    value: a_plus4,
                },
                sp(),
            ),
            (StmtView::Return(abc), sp()),
        ],
    );

    let mir = MirLowerer::lower_module(&t, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks())
        .expect("link_host_jit failed");
    let rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("JitExecutor failed");
    assert_eq!(rep.live_allocs, 0);
    assert_eq!(rep.exit_code, (3 + 4) + 5 + 9);
}

#[test]
fn test_d5_local_static_host_jit_and_standalone_bss() {
    let mut t = AstTable::default();
    let st_sym = t.symbols.intern("G_ACC");
    t.cold.ext.extern_statics.push(ExternStaticDecl {
        local_name: st_sym,
        link_name: "__rux_local_static::G_ACC".to_string(),
        ty: TypeId::I32,
        is_mut: true,
        span: sp(),
    });

    let c10 = t.pod.push_expr(ExprView::IntLit(10), sp());
    push_fn_simple(&mut t, "__rux_static_init::G_ACC", TypeId::I32, &[(StmtView::Return(c10), sp())]);

    let bump_sym = t.symbols.intern("bump_static");
    let st_v = t.pod.push_expr(ExprView::Var(st_sym), sp());
    let c5 = t.pod.push_expr(ExprView::IntLit(5), sp());
    let st_plus5 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: st_v,
            rhs: c5,
        },
        sp(),
    );
    let st_v2 = t.pod.push_expr(ExprView::Var(st_sym), sp());
    push_fn_simple(
        &mut t,
        "bump_static",
        TypeId::I32,
        &[
            (
                StmtView::Assign {
                    target: st_sym,
                    value: st_plus5,
                },
                sp(),
            ),
            (StmtView::Return(st_v2), sp()),
        ],
    );

    let (e1, l1) = t.pod.push_expr_list(&[]);
    let call1 = t.pod.push_expr(
        ExprView::Call {
            callee: bump_sym,
            list_start: e1,
            arg_count: l1,
        },
        sp(),
    );
    let (e2, l2) = t.pod.push_expr_list(&[]);
    let call2 = t.pod.push_expr(
        ExprView::Call {
            callee: bump_sym,
            list_start: e2,
            arg_count: l2,
        },
        sp(),
    );
    let total = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: call1,
            rhs: call2,
        },
        sp(),
    );
    push_fn_simple(&mut t, "main", TypeId::I32, &[(StmtView::Return(total), sp())]);

    let mir = MirLowerer::lower_module(&t, OptLevel::O2);
    let jit_img = StaticLinker::link_host_jit(&mir, OptLevel::O2, JitExecutor::host_callbacks())
        .expect("HostJit link failed");
    let rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("JitExecutor failed");
    assert_eq!(rep.live_allocs, 0);
    // First call: 10 + 5 = 15; second call: 15 + 5 = 20; total = 35.
    assert_eq!(rep.exit_code, 35);

    // Verify Standalone `.bss` static allocation links cleanly with non-zero bss_size.
    let standalone_img = StaticLinker::link_standalone(&mir, TargetTriple::host(), OptLevel::O2)
        .expect("Standalone link failed");
    assert!(
        standalone_img.bss_size >= 12,
        "expected non-zero .bss allocation for local static, got {}",
        standalone_img.bss_size
    );
}
