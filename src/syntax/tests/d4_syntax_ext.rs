//! Wave D4 W1 comprehensive unit tests: N-tuples, `let-else`, match guards /
//! or-patterns / range patterns, `matches!`, `#[path = "..."]`, nested `cfg`,
//! builtin macros (`stringify!`, `concat!`, `env!`, `include_*!`), format specs,
//! and `#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]`.

use crate::core::cold_meta::MatchPatKind;
use crate::core::ext_meta::CfgEnv;
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{ExprId, StmtId, TargetTriple, TypeId};
use crate::syntax::macro_exp::format_specs::{
    parse_format_template, FormatKind, FormatPieceSpec, FormatSelector,
};
use crate::syntax::macro_exp::{expand_source_tokens_scoped, MacroExpander};
use crate::syntax::tests::collect_stmt_calls_and_vars;
use crate::syntax::PodParser;

#[test]
fn test_d4_w1_n_tuples_nested_destructure_and_indexing() {
    let src = r#"
fn tuple_ops(t: ((i32, i32), (bool, &str, f64))) -> i32 {
    let single = (99,);
    let quad: (i32, i32, i32, i32) = (1, 2, 3, 4);
    let ((a, b), (ok, label, _val)) = t;
    let deep = t.0.1 + t.0.0;
    if ok {
        let _len = label.len();
        single.0 + quad.2 + quad.3 + a + b + deep
    } else {
        0
    }
}
"#;
    let table = PodParser::parse_module(src).expect("N-tuple source must parse");
    assert!(table
        .cold
        .pools()
        .tuples
        .iter()
        .any(|t| t.elem_types == [TypeId::I32]));
    assert!(table
        .cold
        .pools()
        .tuples
        .iter()
        .any(|t| t.elem_types == [TypeId::I32, TypeId::I32, TypeId::I32, TypeId::I32]));
    assert!(table
        .cold
        .pools()
        .tuples
        .iter()
        .any(|t| t.elem_types.len() == 2 && t.elem_types[0].is_tuple() && t.elem_types[1].is_tuple()));

    let mut tuple_lit_count = 0usize;
    let mut ei = 0u32;
    while let Some((view, _)) = table.pod.expr_node(ExprId(ei)) {
        if matches!(view, ExprView::TupleLit { .. }) {
            tuple_lit_count += 1;
        }
        ei += 1;
    }
    assert!(tuple_lit_count >= 2, "expected TupleLit nodes, got {tuple_lit_count}");
}

#[test]
fn test_d4_w1_let_else_patterns_and_scope_bindings() {
    let src = r#"
enum TokenVal {
    Num(i32),
    Pair(i32, String),
    Empty,
}

fn process(
    opt: Option<String>,
    res: Result<i32, i32>,
    tok: TokenVal,
    pair: (i32, i32),
    code: i32,
) -> i32 {
    let Some(s) = opt else {
        return -1;
    };
    let Ok(v) = res else {
        return -2;
    };
    let (a, b) = pair else {
        return -3;
    };
    let 1..=100 = code else {
        return -4;
    };
    let TokenVal::Num(n) | TokenVal::Pair(n, _) = tok else {
        return -5;
    };
    let slen = s.len() as i32;
    slen + v + a + b + n
}
"#;
    let table = PodParser::parse_module(src).expect("let-else module must parse");
    let func = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "process")
        .expect("process fn");

    let mut let_else_indices = Vec::new();
    for off in 0..func.stmt_len {
        if let Some((StmtView::LetElse(idx), _)) =
            table.pod.stmt_node(StmtId(func.stmt_start + off))
        {
            let_else_indices.push(idx);
        }
    }
    assert_eq!(let_else_indices.len(), 5, "expected 5 LetElse statements");

    let mut saw_range = false;
    let mut saw_or = false;
    let mut saw_tuple = false;
    for idx in let_else_indices {
        let meta = table.cold.let_else(idx).expect("LetElseMeta must exist");
        assert!(meta.else_len >= 1, "else block must hold statements");
        match &meta.pat {
            MatchPatKind::Range {
                start: 1,
                end: 100,
                inclusive: true,
            } => saw_range = true,
            MatchPatKind::Or(alts) if alts.len() == 2 => saw_or = true,
            MatchPatKind::Tuple(elems) if elems.len() == 2 => saw_tuple = true,
            _ => {}
        }
    }
    assert!(saw_range && saw_or && saw_tuple, "missing expected LetElseMeta patterns");

    let mut callees = Vec::new();
    let mut has_cont = false;
    collect_stmt_calls_and_vars(
        &table,
        func.stmt_start as usize,
        func.stmt_len as usize,
        &mut callees,
        &mut has_cont,
    );
    assert!(
        callees.iter().any(|c| c == "String::len"),
        "outer-scope let-else String binding must resolve String::len: {:?}",
        callees
    );
}

#[test]
fn test_d4_w1_match_guards_or_range_char_byte_and_matches_macro() {
    let src = r#"
fn classify(ch: i32, b: u8, n: i32, pair: (i32, i32), opt: Option<i32>) -> i32 {
    let c_cls = match ch {
        'a'..='z' | 'A'..='Z' => 1,
        '0'..='9' => 2,
        '_' => 3,
        _ => 0,
    };
    let b_cls = match b {
        b'0'..=b'9' => 10,
        b'a'..=b'f' | b'A'..=b'F' => 16,
        _ => 0,
    };
    let n_cls = match n {
        -10..0 => -1,
        0 | 1 | 2 => 1,
        3..=100 => 2,
        _ => 9,
    };
    let p_cls = match pair {
        (x, y) if x == y => x,
        (0, v) | (v, 0) if v > 0 => v,
        (x, y) => x + y,
    };
    let o_cls = match opt {
        Some(v) if v > 10 => v,
        Some(v) => v + 1,
        None => 0,
    };
    let m1 = matches!(n, 1..=10 | 20..30);
    let m2 = matches!(pair, (x, y) if x > y);
    if m1 && m2 {
        c_cls + b_cls + n_cls + p_cls + o_cls
    } else {
        0
    }
}
"#;
    let table = PodParser::parse_module(src).expect("extended match patterns must parse");
    let exts = table.cold.match_arm_exts();
    assert!(!exts.is_empty(), "expected MatchArmExtMeta records");

    let has_guard = exts.iter().any(|e| e.guard.is_some());
    let has_or = exts.iter().any(|e| matches!(e.pat, MatchPatKind::Or(_)));
    let has_incl_range = exts.iter().any(|e| match &e.pat {
        MatchPatKind::Range { inclusive: true, .. } => true,
        MatchPatKind::Or(alts) => alts
            .iter()
            .any(|p| matches!(p, MatchPatKind::Range { inclusive: true, .. })),
        _ => false,
    });
    let has_excl_range = exts.iter().any(|e| match &e.pat {
        MatchPatKind::Range { inclusive: false, .. } => true,
        MatchPatKind::Or(alts) => alts
            .iter()
            .any(|p| matches!(p, MatchPatKind::Range { inclusive: false, .. })),
        _ => false,
    });
    let has_char_lit = exts.iter().any(|e| matches!(e.pat, MatchPatKind::CharLit(_)));
    let has_tuple_pat = exts.iter().any(|e| matches!(e.pat, MatchPatKind::Tuple(_)));

    assert!(has_guard, "expected match arm guard");
    assert!(has_or, "expected or-pattern");
    assert!(has_incl_range, "expected inclusive range pattern");
    assert!(has_excl_range, "expected exclusive range pattern");
    assert!(has_char_lit, "expected CharLit pattern");
    assert!(has_tuple_pat, "expected Tuple pattern");

    // Verify backward-compatible MatchArm entries exist for every Match node.
    let mut match_nodes = 0usize;
    let mut ei = 0u32;
    while let Some((view, _)) = table.pod.expr_node(ExprId(ei)) {
        if let ExprView::Match { arm_start, arm_count, .. } = view {
            match_nodes += 1;
            let arms = table.pod.match_arms(arm_start, arm_count);
            assert_eq!(arms.len(), arm_count as usize);
            for arm in arms {
                assert!(
                    table.cold.match_arm_ext_by_span(arm.span).is_some(),
                    "each MatchArm must link to MatchArmExtMeta by span"
                );
            }
        }
        ei += 1;
    }
    assert_eq!(match_nodes, 7, "5 match exprs + 2 matches! macros");
}

#[test]
fn test_d4_w1_mod_path_attr_and_nested_cfg_all_any_not() {
    let src = r#"
#[path = "custom/lexer_impl.rs"]
mod lexer;

#[cfg_attr(all(windows, not(feature = "posix_only")), path = "os/win_shim.rs")]
#[cfg_attr(all(unix, not(windows)), path = "os/unix_shim.rs")]
mod os_shim;

#[cfg(all(any(target_os = "windows", target_os = "linux"), not(feature = "disable_fast")))]
fn fast_path() -> i32 {
    if cfg!(all(any(windows, unix), not(feature = "disable_fast"))) {
        1
    } else {
        0
    }
}

#[cfg(all(target_os = "linux"), any(target_arch = "x86_64", target_arch = "aarch64"), not(windows))]
fn linux_only() -> i32 {
    2
}

struct Config {
    #[cfg(feature = "extra_field")]
    extra: i32,
    base: i32,
}
"#;
    let mut win_cfg = CfgEnv::new(TargetTriple::X86_64Windows);
    win_cfg.features.push("extra_field".to_string());
    let mut win_ast = PodParser::parse_module_with_cfg(src, &win_cfg).expect("parse windows cfg");

    let lexer_sym = win_ast.symbols.intern("lexer");
    assert_eq!(
        win_ast
            .cold
            .mod_path_by_name(lexer_sym)
            .map(|m| m.file_path.as_str()),
        Some("custom/lexer_impl.rs")
    );
    let shim_sym = win_ast.symbols.intern("os_shim");
    assert_eq!(
        win_ast
            .cold
            .mod_path_by_name(shim_sym)
            .map(|m| m.file_path.as_str()),
        Some("os/win_shim.rs")
    );
    assert!(win_ast
        .functions
        .iter()
        .any(|f| win_ast.symbols.resolve(f.name) == "fast_path"));
    assert!(!win_ast
        .functions
        .iter()
        .any(|f| win_ast.symbols.resolve(f.name) == "linux_only"));
    let cfg_struct = win_ast
        .structs
        .iter()
        .find(|s| win_ast.symbols.resolve(s.name) == "Config")
        .expect("Config struct");
    assert_eq!(cfg_struct.fields.len(), 2);

    let linux_cfg = CfgEnv::new(TargetTriple::X86_64Linux);
    let mut linux_ast = PodParser::parse_module_with_cfg(src, &linux_cfg).expect("parse linux cfg");
    let shim_sym_l = linux_ast.symbols.intern("os_shim");
    assert_eq!(
        linux_ast
            .cold
            .mod_path_by_name(shim_sym_l)
            .map(|m| m.file_path.as_str()),
        Some("os/unix_shim.rs")
    );
    assert!(linux_ast
        .functions
        .iter()
        .any(|f| linux_ast.symbols.resolve(f.name) == "linux_only"));
    let cfg_struct_l = linux_ast
        .structs
        .iter()
        .find(|s| linux_ast.symbols.resolve(s.name) == "Config")
        .expect("Config struct");
    assert_eq!(cfg_struct_l.fields.len(), 1);
}

#[test]
fn test_d4_w1_stringify_concat_env_include_and_format_specs() {
    let pieces = parse_format_template("{:x} {:X} {:02X} {:>6} {:<8} {:^5} {:?} {0} {tag}");
    assert!(matches!(
        pieces.as_slice(),
        [
            FormatPieceSpec::Placeholder { spec: s0, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { spec: s1, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { spec: s2, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { spec: s3, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { spec: s4, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { spec: s5, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { spec: s6, .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Positional(0), .. },
            FormatPieceSpec::Literal(_),
            FormatPieceSpec::Placeholder { selector: FormatSelector::Named(_), .. },
        ] if s0.kind == FormatKind::LowerHex
            && s1.kind == FormatKind::UpperHex
            && s2.kind == FormatKind::UpperHex && s2.zero_pad && s2.width == Some(2)
            && s3.align == Some('>') && s3.width == Some(6)
            && s4.align == Some('<') && s4.width == Some(8)
            && s5.align == Some('^') && s5.width == Some(5)
            && s6.kind == FormatKind::Debug
    ));

    let temp_dir = std::env::temp_dir().join(format!("rux_d4_w1_inc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");
    std::fs::write(temp_dir.join("banner.txt"), "RUX_BANNER").expect("write banner");
    std::fs::write(temp_dir.join("raw.bin"), b"OK").expect("write raw.bin");

    let mut exp = MacroExpander::new().with_base_dir(&temp_dir);
    exp.set_env_var("BUILD_TAG", "d4");
    let src = r#"
fn fmt_demo(n: i32) -> i32 {
    let label = concat!(stringify!(alpha + beta), "-", env!("BUILD_TAG"), "-", include_str!("banner.txt"));
    let magic = include_bytes!("raw.bin");
    let mut buf = String::new();
    let s = format!("{:>6} {:<4} {:02X} {:x} {:?}", label.as_str(), magic.len(), n, n, n);
    let _ = write!(&mut buf, "a={}", s);
    let _ = writeln!(&mut buf, " b={:02X}", n);
    buf.len() as i32
}
"#;
    let expanded = exp.expand_source_macros(src).expect("expand builtin macros");
    assert!(expanded.contains("\"alpha + beta-d4-RUX_BANNER\""), "got: {expanded}");
    assert!(expanded.contains("b\"OK\""), "got: {expanded}");

    let table = PodParser::parse_module(&expanded).expect("parse expanded format_specs");
    let mut fn_callees = Vec::new();
    let func = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "fmt_demo")
        .expect("fmt_demo");
    collect_stmt_calls_and_vars(
        &table,
        func.stmt_start as usize,
        func.stmt_len as usize,
        &mut fn_callees,
        &mut false,
    );
    for expected in [
        "__rux_push_hex_upper",
        "__rux_push_hex_lower",
        "__rux_push_debug",
        "String::push_str",
    ] {
        assert!(
            fn_callees.iter().any(|c| c == expected),
            "expected `{expected}` in callees {:?}",
            fn_callees
        );
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_d4_w1_builtin_derive_debug_clone_copy_eq_default_hash() {
    let copy_only = "#[derive(Copy)]\nstruct OnlyCopy { v: i32 }\nfn main() -> i32 { 0 }";
    assert!(expand_source_tokens_scoped(copy_only).unwrap().is_none());

    let src = r#"
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
struct Point {
    x: i32,
    y: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
struct Named {
    id: i32,
    tag: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
enum Msg {
    #[default]
    Ping,
    Val(i32),
    Pair(i32, i32),
}

fn use_derived() -> i32 {
    let p0 = Point::default();
    let p1 = Point { x: 3, y: 4 };
    let p2 = p1.clone();
    let same = p1 == p2;
    let h = p1.hash();
    let d = format!("{:?}", &p0);
    let m0 = Msg::default();
    let m1 = Msg::Val(7);
    let m_eq = m0 == m1;
    let n0 = Named::default();
    let n1 = n0.clone();
    if same && !m_eq && h != 0u64 && n0 == n1 {
        d.len() as i32
    } else {
        0
    }
}
"#;
    let table = PodParser::parse_module(src).expect("derived struct and enum must parse cleanly");
    let point_def = table
        .structs
        .iter()
        .find(|s| table.symbols.resolve(s.name) == "Point")
        .expect("Point struct");
    assert!(point_def.is_copy, "Point must retain is_copy from #[derive(Copy)]");

    for tr in ["Debug", "Clone", "PartialEq", "Eq", "Default", "Hash"] {
        assert!(
            table.trait_impls.iter().any(|ti| {
                let tn = table.symbols.resolve(ti.trait_name);
                tn == tr || tn.ends_with(&format!("::{}", tr))
            }),
            "expected trait impl for `{tr}`"
        );
    }

    for fn_name in [
        "Point::clone",
        "Point::eq",
        "Point::default",
        "Point::hash",
        "Point::fmt",
        "Named::clone",
        "Named::eq",
        "Named::default",
        "Named::hash",
        "Msg::clone",
        "Msg::eq",
        "Msg::default",
        "Msg::hash",
    ] {
        assert!(
            table
                .functions
                .iter()
                .any(|f| table.symbols.resolve(f.name) == fn_name),
            "expected derived method `{fn_name}`"
        );
    }
}
