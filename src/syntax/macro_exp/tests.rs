//! Comprehensive unit tests for the hygienic `macro_rules!` TokenTree engine.

use super::hygiene::{HygieneTable, SyntaxContextId};
use super::matcher::{match_macro_invocation, parse_macro_rules_in_source, FragmentKind, MacroRegistry};
use super::transcriber::DEFAULT_MAX_RECURSION_DEPTH;
use super::tt::{DelimKind, TokenStream, TokenTree};
use super::MacroExpander;
use crate::syntax::lexer::{SwarLexer, TokenKind};

#[test]
fn test_tt_roundtrip_preserves_keywords_operators_and_spans() {
    let src = "fn demo(x: i32) -> i32 { let y = x + 1; return y; }";
    let raw_tokens = SwarLexer::tokenize(src);
    let stream = TokenStream::from_tokens(&raw_tokens, src).expect("token stream parse");
    let flat = stream.to_flat_tokens();

    let expected_non_eof: Vec<_> = raw_tokens
        .iter()
        .copied()
        .filter(|t| t.kind != TokenKind::Eof)
        .collect();
    assert_eq!(flat.len(), expected_non_eof.len());

    for (actual, expected) in flat.iter().zip(expected_non_eof.iter()) {
        assert_eq!(actual.kind, expected.kind);
        assert_eq!(actual.span, expected.span);
        assert_eq!(actual.lexeme(src), expected.lexeme(src));
    }

    // Verify Delimited nodes keep exact open/close spans for `(...)` and `{...}`.
    assert!(matches!(
        stream.get(2),
        Some(TokenTree::Delimited {
            delim: DelimKind::Paren,
            open_span,
            close_span,
            ..
        }) if &src[open_span.start as usize..open_span.end as usize] == "("
            && &src[close_span.start as usize..close_span.end as usize] == ")"
    ));
    let last_tree = stream.last().expect("body block");
    assert!(matches!(
        last_tree,
        TokenTree::Delimited {
            delim: DelimKind::Brace,
            open_span,
            close_span,
            ..
        } if &src[open_span.start as usize..open_span.end as usize] == "{"
            && &src[close_span.start as usize..close_span.end as usize] == "}"
    ));
}

#[test]
fn test_tt_unclosed_and_mismatched_delimiters_report_errors() {
    let unclosed = TokenStream::from_source("fn bad(x: i32 {");
    assert!(unclosed.is_err());

    let mismatched = TokenStream::from_source("let a = (1 + 2];");
    let err = mismatched.unwrap_err();
    assert!(err.message().contains("Mismatched closing delimiter"));
}

#[test]
fn test_hygiene_sets_of_scopes_visibility_and_deterministic_names() {
    let mut table = HygieneTable::new();
    let root = SyntaxContextId::ROOT;
    let exp1 = table.enter_scope(root, true);
    let exp2 = table.enter_scope(root, true);
    let exp1_inner_block = table.enter_scope(exp1, false);
    let exp1_nested_macro = table.enter_scope(exp1, true);

    assert!(table.is_binding_visible(root, root));
    assert!(table.is_binding_visible(exp1, exp1));
    assert!(table.is_binding_visible(exp1, exp1_inner_block));
    assert!(!table.is_binding_visible(exp1_inner_block, exp1));

    // Macro def-site boundaries isolate `tmp` across caller and expansions.
    assert!(!table.is_binding_visible(root, exp1));
    assert!(!table.is_binding_visible(exp1, root));
    assert!(!table.is_binding_visible(exp1, exp2));
    assert!(!table.is_binding_visible(exp1, exp1_nested_macro));
    assert!(!table.same_hygiene_domain(exp1, exp2));
    assert!(table.same_hygiene_domain(exp1, exp1_inner_block));

    // Deterministic naming: root keeps original ident; macro contexts get collision-free suffixes.
    assert_eq!(table.hygienic_ident_name("tmp", root), "tmp");
    let name1 = table.hygienic_ident_name("tmp", exp1);
    let name1_inner = table.hygienic_ident_name("tmp", exp1_inner_block);
    let name2 = table.hygienic_ident_name("tmp", exp2);
    let name_nested = table.hygienic_ident_name("tmp", exp1_nested_macro);

    assert_eq!(name1, name1_inner);
    assert_ne!(name1, "tmp");
    assert_ne!(name1, name2);
    assert_ne!(name1, name_nested);
    assert_ne!(name2, name_nested);
}

#[test]
fn test_all_13_fragment_specifiers() {
    let mut exp = MacroExpander::new();
    let defs = r#"
        #[macro_export]
        macro_rules! m_ident { ($x:ident) => { let $x = 1; }; }
        macro_rules! m_path { ($p:path) => { $p }; }
        macro_rules! m_ty { ($t:ty) => { let _v: $t; }; }
        macro_rules! m_expr { ($e:expr) => { ($e) + 1 }; }
        macro_rules! m_stmt { ($s:stmt) => { $s; }; }
        macro_rules! m_pat { ($p:pat => $e:expr) => { match val { $p => $e } }; }
        macro_rules! m_block { ($b:block) => { fn run() $b }; }
        macro_rules! m_item { ($i:item) => { $i }; }
        macro_rules! m_lit { ($l:literal) => { $l }; }
        macro_rules! m_tt { ($t:tt) => { $t }; }
        macro_rules! m_meta { ($m:meta) => { #[$m] struct Dummy; }; }
        macro_rules! m_vis { ($v:vis fn $n:ident) => { $v fn $n() {} }; }
        macro_rules! m_lt { ($lt:lifetime, $t:ty) => { &$lt $t }; }
    "#;
    let names = exp.register_macro_rules(defs).expect("register all 13");
    assert_eq!(names.len(), 13);
    assert!(exp.is_exported("m_ident"));
    assert!(!exp.is_exported("m_path"));

    assert_eq!(
        exp.expand_invocation_str("m_ident", "counter")
            .unwrap()
            .to_source_string(),
        "let counter = 1;"
    );
    assert_eq!(
        exp.expand_invocation_str("m_path", "crate::core::Span")
            .unwrap()
            .to_source_string(),
        "crate::core::Span"
    );
    assert_eq!(
        exp.expand_invocation_str("m_ty", "&'a mut Vec<i32>")
            .unwrap()
            .to_source_string(),
        "let _v: &'a mut Vec<i32>;"
    );
    assert_eq!(
        exp.expand_invocation_str("m_expr", "if flag { 10 } else { 20 }")
            .unwrap()
            .to_source_string(),
        "(if flag { 10 } else { 20 }) + 1"
    );
    assert_eq!(
        exp.expand_invocation_str("m_stmt", "let a = 42")
            .unwrap()
            .to_source_string(),
        "let a = 42;"
    );
    assert_eq!(
        exp.expand_invocation_str("m_pat", "Some(x) | None => 0")
            .unwrap()
            .to_source_string(),
        "match val { Some(x) | None => 0 }"
    );
    assert_eq!(
        exp.expand_invocation_str("m_block", "{ let z = 9; z }")
            .unwrap()
            .to_source_string(),
        "fn run() { let z = 9; z }"
    );
    assert_eq!(
        exp.expand_invocation_str("m_item", "pub fn answer() -> i32 { 42 }")
            .unwrap()
            .to_source_string(),
        "pub fn answer() -> i32 { 42 }"
    );
    assert_eq!(
        exp.expand_invocation_str("m_lit", "-42")
            .unwrap()
            .to_source_string(),
        "-42"
    );
    assert_eq!(
        exp.expand_invocation_str("m_lit", "\"hello\"")
            .unwrap()
            .to_source_string(),
        "\"hello\""
    );
    assert_eq!(
        exp.expand_invocation_str("m_tt", "(1 + 2)")
            .unwrap()
            .to_source_string(),
        "(1 + 2)"
    );
    assert_eq!(
        exp.expand_invocation_str("m_meta", "derive(Debug, Clone)")
            .unwrap()
            .to_source_string(),
        "#[derive(Debug, Clone)] struct Dummy;"
    );
    assert_eq!(
        exp.expand_invocation_str("m_vis", "pub(crate) fn helper")
            .unwrap()
            .to_source_string(),
        "pub(crate) fn helper() {}"
    );
    assert_eq!(
        exp.expand_invocation_str("m_vis", "fn priv_helper")
            .unwrap()
            .to_source_string(),
        "fn priv_helper() {}"
    );
    assert_eq!(
        exp.expand_invocation_str("m_lt", "'static, str")
            .unwrap()
            .to_source_string(),
        "&'static str"
    );
}

#[test]
fn test_follow_set_validation_rejects_ambiguous_patterns() {
    let bad_expr_plus = "macro_rules! bad { ($a:expr + $b:expr) => { $a + $b }; }";
    let err = parse_macro_rules_in_source(bad_expr_plus).unwrap_err();
    assert!(err.message().contains("FOLLOW set"));

    let bad_expr_repeat_no_sep = "macro_rules! bad_rep { ($($e:expr)*) => { $($e);* }; }";
    assert!(parse_macro_rules_in_source(bad_expr_repeat_no_sep).is_err());

    let bad_ty_plus = "macro_rules! bad_ty { ($t:ty + $u:ty) => { $t }; }";
    assert!(parse_macro_rules_in_source(bad_ty_plus).is_err());

    let bad_opt_sep = "macro_rules! bad_q { ($($x:ident),?) => { $($x)? }; }";
    assert!(parse_macro_rules_in_source(bad_opt_sep).is_err());

    let valid = r#"
        macro_rules! good {
            ($($e:expr),* $(,)?) => { $($e);* };
            ($t:ty = $e:expr) => { let _: $t = $e; };
            ($p:pat | $q:pat => $res:expr) => { $res };
        }
    "#;
    let (defs, _) = parse_macro_rules_in_source(valid).expect("valid FOLLOW sets");
    assert_eq!(defs[0].rules().len(), 3);
    assert_eq!(FragmentKind::Expr.as_str(), "expr");
}

#[test]
fn test_repetitions_nested_optional_and_backtracking() {
    let mut exp = MacroExpander::new();
    exp.register_macro_rules(
        r#"
        macro_rules! my_vec {
            () => { Vec::new() };
            ($($elem:expr),+ $(,)?) => { { let mut v = Vec::new(); $(v.push($elem);)+ v } };
        }
        macro_rules! matrix {
            ($($($cell:expr),*);*) => { [ $( [ $($cell),* ] ),* ] };
        }
        macro_rules! opt_semi {
            ($x:ident $(; $y:expr)?) => { let $x = 0 $(+ $y)?; };
        }
        macro_rules! init_last {
            ($($head:tt)* , $last:tt) => { ($last, $($head)*) };
        }
        "#,
    )
    .unwrap();

    // Empty arm, `+` arm, and trailing optional comma `$(,)?`.
    assert_eq!(
        exp.expand_invocation_str("my_vec", "")
            .unwrap()
            .to_source_string(),
        "Vec::new()"
    );
    assert_eq!(
        exp.expand_invocation_str("my_vec", "1, 2, 3,")
            .unwrap()
            .to_source_string(),
        "{ let mut v = Vec::new(); v.push(1); v.push(2); v.push(3); v }"
    );

    // Nested repetition (`*;*`).
    assert_eq!(
        exp.expand_invocation_str("matrix", "1, 2; 3, 4")
            .unwrap()
            .to_source_string(),
        "[[1, 2], [3, 4]]"
    );

    // Optional `?` present and absent.
    assert_eq!(
        exp.expand_invocation_str("opt_semi", "acc")
            .unwrap()
            .to_source_string(),
        "let acc = 0;"
    );
    assert_eq!(
        exp.expand_invocation_str("opt_semi", "acc; 10")
            .unwrap()
            .to_source_string(),
        "let acc = 0 + 10;"
    );

    // Backtracking greedy `$($head:tt)* , $last:tt`.
    assert_eq!(
        exp.expand_invocation_str("init_last", "1, 2, 3")
            .unwrap()
            .to_source_string(),
        "(3, 1, 2)"
    );
}

#[test]
fn test_lock_step_repetition_mismatch_errors() {
    let mut exp = MacroExpander::new();
    exp.register_macro_rules(
        r#"
        macro_rules! zip_pairs {
            ([$($k:ident),*] => [$($v:expr),*]) => {
                $(($k, $v)),*
            };
        }
        "#,
    )
    .unwrap();

    let ok = exp
        .expand_invocation_str("zip_pairs", "[a, b] => [10, 20]")
        .unwrap();
    assert_eq!(ok.to_source_string(), "(a, 10), (b, 20)");

    let err = exp
        .expand_invocation_str("zip_pairs", "[a, b, c] => [10, 20]")
        .unwrap_err();
    assert!(err.message().contains("Lock-step repetition length mismatch"));
    assert!(err.message().contains("$k"));
    assert!(err.message().contains("3"));
    assert!(err.message().contains("$v"));
    assert!(err.message().contains("2"));
}

#[test]
fn test_hygienic_isolation_vs_captured_ident_and_nested_macros() {
    let mut exp = MacroExpander::new();
    let src = r#"
        macro_rules! swap {
            ($a:ident, $b:ident) => {
                let tmp = $a;
                $a = $b;
                $b = tmp;
            };
        }
        macro_rules! outer {
            ($v:ident) => {
                let tmp = 100;
                swap!(tmp, $v);
            };
        }
        fn main() {
            let mut tmp = 1;
            let mut y = 2;
            swap!(tmp, y);
            outer!(y);
        }
    "#;

    let expanded = exp.expand_source_macros(src).expect("hygienic expansion");
    // Caller's `tmp` and `y` must remain unmangled (`let mut tmp = 1;`), while macro-internal
    // `let tmp` declarations must receive distinct hygienic suffixes.
    assert!(expanded.contains("let mut tmp = 1;"));
    assert!(expanded.contains("let mut y = 2;"));
    assert!(expanded.contains("tmp = y;"));
    assert!(expanded.contains("__hyg_"));

    // Directly inspect TokenTree SyntaxContextIds on a single invocation:
    let mut direct = MacroExpander::new();
    direct
        .register_macro_rules("macro_rules! set_with_tmp { ($x:ident) => { let tmp = 5; $x = tmp; }; }")
        .unwrap();
    let out_stream = direct.expand_invocation_str("set_with_tmp", "tmp").unwrap();
    let flat = out_stream.flatten_tokens();

    let mut macro_tmp_ctxs = Vec::new();
    let mut caller_tmp_ctxs = Vec::new();
    for (idx, (tok, ctx, lex)) in flat.iter().enumerate() {
        if tok.kind == TokenKind::Ident && lex == "tmp" {
            if idx > 0 && flat[idx - 1].0.kind == TokenKind::KwLet {
                macro_tmp_ctxs.push(*ctx);
            } else if idx > 0 && flat[idx - 1].0.kind == TokenKind::Semi {
                caller_tmp_ctxs.push(*ctx);
            } else {
                macro_tmp_ctxs.push(*ctx);
            }
        }
    }
    assert_eq!(caller_tmp_ctxs, vec![SyntaxContextId::ROOT]);
    assert_eq!(macro_tmp_ctxs.len(), 2);
    assert_eq!(macro_tmp_ctxs[0], macro_tmp_ctxs[1]);
    assert_ne!(macro_tmp_ctxs[0], SyntaxContextId::ROOT);
    assert!(!direct
        .hygiene()
        .is_binding_visible(macro_tmp_ctxs[0], SyntaxContextId::ROOT));
}

#[test]
fn test_tt_muncher_recursive_expansion() {
    let mut exp = MacroExpander::new();
    exp.register_macro_rules(
        r#"
        macro_rules! sum_muncher {
            (@acc $total:expr) => { $total };
            (@acc $total:expr, $head:expr) => { $total + $head };
            (@acc $total:expr, $head:expr, $($rest:tt)+) => {
                sum_muncher!(@acc ($total + $head), $($rest)+)
            };
            ($head:expr, $($rest:tt)+) => {
                sum_muncher!(@acc $head, $($rest)+)
            };
            ($single:expr) => { $single };
        }
        "#,
    )
    .unwrap();

    let res = exp
        .expand_invocation_str("sum_muncher", "1, 2, 3, 4")
        .expect("tt muncher expansion");
    assert_eq!(res.to_source_string(), "((1 + 2) + 3) + 4");

    // Also test expanding inside a built-in unregistered macro call (`println!`).
    let in_builtin = TokenStream::from_source("println!(\"{}\", sum_muncher!(10, 20));").unwrap();
    let expanded_builtin = exp.expand_stream(&in_builtin).unwrap();
    assert_eq!(
        expanded_builtin.to_source_string(),
        "println!(\"{}\", 10 + 20);"
    );
}

#[test]
fn test_recursion_depth_limit_128_protection() {
    assert_eq!(DEFAULT_MAX_RECURSION_DEPTH, 128);
    let mut exp = MacroExpander::new();
    exp.register_macro_rules(
        r#"
        macro_rules! infinite {
            () => { infinite!() };
        }
        "#,
    )
    .unwrap();

    let err = exp.expand_invocation_str("infinite", "").unwrap_err();
    assert!(err.message().contains("recursion depth limit (128) exceeded"));
}

#[test]
fn test_public_api_surface_and_custom_depth() {
    let mut table = HygieneTable::new();
    assert!(table.is_empty());
    assert_eq!(table.len(), 1);
    let scoped = table.enter_scope(SyntaxContextId::ROOT, true);
    assert!(!table.is_empty());
    assert_eq!(table.len(), 2);

    let empty_stream = TokenStream::new();
    assert!(empty_stream.is_empty());
    assert_eq!(empty_stream.iter().count(), 0);

    let mapped = TokenStream::from_source("let x = (y);")
        .unwrap()
        .map_contexts(|_| scoped);
    assert_eq!(mapped.iter().count(), 5);

    let mut reg = MacroRegistry::new();
    assert!(reg.is_empty());

    let (defs, _) = parse_macro_rules_in_source(
        "macro_rules! pair { ($a:ident, $b:expr) => { let tmp = $b; ($a, tmp) }; }",
    )
    .unwrap();
    let def = defs.into_iter().next().unwrap();
    assert!(def.span().end > def.span().start);
    let rule = &def.rules()[0];
    assert!(!rule.matcher().is_empty());
    assert!(rule.span().end > rule.span().start);

    let args = TokenStream::from_source("caller_var, 7").unwrap();
    let bindings = match_macro_invocation(&def, &args).unwrap();
    assert!(bindings.contains("a"));
    assert_eq!(bindings.len(), 2);
    assert!(!bindings.is_empty());
    assert_eq!(bindings.iter().count(), 2);

    reg.register(def.clone());
    assert!(!reg.is_empty());

    let mut custom = MacroExpander::with_max_depth(3);
    assert_eq!(custom.registered_count(), 0);
    custom.register_def(def);
    assert!(custom.is_registered("pair"));
    assert_eq!(custom.registered_count(), 1);

    let expanded = custom.expand_invocation("pair", &args).unwrap();
    let rendered = custom.render_hygienic_source(&expanded);
    assert!(rendered.contains("tmp__hyg_"));
    assert!(rendered.contains("caller_var"));

    custom
        .register_macro_rules("macro_rules! loop_self { () => { loop_self!() }; }")
        .unwrap();
    let depth_err = custom.expand_invocation_str("loop_self", "").unwrap_err();
    assert!(depth_err.message().contains("limit (3)"));
    let _ = depth_err.span();
}

#[test]
fn test_scoped_preprocessor_fast_path_redefinition_and_field_hygiene() {
    use super::expand_source_tokens_scoped;

    // Fast path: source without `macro_rules` returns None with zero overhead.
    let plain = "fn main() -> i32 { let v = vec![1, 2]; println!(\"{}\", v.len()); 0 }";
    assert!(expand_source_tokens_scoped(plain).unwrap().is_none());

    // Comment mentioning `macro_rules` without an actual definition still returns None.
    let comment_only = "// macro_rules! not_a_macro\nfn main() -> i32 { 0 }";
    assert!(expand_source_tokens_scoped(comment_only).unwrap().is_none());

    // Field access `p.x`, struct field init `Point { x: x }`, and `println!` override stay intact.
    let src = r#"
        struct Point { x: i32 }
        macro_rules! make_pt {
            ($v:expr) => {{
                let x: i32 = $v;
                let p = Point { x: x + 1 };
                p.x
            }};
        }
        mod custom {
            macro_rules! println {
                ($e:expr) => { let logged = $e; };
            }
            pub fn run() { println!(42); }
        }
        fn main() -> i32 {
            let x: i32 = 5;
            println!("{}", x);
            make_pt!(x)
        }
    "#;
    let (toks, lexs) = expand_source_tokens_scoped(src)
        .expect("scoped expand")
        .expect("had macros");
    assert_eq!(toks.len(), lexs.len());
    assert_eq!(toks.last().unwrap().kind, TokenKind::Eof);

    // Ensure `p.x` and struct field label `x:` were NOT mangled, while local `let x` and `let p` WERE mangled.
    let joined = lexs.join(" ");
    assert!(joined.contains("Point { x : x__hyg_"), "got: {joined}");
    assert!(joined.contains("p__hyg_") && joined.contains(" . x"), "got: {joined}");
    assert!(!joined.contains(". x__hyg_"), "got: {joined}");
    assert!(joined.contains("logged__hyg_"), "got: {joined}");
    assert!(joined.contains("println ! ( \"{}\" , x )"), "got: {joined}");
}
