//! Wave D5 frontend & sema self-hosting regression tests.

use rux::core::pod_ast::ExprView;
use rux::sema::SemaAnalyzer;
use rux::syntax::{PodParser, SwarLexer, TokenKind};

#[test]
fn test_d5_lexer_unicode_hex_escapes_lifetimes_and_bom() {
    let src = "\u{FEFF}fn f<'a>(s: &'a str) -> i32 { let c = '\\u{000C}'; let h = '\\x7f'; let u = 'é'; c + h + u }";
    let toks = SwarLexer::tokenize(src);
    assert_eq!(toks[0].kind, TokenKind::KwFn);
    assert!(toks.iter().any(|t| t.kind == TokenKind::Lifetime && t.lexeme(src) == "'a"));
    assert!(toks.iter().any(|t| t.kind == TokenKind::IntLit(0x0C)));
    assert!(toks.iter().any(|t| t.kind == TokenKind::IntLit(0x7F)));
    assert!(toks.iter().any(|t| t.kind == TokenKind::IntLit('é' as i32)));
    let table = PodParser::parse_module(src).expect("BOM, unicode/hex char, and lifetime must parse");
    let sema = SemaAnalyzer::analyze(&table);
    assert!(sema.is_ok(), "unexpected sema diagnostics: {:?}", sema.diagnostics);
}

#[test]
fn test_d5_structs_variants_const_fn_static_and_patterns_sema_clean() {
    let src = r#"
pub(in crate::syntax) const MAX_LEN: usize = 4;
static SEED: i32 = 42;

pub struct Marker;
pub struct ExprId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TypeDesc {
    Unit,
    RawPtr { inner: u32, mutable: bool },
}

impl TypeDesc {
    pub const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unit, x) | (x, Self::Unit) => x,
            _ => Self::Unit,
        }
    }
}

pub struct Holder {
    pub val: i32,
}

impl Holder {
    fn set_val(&mut self, v: i32) {
        self.val = v;
    }
}

fn helper(arr: &[u32; 4], pairs: &[(i32, (u32, i32))], items: Vec<i32>) -> i32 {
    let [mut a, mut b, c, d] = *arr;
    a += b;
    let m = Marker;
    let id = ExprId(c + d);
    let _arr_rep = [ExprId(0); MAX_LEN];
    let td = TypeDesc::RawPtr { inner: id.0, mutable: true };
    let mut h = Holder { val: SEED };
    match id.0 {
        0 => h.set_val(1),
        _ => h.val = 2,
    }
    for (i, &(x, y)) in pairs.iter().enumerate() {
        let _ = (i, x, y);
    }
    let has_pos = items.iter().any(|&v| v > 0);
    let in_rng = (0x10..=0x20).contains(&0x15);
    match td {
        TypeDesc::Unit => return 0,
        TypeDesc::RawPtr { inner, mutable } => {
            if has_pos && in_rng && (a > 0) {
                let _ = (m, mutable);
                return inner as i32 + h.val;
            }
            return 1
        }
    }
}
"#;
    let table = PodParser::parse_module(src).expect("D5 constructs must parse");
    assert!(table
        .cold
        .pools()
        .ext
        .view()
        .extern_statics
        .iter()
        .any(|s| s.link_name.starts_with("__rux_local_static::")));
    assert!(table
        .functions
        .iter()
        .any(|f| table.symbols.resolve(f.name).starts_with("__rux_static_init::")));
    let (ecnt, _, _) = table.pod.footprint();
    assert!((0..ecnt).any(|i| matches!(
        table.pod.expr_node(rux::core::ExprId(i as u32)),
        Some((ExprView::StructInit { .. }, _))
    )));
    let sema = SemaAnalyzer::analyze(&table);
    assert!(sema.is_ok(), "unexpected sema diagnostics: {:?}", sema.diagnostics);
}

#[test]
fn test_d5_zero_bloat_minimal_sample_no_std_injection() {
    let minimal = "fn main() -> i32 { 40 + 2 }";
    let table = PodParser::parse_module(minimal).expect("minimal sample must parse");
    assert_eq!(table.functions.len(), 1);
    assert!(table.structs.is_empty());
    assert!(table.enums.is_empty());
}

#[test]
fn test_d5_sh1_real_sources_parse_cleanly() {
    let sh1_sources: &[(&str, &str)] = &[
        ("src/core/hash.rs", include_str!("../../src/core/hash.rs")),
        ("src/core/pod_ast.rs", include_str!("../../src/core/pod_ast.rs")),
        ("src/core/pod_pool.rs", include_str!("../../src/core/pod_pool.rs")),
        ("src/core/pod_hash.rs", include_str!("../../src/core/pod_hash.rs")),
        ("src/core/layout.rs", include_str!("../../src/core/layout.rs")),
        ("src/core/c_abi.rs", include_str!("../../src/core/c_abi.rs")),
        ("src/core/ext_meta.rs", include_str!("../../src/core/ext_meta.rs")),
        ("src/core/types.rs", include_str!("../../src/core/types.rs")),
        ("src/syntax/lexer.rs", include_str!("../../src/syntax/lexer.rs")),
        ("src/sema/diag/diagnostic.rs", include_str!("../../src/sema/diag/diagnostic.rs")),
        ("src/service/json.rs", include_str!("../../src/service/json.rs")),
    ];
    for &(path, src) in sh1_sources {
        let res = PodParser::parse_module(src);
        assert!(res.is_ok(), "{path} failed to parse: {:?}", res.err());
    }
}
