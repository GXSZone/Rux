//! Phase D Wave D4 real-world pure-Rust multi-crate parity and zero-bloat test suite.
//!
//! Covers:
//! 1. Baseline D4 T0 cold metadata and `COLLECTIONS_EXT` shard contracts.
//! 2. Zero-bloat Win64 PE Release size budgets (`showcase`, `telemetry_engine`, `rpn_calc`).
//! 3. Three substantial pure-Rust multi-file / multi-crate parity projects built and executed
//!    under host `rustc -O` (and `RUSTC=rux cargo build --release --offline` when
//!    `RUX_D4_FULL_STRICT=1`), asserting bit-for-byte stdout, exit code, and output file parity:
//!    - `mini_json`: multi-file JSON tokenizer + recursive-descent parser + pretty-printer.
//!    - `text_audit_cli`: multi-module CLI text/file analyzer (`PathBuf`, `read_dir`, iterators).
//!    - `proc_workspace_pro`: 4-crate workspace (`proc_macro`, `build.rs` + `include_str!`,
//!      `#[path = "..."]`, `dyn FnMut`, `async` state machine, and C FFI).

use rux::core::cold_meta::{
    AstColdMeta, LetElseMeta, MatchArmExtMeta, MatchPatKind, ModPathMeta, TupleMeta,
};
use rux::core::ext_meta::{ExtConfigOp, StdModuleMask, StdTierMode};
use rux::core::pod_ast::{AstTable, PodStmt, StmtView};
use rux::core::{ExprId, Span, StmtId, SymbolId, TargetTriple, TypeId};
use rux::syntax::PodParser;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rux_d4_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn rux_exe() -> &'static str {
    env!("CARGO_BIN_EXE_rux")
}

fn full_strict_enabled() -> bool {
    std::env::var("RUX_D4_FULL_STRICT").as_deref() == Ok("1")
}

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dir");
    }
    fs::write(path, content).expect("write test fixture file");
}

fn build_cargo_release(root: &Path, target_dir: &Path, bin_name: &str, use_rux: bool) -> PathBuf {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root)
        .args(["build", "--release", "--offline", "--target-dir"])
        .arg(target_dir)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER");
    if use_rux {
        cmd.env("RUSTC", rux_exe());
    } else {
        cmd.env_remove("RUSTC");
    }
    let out = cmd.output().expect("invoke cargo build --release --offline");
    assert!(
        out.status.success(),
        "cargo build --release --offline (use_rux={}) failed for `{}`:\nstdout:\n{}\nstderr:\n{}",
        use_rux,
        bin_name,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let exe = target_dir
        .join("release")
        .join(format!("{}{}", bin_name, TargetTriple::host().exe_suffix()));
    assert!(exe.is_file(), "missing built binary at {}", exe.display());
    exe
}

fn run_built_binary(exe: &Path, args: &[&Path]) -> Output {
    let mut cmd = Command::new(exe);
    for a in args {
        cmd.arg(a);
    }
    cmd.output().expect("execute built release binary")
}

fn verify_project_parity(
    root: &Path,
    bin_name: &str,
    input_dir: Option<&Path>,
    out_file_name: &str,
    check_stdout: fn(&str),
) {
    let rustc_exe = build_cargo_release(root, &root.join("target_rustc"), bin_name, false);
    let run_rustc_dir = root.join("run_rustc");
    fs::create_dir_all(&run_rustc_dir).expect("create run_rustc dir");
    let rustc_out_file = run_rustc_dir.join(out_file_name);
    let rustc_args: Vec<&Path> = match input_dir {
        Some(inp) => vec![inp, rustc_out_file.as_path()],
        None => vec![rustc_out_file.as_path()],
    };
    let rustc_run = run_built_binary(&rustc_exe, &rustc_args);
    assert_eq!(
        rustc_run.status.code(),
        Some(0),
        "`{}` (host rustc) exited {:?}:\nstdout:\n{}\nstderr:\n{}",
        bin_name,
        rustc_run.status.code(),
        String::from_utf8_lossy(&rustc_run.stdout),
        String::from_utf8_lossy(&rustc_run.stderr)
    );
    let rustc_stdout = String::from_utf8_lossy(&rustc_run.stdout);
    check_stdout(&rustc_stdout);
    let rustc_file_bytes = fs::read(&rustc_out_file).expect("read rustc output artifact");
    assert!(!rustc_file_bytes.is_empty(), "`{}` produced empty output artifact", bin_name);

    if !full_strict_enabled() {
        return;
    }

    let rux_exe_path = build_cargo_release(root, &root.join("target_rux"), bin_name, true);
    let run_rux_dir = root.join("run_rux");
    fs::create_dir_all(&run_rux_dir).expect("create run_rux dir");
    let rux_out_file = run_rux_dir.join(out_file_name);
    let rux_args: Vec<&Path> = match input_dir {
        Some(inp) => vec![inp, rux_out_file.as_path()],
        None => vec![rux_out_file.as_path()],
    };
    let rux_run = run_built_binary(&rux_exe_path, &rux_args);
    assert_eq!(
        rux_run.status.code(),
        rustc_run.status.code(),
        "`{}` exit code mismatch: rux={:?}, rustc={:?}\nrux stderr:\n{}\nrustc stderr:\n{}",
        bin_name,
        rux_run.status.code(),
        rustc_run.status.code(),
        String::from_utf8_lossy(&rux_run.stderr),
        String::from_utf8_lossy(&rustc_run.stderr)
    );
    assert_eq!(
        rux_run.stdout,
        rustc_run.stdout,
        "`{}` stdout parity mismatch:\n--- rux ---\n{}\n--- rustc ---\n{}",
        bin_name,
        String::from_utf8_lossy(&rux_run.stdout),
        rustc_stdout
    );
    let rux_file_bytes = fs::read(&rux_out_file).expect("read rux output artifact");
    assert_eq!(
        rux_file_bytes,
        rustc_file_bytes,
        "`{}` output file `{}` byte-for-byte parity mismatch",
        bin_name,
        out_file_name
    );
}

#[test]
fn test_d4_t0_cold_meta_and_collections_ext_contract() {
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(StdModuleMask::COLLECTIONS_EXT, StdModuleMask(1 << 6));
    assert!(StdModuleMask::WITH_COLLECTIONS_EXT.contains(StdModuleMask::ALL));
    assert!(StdModuleMask::WITH_COLLECTIONS_EXT.contains(StdModuleMask::COLLECTIONS_EXT));

    let mut ast = AstTable::default();
    let sym_a = ast.symbols.intern("val");
    let sym_mod = ast.symbols.intern("submod");
    let sp = Span::new(10, 42);

    let pat = MatchPatKind::Or(vec![
        MatchPatKind::Range { start: 1, end: 5, inclusive: true },
        MatchPatKind::Tuple(vec![MatchPatKind::Wildcard, MatchPatKind::Binding(sym_a)]),
    ]);
    let arm_idx = ast.cold.push_match_arm_ext(MatchArmExtMeta {
        arm_span: sp,
        guard: Some(ExprId(7)),
        pat: pat.clone(),
    });
    assert_eq!(ast.cold.match_arm_ext(arm_idx).and_then(|m| m.guard), Some(ExprId(7)));
    assert_eq!(ast.cold.match_arm_ext_by_span(sp).map(|m| &m.pat), Some(&pat));

    let le_idx = ast.cold.push_let_else(LetElseMeta {
        pat: MatchPatKind::BoolLit(true),
        init: ExprId(3),
        else_start: 12,
        else_len: 2,
        span: sp,
    });
    let (stmt_start, stmt_len) = ast.pod.push_stmts(&[(StmtView::LetElse(le_idx), sp)]);
    assert_eq!(stmt_len, 1);
    assert_eq!(ast.pod.stmt_node(StmtId(stmt_start)), Some((StmtView::LetElse(le_idx), sp)));
    assert_eq!(ast.cold.let_else(le_idx).map(|m| m.else_len), Some(2));

    let mp_idx = ast.cold.register_mod_path(ModPathMeta {
        mod_name: sym_mod,
        file_path: "custom/sub.rs".to_string(),
        span: sp,
    });
    assert_eq!(ast.cold.mod_path(mp_idx).map(|m| m.file_path.as_str()), Some("custom/sub.rs"));
    assert_eq!(ast.cold.mod_path_by_name(sym_mod).map(|m| m.file_path.as_str()), Some("custom/sub.rs"));

    let tup_ty = ast.cold.intern_tuple(TupleMeta {
        elem_types: vec![TypeId::I32, TypeId::BOOL, TypeId::I64, TypeId::U8],
        elem_offsets: vec![0, 4, 8, 16],
        size_bytes: 24,
        align_bytes: 8,
        is_copy: true,
        span: sp,
    });
    assert_eq!(
        ast.cold.tuple_meta(tup_ty.tuple_idx().expect("tuple idx")).map(|t| t.elem_types.len()),
        Some(4)
    );

    let no_std_src = "#![no_std]\nfn main() -> i32 { 0 }\n";
    let no_std_ast = PodParser::parse_module(no_std_src).expect("parse no_std");
    assert_eq!(no_std_ast.cold.pools().ext.view().std_mode, Some(StdTierMode::NoStd));
    assert_eq!(no_std_ast.cold.pools().ext.view().std_mask, StdModuleMask::NONE);

    let col_src = r#"
use std::collections::{BTreeMap, BTreeSet, VecDeque};
fn probe() -> usize {
    let m: BTreeMap<i32, i32> = BTreeMap::new();
    let s: BTreeSet<i32> = BTreeSet::new();
    let d: VecDeque<i32> = VecDeque::new();
    m.len() + s.len() + d.len()
}
"#;
    let col_ast = PodParser::parse_module(col_src).expect("parse collections_ext");
    let ext = col_ast.cold.pools().ext.view();
    assert!(ext.std_mask.contains(StdModuleMask::COLLECTIONS_EXT));
    assert!(ext.std_mask.contains(StdModuleMask::CORE_ALLOC));
    let struct_names: Vec<&str> = col_ast.structs.iter().map(|s| col_ast.symbols.resolve(s.name)).collect();
    for expected in ["BTreeMap__i32__i32", "BTreeSet__i32", "VecDeque__i32"] {
        assert!(struct_names.contains(&expected), "missing `{}` in {:?}", expected, struct_names);
    }

    let mut cold = AstColdMeta::new();
    cold.pools_mut().ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::COLLECTIONS_EXT));
    assert_eq!(cold.ext.view().std_mask, StdModuleMask::COLLECTIONS_EXT);
    let _ = SymbolId::NONE;
}

#[test]
fn test_d4_zero_bloat_release_pe_sizes() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let tmp = make_temp_dir("zero_bloat");
    let cases = [
        ("samples/showcase.rs", "showcase.exe", 2048u64),
        ("samples/telemetry_engine", "telemetry_engine.exe", 4608u64),
        ("samples/rpn_calc", "rpn_calc.exe", 8704u64),
    ];
    for (rel_input, out_name, max_bytes) in cases {
        let input_path = manifest_dir.join(rel_input);
        let out_path = tmp.0.join(out_name);
        let build = Command::new(rux_exe())
            .args([
                "build",
                input_path.to_str().expect("utf8 input path"),
                "--opt",
                "--no-cache",
                "--target",
                "x86_64-windows",
                "--out",
                out_path.to_str().expect("utf8 out path"),
            ])
            .output()
            .unwrap_or_else(|e| panic!("failed to invoke rux build for `{}`: {}", rel_input, e));
        assert!(
            build.status.success(),
            "rux build `{}` failed:\nstdout:\n{}\nstderr:\n{}",
            rel_input,
            String::from_utf8_lossy(&build.stdout),
            String::from_utf8_lossy(&build.stderr)
        );
        let bytes = fs::read(&out_path).expect("read Win64 PE output");
        assert!(bytes.starts_with(b"MZ"), "`{}` missing MZ header", rel_input);
        let size = bytes.len() as u64;
        assert!(size <= max_bytes, "`{}` Win64 PE size {} B > {} B", rel_input, size, max_bytes);
    }
}

fn write_mini_json_project(root: &Path) {
    write_file(
        &root.join("Cargo.toml"),
        "[package]\nname = \"mini_json\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [profile.release]\nopt-level = 3\n",
    );
    write_file(
        &root.join("src/lexer.rs"),
        r#"
#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    LBrace, RBrace, LBracket, RBracket, Colon, Comma,
    Null, Bool(bool), Num(i64), Str(String),
}
pub fn classify_ident_char(ch: char) -> u8 {
    match ch { '0'..='9' => 1, 'a'..='z' | 'A'..='Z' => 2, _ => 0 }
}
fn parse_escaped(bytes: &[u8], i: &mut usize) -> Result<String, String> {
    let mut s = String::new();
    while *i < bytes.len() {
        let b = bytes[*i];
        *i += 1;
        match b {
            b'"' => return Ok(s),
            b'\\' => {
                if *i >= bytes.len() { return Err(String::from("unterminated escape")); }
                let esc = bytes[*i];
                *i += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'n' => s.push('\n'),
                    b't' => s.push('\t'),
                    _ => return Err(String::from("unsupported escape")),
                }
            }
            c if c >= 32 => s.push(c as char),
            _ => return Err(String::from("control char in string")),
        }
    }
    Err(String::from("unterminated string"))
}
pub fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let mut out: Vec<Token> = Vec::new();
    let mut i: usize = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            w if w == b' ' || w == b'\n' || w == b'\r' || w == b'\t' => { i += 1; }
            b'{' => { out.push(Token::LBrace); i += 1; }
            b'}' => { out.push(Token::RBrace); i += 1; }
            b'[' => { out.push(Token::LBracket); i += 1; }
            b']' => { out.push(Token::RBracket); i += 1; }
            b':' => { out.push(Token::Colon); i += 1; }
            b',' => { out.push(Token::Comma); i += 1; }
            b'"' => { i += 1; out.push(Token::Str(parse_escaped(bytes, &mut i)?)); }
            b'-' | b'0'..=b'9' => {
                let mut neg = false;
                if bytes[i] == b'-' { neg = true; i += 1; }
                let mut acc: i64 = 0;
                let mut digits = 0;
                while i < bytes.len() {
                    let d = bytes[i];
                    match d {
                        b'0'..=b'9' => { acc = acc * 10 + ((d - b'0') as i64); digits += 1; i += 1; }
                        _ => break,
                    }
                }
                if digits == 0 { return Err(String::from("expected digits")); }
                out.push(Token::Num(if neg { -acc } else { acc }));
            }
            b'a'..=b'z' => {
                let start = i;
                while i < bytes.len() && classify_ident_char(bytes[i] as char) == 2 { i += 1; }
                match &input[start..i] {
                    "true" => out.push(Token::Bool(true)),
                    "false" => out.push(Token::Bool(false)),
                    "null" => out.push(Token::Null),
                    w => return Err(format!("unknown keyword: {}", w)),
                }
            }
            _ => return Err(format!("unexpected byte: {}", b)),
        }
    }
    Ok(out)
}
"#,
    );
    write_file(
        &root.join("src/parser.rs"),
        r#"
use crate::lexer::Token;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null, Bool(bool), Num(i64), Str(String),
    Arr(Vec<JsonValue>), Obj(BTreeMap<String, JsonValue>),
}
pub struct Parser { tokens: Vec<Token>, pos: usize }
impl Parser {
    pub fn new(tokens: Vec<Token>) -> Parser { Parser { tokens, pos: 0 } }
    fn peek(&self) -> Option<&Token> { self.tokens.get(self.pos) }
    fn next_tok(&mut self) -> Option<Token> {
        if self.pos >= self.tokens.len() { return None; }
        let t = self.tokens[self.pos].clone();
        self.pos += 1;
        Some(t)
    }
    pub fn parse(&mut self) -> Result<JsonValue, String> {
        let val = self.parse_value(0)?;
        if self.pos != self.tokens.len() { return Err(String::from("trailing tokens")); }
        Ok(val)
    }
    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > 32 { return Err(String::from("max depth exceeded")); }
        let Some(tok) = self.next_tok() else { return Err(String::from("unexpected eof")); };
        match tok {
            Token::Null => Ok(JsonValue::Null),
            Token::Bool(b) => Ok(JsonValue::Bool(b)),
            Token::Num(n) if n < 0 => Ok(JsonValue::Num(n)),
            Token::Num(n) => Ok(JsonValue::Num(n)),
            Token::Str(s) => Ok(JsonValue::Str(s)),
            Token::LBracket => self.parse_array(depth),
            Token::LBrace => self.parse_object(depth),
            _ => Err(String::from("unexpected token")),
        }
    }
    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        let mut items: Vec<JsonValue> = Vec::new();
        if let Some(Token::RBracket) = self.peek() { let _ = self.next_tok(); return Ok(JsonValue::Arr(items)); }
        loop {
            items.push(self.parse_value(depth + 1)?);
            let Some(sep) = self.next_tok() else { return Err(String::from("unclosed array")); };
            match sep {
                Token::Comma => continue,
                Token::RBracket => break,
                _ => return Err(String::from("expected ',' or ']'")),
            }
        }
        Ok(JsonValue::Arr(items))
    }
    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        let mut map: BTreeMap<String, JsonValue> = BTreeMap::new();
        if let Some(Token::RBrace) = self.peek() { let _ = self.next_tok(); return Ok(JsonValue::Obj(map)); }
        loop {
            let Some(Token::Str(key)) = self.next_tok() else { return Err(String::from("expected object key")); };
            let Some(Token::Colon) = self.next_tok() else { return Err(String::from("expected ':'")); };
            let val = self.parse_value(depth + 1)?;
            map.insert(key, val);
            let Some(sep) = self.next_tok() else { return Err(String::from("unclosed object")); };
            match sep {
                Token::Comma => continue,
                Token::RBrace => break,
                _ => return Err(String::from("expected ',' or '}'")),
            }
        }
        Ok(JsonValue::Obj(map))
    }
}
"#,
    );
    write_file(
        &root.join("src/printer.rs"),
        r#"
use crate::parser::JsonValue;
fn push_indent(out: &mut String, indent: usize) {
    let mut i = 0;
    while i < indent { out.push_str("  "); i += 1; }
}
pub fn count_nodes(val: &JsonValue) -> usize {
    match val {
        JsonValue::Arr(items) => {
            let mut sum = 1;
            for item in items { sum += count_nodes(item); }
            sum
        }
        JsonValue::Obj(map) => {
            let mut sum = 1;
            for (_, v) in map.iter() { sum += count_nodes(v); }
            sum
        }
        _ => 1,
    }
}
pub fn pretty_print(val: &JsonValue, indent: usize, out: &mut String) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Num(n) => out.push_str(&format!("{}", n)),
        JsonValue::Str(s) => {
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\t' => out.push_str("\\t"),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        JsonValue::Arr(items) if items.is_empty() => out.push_str("[]"),
        JsonValue::Arr(items) => {
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                push_indent(out, indent + 1);
                pretty_print(item, indent + 1, out);
                if idx + 1 < items.len() { out.push(','); }
                out.push('\n');
            }
            push_indent(out, indent);
            out.push(']');
        }
        JsonValue::Obj(map) if map.is_empty() => out.push_str("{}"),
        JsonValue::Obj(map) => {
            out.push_str("{\n");
            let mut idx = 0;
            for (k, v) in map.iter() {
                push_indent(out, indent + 1);
                out.push('"');
                out.push_str(k.as_str());
                out.push_str("\": ");
                pretty_print(v, indent + 1, out);
                if idx + 1 < map.len() { out.push(','); }
                out.push('\n');
                idx += 1;
            }
            push_indent(out, indent);
            out.push('}');
        }
    }
}
"#,
    );
    write_file(
        &root.join("src/main.rs"),
        r##"
mod lexer;
mod parser;
mod printer;
use lexer::tokenize;
use parser::{JsonValue, Parser};
use printer::{count_nodes, pretty_print};
use std::env;
use std::fs::File;
use std::io::Write;

fn parse_doc(src: &str) -> Result<JsonValue, String> {
    let toks = tokenize(src)?;
    let mut p = Parser::new(toks);
    p.parse()
}
fn main() {
    let args: Vec<String> = env::args().collect();
    let out_path = if args.len() >= 2 { args[1].as_str() } else { "mini_json_out.json" };
    let payload = r#"{"zeta":-42,"alpha":[true,null,"hi\n\"rux\""],"meta":{"ver":4,"tags":[]}}"#;
    let Ok(val) = parse_doc(payload) else { std::process::exit(2); };
    let nodes = count_nodes(&val);
    let mut pretty = String::new();
    pretty_print(&val, 0, &mut pretty);
    let Err(err_msg) = parse_doc("{\"broken\":}") else { std::process::exit(3); };
    let meta_key = String::from("meta");
    let has_meta = match &val { JsonValue::Obj(m) => m.get(&meta_key).is_some(), _ => false };
    let report = format!("nodes={} has_meta={} err={}\n{}\n", nodes, has_meta, err_msg, pretty);
    print!("{}", report);
    let mut f = File::create(out_path).unwrap();
    let _ = f.write_all(report.as_bytes());
    let _ = f.flush();
}
"##,
    );
}

#[test]
fn test_d4_e2e_1_mini_json_parity() {
    let tmp = make_temp_dir("mini_json");
    write_mini_json_project(&tmp.0);
    verify_project_parity(&tmp.0, "mini_json", None, "mini_json_pretty.json", |stdout| {
        assert!(stdout.contains("nodes=9 has_meta=true"), "stdout:\n{}", stdout);
        assert!(stdout.contains("\"alpha\": ["), "stdout:\n{}", stdout);
        assert!(stdout.contains("\"zeta\": -42"), "stdout:\n{}", stdout);
    });
}

fn write_text_audit_cli_project(root: &Path, fixtures_dir: &Path) {
    write_file(
        &fixtures_dir.join("alpha.log"),
        "# comment ignored\n\nWARN disk latency high\nINFO worker booted\nERR timeout on node7\n",
    );
    write_file(
        &fixtures_dir.join("beta.txt"),
        "INFO check ok\nWARN disk queue full\n# trailing comment\n",
    );
    write_file(&fixtures_dir.join("skip.bin"), "binary ignored");
    write_file(
        &root.join("Cargo.toml"),
        "[package]\nname = \"text_audit_cli\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [profile.release]\nopt-level = 3\n",
    );
    write_file(
        &root.join("src/model.rs"),
        r#"
#[derive(Debug, Clone, PartialEq)]
pub struct LineFinding {
    pub file_tag: String,
    pub line_no: usize,
    pub checksum: u8,
    pub kind: String,
}
#[derive(Debug, Clone, PartialEq)]
pub struct AuditReport {
    pub files_scanned: usize,
    pub findings: Vec<LineFinding>,
    pub tag_summary: Vec<(String, usize)>,
    pub unique_words: Vec<String>,
}
"#,
    );
    write_file(
        &root.join("src/scanner.rs"),
        r#"
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

pub fn collect_sorted_files(dir: &PathBuf) -> Result<Vec<(String, PathBuf)>, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir failed: {:?}", e))?;
    let mut names: BTreeSet<String> = BTreeSet::new();
    for item in entries {
        let entry = item.map_err(|e| format!("dir entry error: {:?}", e))?;
        let fname = entry.file_name().into_string().unwrap_or_default();
        if fname.ends_with(".log") || fname.ends_with(".txt") {
            names.insert(fname);
        }
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for name in names.iter() {
        files.push((name.clone(), dir.join(name.as_str())));
    }
    Ok(files)
}
"#,
    );
    write_file(
        &root.join("src/analyzer.rs"),
        r#"
use crate::model::{AuditReport, LineFinding};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;

fn line_checksum(s: &str) -> u8 {
    let mut acc: u8 = 0x5A;
    for b in s.as_bytes() { acc = acc.wrapping_add(*b) ^ 0x13; }
    acc
}
pub fn analyze_files(files: &[(String, PathBuf)]) -> Result<AuditReport, String> {
    let mut findings: Vec<LineFinding> = Vec::new();
    let mut tag_counts: HashMap<String, usize> = HashMap::new();
    let mut words: BTreeSet<String> = BTreeSet::new();
    for (name, path) in files {
        let content = fs::read_to_string(path).map_err(|e| format!("read failed: {:?}", e))?;
        let parsed: Vec<LineFinding> = content
            .lines()
            .enumerate()
            .filter_map(|(idx, raw)| {
                let trimmed = raw.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') { return None; }
                let tag = if trimmed.contains("ERR") { "ERR" }
                    else if trimmed.contains("WARN") { "WARN" }
                    else { "INFO" };
                Some(LineFinding {
                    file_tag: name.clone(),
                    line_no: idx + 1,
                    checksum: line_checksum(trimmed),
                    kind: String::from(tag),
                })
            })
            .collect();
        for f in parsed {
            let prev = tag_counts.get(&f.kind).copied().unwrap_or(0);
            tag_counts.insert(f.kind.clone(), prev + 1);
            words.insert(f.kind.clone());
            findings.push(f);
        }
    }
    let mut ordered_tags: BTreeSet<String> = BTreeSet::new();
    for k in tag_counts.keys() { ordered_tags.insert(k.clone()); }
    let mut tag_summary: Vec<(String, usize)> = Vec::new();
    for k in ordered_tags.iter() {
        tag_summary.push((k.clone(), tag_counts.get(k).copied().unwrap_or(0)));
    }
    Ok(AuditReport {
        files_scanned: files.len(),
        findings,
        tag_summary,
        unique_words: words.iter().cloned().collect(),
    })
}
pub fn format_report(rep: &AuditReport) -> String {
    let mut out = format!(
        "files={} findings={} unique={}\n",
        rep.files_scanned, rep.findings.len(), rep.unique_words.len()
    );
    for f in &rep.findings {
        out.push_str(&format!("{:>6} {:02X} {} {}\n", f.line_no, f.checksum, f.file_tag, f.kind));
    }
    for (k, v) in &rep.tag_summary {
        out.push_str(&format!("tag:{}={}\n", k, v));
    }
    out
}
"#,
    );
    write_file(
        &root.join("src/main.rs"),
        r#"
mod analyzer;
mod model;
mod scanner;
use analyzer::{analyze_files, format_report};
use scanner::collect_sorted_files;
use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();
    let in_dir = PathBuf::from(args[1].as_str());
    let out_path = args[2].as_str();
    let files = collect_sorted_files(&in_dir).unwrap();
    let rep = analyze_files(&files).unwrap();
    assert!(rep == rep.clone());
    let mut text = format_report(&rep);
    if let Some(first) = rep.findings.first() {
        text.push_str(&format!("first_debug={:?}\n", first));
    }
    print!("{}", text);
    let mut f = File::create(out_path).unwrap();
    let _ = f.write_all(text.as_bytes());
    let _ = f.flush();
}
"#,
    );
}

#[test]
fn test_d4_e2e_2_text_audit_cli_parity() {
    let tmp = make_temp_dir("text_audit");
    let fixtures_dir = tmp.0.join("fixtures");
    let proj_dir = tmp.0.join("proj");
    write_text_audit_cli_project(&proj_dir, &fixtures_dir);
    verify_project_parity(
        &proj_dir,
        "text_audit_cli",
        Some(fixtures_dir.as_path()),
        "audit_report.txt",
        |stdout| {
            assert!(stdout.contains("files=2 findings=5 unique=3"), "stdout:\n{}", stdout);
            assert!(stdout.contains("tag:ERR=1"), "stdout:\n{}", stdout);
            assert!(stdout.contains("tag:INFO=2"), "stdout:\n{}", stdout);
            assert!(stdout.contains("tag:WARN=2"), "stdout:\n{}", stdout);
            assert!(stdout.contains("first_debug=LineFinding"), "stdout:\n{}", stdout);
        },
    );
}

fn write_proc_workspace_pro(root: &Path) {
    write_file(
        &root.join("Cargo.toml"),
        "[workspace]\n\
         members = [\"crates/pro_macros\", \"crates/pro_ffi\", \"crates/pro_engine\", \"crates/pro_app\"]\n\
         resolver = \"2\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &root.join("crates/pro_macros/Cargo.toml"),
        "[package]\nname = \"pro_macros\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [lib]\nproc-macro = true\n",
    );
    write_file(
        &root.join("crates/pro_macros/src/lib.rs"),
        r#"
extern crate proc_macro;
use proc_macro::TokenStream;

fn parse_struct_ident(src: &str) -> String {
    let b = src.as_bytes();
    let mut i = 0usize;
    while i + 6 < b.len() {
        let hit = b[i] == b's' && b[i + 1] == b't' && b[i + 2] == b'r'
            && b[i + 3] == b'u' && b[i + 4] == b'c' && b[i + 5] == b't'
            && (i == 0 || b[i - 1] <= 32) && b[i + 6] <= 32;
        if hit {
            let mut j = i + 6;
            while j < b.len() && b[j] <= 32 { j += 1; }
            let mut name = String::new();
            while j < b.len() {
                let c = b[j];
                let ok = (c >= b'A' && c <= b'Z') || (c >= b'a' && c <= b'z') || (c >= b'0' && c <= b'9') || c == b'_';
                if ok { name.push(c as char); j += 1; } else { break; }
            }
            if !name.is_empty() { return name; }
        }
        i += 1;
    }
    String::from("Unknown")
}
#[proc_macro_derive(AuditStamp)]
pub fn derive_audit_stamp(input: TokenStream) -> TokenStream {
    let name = parse_struct_ident(input.to_string().as_str());
    format!("impl {} {{ pub fn audit_stamp(&self) -> i32 {{ 37 }} }}", name)
        .parse::<TokenStream>().unwrap()
}
#[proc_macro]
pub fn pro_magic(_input: TokenStream) -> TokenStream {
    "pub fn pro_macro_magic() -> i32 { 91 }".parse::<TokenStream>().unwrap()
}
"#,
    );
    write_file(
        &root.join("crates/pro_ffi/Cargo.toml"),
        "[package]\nname = \"pro_ffi\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &root.join("crates/pro_ffi/src/lib.rs"),
        r#"
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NativePacket { pub id: i32, pub weight: i32 }

#[cfg_attr(windows, link(name = "legacy_stdio_definitions"))]
#[cfg_attr(unix, link(name = "c"))]
extern "C" {
    fn qsort(base: *mut u8, nmemb: usize, size: usize, cmp: extern "C" fn(*const u8, *const u8) -> i32);
}
#[no_mangle]
pub extern "C" fn pro_ffi_fold(pkt: NativePacket, scale: i32) -> i64 {
    ((pkt.id as i64) * 17 + (pkt.weight as i64)) * (scale as i64)
}
extern "C" fn cmp_i32_asc(a: *const u8, b: *const u8) -> i32 {
    unsafe {
        let (va, vb) = (*(a as *const i32), *(b as *const i32));
        if va < vb { -1 } else if va > vb { 1 } else { 0 }
    }
}
pub fn run_ffi_suite() -> i64 {
    let mut vals: [i32; 4] = [30, 5, 18, 12];
    unsafe { qsort(vals.as_mut_ptr() as *mut u8, 4, 4, cmp_i32_asc); }
    pro_ffi_fold(NativePacket { id: vals[0], weight: vals[3] }, 3)
}
"#,
    );
    write_file(
        &root.join("crates/pro_engine/Cargo.toml"),
        "[package]\nname = \"pro_engine\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\npro_macros = { path = \"../pro_macros\" }\n",
    );
    write_file(
        &root.join("crates/pro_engine/build.rs"),
        r#"
use std::env;
use std::fs::File;
use std::io::Write;
fn main() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let mut f = File::create(&format!("{}/banner.txt", out_dir)).unwrap();
    let _ = f.write_all(b"PRO_BANNER_42");
    let _ = f.flush();
    println!("cargo:rustc-cfg=pro_ready");
    println!("cargo:rustc-env=PRO_BUILD_TAG=d4_pro_2026");
}
"#,
    );
    write_file(
        &root.join("crates/pro_engine/src/extra/codec.rs"),
        r#"
#[derive(Debug, Clone, PartialEq)]
pub struct CodecFrame { pub tag: i32, pub payload: i32 }
pub fn encode_frame(tag: i32, payload: i32) -> CodecFrame {
    CodecFrame { tag, payload: (payload * 3) ^ 0x15 }
}
"#,
    );
    write_file(
        &root.join("crates/pro_engine/src/lib.rs"),
        r#"
#[path = "extra/codec.rs"]
mod codec;
use pro_macros::{pro_magic, AuditStamp};
use std::boxed::Box;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

pub const GENERATED_BANNER: &str = include_str!(concat!(env!("OUT_DIR"), "/banner.txt"));
pro_magic!();

#[cfg(pro_ready)]
pub fn build_tag() -> &'static str { env!("PRO_BUILD_TAG") }

#[derive(Debug, Clone, AuditStamp)]
pub struct EngineJob { pub id: i32, pub load: i32 }

pub fn make_codec_summary(tag: i32, payload: i32) -> String {
    let frame = codec::encode_frame(tag, payload);
    let cloned = frame.clone();
    format!("{:?}:eq={}", cloned, frame == cloned)
}
pub fn run_dyn_fn_mut(items: &[i32], cb: &mut dyn FnMut(i32) -> i32) -> i32 {
    let mut total = 0;
    let mut i = 0;
    while i < items.len() { total += cb(items[i]); i += 1; }
    total
}
pub fn run_boxed_fn_mut(items: &[i32]) -> i32 {
    let mut bias = 2;
    let mut cb: Box<dyn FnMut(i32) -> i32> = Box::new(|v: i32| -> i32 { bias += 1; v + bias });
    let mut acc = 0;
    let mut i = 0;
    while i < items.len() { acc += cb(items[i]); i += 1; }
    acc
}
struct StepYield { rem: i32, val: i32 }
impl Future for StepYield {
    type Output = i32;
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<i32> {
        if self.rem > 0 { self.rem -= 1; Poll::Pending } else { Poll::Ready(self.val) }
    }
}
fn rw_clone(data: *const ()) -> RawWaker {
    RawWaker::new(data, unsafe { &*(data as *const RawWakerVTable) })
}
fn rw_noop(_data: *const ()) {}
async fn async_stage(x: i32) -> i32 { StepYield { rem: 1, val: x + 9 }.await }
pub fn run_async_engine(seed: i32) -> i32 {
    let mut fut = async move {
        let a = async_stage(seed).await;
        StepYield { rem: 1, val: a * 2 }.await
    };
    let vt_ptr = Box::into_raw(Box::new(RawWakerVTable::new(rw_clone, rw_noop, rw_noop, rw_noop)));
    let waker = unsafe { Waker::from_raw(RawWaker::new(vt_ptr as *const (), &*vt_ptr)) };
    let mut cx = Context::from_waker(&waker);
    let ans;
    loop {
        let pinned = unsafe { Pin::new_unchecked(&mut fut) };
        match Future::poll(pinned, &mut cx) {
            Poll::Ready(v) => { ans = v; break; }
            Poll::Pending => {}
        }
    }
    drop(cx);
    drop(waker);
    unsafe { let _ = Box::from_raw(vt_ptr); }
    ans
}
"#,
    );
    write_file(
        &root.join("crates/pro_app/Cargo.toml"),
        "[package]\nname = \"pro_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\npro_engine = { path = \"../pro_engine\" }\n\
         pro_ffi = { path = \"../pro_ffi\" }\npro_macros = { path = \"../pro_macros\" }\n",
    );
    write_file(
        &root.join("crates/pro_app/src/main.rs"),
        r#"
use pro_engine::{
    build_tag, make_codec_summary, pro_macro_magic, run_async_engine, run_boxed_fn_mut,
    run_dyn_fn_mut, EngineJob, GENERATED_BANNER,
};
use pro_ffi::run_ffi_suite;
use pro_macros::AuditStamp;
use std::env;
use std::fs::File;
use std::io::Write;

#[derive(Debug, Clone, AuditStamp)]
struct AppRecord { code: i32 }

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_path = if args.len() >= 2 { args[1].as_str() } else { "pro_report.txt" };
    let job = EngineJob { id: 7, load: 11 };
    let job_copy = job.clone();
    let rec = AppRecord { code: 5 };
    let mut state = 10;
    let dyn_sum = run_dyn_fn_mut(&[1, 2, 3], &mut |v| { state += v; v + state });
    let summary = format!(
        "banner={} tag={} magic={} stamp={} job_stamp={} dyn={} boxed={} async={} ffi={} codec={} job={:?} rec={:?}\n",
        GENERATED_BANNER,
        build_tag(),
        pro_macro_magic(),
        rec.audit_stamp(),
        job_copy.audit_stamp(),
        dyn_sum,
        run_boxed_fn_mut(&[4, 5]),
        run_async_engine(6),
        run_ffi_suite(),
        make_codec_summary(2, 9),
        job_copy,
        rec,
    );
    print!("{}", summary);
    let mut f = File::create(out_path).unwrap();
    let _ = f.write_all(summary.as_bytes());
    let _ = f.flush();
}
"#,
    );
}

#[test]
fn test_d4_e2e_3_proc_workspace_pro_parity() {
    let tmp = make_temp_dir("proc_ws_pro");
    write_proc_workspace_pro(&tmp.0);
    verify_project_parity(&tmp.0, "pro_app", None, "pro_report.txt", |stdout| {
        assert!(stdout.contains("banner=PRO_BANNER_42"), "stdout:\n{}", stdout);
        assert!(stdout.contains("tag=d4_pro_2026 magic=91 stamp=37 job_stamp=37"), "stdout:\n{}", stdout);
        assert!(stdout.contains("dyn=46 boxed=16 async=30 ffi=345"), "stdout:\n{}", stdout);
        assert!(stdout.contains("CodecFrame { tag: 2, payload: 14 }"), "stdout:\n{}", stdout);
    });
}
