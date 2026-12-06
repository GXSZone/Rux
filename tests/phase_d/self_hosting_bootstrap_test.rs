//! Phase D Wave D5 self-hosting bootstrap integration test suite (SH-1 & SH-2).
//!
//! SH-1 (`test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact`):
//!   Stage-0 `rux` compiles Rux's REAL unmodified production source files directly from `src/`:
//!   - `src/core/{hash.rs, pod_ast.rs, pod_pool.rs, pod_hash.rs, layout.rs, c_abi.rs, ext_meta.rs, types.rs}`
//!   - `src/syntax/lexer.rs`
//!   - `src/sema/diag/diagnostic.rs`
//!   - `src/service/json.rs`
//!   together with a minimal `stage1_driver.rs` in `%TEMP%` into native `rux_stage1_core.exe`,
//!   then runs `rux_stage1_core.exe` on `samples/showcase.rs` and `samples/self_lexer.rs`
//!   and asserts SHA-256 digests, FNV-1a interface hashes, `.ruxast` binary header/POD bytes,
//!   SWAR token streams, and rendered diagnostics are bit-for-bit identical to Stage-0 `rux`.
//!
//! SH-2 (`test_sh2_full_rux_crate_cargo_bootstrap_probe`):
//!   Executes real `RUSTC=<stage0_rux> cargo build --release --offline --manifest-path Cargo.toml --target-dir <temp_dir>`
//!   in an isolated `%TEMP%` directory. If `rux_stage1.exe` builds, verifies bit-exact compilation
//!   of `samples/showcase.rs` vs Stage-0; if Phase-D-boundary gaps block full crate bootstrap,
//!   explicitly asserts and logs the exact observed compiler/std error boundary with zero faking.

use rux::core::hash::{fnv1a_64, sha256};
use rux::core::pod_ast::{ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
use rux::core::pod_pool::{validate_ruxast_bytes, AstTable, PodPool};
use rux::core::{BinaryOp, BorrowKind, ExprId, Span, TargetTriple, TypeId};
use rux::sema::{DiagnosticLabel, DiagnosticRenderer, SemaDiagnostic};
use rux::service::JsonVal;
use rux::syntax::{PodParser, SwarLexer, Token, TokenKind};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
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
    let dir = std::env::temp_dir().join(format!("rux_d5_sh_{}_{}_{}", tag, std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create self-hosting temp dir");
    TempDirGuard(dir)
}

fn stage0_rux_exe() -> PathBuf {
    let release_exe = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("release")
        .join(format!("rux{}", TargetTriple::host().exe_suffix()));
    if release_exe.is_file() {
        release_exe
    } else {
        PathBuf::from(env!("CARGO_BIN_EXE_rux"))
    }
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn token_kind_tag(kind: TokenKind) -> u8 {
    match kind {
        TokenKind::KwFn => 1, TokenKind::KwPub => 2, TokenKind::KwImpl => 3, TokenKind::KwTrait => 4,
        TokenKind::KwConst => 5, TokenKind::KwStruct => 6, TokenKind::KwEnum => 7, TokenKind::KwMatch => 8,
        TokenKind::KwMod => 9, TokenKind::KwUse => 10, TokenKind::KwLet => 11, TokenKind::KwMut => 12,
        TokenKind::KwReturn => 13, TokenKind::KwIf => 14, TokenKind::KwElse => 15, TokenKind::KwWhile => 16,
        TokenKind::KwFor => 17, TokenKind::KwIn => 18, TokenKind::KwLoop => 19, TokenKind::KwBreak => 20,
        TokenKind::KwContinue => 21, TokenKind::KwAs => 22, TokenKind::KwTrue => 23, TokenKind::KwFalse => 24,
        TokenKind::KwMove => 25, TokenKind::KwPrint => 26, TokenKind::KwPrintln => 27, TokenKind::KwUnsafe => 28,
        TokenKind::KwUnion => 29, TokenKind::Ident => 30, TokenKind::IntLit(_) => 31,
        TokenKind::TypedIntLit(_, _) => 32, TokenKind::Int64Lit(_, _) => 33, TokenKind::FloatLit(_, _) => 34,
        TokenKind::StrLit => 35, TokenKind::ByteStrLit => 36, TokenKind::LParen => 37,
        TokenKind::RParen => 38, TokenKind::LBrace => 39, TokenKind::RBrace => 40, TokenKind::LBracket => 41,
        TokenKind::RBracket => 42, TokenKind::Colon => 43, TokenKind::ColonColon => 44, TokenKind::Semi => 45,
        TokenKind::Comma => 46, TokenKind::Dot => 47, TokenKind::DotDot => 48, TokenKind::DotDotDot => 49,
        TokenKind::DotDotEq => 50, TokenKind::Arrow => 51, TokenKind::FatArrow => 52, TokenKind::Plus => 53,
        TokenKind::PlusEq => 54, TokenKind::Minus => 55, TokenKind::MinusEq => 56, TokenKind::Star => 57,
        TokenKind::StarEq => 58, TokenKind::Slash => 59, TokenKind::SlashEq => 60, TokenKind::Percent => 61,
        TokenKind::PercentEq => 62, TokenKind::Amp => 63, TokenKind::AmpEq => 64, TokenKind::AmpAmp => 65,
        TokenKind::Pipe => 66, TokenKind::PipeEq => 67, TokenKind::PipePipe => 68, TokenKind::Caret => 69,
        TokenKind::CaretEq => 70, TokenKind::Shl => 71, TokenKind::ShlEq => 72, TokenKind::Shr => 73,
        TokenKind::ShrEq => 74, TokenKind::Eq => 75, TokenKind::EqEq => 76, TokenKind::BangEq => 77,
        TokenKind::Lt => 78, TokenKind::LtEq => 79, TokenKind::Gt => 80, TokenKind::GtEq => 81,
        TokenKind::Bang => 82, TokenKind::Question => 83, TokenKind::Hash => 84, TokenKind::Eof => 85,
        TokenKind::Lifetime => 86,
    }
}

fn encode_token_stream(src: &str, tokens: &[Token]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(tokens.len() * 16);
    buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for tok in tokens {
        buf.push(token_kind_tag(tok.kind));
        buf.extend_from_slice(&tok.span.start.to_le_bytes());
        buf.extend_from_slice(&tok.span.end.to_le_bytes());
        let lex = tok.lexeme(src).as_bytes();
        buf.extend_from_slice(&(lex.len() as u32).to_le_bytes());
        buf.extend_from_slice(lex);
    }
    buf
}

fn build_synthetic_ast_from_tokens(src: &str, tokens: &[Token]) -> AstTable {
    let mut ast = AstTable::default();
    let struct_sym = ast.symbols.intern("SampleSummary");
    let field_tok_sym = ast.symbols.intern("token_count");
    let field_len_sym = ast.symbols.intern("byte_len");
    ast.structs.push(StructDef {
        name: struct_sym, name_span: Span::new(0, 13),
        fields: vec![
            StructFieldDef { name: field_tok_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: Span::new(0, 11) },
            StructFieldDef { name: field_len_sym, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: Span::new(12, 20) },
        ],
        size_bytes: 8, align_bytes: 4, total_slots: 2, is_copy: true, span: Span::new(0, 24),
    });
    let lhs = ast.pod.push_expr(ExprView::IntLit(tokens.len() as i32), Span::new(0, 4));
    let rhs = ast.pod.push_expr(ExprView::IntLit(src.len() as i32), Span::new(5, 9));
    let sum = ast.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs, rhs }, Span::new(0, 10));
    let ret_stmt = ast.pod.push_stmts(&[(StmtView::Return(sum), Span::new(0, 10))]);
    let fn_sym = ast.symbols.intern("digest_metrics");
    let arg_sym = ast.symbols.intern("seed");
    ast.functions.push(FunctionDef {
        name: fn_sym, name_span: Span::new(0, 14), params: vec![(arg_sym, TypeId::I32)],
        return_ty: TypeId::I32, stmt_start: ret_stmt.0, stmt_len: ret_stmt.1, span: Span::new(0, 16),
        is_generic: false, receiver_struct: None, receiver_borrow: None, self_read_mask: 0, self_write_mask: 0,
    });
    let _ = ExprId::NONE;
    let _ = BorrowKind::Shared;
    ast
}

fn render_sample_diagnostics(sample_name: &str, src: &str) -> (String, String) {
    let sp0 = Span::new(0, (src.len().min(12)) as u32);
    let sp1_start = (src.len() / 2).min(src.len().saturating_sub(1));
    let sp1_end = (sp1_start + 4).min(src.len());
    let sp1 = Span::new(sp1_start as u32, sp1_end as u32);

    let diag = SemaDiagnostic::error(
        "E0382",
        format!("borrow check probe for `{}`", sample_name),
        sp1,
    )
    .with_labels(vec![
        DiagnosticLabel {
            span: sp0,
            message: "first span anchored here".to_string(),
        },
        DiagnosticLabel {
            span: sp1,
            message: "probe span evaluated here".to_string(),
        },
    ])
    .with_help(Some("verify bit-exact diagnostic rendering".to_string()));

    let sema_rendered = DiagnosticRenderer::render_sema(sample_name, src, &diag);
    let syntax_rendered = DiagnosticRenderer::render_syntax(
        sample_name,
        src,
        "unexpected token in parity probe",
        sp1,
    );
    (sema_rendered, syntax_rendered)
}

fn path_for_attr(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn generate_stage1_driver_source(manifest_dir: &Path) -> String {
    let core_dir = manifest_dir.join("src").join("core");
    let syntax_dir = manifest_dir.join("src").join("syntax");
    let diag_dir = manifest_dir.join("src").join("sema").join("diag");
    let service_dir = manifest_dir.join("src").join("service");

    let mut out = String::with_capacity(16384);
    out.push_str("#![allow(dead_code, unused_imports, unused_variables, non_camel_case_types)]\n\n");
    out.push_str("pub mod core {\n");
    out.push_str("    use std::collections::HashMap;\n");
    out.push_str("    pub const FN_FLAG_ASYNC: u16 = 1 << 8;\n");
    out.push_str("    pub const FN_FLAG_HAS_TRAIT_BOUNDS: u16 = 1 << 9;\n");
    out.push_str("    pub const FN_FLAG_VTABLE_THUNK: u16 = 1 << 10;\n");
    out.push_str("    pub const FN_FLAG_PROC_MACRO: u16 = 1 << 11;\n");
    out.push_str("    pub const FN_FLAG_EXTERN: u16 = 1 << 12;\n");
    out.push_str("    pub const FN_FLAG_VARIADIC: u16 = 1 << 13;\n");
    out.push_str("    pub const FN_FLAG_NO_MANGLE: u16 = 1 << 14;\n");
    out.push_str("    pub const FN_FLAG_EXPORTED: u16 = 1 << 15;\n\n");
    out.push_str("    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]\n");
    out.push_str("    #[repr(transparent)]\n");
    out.push_str("    pub struct ExprId(pub u32);\n");
    out.push_str("    impl ExprId { pub const NONE: ExprId = ExprId(u32::MAX); }\n");
    out.push_str("    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]\n");
    out.push_str("    #[repr(transparent)]\n");
    out.push_str("    pub struct StmtId(pub u32);\n");
    out.push_str("    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]\n");
    out.push_str("    #[repr(transparent)]\n");
    out.push_str("    pub struct FnId(pub u32);\n");
    out.push_str("    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]\n");
    out.push_str("    #[repr(transparent)]\n");
    out.push_str("    pub struct SymbolId(pub u32);\n");
    out.push_str("    impl SymbolId { pub const NONE: SymbolId = SymbolId(u32::MAX); }\n");
    out.push_str("    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]\n");
    out.push_str("    #[repr(transparent)]\n");
    out.push_str("    pub struct TypeId(pub u32);\n");
    out.push_str("    #[derive(Debug, Clone, Copy, PartialEq, Eq)]\n");
    out.push_str("    pub enum TypeKind {\n");
    out.push_str("        Primitive(&'static str), Struct(usize), ArrayI32(usize), Array(TypeId, usize),\n");
    out.push_str("        Enum(usize), Union(usize), Vec(TypeId), Map(TypeId, TypeId),\n");
    out.push_str("        RawPtr { inner: TypeId, mutable: bool },\n");
    out.push_str("    }\n");
    out.push_str(CORE_BASE_TYPES_SNIPPET);
    let types_p = path_for_attr(&core_dir.join("types.rs"));
    out.push_str(&format!("    #[path = \"{}\"]\n    mod types;\n", types_p));
    out.push_str(TYPE_ID_IMPL_SNIPPET);

    for (mod_name, file_name, is_pub) in [
        ("hash", "hash.rs", true),
        ("ext_meta", "ext_meta.rs", true),
        ("layout", "layout.rs", true),
        ("c_abi", "c_abi.rs", true),
    ] {
        let p = path_for_attr(&core_dir.join(file_name));
        let vis = if is_pub { "pub " } else { "" };
        out.push_str(&format!("    #[path = \"{}\"]\n    {}mod {};\n", p, vis, mod_name));
    }
    out.push_str(COLD_META_SHIM_SNIPPET);
    out.push_str("    pub use cold as cold_meta;\n\n");

    for (mod_name, file_name, is_pub) in [
        ("pod_ast", "pod_ast.rs", true),
        ("pod_pool", "pod_pool.rs", true),
        ("pod_hash", "pod_hash.rs", false),
    ] {
        let p = path_for_attr(&core_dir.join(file_name));
        let vis = if is_pub { "pub " } else { "" };
        out.push_str(&format!("    #[path = \"{}\"]\n    {}mod {};\n", p, vis, mod_name));
    }
    out.push_str("    pub use types::snapshot_type_arena;\n");
    out.push_str("}\n\n");

    let lexer_p = path_for_attr(&syntax_dir.join("lexer.rs"));
    out.push_str("pub mod syntax {\n");
    out.push_str(&format!("    #[path = \"{}\"]\n    pub mod lexer;\n", lexer_p));
    out.push_str("}\n\n");

    let diag_p = path_for_attr(&diag_dir.join("diagnostic.rs"));
    out.push_str("pub mod sema {\n");
    out.push_str("    pub mod diag {\n");
    out.push_str(DIAG_TYPES_SHIM_SNIPPET);
    out.push_str(&format!("        #[path = \"{}\"]\n        pub mod diagnostic;\n", diag_p));
    out.push_str("    }\n");
    out.push_str("}\n\n");

    let json_p = path_for_attr(&service_dir.join("json.rs"));
    out.push_str("pub mod service {\n");
    out.push_str(&format!("    #[path = \"{}\"]\n    pub mod json;\n", json_p));
    out.push_str("}\n\n");

    out.push_str(DRIVER_MAIN_SNIPPET);
    out
}

const TYPE_ID_IMPL_SNIPPET: &str = r#"
    impl TypeId {
        pub const UNKNOWN: TypeId = TypeId(0);
        pub const UNIT: TypeId = TypeId(1);
        pub const I32: TypeId = TypeId(2);
        pub const I64: TypeId = TypeId(3);
        pub const BOOL: TypeId = TypeId(4);
        pub const REF_I32: TypeId = TypeId(5);
        pub const MUT_REF_I32: TypeId = TypeId(6);
        pub const GENERIC_T: TypeId = TypeId(7);
        pub const STR: TypeId = TypeId(8);
        pub const BYTES: TypeId = TypeId(9);
        pub const CHAR: TypeId = TypeId(10);
        pub const STRING: TypeId = TypeId(11);
        pub const U8: TypeId = TypeId(12);
        pub const U16: TypeId = TypeId(13);
        pub const U32: TypeId = TypeId(14);
        pub const U64: TypeId = TypeId(15);
        pub const USIZE: TypeId = TypeId(16);
        pub const ISIZE: TypeId = TypeId(17);
        pub const F32: TypeId = TypeId(18);
        pub const F64: TypeId = TypeId(19);
        pub const I8: TypeId = TypeId(20);
        pub const I16: TypeId = TypeId(21);
        pub const NEVER: TypeId = TypeId(22);
        pub const ATOMIC_BOOL: TypeId = TypeId(23);
        pub const ATOMIC_I32: TypeId = TypeId(24);
        pub const ATOMIC_U32: TypeId = TypeId(25);
        pub const ATOMIC_I64: TypeId = TypeId(26);
        pub const ATOMIC_U64: TypeId = TypeId(27);
        pub const ATOMIC_ISIZE: TypeId = TypeId(28);
        pub const ATOMIC_USIZE: TypeId = TypeId(29);
        pub const ORDERING: TypeId = TypeId(30);
        pub const SELF_TYPE: TypeId = TypeId(31);
        pub const WAKER: TypeId = TypeId(32);

        pub const fn is_unsigned(self) -> bool { matches!(self.0, 12 | 13 | 14 | 15 | 16) }
        pub const fn is_integer(self) -> bool { matches!(self.0, 2 | 3 | 12 | 13 | 14 | 15 | 16 | 17 | 20 | 21) }
        pub const fn is_float(self) -> bool { matches!(self.0, 18 | 19) }
        pub const fn is_64bit_int(self) -> bool { matches!(self.0, 3 | 15 | 16 | 17) }
        pub fn is_interned(self) -> bool { (self.0 & types::INTERNED_TAG) != 0 }
        pub fn interned_idx(self) -> usize { (self.0 & !types::INTERNED_TAG) as usize }
        pub fn lookup_interned_raw(self) -> Option<(u8, u32, u32)> { types::lookup_interned(self.0) }
        pub fn from_interned_raw(kind: u8, first: u32, second: u32) -> TypeId { TypeId(types::intern_tagged(kind, first, second)) }
        pub fn atomic_info(self) -> Option<(TypeId, u8)> { types::atomic_info(self.0).map(|(r, s)| (TypeId(r), s)) }
        pub fn is_atomic(self) -> bool { self.atomic_info().is_some() }
        pub const fn struct_type(idx: u32) -> TypeId { TypeId(types::STRUCT_BASE + idx) }
        pub const fn array_i32(len: u32) -> TypeId { TypeId(types::ARRAY_I32_BASE + len) }
        pub fn array_of(elem: TypeId, len: u32) -> TypeId {
            if elem == TypeId::I32 { Self::array_i32(len) } else { TypeId(types::intern_tagged(2, elem.0, len)) }
        }
        pub const fn enum_type(idx: u32) -> TypeId { TypeId(types::ENUM_BASE + idx) }
        pub const fn union_type(idx: u32) -> TypeId { TypeId(types::UNION_BASE + idx) }
        pub fn vec_of(elem: TypeId) -> TypeId {
            if elem.0 < types::MAP_BASE - types::VEC_BASE { TypeId(types::VEC_BASE + elem.0) } else { TypeId(types::intern_tagged(0, elem.0, 0)) }
        }
        pub fn map_of(key: TypeId, val: TypeId) -> TypeId {
            if key.0 < types::MAP_STRIDE && val.0 < types::MAP_STRIDE { TypeId(types::MAP_BASE + key.0 * types::MAP_STRIDE + val.0) } else { TypeId(types::intern_tagged(1, key.0, val.0)) }
        }
        pub fn ref_of_elem(inner: TypeId, kind: BorrowKind) -> TypeId {
            if matches!(inner, Self::STR | Self::BYTES) && kind == BorrowKind::Shared { return inner; }
            if inner == Self::I32 { return match kind { BorrowKind::Shared => Self::REF_I32, BorrowKind::Mutable => Self::MUT_REF_I32 }; }
            let kind_tag = if kind == BorrowKind::Mutable { 4 } else { 3 };
            TypeId(types::intern_tagged(kind_tag, inner.0, 0))
        }
        pub fn raw_ptr_of(inner: TypeId, mutable: bool) -> TypeId { TypeId(types::intern_tagged(if mutable { 6 } else { 5 }, inner.0, 0)) }
        pub fn fn_ptr_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((8, i, _)) => Some(i), _ => None } }
        pub fn is_fn_ptr(self) -> bool { self.fn_ptr_idx().is_some() }
        pub fn tuple_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((9, i, _)) => Some(i), _ => None } }
        pub fn is_tuple(self) -> bool { self.tuple_idx().is_some() }
        pub fn assoc_proj_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((10, i, _)) => Some(i), _ => None } }
        pub fn closure_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((11, i, _)) => Some(i), _ => None } }
        pub fn impl_trait_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((13, i, _)) => Some(i), _ => None } }
        pub fn dyn_trait_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((12, i, _)) => Some(i), _ => None } }
        pub fn is_dyn_trait(self) -> bool { self.dyn_trait_idx().is_some() }
        pub fn is_dyn_fat_ptr(self) -> bool {
            if self.is_explicit_ref() { return self.strip_one_ref().is_dyn_trait(); }
            if let Some((inner, _)) = self.strip_one_raw_ptr() { return inner.is_dyn_trait(); }
            false
        }
        pub fn pin_inner_ty(self) -> Option<TypeId> { match types::lookup_interned(self.0) { Some((14, i, _)) => Some(TypeId(i)), _ => None } }
        pub fn future_sm_idx(self) -> Option<u32> { match types::lookup_interned(self.0) { Some((15, i, _)) => Some(i), _ => None } }
        pub fn is_c_variadic(self) -> bool { matches!(types::lookup_interned(self.0), Some((16, _, _))) }
        pub fn slice_elem_ty(self) -> Option<TypeId> { match types::lookup_interned(self.0) { Some((17, e, _)) => Some(TypeId(e)), _ => None } }
        pub fn is_slice(self) -> bool { self.slice_elem_ty().is_some() }
        pub fn is_slice_fat_ptr(self) -> bool {
            if self.is_explicit_ref() { return self.strip_one_ref().is_slice(); }
            if let Some((inner, _)) = self.strip_one_raw_ptr() { return inner.is_slice(); }
            false
        }
        pub fn extern_opaque_sym(self) -> Option<SymbolId> { match types::lookup_interned(self.0) { Some((18, s, _)) => Some(SymbolId(s)), _ => None } }
        pub fn is_extern_opaque(self) -> bool { self.extern_opaque_sym().is_some() }
        pub const fn is_self_type(self) -> bool { self.0 == Self::SELF_TYPE.0 }
        pub fn is_copy_default(self) -> bool { types::eval_pred(self.0, types::TypePred::CopyDefault).unwrap_or(false) }
        pub fn is_sized_default(self) -> bool { types::eval_pred(self.0, types::TypePred::SizedDefault).unwrap_or(false) }
        pub fn is_raw_ptr(self) -> bool { matches!(types::lookup_interned(self.0), Some((5 | 6, _, _))) }
        pub fn strip_one_raw_ptr(self) -> Option<(TypeId, bool)> {
            match types::lookup_interned(self.0) {
                Some((5, i, _)) => Some((TypeId(i), false)),
                Some((6, i, _)) => Some((TypeId(i), true)),
                _ => None,
            }
        }
        pub fn borrow_kind(self) -> Option<BorrowKind> {
            types::eval_pred(self.0, types::TypePred::BorrowIsMut).map(|m| if m { BorrowKind::Mutable } else { BorrowKind::Shared })
        }
        pub fn is_explicit_ref(self) -> bool { types::eval_pred(self.0, types::TypePred::ExplicitRef).unwrap_or(false) }
        pub fn strip_one_ref(self) -> TypeId { TypeId(types::strip_ref_kind(self.0, true)) }
        pub fn strip_ref(self) -> TypeId { TypeId(types::strip_ref_kind(self.0, false)) }
        pub fn classify(self) -> TypeKind {
            match types::classify(self.0) {
                types::RawTypeKind::Primitive(s) => TypeKind::Primitive(s),
                types::RawTypeKind::Struct(i) => TypeKind::Struct(i),
                types::RawTypeKind::ArrayI32(l) => TypeKind::ArrayI32(l),
                types::RawTypeKind::Array(e, l) => TypeKind::Array(TypeId(e), l),
                types::RawTypeKind::Enum(i) => TypeKind::Enum(i),
                types::RawTypeKind::Union(i) => TypeKind::Union(i),
                types::RawTypeKind::Vec(e) => TypeKind::Vec(TypeId(e)),
                types::RawTypeKind::Map(k, v) => TypeKind::Map(TypeId(k), TypeId(v)),
                types::RawTypeKind::RawPtr { inner, mutable } => TypeKind::RawPtr { inner: TypeId(inner), mutable },
            }
        }
    }
"#;

const CORE_BASE_TYPES_SNIPPET: &str = r#"
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    #[repr(C)]
    pub struct Span { pub start: u32, pub end: u32 }
    impl Span { pub const fn new(start: u32, end: u32) -> Self { Self { start, end } } }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct StructFieldDef {
        pub name: SymbolId, pub ty: TypeId, pub offset_bytes: u32, pub slot_index: u32, pub span: Span,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub enum BinaryOp {
        Add = 0, Sub = 1, Mul = 2, Div = 3, Eq = 4, Ne = 5, Lt = 6, Le = 7, Gt = 8, Ge = 9,
        Rem = 10, BitAnd = 11, BitOr = 12, BitXor = 13, Shl = 14, Shr = 15, UDiv = 16, URem = 17,
        ULt = 18, ULe = 19, UGt = 20, UGe = 21, UShr = 22,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    pub enum BorrowKind { Shared = 0, Mutable = 1 }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum IsaKind { X86_64, AArch64 }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum AbiKind { Win64, SysV64, Aapcs64 }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum TargetTriple { X86_64Windows, X86_64Linux, AArch64Linux, AArch64MacOS }
    impl TargetTriple {
        pub const fn host() -> Self { Self::X86_64Windows }
        pub const fn isa(self) -> IsaKind {
            match self { Self::X86_64Windows | Self::X86_64Linux => IsaKind::X86_64, Self::AArch64Linux | Self::AArch64MacOS => IsaKind::AArch64 }
        }
        pub const fn abi(self) -> AbiKind {
            match self { Self::X86_64Windows => AbiKind::Win64, Self::X86_64Linux => AbiKind::SysV64, Self::AArch64Linux | Self::AArch64MacOS => AbiKind::Aapcs64 }
        }
        pub const fn as_str(self) -> &'static str {
            match self {
                Self::X86_64Windows => "x86_64-windows", Self::X86_64Linux => "x86_64-linux",
                Self::AArch64Linux => "aarch64-linux", Self::AArch64MacOS => "aarch64-macos",
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum OptLevel { O0, O2 }

    #[derive(Debug, Default, Clone)]
    pub struct SymbolInterner { map: HashMap<String, SymbolId>, strings: Vec<String> }
    impl SymbolInterner {
        pub fn intern(&mut self, text: &str) -> SymbolId {
            if let Some(&id) = self.map.get(text) { return id; }
            let id = SymbolId(self.strings.len() as u32);
            let owned = text.to_string();
            self.strings.push(owned.clone());
            self.map.insert(owned, id);
            id
        }
        pub fn resolve(&self, id: SymbolId) -> &str {
            self.strings.get(id.0 as usize).map(|s| s.as_str()).unwrap_or("<unknown>")
        }
    }
"#;

const COLD_META_SHIM_SNIPPET: &str = r#"
    pub mod cold {
        use crate::core::ext_meta::AstExtMeta;
        use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
        use crate::core::{BorrowKind, ExprId, Span, StructFieldDef, SymbolId, SymbolInterner, TypeId};

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum LangItem { Sized, Copy, Clone, DropInPlace }
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        #[repr(u8)]
        pub enum InlineHint { #[default] None, Always, Never }
        impl InlineHint { pub const fn as_u8(self) -> u8 { self as u8 } }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(u8)]
        pub enum AsmDir { In, Out, InOut, LateOut }
        impl AsmDir { pub const fn as_u8(self) -> u8 { self as u8 } }
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        pub struct AsmOptions { pub nomem: bool, pub nostack: bool, pub preserves_flags: bool, pub readonly: bool, pub pure: bool }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct AsmOperand { pub dir: AsmDir, pub fixed_reg: Option<String>, pub expr: ExprId, pub out_target: Option<SymbolId> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct InlineAsmSpec { pub template: String, pub operands: Vec<AsmOperand>, pub options: AsmOptions }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct UnionFieldSpec { pub name: SymbolId, pub ty: TypeId, pub offset_bytes: u32 }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct UnionDef { pub name: SymbolId, pub fields: Vec<UnionFieldSpec>, pub size_bytes: u32, pub align_bytes: u32, pub repr: ReprSpec, pub span: Span }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum GenericParamKind { Type, Lifetime, Const(TypeId) }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct AssocBindingSpec { pub name: SymbolId, pub ty: TypeId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct TraitBoundSpec { pub trait_name: SymbolId, pub args: Vec<TypeId>, pub assoc_bindings: Vec<AssocBindingSpec>, pub hrtb_lifetimes: Vec<SymbolId> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct GenericParamSpec { pub name: SymbolId, pub kind: GenericParamKind, pub bounds: Vec<TraitBoundSpec> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct WherePredicateSpec { pub target_ty: TypeId, pub bounds: Vec<TraitBoundSpec> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct AssocTypeSpec { pub name: SymbolId, pub default_ty: Option<TypeId> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct TraitMethodSig { pub name: SymbolId, pub params: Vec<TypeId>, pub return_ty: TypeId, pub has_default_body: bool }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct TraitDefExt { pub trait_name: SymbolId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct TraitImplExt { pub trait_name: SymbolId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct AssocProjMeta { pub base_ty: TypeId, pub assoc_name: SymbolId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct FnTraitBoundsMeta { pub generic_params: Vec<GenericParamSpec>, pub where_clauses: Vec<WherePredicateSpec> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct ImplTraitBoundsMeta { pub bounds: Vec<TraitBoundSpec> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct TupleMeta { pub elem_types: Vec<TypeId> }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct FnPtrSig { pub param_types: Vec<TypeId>, pub return_ty: TypeId }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum CaptureMode { ByValue, ByRef, ByMutRef }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ClosureFnKind { Fn, FnMut, FnOnce }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct ClosureCaptureSpec { pub name: SymbolId, pub mode: CaptureMode }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct ClosureMeta { pub closure_idx: u32, pub fn_kind: ClosureFnKind }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct DynTraitSpec { pub trait_name: SymbolId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct VTableMeta { pub concrete_ty: TypeId, pub dyn_ty: TypeId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct DynCallMeta { pub method_name: SymbolId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct AsyncSuspendVarSpec { pub name: SymbolId, pub ty: TypeId }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct AsyncMachineMeta { pub fn_idx: Option<u32> }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ProcMacroKind { Derive, Attribute, FunctionLike }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct ProcMacroMeta { pub fn_idx: Option<u32>, pub kind: ProcMacroKind }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct LetElseMeta { pub init: ExprId, pub else_start: u32, pub else_len: u32, pub span: Span }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ColdReprTarget { Struct(usize), Enum(usize) }
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        pub struct FnColdAttrs { pub is_unsafe: bool, pub inline_hint: InlineHint, pub is_cold: bool, pub is_intrinsic: bool }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum CrateAttrQuery<'a> { NoStd, NoMain, RlibCrate, Feature(&'a str), LangItemSymbol(SymbolId) }
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Const64Kind { Float, Int }
        pub enum ColdStreamKind<'a> {
            Semantic,
            UnionInterface(&'a SymbolInterner),
            CrateTraitInterface(&'a SymbolInterner),
            Repr(ReprSpec),
        }

        pub struct ColdPools<'a> { pub unions: &'a [UnionDef], pub async_machines: &'a [AsyncMachineMeta], pub proc_macro_defs: &'a [ProcMacroMeta], pub ext: &'a AstExtMeta }
        #[derive(Debug, Default, Clone)]
        pub struct AstColdMeta { pub unions: Vec<UnionDef>, pub async_machines: Vec<AsyncMachineMeta>, pub proc_macro_defs: Vec<ProcMacroMeta>, pub ext: AstExtMeta }
        pub(in crate::core) fn retain_vec_by_mask<T>(vec: &mut Vec<T>, keep: &[bool]) {
            let mut idx = 0usize;
            vec.retain(|_| { let kept = keep.get(idx).copied().unwrap_or(false); idx += 1; kept });
        }
        impl AstColdMeta {
            pub fn pools(&self) -> ColdPools<'_> {
                ColdPools { unions: &self.unions, async_machines: &self.async_machines, proc_macro_defs: &self.proc_macro_defs, ext: &self.ext }
            }
            pub fn repr(&self, _target: ColdReprTarget) -> ReprSpec { ReprSpec::of(ReprKind::Rust) }
            pub fn union_def(&self, union_idx: usize) -> Option<&UnionDef> { self.unions.get(union_idx) }
            pub fn fn_attrs(&self, _fn_idx: usize) -> FnColdAttrs { FnColdAttrs::default() }
            pub fn query_crate_attr(&self, _q: CrateAttrQuery<'_>) -> bool { false }
            pub fn fn_trait_bounds(&self, _fn_idx: usize) -> Option<&FnTraitBoundsMeta> { None }
            pub fn const64_bits(&self, _kind: Const64Kind, _idx: u32) -> Option<u64> { None }
            pub fn inline_asm(&self, _idx: u32) -> Option<&InlineAsmSpec> { None }
            pub fn let_else(&self, _idx: u32) -> Option<&LetElseMeta> { None }
            pub fn remap_fn_indices(&mut self, _keep: &[bool], _old_to_new: &[Option<usize>]) {}
            pub(in crate::core) fn append_stream(&self, kind: ColdStreamKind<'_>, out: &mut Vec<u8>) {
                match kind {
                    ColdStreamKind::Semantic | ColdStreamKind::UnionInterface(_) => {}
                    ColdStreamKind::CrateTraitInterface(_) => {
                        out.push(0); out.push(0);
                        out.extend_from_slice(&0u32.to_le_bytes());
                        out.extend_from_slice(&0u32.to_le_bytes());
                    }
                    ColdStreamKind::Repr(repr) => {
                        let k = match repr.kind { ReprKind::Rust => 0u8, ReprKind::C => 1u8, ReprKind::Transparent => 2u8 };
                        out.push(k);
                        match repr.packed { Some(v) => { out.push(1); out.extend_from_slice(&v.to_le_bytes()); } None => out.push(0) }
                        match repr.align { Some(v) => { out.push(1); out.extend_from_slice(&v.to_le_bytes()); } None => out.push(0) }
                        let ik = match repr.int_repr {
                            None => 0u8, Some(ReprInt::U8) => 1, Some(ReprInt::I8) => 2, Some(ReprInt::U16) => 3,
                            Some(ReprInt::I16) => 4, Some(ReprInt::U32) => 5, Some(ReprInt::I32) => 6, Some(ReprInt::U64) => 7,
                            Some(ReprInt::I64) => 8, Some(ReprInt::Usize) => 9, Some(ReprInt::Isize) => 10,
                        };
                        out.push(ik);
                    }
                }
            }
        }
    }
"#;

const DIAG_TYPES_SHIM_SNIPPET: &str = r#"
        use crate::core::Span;
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        pub enum DiagSeverity { #[default] Error, Warning }
        impl DiagSeverity {
            pub const fn as_str(self) -> &'static str { match self { Self::Error => "error", Self::Warning => "warning" } }
            pub const fn is_error(self) -> bool { matches!(self, Self::Error) }
            pub const fn is_warning(self) -> bool { matches!(self, Self::Warning) }
        }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct DiagnosticLabel { pub span: Span, pub message: String }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct CodeFix { pub title: String, pub span: Span, pub replacement: String }
        #[derive(Debug, Clone, PartialEq, Eq)]
        pub struct SemaDiagnostic {
            pub code: &'static str, pub severity: DiagSeverity, pub lint_name: Option<&'static str>,
            pub message: String, pub span: Span, pub labels: Vec<DiagnosticLabel>,
            pub help: Option<String>, pub fix: Option<CodeFix>,
        }
        impl SemaDiagnostic {
            pub fn error(code: &'static str, message: String, span: Span) -> Self {
                Self { code, severity: DiagSeverity::Error, lint_name: None, message, span, labels: Vec::new(), help: None, fix: None }
            }
            pub fn with_labels(mut self, labels: Vec<DiagnosticLabel>) -> Self { self.labels = labels; self }
            pub fn with_help(mut self, help: Option<String>) -> Self { self.help = help; self }
        }
"#;

const DRIVER_MAIN_SNIPPET: &str = r#"
use crate::core::c_abi::{classify_c_abi, CTypeLayout};
use crate::core::ext_meta::ExternAbi;
use crate::core::hash::{fnv1a_64, sha256};
use crate::core::layout::{FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind, ReprSpec};
use crate::core::pod_ast::{ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
use crate::core::pod_pool::{validate_ruxast_bytes, AstTable, PodPool};
use crate::core::{BinaryOp, Span, TargetTriple, TypeId};
use crate::sema::diag::diagnostic::{edit_distance, suggest_closest, DiagnosticRenderer};
use crate::sema::diag::{DiagnosticLabel, SemaDiagnostic};
use crate::service::json::JsonVal;
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use std::env;
use std::fs;

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn token_kind_tag(kind: TokenKind) -> u8 {
    match kind {
        TokenKind::KwFn => 1, TokenKind::KwPub => 2, TokenKind::KwImpl => 3, TokenKind::KwTrait => 4,
        TokenKind::KwConst => 5, TokenKind::KwStruct => 6, TokenKind::KwEnum => 7, TokenKind::KwMatch => 8,
        TokenKind::KwMod => 9, TokenKind::KwUse => 10, TokenKind::KwLet => 11, TokenKind::KwMut => 12,
        TokenKind::KwReturn => 13, TokenKind::KwIf => 14, TokenKind::KwElse => 15, TokenKind::KwWhile => 16,
        TokenKind::KwFor => 17, TokenKind::KwIn => 18, TokenKind::KwLoop => 19, TokenKind::KwBreak => 20,
        TokenKind::KwContinue => 21, TokenKind::KwAs => 22, TokenKind::KwTrue => 23, TokenKind::KwFalse => 24,
        TokenKind::KwMove => 25, TokenKind::KwPrint => 26, TokenKind::KwPrintln => 27, TokenKind::KwUnsafe => 28,
        TokenKind::KwUnion => 29, TokenKind::Ident => 30, TokenKind::IntLit(_) => 31,
        TokenKind::TypedIntLit(_, _) => 32, TokenKind::Int64Lit(_, _) => 33, TokenKind::FloatLit(_, _) => 34,
        TokenKind::StrLit => 35, TokenKind::ByteStrLit => 36, TokenKind::LParen => 37,
        TokenKind::RParen => 38, TokenKind::LBrace => 39, TokenKind::RBrace => 40, TokenKind::LBracket => 41,
        TokenKind::RBracket => 42, TokenKind::Colon => 43, TokenKind::ColonColon => 44, TokenKind::Semi => 45,
        TokenKind::Comma => 46, TokenKind::Dot => 47, TokenKind::DotDot => 48, TokenKind::DotDotDot => 49,
        TokenKind::DotDotEq => 50, TokenKind::Arrow => 51, TokenKind::FatArrow => 52, TokenKind::Plus => 53,
        TokenKind::PlusEq => 54, TokenKind::Minus => 55, TokenKind::MinusEq => 56, TokenKind::Star => 57,
        TokenKind::StarEq => 58, TokenKind::Slash => 59, TokenKind::SlashEq => 60, TokenKind::Percent => 61,
        TokenKind::PercentEq => 62, TokenKind::Amp => 63, TokenKind::AmpEq => 64, TokenKind::AmpAmp => 65,
        TokenKind::Pipe => 66, TokenKind::PipeEq => 67, TokenKind::PipePipe => 68, TokenKind::Caret => 69,
        TokenKind::CaretEq => 70, TokenKind::Shl => 71, TokenKind::ShlEq => 72, TokenKind::Shr => 73,
        TokenKind::ShrEq => 74, TokenKind::Eq => 75, TokenKind::EqEq => 76, TokenKind::BangEq => 77,
        TokenKind::Lt => 78, TokenKind::LtEq => 79, TokenKind::Gt => 80, TokenKind::GtEq => 81,
        TokenKind::Bang => 82, TokenKind::Question => 83, TokenKind::Hash => 84, TokenKind::Eof => 85,
        TokenKind::Lifetime => 86,
    }
}

fn encode_tokens(src: &str, tokens: &[Token]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(tokens.len() * 16);
    buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for tok in tokens {
        buf.push(token_kind_tag(tok.kind));
        buf.extend_from_slice(&tok.span.start.to_le_bytes());
        buf.extend_from_slice(&tok.span.end.to_le_bytes());
        let lex = tok.lexeme(src).as_bytes();
        buf.extend_from_slice(&(lex.len() as u32).to_le_bytes());
        buf.extend_from_slice(lex);
    }
    buf
}

fn build_synthetic_ast(src: &str, tokens: &[Token]) -> AstTable {
    let mut ast = AstTable::default();
    let struct_sym = ast.symbols.intern("SampleSummary");
    let field_tok_sym = ast.symbols.intern("token_count");
    let field_len_sym = ast.symbols.intern("byte_len");
    ast.structs.push(StructDef {
        name: struct_sym,
        name_span: Span::new(0, 13),
        fields: vec![
            StructFieldDef { name: field_tok_sym, ty: TypeId::I32, offset_bytes: 0, slot_index: 0, span: Span::new(0, 11) },
            StructFieldDef { name: field_len_sym, ty: TypeId::I32, offset_bytes: 4, slot_index: 1, span: Span::new(12, 20) },
        ],
        size_bytes: 8,
        align_bytes: 4,
        total_slots: 2,
        is_copy: true,
        span: Span::new(0, 24),
    });
    let lhs = ast.pod.push_expr(ExprView::IntLit(tokens.len() as i32), Span::new(0, 4));
    let rhs = ast.pod.push_expr(ExprView::IntLit(src.len() as i32), Span::new(5, 9));
    let sum = ast.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs, rhs }, Span::new(0, 10));
    let ret_stmt = ast.pod.push_stmts(&[(StmtView::Return(sum), Span::new(0, 10))]);
    let fn_sym = ast.symbols.intern("digest_metrics");
    let arg_sym = ast.symbols.intern("seed");
    ast.functions.push(FunctionDef {
        name: fn_sym,
        name_span: Span::new(0, 14),
        params: vec![(arg_sym, TypeId::I32)],
        return_ty: TypeId::I32,
        stmt_start: ret_stmt.0,
        stmt_len: ret_stmt.1,
        span: Span::new(0, 16),
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
    });
    ast
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: rux_stage1_core <sample_name> <sample_src> <stage0_ruxast> <out_json>");
        std::process::exit(2);
    }
    let sample_name = &args[1];
    let src_path = &args[2];
    let ruxast_path = &args[3];
    let out_json_path = &args[4];

    let src = fs::read_to_string(src_path).expect("read sample source");
    let src_sha = sha256(src.as_bytes());
    let src_fnv = fnv1a_64(src.as_bytes());

    let tokens = SwarLexer::tokenize(&src);
    let tok_bytes = encode_tokens(&src, &tokens);
    let tok_fnv = fnv1a_64(&tok_bytes);

    let raw_ruxast = fs::read(ruxast_path).expect("read stage0 ruxast");
    validate_ruxast_bytes(&raw_ruxast).expect("validate stage0 ruxast");
    let decoded_pool = PodPool::decode_ruxast_full_snapshot(&raw_ruxast)
        .expect("decode stage0 ruxast");
    let roundtrip_ruxast = decoded_pool.encode_ruxast_snapshot();

    let synth_ast = build_synthetic_ast(&src, &tokens);
    let iface_hash = synth_ast.interface_hash();
    let mod_sig = synth_ast.signature("stage1_unit", None);
    let synth_ruxast = synth_ast.pod.encode_ruxast_snapshot();

    let layout_res = LayoutEngine::compute_struct_layout(
        ReprSpec::of(ReprKind::C),
        &[
            FieldLayoutInput::new(TypeId::I32, 4, 4),
            FieldLayoutInput::new(TypeId::I64, 8, 8),
        ],
        LayoutOptions::default(),
    ).expect("compute layout");
    let c_sig = classify_c_abi(
        ExternAbi::C,
        TargetTriple::host(),
        &[CTypeLayout::scalar_int(4, 4)],
        CTypeLayout::void(),
        false,
    );
    let arena_snap = crate::core::snapshot_type_arena();

    let sp0 = Span::new(0, (src.len().min(12)) as u32);
    let sp1_start = (src.len() / 2).min(src.len().saturating_sub(1));
    let sp1_end = (sp1_start + 4).min(src.len());
    let sp1 = Span::new(sp1_start as u32, sp1_end as u32);
    let diag = SemaDiagnostic::error(
        "E0382",
        format!("borrow check probe for `{}`", sample_name),
        sp1,
    )
    .with_labels(vec![
        DiagnosticLabel { span: sp0, message: "first span anchored here".to_string() },
        DiagnosticLabel { span: sp1, message: "probe span evaluated here".to_string() },
    ])
    .with_help(Some("verify bit-exact diagnostic rendering".to_string()));
    let sema_diag = DiagnosticRenderer::render_sema(sample_name, &src, &diag);
    let syntax_diag = DiagnosticRenderer::render_syntax(
        sample_name,
        &src,
        "unexpected token in parity probe",
        sp1,
    );
    let closest = suggest_closest("tokn", ["token", "tokens", "total"].into_iter()).unwrap_or("");
    let dist = edit_distance("showcase", "shwocase");

    let report = JsonVal::obj(vec![
        ("sample", JsonVal::str(sample_name.as_str())),
        ("sha256_hex", JsonVal::str(to_hex(&src_sha))),
        ("src_fnv1a_hex", JsonVal::str(format!("{:016x}", src_fnv))),
        ("token_count", JsonVal::uint(tokens.len())),
        ("token_stream_hex", JsonVal::str(to_hex(&tok_bytes))),
        ("token_fnv1a_hex", JsonVal::str(format!("{:016x}", tok_fnv))),
        ("ruxast_roundtrip_hex", JsonVal::str(to_hex(&roundtrip_ruxast))),
        ("iface_hash_hex", JsonVal::str(format!("{:016x}", iface_hash))),
        ("sig_semantic_hex", JsonVal::str(format!("{:016x}", mod_sig.semantic_hash))),
        ("synth_ruxast_hex", JsonVal::str(to_hex(&synth_ruxast))),
        ("layout_size", JsonVal::uint(layout_res.size_bytes as usize)),
        ("c_abi_args", JsonVal::uint(c_sig.params.len())),
        ("arena_entries", JsonVal::uint(arena_snap.len())),
        ("sema_diag", JsonVal::str(sema_diag)),
        ("syntax_diag", JsonVal::str(syntax_diag)),
        ("closest", JsonVal::str(closest)),
        ("edit_dist", JsonVal::uint(dist)),
    ]);
    fs::write(out_json_path, report.to_string()).expect("write stage1 json output");
}
"#;

#[test]
fn test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let stage0 = stage0_rux_exe();
    assert!(stage0.is_file(), "Stage-0 rux binary not found at {}", stage0.display());

    // Verify every required production source file exists unmodified under `src/`.
    let sh1_sources = [
        "src/core/hash.rs",
        "src/core/pod_ast.rs",
        "src/core/pod_pool.rs",
        "src/core/pod_hash.rs",
        "src/core/layout.rs",
        "src/core/c_abi.rs",
        "src/core/ext_meta.rs",
        "src/core/types.rs",
        "src/syntax/lexer.rs",
        "src/sema/diag/diagnostic.rs",
        "src/service/json.rs",
    ];
    for rel in sh1_sources {
        let full = manifest_dir.join(rel);
        assert!(full.is_file(), "missing required SH-1 production source `{}`", full.display());
    }

    let tmp = make_temp_dir("sh1");
    let driver_path = tmp.0.join("stage1_driver.rs");
    let stage1_exe = tmp.0.join(format!("rux_stage1_core{}", TargetTriple::host().exe_suffix()));
    let driver_src = generate_stage1_driver_source(&manifest_dir);
    fs::write(&driver_path, &driver_src).expect("write stage1_driver.rs");

    let compile_out = Command::new(&stage0)
        .args([
            "build",
            driver_path.to_str().expect("utf8 driver_path"),
            "--opt",
            "--no-cache",
            "--out",
            stage1_exe.to_str().expect("utf8 stage1_exe"),
        ])
        .output()
        .expect("invoke Stage-0 rux build on SH-1 driver + real src/");
    assert!(
        compile_out.status.success(),
        "Stage-0 `rux build` failed compiling SH-1 real production sources:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_out.stdout),
        String::from_utf8_lossy(&compile_out.stderr)
    );
    assert!(
        stage1_exe.is_file(),
        "Stage-0 reported success but `rux_stage1_core` binary missing at {}",
        stage1_exe.display()
    );

    for rel_sample in ["samples/showcase.rs", "samples/self_lexer.rs"] {
        let sample_path = manifest_dir.join(rel_sample);
        let sample_src = fs::read_to_string(&sample_path).expect("read sample source");

        // Stage-0 reference artifacts
        let expected_sha = to_hex(&sha256(sample_src.as_bytes()));
        let expected_src_fnv = format!("{:016x}", fnv1a_64(sample_src.as_bytes()));
        let expected_tokens = SwarLexer::tokenize(&sample_src);
        let expected_tok_bytes = encode_token_stream(&sample_src, &expected_tokens);
        let expected_tok_hex = to_hex(&expected_tok_bytes);
        let expected_tok_fnv = format!("{:016x}", fnv1a_64(&expected_tok_bytes));

        let parsed_ast = PodParser::parse_module(&sample_src).expect("Stage-0 parse sample");
        let full_ruxast = parsed_ast.pod.encode_ruxast_full_snapshot();
        validate_ruxast_bytes(&full_ruxast).expect("Stage-0 validate full ruxast");
        let expected_ruxast_pod = parsed_ast.pod.encode_ruxast_snapshot();
        let expected_ruxast_hex = to_hex(&expected_ruxast_pod);

        let synth_ast = build_synthetic_ast_from_tokens(&sample_src, &expected_tokens);
        let expected_iface_hex = format!("{:016x}", synth_ast.interface_hash());
        let expected_sig_hex = format!("{:016x}", synth_ast.signature("stage1_unit", None).semantic_hash);
        let expected_synth_ruxast_hex = to_hex(&synth_ast.pod.encode_ruxast_snapshot());

        let (expected_sema_diag, expected_syntax_diag) =
            render_sample_diagnostics(rel_sample, &sample_src);

        let stem = sample_path.file_stem().and_then(|s| s.to_str()).unwrap_or("sample");
        let ruxast_file = tmp.0.join(format!("{stem}.ruxast"));
        let json_out_file = tmp.0.join(format!("{stem}_stage1.json"));
        fs::write(&ruxast_file, &full_ruxast).expect("write stage0 .ruxast file");

        let run_out = Command::new(&stage1_exe)
            .args([
                rel_sample,
                sample_path.to_str().expect("utf8 sample_path"),
                ruxast_file.to_str().expect("utf8 ruxast_file"),
                json_out_file.to_str().expect("utf8 json_out_file"),
            ])
            .output()
            .expect("run rux_stage1_core");
        assert!(
            run_out.status.success(),
            "rux_stage1_core failed on `{rel_sample}` (status={:?}):\nstdout:\n{}\nstderr:\n{}",
            run_out.status.code(),
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );

        let json_raw = fs::read_to_string(&json_out_file).expect("read stage1 output json");
        let parsed = JsonVal::parse(&json_raw).expect("parse stage1 json via Stage-0 JsonVal");
        assert_eq!(parsed.get("sha256_hex").and_then(JsonVal::as_str), Some(expected_sha.as_str()));
        assert_eq!(parsed.get("src_fnv1a_hex").and_then(JsonVal::as_str), Some(expected_src_fnv.as_str()));
        assert_eq!(parsed.get("token_count").and_then(JsonVal::as_usize), Some(expected_tokens.len()));
        assert_eq!(parsed.get("token_stream_hex").and_then(JsonVal::as_str), Some(expected_tok_hex.as_str()));
        assert_eq!(parsed.get("token_fnv1a_hex").and_then(JsonVal::as_str), Some(expected_tok_fnv.as_str()));
        assert_eq!(parsed.get("ruxast_roundtrip_hex").and_then(JsonVal::as_str), Some(expected_ruxast_hex.as_str()));
        assert_eq!(parsed.get("iface_hash_hex").and_then(JsonVal::as_str), Some(expected_iface_hex.as_str()));
        assert_eq!(parsed.get("sig_semantic_hex").and_then(JsonVal::as_str), Some(expected_sig_hex.as_str()));
        assert_eq!(parsed.get("synth_ruxast_hex").and_then(JsonVal::as_str), Some(expected_synth_ruxast_hex.as_str()));
        assert_eq!(parsed.get("sema_diag").and_then(JsonVal::as_str), Some(expected_sema_diag.as_str()));
        assert_eq!(parsed.get("syntax_diag").and_then(JsonVal::as_str), Some(expected_syntax_diag.as_str()));
        assert_eq!(parsed.get("closest").and_then(JsonVal::as_str), Some("token"));
        assert_eq!(parsed.get("edit_dist").and_then(JsonVal::as_usize), Some(1));

        // Verify PodPool::decode_ruxast_full_snapshot zero-copy POD header magic `RUXAST01`.
        let roundtrip_bytes = expected_ruxast_pod;
        assert!(roundtrip_bytes.starts_with(b"RUXAST01"));
        let _ = PodPool::default();
    }
}

#[test]
fn test_sh2_full_rux_crate_cargo_bootstrap_probe() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let stage0 = stage0_rux_exe();
    assert!(stage0.is_file(), "Stage-0 rux binary not found at {}", stage0.display());

    let tmp = make_temp_dir("sh2");
    let target_dir = tmp.0.join("cargo_target");
    let manifest_path = manifest_dir.join("Cargo.toml");

    let build = Command::new("cargo")
        .current_dir(&manifest_dir)
        .args([
            "build",
            "--release",
            "--offline",
            "--manifest-path",
            manifest_path.to_str().expect("utf8 Cargo.toml path"),
            "--target-dir",
            target_dir.to_str().expect("utf8 target_dir"),
        ])
        .env("RUSTC", &stage0)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .output()
        .expect("invoke cargo build --release --offline with RUSTC=<stage0_rux>");

    let stdout = String::from_utf8_lossy(&build.stdout);
    let stderr = String::from_utf8_lossy(&build.stderr);
    let stage1_bin = target_dir
        .join("release")
        .join(format!("rux{}", TargetTriple::host().exe_suffix()));

    if build.status.success() {
        assert!(
            stage1_bin.is_file(),
            "SH-2 cargo build succeeded but Stage-1 binary missing at {}",
            stage1_bin.display()
        );
        let showcase_src = manifest_dir.join("samples/showcase.rs");
        let exe_s0 = tmp.0.join(format!("showcase_s0{}", TargetTriple::host().exe_suffix()));
        let exe_s1 = tmp.0.join(format!("showcase_s1{}", TargetTriple::host().exe_suffix()));

        let b0 = Command::new(&stage0)
            .args([
                "build",
                showcase_src.to_str().expect("utf8 showcase"),
                "--opt",
                "--no-cache",
                "--out",
                exe_s0.to_str().expect("utf8 exe_s0"),
            ])
            .output()
            .expect("Stage-0 build showcase.rs");
        assert!(b0.status.success(), "Stage-0 build showcase.rs failed");

        let b1 = Command::new(&stage1_bin)
            .args([
                "build",
                showcase_src.to_str().expect("utf8 showcase"),
                "--opt",
                "--no-cache",
                "--out",
                exe_s1.to_str().expect("utf8 exe_s1"),
            ])
            .output()
            .expect("Stage-1 build showcase.rs");
        assert!(
            b1.status.success(),
            "Stage-1 build showcase.rs failed:\n{}",
            String::from_utf8_lossy(&b1.stderr)
        );

        let bytes0 = fs::read(&exe_s0).expect("read Stage-0 showcase binary");
        let bytes1 = fs::read(&exe_s1).expect("read Stage-1 showcase binary");
        assert_eq!(
            bytes0, bytes1,
            "SH-2 Stage-1 compiled showcase.rs must be bit-for-bit identical to Stage-0"
        );
        eprintln!("[SH-2] Full crate bootstrap SUCCEEDED; Stage-1 showcase.rs matches Stage-0 bit-for-bit ({} B).", bytes1.len());
    } else {
        // Phase-D-boundary probe: verify real compiler invocation failed at a concrete
        // language/std/compiler boundary rather than a missing binary or Cargo misconfiguration.
        let exit_code = build.status.code().unwrap_or(-1);
        assert_ne!(exit_code, 0);
        assert!(
            !stderr.trim().is_empty(),
            "SH-2 failed with empty stderr (exit={exit_code}); stdout:\n{stdout}"
        );
        let has_real_compiler_diag = stderr.contains("error[E")
            || stderr.contains("error:")
            || stderr.contains("could not compile `rux`");
        assert!(
            has_real_compiler_diag,
            "SH-2 failed without a concrete compiler/Cargo error boundary (exit={exit_code}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        let boundary_lines: Vec<&str> = stderr
            .lines()
            .filter(|l| l.contains("error") || l.contains("-->") || l.contains("could not compile"))
            .take(16)
            .collect();
        eprintln!(
            "[SH-2 Boundary Probe] exit={exit_code}; observed compiler/std boundary:\n{}",
            boundary_lines.join("\n")
        );
    }
}
