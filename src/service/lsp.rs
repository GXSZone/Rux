//! # DP7b `service::lsp` -- Zero-Dependency JSON-RPC 2.0 Language Server with Cross-Module Navigation
//!
//! Adheres to MIT Axiomatic Design and Ousterhout's Deep Module principle:
//! - Standard `Content-Length: <N>\r\n\r\n` framing state machine (`run_stdio` and generic `run_session`);
//! - Depends strictly on `core`, `syntax`, `sema`, `mir`, `isa`, and sibling `service::{db, json}`;
//! - Pushes real-time syntax (`E0001`), Polonius NLL borrow (`E0502`/`E0499`/`E0382`/etc.), and `enum`/`match`
//!   exhaustiveness (`E0004`/`E0599`) diagnostics;
//! - Provides sub-millisecond `struct`/`enum` layout inspection, 56B `FunctionSignature` / MIR / RegAlloc
//!   insights, and cross-document `textDocument/hover` & `textDocument/definition` across `mod` and `use` edges.

use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{
    BinaryOp, BorrowKind, ExprId, OptLevel, Span, StmtId, SymbolId, TargetTriple, TypeId, TypeKind,
};
use crate::isa::emit_function_object;
use crate::mir::MirLowerer;
use crate::sema::{populate_ast_view_masks, SemaAnalyzer};
use crate::service::db::IncrementalDatabase;
pub use crate::service::json::JsonVal;
use crate::syntax::{PodParser, SwarLexer, TokenKind};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};

fn offset_to_position(source: &str, byte_offset: u32) -> (u32, u32) {
    let target = (byte_offset as usize).min(source.len());
    let (mut line, mut col_utf16) = (0u32, 0u32);
    for (idx, ch) in source.char_indices() {
        if idx >= target {
            break;
        }
        if ch == '\n' {
            line += 1;
            col_utf16 = 0;
        } else if ch != '\r' {
            col_utf16 += ch.len_utf16() as u32;
        }
    }
    (line, col_utf16)
}

fn position_to_offset(source: &str, target_line: u32, target_col_utf16: u32) -> usize {
    let (mut cur_line, mut cur_col) = (0u32, 0u32);
    for (idx, ch) in source.char_indices() {
        if cur_line == target_line && cur_col >= target_col_utf16 {
            return idx;
        }
        if ch == '\n' {
            if cur_line == target_line {
                return idx;
            }
            cur_line += 1;
            cur_col = 0;
        } else if ch != '\r' && cur_line == target_line {
            cur_col += ch.len_utf16() as u32;
            if cur_col > target_col_utf16 {
                return idx;
            }
        }
    }
    source.len()
}

fn lsp_pos_json(line: u32, character: u32) -> JsonVal {
    JsonVal::obj(vec![("line", JsonVal::int(line as i64)), ("character", JsonVal::int(character as i64))])
}

fn extract_lsp_pos(node: &JsonVal) -> (u32, u32) {
    (
        node.get("line").and_then(JsonVal::as_u32).unwrap_or(0),
        node.get("character").and_then(JsonVal::as_u32).unwrap_or(0),
    )
}

fn span_to_lsp_range(source: &str, span: Span) -> JsonVal {
    let start_off = span.start.min(source.len() as u32);
    let end_off = span.end.min(source.len() as u32).max(start_off);
    let (sl, sc) = offset_to_position(source, start_off);
    let (el, ec) = offset_to_position(source, end_off);
    JsonVal::obj(vec![("start", lsp_pos_json(sl, sc)), ("end", lsp_pos_json(el, ec))])
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn uri_module_stem(uri: &str) -> Option<&str> {
    let clean = uri.split(&['?', '#'][..]).next().unwrap_or(uri);
    let mut parts = clean.rsplit(&['/', '\\'][..]);
    let file = parts.next()?;
    let stem = file.strip_suffix(".rs")?;
    if stem == "mod" {
        parts.next().filter(|s| !s.is_empty())
    } else {
        Some(stem)
    }
}

struct IdentContext {
    ident: String,
    span: Span,
    dot_receiver: Option<String>,
    path_prefix: Option<String>,
    has_trailing_colon_colon: bool,
    preceded_by_mod_or_use: bool,
}

fn scan_prev_ident(source: &str, end_pos: usize) -> Option<String> {
    let bytes = source.as_bytes();
    if end_pos == 0 || !is_ident_byte(bytes[end_pos - 1]) {
        return None;
    }
    let mut s = end_pos - 1;
    while s > 0 && is_ident_byte(bytes[s - 1]) {
        s -= 1;
    }
    (!bytes[s].is_ascii_digit()).then(|| source[s..end_pos].to_string())
}

fn extract_ident_context(source: &str, offset: usize) -> Option<IdentContext> {
    let bytes = source.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let pivot = if offset < bytes.len() && is_ident_byte(bytes[offset]) {
        offset
    } else if offset > 0 && offset <= bytes.len() && is_ident_byte(bytes[offset - 1]) {
        offset - 1
    } else {
        return None;
    };

    let mut start = pivot;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    if bytes[start].is_ascii_digit() {
        return None;
    }
    let mut end = pivot + 1;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }

    let ident = source[start..end].to_string();
    let span = Span::new(start as u32, end as u32);
    let dot_receiver = (start > 0 && bytes[start - 1] == b'.').then(|| scan_prev_ident(source, start - 1)).flatten();
    let path_prefix = (start >= 2 && &bytes[start - 2..start] == b"::")
        .then(|| scan_prev_ident(source, start - 2))
        .flatten();
    let has_trailing_colon_colon = end + 2 <= bytes.len() && &bytes[end..end + 2] == b"::";

    let mut preceded_by_mod_or_use = false;
    if dot_receiver.is_none() && path_prefix.is_none() {
        let mut p = start;
        while p > 0 && matches!(bytes[p - 1], b' ' | b'\t') {
            p -= 1;
        }
        if let Some(kw) = scan_prev_ident(source, p) {
            preceded_by_mod_or_use = kw == "mod" || kw == "use";
        }
    }

    Some(IdentContext { ident, span, dot_receiver, path_prefix, has_trailing_colon_colon, preceded_by_mod_or_use })
}

fn refine_let_binding_span(source: &str, stmt_span: Span, var_name: &str) -> Span {
    let (s, e) = ((stmt_span.start as usize).min(source.len()), (stmt_span.end as usize).min(source.len()));
    if s >= e {
        return stmt_span;
    }
    let slice = &source[s..e];
    let toks = SwarLexer::tokenize(slice);
    for i in 0..toks.len() {
        if toks[i].kind == TokenKind::KwLet {
            let next_idx = if toks.get(i + 1).map(|t| t.kind) == Some(TokenKind::KwMut) { i + 2 } else { i + 1 };
            if let Some(id_tok) = toks.get(next_idx) {
                if id_tok.kind == TokenKind::Ident && id_tok.lexeme(slice) == var_name {
                    return Span::new(stmt_span.start + id_tok.span.start, stmt_span.start + id_tok.span.end);
                }
            }
        }
    }
    stmt_span
}

fn find_param_def_span(source: &str, func: &FunctionDef, param_name: &str) -> Span {
    let (s, e) = ((func.span.start as usize).min(source.len()), (func.span.end as usize).min(source.len()));
    if s >= e {
        return func.name_span;
    }
    let slice = &source[s..e];
    let toks = SwarLexer::tokenize(slice);
    let mut in_parens = false;
    for i in 0..toks.len() {
        match toks[i].kind {
            TokenKind::LParen => in_parens = true,
            TokenKind::RParen => break,
            TokenKind::Ident if in_parens && toks.get(i + 1).map(|t| t.kind) == Some(TokenKind::Colon) => {
                if toks[i].lexeme(slice) == param_name {
                    return Span::new(func.span.start + toks[i].span.start, func.span.start + toks[i].span.end);
                }
            }
            _ => {}
        }
    }
    func.name_span
}

#[derive(Debug, Clone)]
struct LocalBinding {
    name: String,
    ty: TypeId,
    mutable: bool,
    stmt_span: Span,
    name_span: Span,
}

fn collect_function_locals(source: &str, ast: &AstTable, func: &FunctionDef) -> Vec<LocalBinding> {
    let mut sym_types: HashMap<SymbolId, TypeId> = func.params.iter().copied().collect();
    let mut locals = Vec::new();
    collect_stmts_locals(source, ast, func.stmt_start as usize, func.stmt_len as usize, &mut sym_types, &mut locals);
    locals
}

fn find_scoped_local<'a>(locals: &'a [LocalBinding], name: &str, cursor_start: u32) -> Option<&'a LocalBinding> {
    locals
        .iter()
        .rev()
        .find(|b| b.name == name && b.stmt_span.start <= cursor_start)
        .or_else(|| locals.iter().find(|b| b.name == name))
}

fn resolve_receiver_field<'a>(
    source: &str,
    ast: &'a AstTable,
    func: &FunctionDef,
    base_var: &str,
    field_name: &str,
    cursor_start: u32,
) -> Option<(&'a StructDef, &'a StructFieldDef)> {
    let locals = collect_function_locals(source, ast, func);
    let base_ty = func
        .params
        .iter()
        .find(|&&(ps, _)| ast.symbols.resolve(ps) == base_var)
        .map(|&(_, pt)| pt)
        .or_else(|| find_scoped_local(&locals, base_var, cursor_start).map(|b| b.ty))?;
    if let TypeKind::Struct(sidx) = base_ty.classify() {
        let sdef = ast.structs.get(sidx)?;
        let fdef = sdef.fields.iter().find(|f| ast.symbols.resolve(f.name) == field_name)?;
        return Some((sdef, fdef));
    }
    None
}

fn infer_expr_type(ast: &AstTable, expr_id: ExprId, sym_types: &HashMap<SymbolId, TypeId>) -> TypeId {
    let Some((expr, _)) = ast.pod.expr_node(expr_id) else { return TypeId::UNKNOWN };
    match expr {
        ExprView::IntLit(_) => TypeId::I32,
        ExprView::BoolLit(_) => TypeId::BOOL,
        ExprView::StrLit(_) => TypeId::STR,
        ExprView::ByteStrLit(_) | ExprView::SubSlice { .. } => TypeId::BYTES,
        ExprView::Var(sym) => sym_types.get(&sym).copied().unwrap_or(TypeId::I32),
        ExprView::Binary { op, lhs, .. } => match op {
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::ULt
            | BinaryOp::ULe
            | BinaryOp::UGt
            | BinaryOp::UGe => TypeId::BOOL,
            _ => infer_expr_type(ast, lhs, sym_types),
        },
        ExprView::Borrow { kind, .. } | ExprView::BorrowField { kind, .. } => match kind {
            BorrowKind::Shared => TypeId::REF_I32,
            BorrowKind::Mutable => TypeId::MUT_REF_I32,
        },
        ExprView::Deref(_)
        | ExprView::FieldAccess { .. }
        | ExprView::ArrayIndex { .. }
        | ExprView::SliceLen(_)
        | ExprView::SliceIndex { .. }
        | ExprView::Try(_) => TypeId::I32,
        ExprView::StructInit { struct_name, .. } => {
            ast.structs.iter().position(|d| d.name == struct_name).map(|i| TypeId::struct_type(i as u32)).unwrap_or(TypeId::UNIT)
        }
        ExprView::EnumInit { enum_name, .. } => {
            ast.enums.iter().position(|d| d.name == enum_name).map(|i| TypeId::enum_type(i as u32)).unwrap_or(TypeId::I32)
        }
        ExprView::ArrayLit { list_len, .. } => TypeId::array_i32(list_len as u32),
        ExprView::Call { callee, .. } => {
            let cname = ast.symbols.resolve(callee);
            if cname == "Vec::new" || cname == "Vec::with_capacity" {
                return TypeId::VEC_I32;
            }
            if matches!(cname, "String::new" | "String::from" | "to_string") {
                return TypeId::STRING;
            }
            ast.functions.iter().find(|f| f.name == callee).map(|f| f.return_ty).unwrap_or(TypeId::I32)
        }
        ExprView::If { then_expr, .. } => infer_expr_type(ast, then_expr, sym_types),
        ExprView::Match { arm_start, arm_count, .. } => {
            ast.pod.match_arms(arm_start, arm_count).first().map(|a| infer_expr_type(ast, a.body, sym_types)).unwrap_or(TypeId::I32)
        }
        ExprView::Block { tail, .. } => {
            if tail == ExprId::NONE {
                TypeId::UNIT
            } else {
                infer_expr_type(ast, tail, sym_types)
            }
        }
        ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => ty,
        ExprView::FloatLit { is_f64, .. } => {
            if is_f64 {
                TypeId::F64
            } else {
                TypeId::F32
            }
        }
        ExprView::UnaryNeg(inner) | ExprView::UnsafeBlock(inner) => {
            infer_expr_type(ast, inner, sym_types)
        }
        ExprView::RawAddrOf { is_mut, target } => {
            TypeId::raw_ptr_of(infer_expr_type(ast, target, sym_types), is_mut)
        }
        ExprView::SizeOf(_) | ExprView::AlignOf(_) => TypeId::USIZE,
        ExprView::UnionInit { union_name, .. } => ast
            .cold
            .find_union_index(union_name)
            .map(|i| TypeId::union_type(i as u32))
            .unwrap_or(TypeId::UNIT),
        ExprView::Int64Lit { is_unsigned, .. } => {
            if is_unsigned { TypeId::U64 } else { TypeId::I64 }
        }
        ExprView::Tombstone | ExprView::InlineAsm(_) => TypeId::UNKNOWN,
    }
}

fn collect_stmts_locals(
    source: &str,
    ast: &AstTable,
    start: usize,
    len: usize,
    sym_types: &mut HashMap<SymbolId, TypeId>,
    locals: &mut Vec<LocalBinding>,
) {
    for idx in start..(start + len) {
        let Some((stmt, stmt_span)) = ast.pod.stmt_node(StmtId(idx as u32)) else { break };
        match stmt {
            StmtView::Let { name, mutable, ty, init } => {
                let resolved_ty = if ty != TypeId::UNKNOWN { ty } else { infer_expr_type(ast, init, sym_types) };
                sym_types.insert(name, resolved_ty);
                let name_str = ast.symbols.resolve(name).to_string();
                let name_span = refine_let_binding_span(source, stmt_span, &name_str);
                locals.push(LocalBinding { name: name_str, ty: resolved_ty, mutable, stmt_span, name_span });
            }
            StmtView::Move { source: src, dest } => {
                let resolved_ty = sym_types.get(&src).copied().unwrap_or(TypeId::I32);
                sym_types.insert(dest, resolved_ty);
                let name_str = ast.symbols.resolve(dest).to_string();
                let name_span = refine_let_binding_span(source, stmt_span, &name_str);
                locals.push(LocalBinding { name: name_str, ty: resolved_ty, mutable: false, stmt_span, name_span });
            }
            StmtView::While { body_start, body_len, .. } => {
                collect_stmts_locals(source, ast, body_start as usize, body_len as usize, sym_types, locals);
            }
            StmtView::IfStmt { then_start, then_len, else_len, .. } => {
                collect_stmts_locals(source, ast, then_start as usize, (then_len + else_len) as usize, sym_types, locals);
            }
            _ => {}
        }
    }
}

fn imported_module_candidates<'a>(ast: &'a AstTable, item_name: &str) -> Vec<&'a str> {
    let mut mods = Vec::new();
    for imp in &ast.imports {
        if imp.item_name.map(|s| ast.symbols.resolve(s) == item_name) == Some(true) {
            let m = ast.symbols.resolve(imp.module_name);
            if !mods.contains(&m) {
                mods.push(m);
            }
        }
    }
    for imp in &ast.imports {
        if imp.item_name.is_none() {
            let m = ast.symbols.resolve(imp.module_name);
            if !mods.contains(&m) {
                mods.push(m);
            }
        }
    }
    mods
}

fn resolve_receiver_method<'a>(
    source: &str,
    ast: &'a AstTable,
    func: &FunctionDef,
    base_var: &str,
    method_name: &str,
    cursor_start: u32,
) -> Option<&'a FunctionDef> {
    let locals = collect_function_locals(source, ast, func);
    let base_ty = func
        .params
        .iter()
        .find(|&&(ps, _)| ast.symbols.resolve(ps) == base_var)
        .map(|&(_, pt)| pt)
        .or_else(|| find_scoped_local(&locals, base_var, cursor_start).map(|b| b.ty))?;
    if let TypeKind::Struct(sidx) = base_ty.classify() {
        let sdef = ast.structs.get(sidx)?;
        let expected = format!("{}::{}", ast.symbols.resolve(sdef.name), method_name);
        return ast
            .functions
            .iter()
            .find(|f| ast.symbols.resolve(f.name) == expected);
    }
    None
}

fn find_decl_name_span(ast: &AstTable, item: &str) -> Option<Span> {
    let syms = &ast.symbols;
    ast.functions
        .iter()
        .find(|f| syms.resolve(f.name) == item)
        .map(|f| f.name_span)
        .or_else(|| ast.structs.iter().find(|s| syms.resolve(s.name) == item).map(|s| s.name_span))
        .or_else(|| ast.enums.iter().find(|e| syms.resolve(e.name) == item).map(|e| e.name_span))
        .or_else(|| ast.constants.iter().find(|c| syms.resolve(c.name) == item).map(|c| c.span))
}

fn find_local_variant<'a>(ast: &'a AstTable, enum_filter: Option<&str>, variant: &str) -> Option<(&'a EnumDef, &'a EnumVariantDef)> {
    for edef in &ast.enums {
        if enum_filter.map(|ef| ast.symbols.resolve(edef.name) == ef).unwrap_or(true) {
            if let Some(vdef) = edef.variants.iter().find(|v| ast.symbols.resolve(v.name) == variant) {
                return Some((edef, vdef));
            }
        }
    }
    None
}

fn format_payload_tuple(ast: &AstTable, tys: &[TypeId]) -> String {
    let items: Vec<String> = tys.iter().map(|&t| ast.format_type(t)).collect();
    format!("({})", items.join(", "))
}

struct DocumentState {
    version: i64,
    text: String,
    ast: Option<AstTable>,
}

/// Real-time JSON-RPC 2.0 language server with cross-document hover, definition, and `E0004` diagnostics.
pub struct LspServer {
    db: IncrementalDatabase,
    documents: HashMap<String, DocumentState>,
    initialized: bool,
    shutdown_requested: bool,
    should_exit: bool,
}

impl Default for LspServer {
    fn default() -> Self {
        Self::new()
    }
}

impl LspServer {
    pub fn new() -> Self {
        Self::with_database(IncrementalDatabase::new())
    }

    pub fn with_database(db: IncrementalDatabase) -> Self {
        Self {
            db,
            documents: HashMap::new(),
            initialized: false,
            shutdown_requested: false,
            should_exit: false,
        }
    }

    pub fn with_memory_budget(budget_bytes: usize) -> Self {
        Self::with_database(IncrementalDatabase::with_memory_budget(budget_bytes))
    }

    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    #[inline]
    pub fn is_shutdown_requested(&self) -> bool {
        self.shutdown_requested
    }

    #[inline]
    pub fn document_count(&self) -> usize {
        self.documents.len()
    }

    /// Encodes a `JsonVal` payload into a standard `Content-Length: <N>\r\n\r\n<BODY>` LSP wire frame.
    pub fn encode_frame(msg: &JsonVal) -> String {
        let body = msg.to_json_string();
        format!("Content-Length: {}\r\n\r\n{}", body.len(), body)
    }

    /// Reads a single `Content-Length` framed JSON-RPC message from `reader` (`Ok(None)` on clean EOF).
    pub fn read_frame<R: BufRead>(reader: &mut R) -> Result<Option<JsonVal>, String> {
        let (mut content_len, mut saw_header, mut line) = (None, false, String::new());
        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| format!("LSP frame header read error: {}", e))?;
            if n == 0 {
                return if !saw_header {
                    Ok(None)
                } else {
                    Err("Unexpected EOF inside LSP frame headers".into())
                };
            }
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                if saw_header {
                    break;
                }
                continue;
            }
            saw_header = true;
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    let parsed = v.trim().parse::<usize>().map_err(|_| format!("Invalid Content-Length value `{}`", v.trim()))?;
                    content_len = Some(parsed);
                }
            }
        }
        let len = content_len.ok_or_else(|| "Missing `Content-Length` header in LSP frame".to_string())?;
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|e| format!("Failed reading LSP body ({} bytes): {}", len, e))?;
        let body_str = std::str::from_utf8(&buf).map_err(|e| format!("Invalid UTF-8 in LSP frame body: {}", e))?;
        Ok(Some(JsonVal::parse(body_str)?))
    }

    /// Writes and flushes a single `Content-Length` framed JSON-RPC message to `writer`.
    pub fn write_frame<W: Write>(writer: &mut W, msg: &JsonVal) -> Result<(), String> {
        let body = msg.to_json_string();
        write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body).map_err(|e| format!("LSP write error: {}", e))?;
        writer.flush().map_err(|e| format!("LSP flush error: {}", e))
    }

    /// Runs a blocking LSP session bound to standard input and standard output.
    pub fn run_stdio(&mut self) -> Result<(), String> {
        let (stdin, stdout) = (io::stdin(), io::stdout());
        self.run_session(stdin.lock(), stdout.lock())
    }

    /// Runs a complete LSP session over arbitrary `BufRead` / `Write` byte streams.
    pub fn run_session<R: BufRead, W: Write>(&mut self, mut reader: R, mut writer: W) -> Result<(), String> {
        self.should_exit = false;
        while let Some(msg) = Self::read_frame(&mut reader)? {
            for out_msg in self.handle_message(&msg) {
                Self::write_frame(&mut writer, &out_msg)?;
            }
            if self.should_exit {
                break;
            }
        }
        Ok(())
    }

    /// Dispatches one inbound JSON-RPC request or notification and returns outbound frames.
    pub fn handle_message(&mut self, msg: &JsonVal) -> Vec<JsonVal> {
        let method = msg.get("method").and_then(JsonVal::as_str).unwrap_or("");
        let id = msg.get("id").cloned();
        let params = msg.get("params");

        match method {
            "initialize" => {
                self.initialized = true;
                let caps = JsonVal::obj(vec![
                    ("textDocumentSync", JsonVal::int(1)),
                    ("hoverProvider", JsonVal::Bool(true)),
                    ("definitionProvider", JsonVal::Bool(true)),
                    ("codeActionProvider", JsonVal::Bool(true)),
                ]);
                let info = JsonVal::obj(vec![("name", JsonVal::str("rux-lsp")), ("version", JsonVal::str("0.1.0"))]);
                vec![Self::ok_response(id.unwrap_or(JsonVal::Null), JsonVal::obj(vec![("capabilities", caps), ("serverInfo", info)]))]
            }
            "initialized" => {
                self.initialized = true;
                Vec::new()
            }
            "shutdown" => {
                self.shutdown_requested = true;
                vec![Self::ok_response(id.unwrap_or(JsonVal::Null), JsonVal::Null)]
            }
            "exit" => {
                self.should_exit = true;
                Vec::new()
            }
            "textDocument/didOpen" => {
                if let Some(td) = params.and_then(|p| p.get("textDocument")) {
                    let uri = td.get("uri").and_then(JsonVal::as_str).unwrap_or("");
                    let version = td.get("version").and_then(JsonVal::as_i64).unwrap_or(1);
                    let text = td.get("text").and_then(JsonVal::as_str).unwrap_or("");
                    if !uri.is_empty() {
                        return vec![self.update_document_and_diagnose(uri, version, text.to_string())];
                    }
                }
                Vec::new()
            }
            "textDocument/didChange" => params.and_then(|p| self.apply_did_change(p)).into_iter().collect(),
            "textDocument/didClose" => {
                if let Some(uri) = params.and_then(|p| p.get("textDocument")).and_then(|t| t.get("uri")).and_then(JsonVal::as_str) {
                    self.documents.remove(uri);
                }
                Vec::new()
            }
            "textDocument/hover" => {
                let res = params.and_then(|p| self.handle_hover(p)).unwrap_or(JsonVal::Null);
                vec![Self::ok_response(id.unwrap_or(JsonVal::Null), res)]
            }
            "textDocument/definition" => {
                let res = params.and_then(|p| self.handle_definition(p)).unwrap_or(JsonVal::Null);
                vec![Self::ok_response(id.unwrap_or(JsonVal::Null), res)]
            }
            "textDocument/codeAction" => {
                let res = params
                    .and_then(|p| self.handle_code_action(p))
                    .unwrap_or_else(|| JsonVal::Arr(Vec::new()));
                vec![Self::ok_response(id.unwrap_or(JsonVal::Null), res)]
            }
            _ => id
                .map(|req_id| Self::error_response(req_id, -32601, &format!("Method not found: {}", method)))
                .into_iter()
                .collect(),
        }
    }

    fn apply_did_change(&mut self, p: &JsonVal) -> Option<JsonVal> {
        let td = p.get("textDocument")?;
        let uri = td.get("uri").and_then(JsonVal::as_str).filter(|u| !u.is_empty())?;
        let version = td.get("version").and_then(JsonVal::as_i64).unwrap_or(1);
        let mut text = self.documents.get(uri).map(|d| d.text.clone()).unwrap_or_default();
        if let Some(changes) = p.get("contentChanges").and_then(JsonVal::as_arr) {
            for chg in changes {
                let new_part = chg.get("text").and_then(JsonVal::as_str).unwrap_or("");
                if let Some(range) = chg.get("range") {
                    let (sl, sc) = range.get("start").map(extract_lsp_pos).unwrap_or((0, 0));
                    let (el, ec) = range.get("end").map(extract_lsp_pos).unwrap_or((0, 0));
                    let s_off = position_to_offset(&text, sl, sc);
                    let e_off = position_to_offset(&text, el, ec).max(s_off);
                    text.replace_range(s_off..e_off, new_part);
                } else {
                    text = new_part.to_string();
                }
            }
        }
        Some(self.update_document_and_diagnose(uri, version, text))
    }

    fn ok_response(id: JsonVal, result: JsonVal) -> JsonVal {
        JsonVal::obj(vec![("jsonrpc", JsonVal::str("2.0")), ("id", id), ("result", result)])
    }

    fn error_response(id: JsonVal, code: i64, message: &str) -> JsonVal {
        let err = JsonVal::obj(vec![("code", JsonVal::int(code)), ("message", JsonVal::str(message))]);
        JsonVal::obj(vec![("jsonrpc", JsonVal::str("2.0")), ("id", id), ("error", err)])
    }

    fn make_diag(source_text: &str, span: Span, code: &str, origin: &str, msg: &str) -> JsonVal {
        JsonVal::obj(vec![
            ("range", span_to_lsp_range(source_text, span)),
            ("severity", JsonVal::int(1)),
            ("code", JsonVal::str(code)),
            ("source", JsonVal::str(origin)),
            ("message", JsonVal::str(format!("[{}] {}", code, msg))),
        ])
    }

    fn update_document_and_diagnose(&mut self, uri: &str, version: i64, text: String) -> JsonVal {
        let mut diagnostics = Vec::new();
        let parsed_ast = match PodParser::parse_module(&text) {
            Ok(mut ast) => {
                populate_ast_view_masks(&mut ast);
                let sema = SemaAnalyzer::analyze(&ast);
                for d in &sema.diagnostics {
                    let full_msg = match &d.help {
                        Some(h) => format!("{}\nhelp: {}", d.message, h),
                        None => d.message.clone(),
                    };
                    diagnostics.push(Self::make_diag(&text, d.span, d.code, "rux-sema", &full_msg));
                }
                if sema.is_ok() {
                    let _ = self.db.set_module_source(uri_module_stem(uri).unwrap_or(uri), &text);
                }
                Some(ast)
            }
            Err(parse_errors) => {
                for err in &parse_errors {
                    diagnostics.push(Self::make_diag(&text, err.span, "E0001", "rux-syntax", &err.message));
                }
                None
            }
        };

        let prev_ast = self.documents.get(uri).and_then(|d| d.ast.clone());
        self.documents.insert(uri.to_string(), DocumentState { version, text, ast: parsed_ast.or(prev_ast) });
        let _ = self.documents.get(uri).map(|d| d.version);

        let payload = JsonVal::obj(vec![("uri", JsonVal::str(uri)), ("diagnostics", JsonVal::Arr(diagnostics))]);
        JsonVal::obj(vec![
            ("jsonrpc", JsonVal::str("2.0")),
            ("method", JsonVal::str("textDocument/publishDiagnostics")),
            ("params", payload),
        ])
    }

    fn extract_doc_pos<'a>(&'a self, params: &JsonVal) -> Option<(&'a str, &'a DocumentState, usize)> {
        let uri = params.get("textDocument").and_then(|td| td.get("uri")).and_then(JsonVal::as_str)?;
        let pos = params.get("position")?;
        let (line, character) = (pos.get("line").and_then(JsonVal::as_u32)?, pos.get("character").and_then(JsonVal::as_u32)?);
        let (doc_uri, doc) = self.documents.get_key_value(uri)?;
        Some((doc_uri.as_str(), doc, position_to_offset(&doc.text, line, character)))
    }

    fn find_module_doc<'a>(&'a self, current_uri: &str, mod_name: &str) -> Option<(&'a str, &'a DocumentState)> {
        self.documents
            .iter()
            .filter(|(u, _)| uri_module_stem(u) == Some(mod_name))
            .min_by_key(|(u, _)| (u.as_str() == current_uri, u.as_str()))
            .map(|(u, d)| (u.as_str(), d))
    }

    fn resolve_imported_enum_variant<'a>(
        &'a self,
        current_uri: &str,
        ast: &AstTable,
        enum_name: &str,
        variant_name: &str,
    ) -> Option<(&'a str, &'a DocumentState, &'a AstTable, &'a EnumDef, &'a EnumVariantDef, String)> {
        for mod_name in imported_module_candidates(ast, enum_name) {
            if let Some((target_uri, target_doc)) = self.find_module_doc(current_uri, mod_name) {
                if let Some(ref target_ast) = target_doc.ast {
                    if let Some(edef) = target_ast.enums.iter().find(|e| target_ast.symbols.resolve(e.name) == enum_name) {
                        if let Some(vdef) = edef.variants.iter().find(|v| target_ast.symbols.resolve(v.name) == variant_name) {
                            return Some((target_uri, target_doc, target_ast, edef, vdef, mod_name.to_string()));
                        }
                    }
                }
            }
        }
        None
    }

    fn format_struct_hover(ast: &AstTable, sdef: &StructDef, module_origin: Option<&str>) -> String {
        let mut md = module_origin.map(|m| format!("**[module {}]**\n", m)).unwrap_or_default();
        let copy_attr = if sdef.is_copy { "#[derive(Copy, Clone)]\n" } else { "" };
        md.push_str(&format!(
            "```rust\n{}struct {} // size: {} bytes, align: {} bytes, slots: {}\n```\n\
             | Field | Type | Offset (Bytes) | Slot |\n| :--- | :--- | :---: | :---: |\n",
            copy_attr,
            ast.symbols.resolve(sdef.name),
            sdef.size_bytes,
            sdef.align_bytes,
            sdef.total_slots
        ));
        for f in &sdef.fields {
            md.push_str(&format!(
                "| `{}` | `{}` | `+{}` | `{}` |\n",
                ast.symbols.resolve(f.name),
                ast.format_type(f.ty),
                f.offset_bytes,
                f.slot_index
            ));
        }
        md
    }

    fn format_field_hover(ast: &AstTable, sdef: &StructDef, fdef: &StructFieldDef) -> String {
        format!(
            "```rust\n(field) {}.{}: {} // offset: +{} bytes, slot: {}\n```\n{}",
            ast.symbols.resolve(sdef.name),
            ast.symbols.resolve(fdef.name),
            ast.format_type(fdef.ty),
            fdef.offset_bytes,
            fdef.slot_index,
            Self::format_struct_hover(ast, sdef, None)
        )
    }

    fn format_enum_hover(
        ast: &AstTable,
        edef: &EnumDef,
        focused_variant: Option<&EnumVariantDef>,
        module_origin: Option<&str>,
    ) -> String {
        let ename = ast.symbols.resolve(edef.name);
        let size_bytes = edef.total_slots * 4;
        let mut md = module_origin.map(|m| format!("**[module {}]**\n", m)).unwrap_or_default();
        if let Some(vdef) = focused_variant {
            let psig = if vdef.payload_types.is_empty() { String::new() } else { format_payload_tuple(ast, &vdef.payload_types) };
            md.push_str(&format!("```rust\n(variant) {}::{}{} = {}\n```\n", ename, ast.symbols.resolve(vdef.name), psig, vdef.discriminant));
        }
        md.push_str(&format!(
            "```rust\nenum {} // layout: {} Bytes ({} slots * 4B, max_payload_slots: {})\n```\n\
             | Variant | Discriminant | Payload |\n| :--- | :---: | :--- |\n",
            ename, size_bytes, edef.total_slots, edef.max_payload_slots
        ));
        for v in &edef.variants {
            let p_str = if v.payload_types.is_empty() { "-".to_string() } else { format!("`{}`", format_payload_tuple(ast, &v.payload_types)) };
            md.push_str(&format!("| `{}` | `{}` | {} |\n", ast.symbols.resolve(v.name), v.discriminant, p_str));
        }
        md
    }

    fn format_fn_hover(ast: &AstTable, fdef: &FunctionDef, module_origin: Option<&str>) -> String {
        let fname = ast.symbols.resolve(fdef.name);
        let generic_suffix = if fdef.is_generic { "<T>" } else { "" };
        let params_str = fdef
            .params
            .iter()
            .map(|&(ps, pt)| format!("{}: {}", ast.symbols.resolve(ps), ast.format_type(pt)))
            .collect::<Vec<_>>()
            .join(", ");
        let ret_str = ast.format_type(fdef.return_ty);

        let sig = ast.signature("", Some(fdef));
        let mf = MirLowerer::lower_function(ast, fdef, TypeId::I32, OptLevel::O2);
        let host = TargetTriple::host();
        let obj = emit_function_object(&mf, host, OptLevel::O2);
        let origin_hdr = module_origin.map(|m| format!("**[module {}]**\n", m)).unwrap_or_default();
        let origin_line = module_origin
            .map(|m| format!("- **Module**: `[module {}]` (Interface Hash: `0x{:016x}`)\n", m, ast.interface_hash()))
            .unwrap_or_default();
        let view_line = if let Some(sidx) = fdef.receiver_struct {
            let decode_fields = |mask: u16| -> String {
                if let Some(sd) = ast.structs.get(sidx) {
                    let names: Vec<&str> = sd
                        .fields
                        .iter()
                        .enumerate()
                        .filter(|&(ord, _)| (mask & (1u16 << ord.min(15))) != 0)
                        .map(|(_, f)| ast.symbols.resolve(f.name))
                        .collect();
                    if names.is_empty() {
                        "<none>".to_string()
                    } else {
                        names.join(", ")
                    }
                } else {
                    format!("0x{:04x}", mask)
                }
            };
            format!(
                "- **16-Bit View-Mask Borrow**: `read=0x{:04x} [{}]` · `write=0x{:04x} [{}]` (disjoint `&mut self` field borrowing)\n",
                fdef.self_read_mask,
                decode_fields(fdef.self_read_mask),
                fdef.self_write_mask,
                decode_fields(fdef.self_write_mask)
            )
        } else {
            String::new()
        };

        format!(
            "{}```rust\nfn {}{}({}) -> {}\n```\n\
             {}{}- **Semantic Hash**: `0x{:016x}` ({}B Resident Cache-Line Signature)\n\
             - **MIR Optimization (`-O2`)**: `{} -> {}` insts (`{:.1}%` reduction, `{}` consts folded, `{}` DCE)\n\
             - **Linear-Scan RegAlloc**: `{}` physical regs assigned, `{}` spilled (`{}` pool regs used, `{}` spill slots)\n\
             - **Host Machine Code (`{}`)**: `{}` bytes",
            origin_hdr, fname, generic_suffix, params_str, ret_str, origin_line, view_line,
            sig.semantic_hash, std::mem::size_of::<crate::core::pod_ast::FunctionSignature>(),
            mf.opt_stats.raw_inst_count, mf.opt_stats.opt_inst_count, mf.opt_stats.reduction_percent(),
            mf.opt_stats.constants_folded, mf.opt_stats.dead_insts_removed,
            obj.regalloc.phys_assigned_count, obj.regalloc.spilled_count,
            obj.regalloc.used_pool_indices.len(), obj.regalloc.spill_slots, host.as_str(), obj.code.len()
        )
    }

    fn hover_item_in_module(&self, target_ast: &AstTable, mod_name: &str, item: &str) -> Option<String> {
        let syms = &target_ast.symbols;
        if let Some(fdef) = target_ast.functions.iter().find(|f| syms.resolve(f.name) == item) {
            return Some(Self::format_fn_hover(target_ast, fdef, Some(mod_name)));
        }
        if let Some(sdef) = target_ast.structs.iter().find(|s| syms.resolve(s.name) == item) {
            return Some(Self::format_struct_hover(target_ast, sdef, Some(mod_name)));
        }
        target_ast
            .enums
            .iter()
            .find(|e| syms.resolve(e.name) == item)
            .map(|edef| Self::format_enum_hover(target_ast, edef, None, Some(mod_name)))
    }

    fn locate_item_in_module(target_uri: &str, target_doc: &DocumentState, item: &str) -> Option<JsonVal> {
        let span = find_decl_name_span(target_doc.ast.as_ref()?, item)?;
        Some(Self::make_location_json(target_uri, &target_doc.text, span))
    }

    fn handle_hover(&self, params: &JsonVal) -> Option<JsonVal> {
        let (uri, doc, offset) = self.extract_doc_pos(params)?;
        let ast = doc.ast.as_ref()?;
        let symbols = &ast.symbols;
        let ctx = extract_ident_context(&doc.text, offset)?;
        let (ident, ident_span) = (ctx.ident.as_str(), ctx.span);

        if let Some(ref prefix) = ctx.path_prefix {
            if let Some((edef, vdef)) = find_local_variant(ast, Some(prefix), ident) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_enum_hover(ast, edef, Some(vdef), None)));
            }
            let assoc_fn = format!("{}::{}", prefix, ident);
            if let Some(fdef) = ast.functions.iter().find(|f| symbols.resolve(f.name) == assoc_fn) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_fn_hover(ast, fdef, None)));
            }
            if let Some(md) = self.find_module_doc(uri, prefix).and_then(|(_, d)| d.ast.as_ref()).and_then(|ta| self.hover_item_in_module(ta, prefix, ident)) {
                return Some(Self::make_hover_json(&doc.text, ident_span, md));
            }
            if let Some((_, _, target_ast, edef, vdef, mod_name)) = self.resolve_imported_enum_variant(uri, ast, prefix, ident) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_enum_hover(target_ast, edef, Some(vdef), Some(&mod_name))));
            }
        }

        let enclosing_fn = ast.functions.iter().find(|f| f.span.start <= offset as u32 && (offset as u32) <= f.span.end);
        if let (Some(base_var), Some(func)) = (ctx.dot_receiver.as_deref(), enclosing_fn) {
            if let Some((sdef, fdef)) = resolve_receiver_field(&doc.text, ast, func, base_var, ident, ident_span.start) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_field_hover(ast, sdef, fdef)));
            }
            if let Some(mdef) = resolve_receiver_method(&doc.text, ast, func, base_var, ident, ident_span.start) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_fn_hover(ast, mdef, None)));
            }
        }

        if let Some(cdef) = ast.constants.iter().find(|c| symbols.resolve(c.name) == ident) {
            let md = format!("```rust\nconst {}: i32 = {};\n```", ident, cdef.value);
            return Some(Self::make_hover_json(&doc.text, ident_span, md));
        }

        if let Some(sdef) = ast.structs.iter().find(|s| symbols.resolve(s.name) == ident) {
            return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_struct_hover(ast, sdef, None)));
        }
        if let Some(sdef) = ast.structs.iter().find(|s| s.span.start <= offset as u32 && (offset as u32) <= s.span.end) {
            if let Some(fdef) = sdef.fields.iter().find(|f| symbols.resolve(f.name) == ident) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_field_hover(ast, sdef, fdef)));
            }
        }

        if let Some(edef) = ast.enums.iter().find(|e| symbols.resolve(e.name) == ident) {
            return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_enum_hover(ast, edef, None, None)));
        }
        if let Some(edef) = ast.enums.iter().find(|e| e.span.start <= offset as u32 && (offset as u32) <= e.span.end) {
            if let Some(vdef) = edef.variants.iter().find(|v| symbols.resolve(v.name) == ident) {
                return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_enum_hover(ast, edef, Some(vdef), None)));
            }
        }

        let suffix = format!("::{}", ident);
        if let Some(fdef) = ast.functions.iter().find(|f| {
            let fn_str = symbols.resolve(f.name);
            fn_str == ident || (f.name_span.start <= offset as u32 && (offset as u32) <= f.name_span.end && fn_str.ends_with(&suffix))
        }) {
            return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_fn_hover(ast, fdef, None)));
        }

        if let Some(func) = enclosing_fn {
            if let Some(&(_, pty)) = func.params.iter().find(|&&(ps, _)| symbols.resolve(ps) == ident) {
                return Some(Self::make_hover_json(&doc.text, ident_span, format!("```rust\n(parameter) {}: {}\n```", ident, ast.format_type(pty))));
            }
            let locals = collect_function_locals(&doc.text, ast, func);
            if let Some(b) = find_scoped_local(&locals, ident, ident_span.start) {
                let mut_kw = if b.mutable { "mut " } else { "" };
                return Some(Self::make_hover_json(&doc.text, ident_span, format!("```rust\nlet {}{}: {}\n```", mut_kw, b.name, ast.format_type(b.ty))));
            }
        }

        if let Some((edef, vdef)) = find_local_variant(ast, None, ident) {
            return Some(Self::make_hover_json(&doc.text, ident_span, Self::format_enum_hover(ast, edef, Some(vdef), None)));
        }

        for mod_name in imported_module_candidates(ast, ident) {
            if let Some(md) = self.find_module_doc(uri, mod_name).and_then(|(_, d)| d.ast.as_ref()).and_then(|ta| self.hover_item_in_module(ta, mod_name, ident)) {
                return Some(Self::make_hover_json(&doc.text, ident_span, md));
            }
        }

        if ctx.preceded_by_mod_or_use || ctx.has_trailing_colon_colon {
            if let Some(target_ast) = self.find_module_doc(uri, ident).and_then(|(_, d)| d.ast.as_ref()) {
                let md = format!(
                    "**[module {}]**\n- **Interface Hash**: `0x{:016x}`\n- **Declarations**: `{}` functions, `{}` structs, `{}` enums",
                    ident, target_ast.interface_hash(), target_ast.functions.len(), target_ast.structs.len(), target_ast.enums.len()
                );
                return Some(Self::make_hover_json(&doc.text, ident_span, md));
            }
        }
        None
    }

    fn make_hover_json(source: &str, span: Span, markdown: String) -> JsonVal {
        let contents = JsonVal::obj(vec![("kind", JsonVal::str("markdown")), ("value", JsonVal::str(markdown))]);
        JsonVal::obj(vec![("contents", contents), ("range", span_to_lsp_range(source, span))])
    }

    fn handle_definition(&self, params: &JsonVal) -> Option<JsonVal> {
        let (uri, doc, offset) = self.extract_doc_pos(params)?;
        let ast = doc.ast.as_ref()?;
        let symbols = &ast.symbols;
        let ctx = extract_ident_context(&doc.text, offset)?;
        let (ident, ident_span) = (ctx.ident.as_str(), ctx.span);

        if ctx.preceded_by_mod_or_use {
            if let Some((target_uri, target_doc)) = self.find_module_doc(uri, ident) {
                return Some(Self::make_location_json(target_uri, &target_doc.text, Span::new(0, 0)));
            }
        }

        if let Some(ref prefix) = ctx.path_prefix {
            if let Some((_, vdef)) = find_local_variant(ast, Some(prefix), ident) {
                return Some(Self::make_location_json(uri, &doc.text, vdef.name_span));
            }
            if let Some((target_uri, target_doc)) = self.find_module_doc(uri, prefix) {
                if let Some(loc) = Self::locate_item_in_module(target_uri, target_doc, ident) {
                    return Some(loc);
                }
            }
            if let Some((target_uri, target_doc, _, _, vdef, _)) = self.resolve_imported_enum_variant(uri, ast, prefix, ident) {
                return Some(Self::make_location_json(target_uri, &target_doc.text, vdef.name_span));
            }
        }

        let enclosing_fn = ast.functions.iter().find(|f| f.span.start <= offset as u32 && (offset as u32) <= f.span.end);
        if let (Some(base_var), Some(func)) = (ctx.dot_receiver.as_deref(), enclosing_fn) {
            if let Some((_, fdef)) = resolve_receiver_field(&doc.text, ast, func, base_var, ident, ident_span.start) {
                return Some(Self::make_location_json(uri, &doc.text, fdef.span));
            }
            if let Some(mdef) = resolve_receiver_method(&doc.text, ast, func, base_var, ident, ident_span.start) {
                return Some(Self::make_location_json(uri, &doc.text, mdef.name_span));
            }
        }

        if let Some(func) = enclosing_fn {
            let locals = collect_function_locals(&doc.text, ast, func);
            if let Some(b) = find_scoped_local(&locals, ident, ident_span.start) {
                return Some(Self::make_location_json(uri, &doc.text, b.name_span));
            }
            if func.params.iter().any(|&(ps, _)| symbols.resolve(ps) == ident) {
                return Some(Self::make_location_json(uri, &doc.text, find_param_def_span(&doc.text, func, ident)));
            }
        }

        if let Some(decl_span) = find_decl_name_span(ast, ident) {
            return Some(Self::make_location_json(uri, &doc.text, decl_span));
        }
        if let Some((_, vdef)) = find_local_variant(ast, None, ident) {
            return Some(Self::make_location_json(uri, &doc.text, vdef.name_span));
        }

        for mod_name in imported_module_candidates(ast, ident) {
            if let Some((target_uri, target_doc)) = self.find_module_doc(uri, mod_name) {
                if let Some(loc) = Self::locate_item_in_module(target_uri, target_doc, ident) {
                    return Some(loc);
                }
            }
        }

        if ctx.has_trailing_colon_colon {
            if let Some((target_uri, target_doc)) = self.find_module_doc(uri, ident) {
                return Some(Self::make_location_json(target_uri, &target_doc.text, Span::new(0, 0)));
            }
        }
        None
    }

    fn make_location_json(uri: &str, source: &str, span: Span) -> JsonVal {
        JsonVal::obj(vec![("uri", JsonVal::str(uri)), ("range", span_to_lsp_range(source, span))])
    }

    fn handle_code_action(&self, params: &JsonVal) -> Option<JsonVal> {
        let uri = params.get("textDocument")?.get("uri")?.as_str()?;
        let doc = self.documents.get(uri)?;
        let ast = doc.ast.as_ref()?;
        let req_range = params.get("range");
        let (q_start, q_end) = if let Some(r) = req_range {
            let (sl, sc) = r.get("start").map(extract_lsp_pos).unwrap_or((0, 0));
            let (el, ec) = r.get("end").map(extract_lsp_pos).unwrap_or((u32::MAX, 0));
            (position_to_offset(&doc.text, sl, sc) as u32, position_to_offset(&doc.text, el, ec) as u32)
        } else {
            (0, doc.text.len() as u32)
        };

        let sema = SemaAnalyzer::analyze(ast);
        let mut actions = Vec::new();
        for diag in &sema.diagnostics {
            let Some(fix) = &diag.fix else { continue };
            let overlaps = diag.span.start <= q_end && q_start <= diag.span.end.max(diag.span.start + 1);
            if req_range.is_none() || overlaps {
                let text_edit = JsonVal::obj(vec![
                    ("range", span_to_lsp_range(&doc.text, fix.span)),
                    ("newText", JsonVal::str(&fix.replacement)),
                ]);
                let changes = JsonVal::obj(vec![(uri, JsonVal::Arr(vec![text_edit]))]);
                let ws_edit = JsonVal::obj(vec![("changes", changes)]);
                actions.push(JsonVal::obj(vec![
                    ("title", JsonVal::str(&fix.title)),
                    ("kind", JsonVal::str("quickfix")),
                    ("edit", ws_edit),
                ]));
            }
        }
        Some(JsonVal::Arr(actions))
    }
}
