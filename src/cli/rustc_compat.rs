//! `rustc`-compatible CLI driver (`-vV`, `--print`, `--emit=dep-info,metadata,link`,
//! `--error-format=json`, `--extern`, `-L`, `-l`, `-C`, and Cargo multi-crate builds).

use super::rustc_args::{
    Edition, EmitKind, ErrorFormat, LibSearchKind, PanicStrategy, PrintKind, RustcInvocation,
};
use rux::core::cold_meta::AstColdMeta;
use rux::core::ext_meta::{CfgEnv, CrateType, ExtConfigOp, LinkLibKind};
use rux::core::pod_ast::AstTable;
use rux::core::rmeta::{
    mangle_crate_pub_symbol, CrateMetadataBlob, ExportedMacroRule, ExternCrateRef,
};
use rux::core::{BorrowKind, OptLevel, SymbolId, TargetTriple, TypeId, TypeKind};
use rux::emit::{emit_binary, emit_shared_library, write_binary_to_file};
use rux::link::ext::{ExtExportSpec, ExtInput, ExtLinkOptions};
use rux::link::{emit_relocatable_object, StaticLinker};
use rux::mir::{prepare_extern_mono_ast, ExternCrateRegistry, MirLowerer, MirModule};
use rux::sema::{
    format_json_artifact_notice, format_json_diagnostic, format_json_message,
    format_json_syntax_diagnostic, populate_ast_view_masks, DiagnosticRenderer, SemaAnalyzer,
};
use rux::service::{
    collect_exported_fn_symbols, compute_input_svh, default_rlib_object_name,
    encode_rmeta_artifact, pack_rlib_archive, write_dep_info_file, ArtifactNameSpec,
    RmetaBuildInput, EDITION_2015, EDITION_2018, EDITION_2021, EDITION_2024,
};
use rux::syntax::extern_crate::{
    expand_source_with_externs_in_dir, inject_extern_crate_items, ExternCrateTable,
};
use rux::syntax::macro_exp::{expand_source_tokens_scoped_with_env, take_last_macro_env_log};
use rux::syntax::{PodParser, SwarLexer, TokenKind};
use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const RUX_RUSTC_VERSION: &str = "1.84.0-rux";
const RUX_COMMIT_HASH: &str = "0000000000000000000000000000000000000000";
const RUX_COMMIT_DATE: &str = "2026-12-04";
const RUX_LLVM_VERSION: &str = "19.1.0-rux-native";

/// Executes a `rustc`-compatible driver invocation, exiting with code 1 on diagnostics/errors.
pub fn run_rustc_driver(args: &[String]) {
    let inv = match RustcInvocation::parse(args) {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("error: {}", msg);
            std::process::exit(1);
        }
    };
    if inv.version_only {
        print!("{}", format_version_output(inv.verbose, TargetTriple::host()));
        return;
    }
    if !inv.prints.is_empty() {
        match format_print_outputs(&inv) {
            Ok(out) => {
                print!("{}", out);
                return;
            }
            Err(msg) => {
                for l in CompileFailure::single(&inv, None, &msg).stderr_lines {
                    eprintln!("{}", l);
                }
                std::process::exit(1);
            }
        }
    }
    if let Err(err) = execute_compile_invocation(&inv) {
        for line in &err.stderr_lines {
            eprintln!("{}", line);
        }
        std::process::exit(1);
    }
}

/// Formats `-V` / `--version` / `-vV` identity text expected by Cargo.
pub fn format_version_output(verbose: bool, host: TargetTriple) -> String {
    let mut out = format!("rustc {} ({} {})\n", RUX_RUSTC_VERSION, &RUX_COMMIT_HASH[..9], RUX_COMMIT_DATE);
    if verbose {
        out.push_str(&format!(
            "binary: rux\ncommit-hash: {}\ncommit-date: {}\nhost: {}\nrelease: {}\nLLVM version: {}\n",
            RUX_COMMIT_HASH,
            RUX_COMMIT_DATE,
            host.rustc_triple(),
            RUX_RUSTC_VERSION,
            RUX_LLVM_VERSION
        ));
    }
    out
}

fn ensure_sysroot_layout(inv: &RustcInvocation, target: TargetTriple) -> (PathBuf, PathBuf) {
    let mut sysroot = inv
        .sysroot
        .clone()
        .or_else(|| std::env::var_os("RUX_SYSROOT").filter(|v| !v.is_empty()).map(PathBuf::from))
        .or_else(|| std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("sysroot"))))
        .unwrap_or_else(|| std::env::temp_dir().join("rux-sysroot"));
    let suffix = Path::new("lib").join("rustlib").join(target.rustc_triple()).join("lib");
    let mut libdir = sysroot.join(&suffix);
    if !libdir.exists() && fs::create_dir_all(&libdir).is_err() {
        sysroot = std::env::temp_dir().join("rux-sysroot");
        libdir = sysroot.join(&suffix);
        let _ = fs::create_dir_all(&libdir);
    }
    (sysroot, libdir)
}

fn derive_crate_name(inv: &RustcInvocation) -> String {
    inv.crate_name
        .clone()
        .or_else(|| {
            inv.input_file
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty() && *s != "-")
                .map(|s| s.replace('-', "_"))
        })
        .unwrap_or_else(|| "rust_out".to_string())
}

fn format_cfg_output(inv: &RustcInvocation, target: TargetTriple) -> String {
    let (os, arch, family, env, vendor) = match target {
        TargetTriple::X86_64Windows => ("windows", "x86_64", "windows", "msvc", "pc"),
        TargetTriple::X86_64Linux => ("linux", "x86_64", "unix", "gnu", "unknown"),
        TargetTriple::AArch64Linux => ("linux", "aarch64", "unix", "gnu", "unknown"),
        TargetTriple::AArch64MacOS => ("macos", "aarch64", "unix", "", "apple"),
    };
    let mut lines = BTreeSet::new();
    if matches!(inv.codegen.opt_level.as_str(), "" | "0")
        || inv.cfgs.iter().any(|(k, v)| k == "debug_assertions" && v.is_none())
    {
        lines.insert("debug_assertions".to_string());
    }
    if inv.test_mode {
        lines.insert("test".to_string());
    }
    let panic_val = if inv.codegen.panic == PanicStrategy::Abort { "abort" } else { "unwind" };
    lines.insert(format!("panic=\"{}\"", panic_val));
    lines.insert("target_abi=\"\"".to_string());
    lines.insert(format!("target_arch=\"{}\"", arch));
    lines.insert("target_endian=\"little\"".to_string());
    lines.insert(format!("target_env=\"{}\"", env));
    lines.insert(format!("target_family=\"{}\"", family));
    for w in ["8", "16", "32", "64", "128", "ptr"] {
        lines.insert(format!("target_has_atomic=\"{}\"", w));
    }
    lines.insert(format!("target_os=\"{}\"", os));
    lines.insert("target_pointer_width=\"64\"".to_string());
    lines.insert(format!("target_vendor=\"{}\"", vendor));
    lines.insert(family.to_string());
    for (k, v) in &inv.cfgs {
        lines.insert(match v {
            Some(val) => format!("{}=\"{}\"", k, val),
            None => k.clone(),
        });
    }
    lines.into_iter().map(|l| format!("{}\n", l)).collect()
}

/// Formats `--print <kind>` responses for Cargo toolchain discovery.
pub fn format_print_outputs(inv: &RustcInvocation) -> Result<String, String> {
    let target = inv.target.unwrap_or_else(TargetTriple::host);
    let crate_name = derive_crate_name(inv);
    let extra = inv.codegen.extra_filename.as_deref().unwrap_or("");
    let crate_types = if inv.crate_types.is_empty() {
        vec![CrateType::Bin]
    } else {
        inv.crate_types.clone()
    };

    let mut out = String::new();
    for kind in &inv.prints {
        match kind {
            PrintKind::Cfg => out.push_str(&format_cfg_output(inv, target)),
            PrintKind::Sysroot => out.push_str(&format!("{}\n", ensure_sysroot_layout(inv, target).0.display())),
            PrintKind::TargetLibdir => out.push_str(&format!("{}\n", ensure_sysroot_layout(inv, target).1.display())),
            PrintKind::CrateName => out.push_str(&format!("{}\n", crate_name)),
            PrintKind::FileNames => {
                for &ct in &crate_types {
                    out.push_str(&format!("{}\n", ArtifactNameSpec::new(&crate_name, ct, extra, target).file_name()));
                }
            }
            PrintKind::TargetList => {
                for t in TargetTriple::ALL {
                    out.push_str(&format!("{}\n", t.rustc_triple()));
                }
            }
            PrintKind::SplitDebuginfo => {
                let mode = match target {
                    TargetTriple::X86_64Windows | TargetTriple::AArch64MacOS => "packed",
                    TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => "off",
                };
                out.push_str(&format!("{}\n", mode));
            }
            PrintKind::NativeStaticLibs => {
                let libs: Vec<&str> = inv
                    .link_libs
                    .iter()
                    .filter(|l| l.kind.as_deref() == Some("static"))
                    .map(|l| l.name.as_str())
                    .collect();
                out.push_str(&format!("note: native-static-libs: {}\n", libs.join(" ")));
            }
            PrintKind::TargetSpecJson => out.push_str(&format!(
                "{{\"llvm-target\":\"{}\",\"target-pointer-width\":\"64\",\"target-endian\":\"little\"}}\n",
                target.rustc_triple()
            )),
            PrintKind::Other(other) => return Err(format!("Unsupported `--print` request `{}`", other)),
        }
    }
    Ok(out)
}

struct CompileFailure {
    stderr_lines: Vec<String>,
}

impl CompileFailure {
    fn single(inv: &RustcInvocation, code: Option<&str>, msg: &str) -> Self {
        let line = if inv.error_format == ErrorFormat::Json {
            format_json_message("error", code, msg)
        } else if let Some(c) = code {
            format!("error[{}]: {}", c, msg)
        } else {
            format!("error: {}", msg)
        };
        Self { stderr_lines: vec![line] }
    }
}

fn emit_artifact_notice(inv: &RustcInvocation, path: &Path, emit_kind: &str) {
    let wants = inv.error_format == ErrorFormat::Json
        && (inv.json_options.is_empty()
            || inv.json_options.iter().any(|o| o.split(',').any(|t| t.trim() == "artifacts")));
    if wants {
        eprintln!("{}", format_json_artifact_notice(path, emit_kind));
    }
}

fn build_cfg_env(inv: &RustcInvocation, target: TargetTriple, opt: OptLevel) -> CfgEnv {
    let mut cfg = CfgEnv::new(target);
    cfg.test_mode = inv.test_mode;
    cfg.debug_assertions = opt == OptLevel::O0
        || inv.cfgs.iter().any(|(k, v)| k == "debug_assertions" && v.is_none());
    for (k, v) in &inv.cfgs {
        if k == "feature" {
            if let Some(val) = v.as_ref().filter(|val| !cfg.features.iter().any(|f| f == *val)) {
                cfg.features.push(val.clone());
            }
        } else {
            cfg.cfgs.push((k.clone(), v.clone()));
        }
    }
    cfg
}

fn find_extern_in_search_dirs(crate_name: &str, lib_dirs: &[super::rustc_args::LibSearchDir]) -> Option<PathBuf> {
    let norm = crate_name.replace('-', "_");
    let exact = [
        format!("lib{}.rlib", norm),
        format!("lib{}.rmeta", norm),
        format!("{}.dll", norm),
        format!("lib{}.so", norm),
        format!("lib{}.dylib", norm),
    ];
    let pfx = format!("lib{}-", norm);
    let dirs = lib_dirs.iter().filter(|d| {
        matches!(d.kind, LibSearchKind::Dependency | LibSearchKind::Crate | LibSearchKind::All)
    });
    for dir in dirs {
        if let Some(found) = exact.iter().map(|c| dir.path.join(c)).find(|p| p.is_file()) {
            return Some(found);
        }
        if let Ok(entries) = fs::read_dir(&dir.path) {
            let mut fallback_rmeta = None;
            for p in entries.flatten().map(|e| e.path()).filter(|p| p.is_file()) {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname.starts_with(&pfx) && fname.ends_with(".rlib") {
                    return Some(p);
                }
                if fallback_rmeta.is_none() && fname.starts_with(&pfx) && fname.ends_with(".rmeta") {
                    fallback_rmeta = Some(p);
                }
            }
            if fallback_rmeta.is_some() {
                return fallback_rmeta;
            }
        }
    }
    None
}

fn resolve_all_externs(
    inv: &RustcInvocation,
    dep_paths: &mut Vec<PathBuf>,
    link_inputs: &mut Vec<ExtInput>,
) -> Result<ExternCrateTable, CompileFailure> {
    let mut externs = ExternCrateTable::new();
    for spec in &inv.externs {
        let path = spec
            .path
            .clone()
            .or_else(|| find_extern_in_search_dirs(&spec.name, &inv.lib_dirs))
            .ok_or_else(|| CompileFailure::single(inv, Some("E0463"), &format!("can't find crate for `{}`", spec.name)))?;
        if !path.is_file() {
            return Err(CompileFailure::single(
                inv,
                Some("E0463"),
                &format!("extern crate `{}` artifact `{}` does not exist", spec.name, path.display()),
            ));
        }
        dep_paths.push(path.clone());
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "rlib" | "rmeta" | "") {
            externs
                .insert_from_path(&spec.name, &path)
                .map_err(|e| CompileFailure::single(inv, Some("E0463"), &e))?;
        }
        if matches!(ext.as_str(), "rlib" | "a" | "lib" | "o" | "obj" | "") {
            link_inputs.push(ExtInput::FilePath(path));
        }
    }
    Ok(externs)
}

fn up_sym<'a>(blob: &'a CrateMetadataBlob, sym: SymbolId) -> &'a str {
    if sym == SymbolId::NONE {
        ""
    } else {
        blob.symbols.get(sym.0 as usize).map(String::as_str).unwrap_or("")
    }
}

fn short_up_sym<'a>(blob: &'a CrateMetadataBlob, sym: SymbolId, fallback: &'a str) -> &'a str {
    up_sym(blob, sym).rsplit("::").next().filter(|s| !s.is_empty()).unwrap_or(fallback)
}

fn format_up_type(blob: &CrateMetadataBlob, cold: &AstColdMeta, ty: TypeId) -> String {
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            let p = if bk == BorrowKind::Mutable { "&mut " } else { "&" };
            return format!("{}{}", p, format_up_type(blob, cold, inner));
        }
    }
    if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
        let p = if mutable { "*mut " } else { "*const " };
        return format!("{}{}", p, format_up_type(blob, cold, inner));
    }
    match ty.classify() {
        TypeKind::Struct(i) => blob.structs.get(i).map(|s| short_up_sym(blob, s.name, "i32")).unwrap_or("i32").into(),
        TypeKind::Enum(i) => blob.enums.get(i).map(|e| short_up_sym(blob, e.name, "i32")).unwrap_or("i32").into(),
        TypeKind::Union(i) => cold.union_def(i).map(|u| short_up_sym(blob, u.name, "i32")).unwrap_or("i32").into(),
        TypeKind::Vec(e) => format!("Vec<{}>", format_up_type(blob, cold, e)),
        TypeKind::Map(k, v) => format!("HashMap<{}, {}>", format_up_type(blob, cold, k), format_up_type(blob, cold, v)),
        TypeKind::ArrayI32(n) => format!("[i32; {}]", n),
        TypeKind::Array(e, n) => format!("[{}; {}]", format_up_type(blob, cold, e), n),
        TypeKind::RawPtr { inner, mutable } => {
            format!("{}{}", if mutable { "*mut " } else { "*const " }, format_up_type(blob, cold, inner))
        }
        TypeKind::Primitive(lbl) => if matches!(lbl, "?" | "Custom" | "T" | "Self") { "i32" } else { lbl }.into(),
    }
}

fn render_extern_predecls(externs: &ExternCrateTable) -> String {
    let mut out = String::new();
    let mut seen = HashSet::new();
    for entry in externs.iter() {
        let b = &entry.blob;
        if !seen.insert(&entry.crate_name)
            || (b.structs.is_empty() && b.enums.is_empty() && b.traits.is_empty() && b.constants.is_empty())
        {
            continue;
        }
        out.push_str(&format!("mod {} {{\n", entry.crate_name));
        for st in &b.structs {
            let fs: Vec<String> = st.fields.iter()
                .map(|f| format!("pub {}: {}", up_sym(b, f.name), format_up_type(b, &entry.cold, f.ty)))
                .collect();
            out.push_str(&format!("  pub struct {} {{ {} }}\n", short_up_sym(b, st.name, "S"), fs.join(", ")));
        }
        for en in &b.enums {
            let vs: Vec<String> = en.variants.iter().map(|v| {
                let vn = up_sym(b, v.name);
                if v.payload_types.is_empty() {
                    vn.to_string()
                } else {
                    let args: Vec<String> = v.payload_types.iter().map(|&t| format_up_type(b, &entry.cold, t)).collect();
                    format!("{}({})", vn, args.join(", "))
                }
            }).collect();
            out.push_str(&format!("  pub enum {} {{ {} }}\n", short_up_sym(b, en.name, "E"), vs.join(", ")));
        }
        for tr in &b.traits {
            out.push_str(&format!("  pub trait {} {{}}\n", short_up_sym(b, tr.name, "T")));
        }
        for c in &b.constants {
            out.push_str(&format!("  pub const {}: i32 = {};\n", short_up_sym(b, c.name, "C"), c.value));
        }
        out.push_str("}\n");
    }
    out
}

fn record_macro_env_deps(files: Vec<PathBuf>, dep_paths: &mut Vec<PathBuf>) {
    for p in files {
        if !dep_paths.iter().any(|existing| existing == &p) {
            dep_paths.push(p);
        }
    }
}

fn macro_err_failure(inv: &RustcInvocation, file_disp: &str, src: &str, msg: &str, span: rux::core::Span) -> CompileFailure {
    let line = if inv.error_format == ErrorFormat::Json {
        format_json_syntax_diagnostic(file_disp, src, msg, span)
    } else {
        DiagnosticRenderer::render_syntax(file_disp, src, msg, span)
    };
    CompileFailure { stderr_lines: vec![line] }
}

fn parse_source_with_externs_and_cfg(
    inv: &RustcInvocation,
    file_path: &Path,
    src: &str,
    externs: &ExternCrateTable,
    cfg_env: &CfgEnv,
    dep_paths: &mut Vec<PathBuf>,
) -> Result<AstTable, CompileFailure> {
    let file_disp = file_path.display().to_string();
    let base_dir = file_path.parent().filter(|p| !p.as_os_str().is_empty());
    let _ = take_last_macro_env_log();

    let combined_buf: String;
    let parse_src: &str = if externs.is_empty() {
        src
    } else {
        let expanded = expand_source_with_externs_in_dir(src, externs, base_dir)
            .map_err(|err| macro_err_failure(inv, &file_disp, src, err.message(), err.span()))?;
        record_macro_env_deps(take_last_macro_env_log().accessed_files, dep_paths);
        let pre = render_extern_predecls(externs);
        combined_buf = if pre.is_empty() { expanded } else { format!("{}\n{}", pre, expanded) };
        &combined_buf
    };

    let pre_expanded = match expand_source_tokens_scoped_with_env(parse_src, base_dir) {
        Ok(Some((tokens, lexemes, env_log))) => {
            record_macro_env_deps(env_log.accessed_files, dep_paths);
            Some((tokens, lexemes))
        }
        Ok(None) => {
            record_macro_env_deps(take_last_macro_env_log().accessed_files, dep_paths);
            None
        }
        Err(err) => return Err(macro_err_failure(inv, &file_disp, parse_src, err.message(), err.span())),
    };

    let parse_res = PodParser::parse_module_with_cfg_tokens(parse_src, pre_expanded, cfg_env).map(|mut table| {
        if !externs.is_empty() {
            let _ = inject_extern_crate_items(externs, &mut table);
        }
        table
    });

    parse_res.map_err(|errs| {
        let mut lines: Vec<String> = errs
            .iter()
            .map(|err| {
                if inv.error_format == ErrorFormat::Json {
                    format_json_syntax_diagnostic(&file_disp, parse_src, &err.message, err.span)
                } else {
                    DiagnosticRenderer::render_syntax(&file_disp, parse_src, &err.message, err.span)
                }
            })
            .collect();
        if inv.error_format == ErrorFormat::Json {
            lines.push(format_json_message("error", None, &format!("aborting due to {} previous error(s)", errs.len())));
        }
        CompileFailure { stderr_lines: lines }
    })
}

/// Extracts `#[macro_export] macro_rules! <name> { ... }` raw definitions from `source`.
fn extract_exported_macro_rules(source: &str) -> Vec<ExportedMacroRule> {
    let tokens = SwarLexer::tokenize(source);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i].kind != TokenKind::Hash || tokens.get(i + 1).map(|t| t.kind) != Some(TokenKind::LBracket) {
            i += 1;
            continue;
        }
        let attr_start = tokens[i].span.start as usize;
        let mut j = i + 2;
        let mut has_export = false;
        while j < tokens.len() && tokens[j].kind != TokenKind::RBracket {
            if tokens[j].kind == TokenKind::Ident && tokens[j].lexeme(source) == "macro_export" {
                has_export = true;
            }
            j += 1;
        }
        let k = j + 1;
        if !has_export
            || j >= tokens.len()
            || tokens.get(k).map(|t| t.lexeme(source)) != Some("macro_rules")
            || tokens.get(k + 1).map(|t| t.kind) != Some(TokenKind::Bang)
            || tokens.get(k + 2).map(|t| t.kind) != Some(TokenKind::Ident)
        {
            i += 1;
            continue;
        }
        let macro_name = tokens[k + 2].lexeme(source).to_string();
        let Some(open_tok) = tokens.get(k + 3) else { break };
        let close_kind = match open_tok.kind {
            TokenKind::LBrace => TokenKind::RBrace,
            TokenKind::LParen => TokenKind::RParen,
            TokenKind::LBracket => TokenKind::RBracket,
            _ => {
                i = k + 3;
                continue;
            }
        };
        let (open_kind, mut depth, mut m) = (open_tok.kind, 1usize, k + 4);
        while m < tokens.len() && depth > 0 {
            if tokens[m].kind == open_kind {
                depth += 1;
            } else if tokens[m].kind == close_kind {
                depth -= 1;
            }
            m += 1;
        }
        if depth == 0 {
            let mut end_byte = tokens[m - 1].span.end as usize;
            if close_kind != TokenKind::RBrace && tokens.get(m).map(|t| t.kind) == Some(TokenKind::Semi) {
                end_byte = tokens[m].span.end as usize;
                m += 1;
            }
            if let Some(snippet) = source.get(attr_start..end_byte) {
                out.push(ExportedMacroRule { name: macro_name, raw_source: snippet.to_string() });
            }
        }
        i = m;
    }
    out
}

fn resolve_rust_submodule(base_dir: &Path, entry_stem: Option<&str>, mod_name: &str) -> Option<PathBuf> {
    let direct = base_dir.join(format!("{}.rs", mod_name));
    if direct.is_file() {
        return Some(direct);
    }
    let nested = base_dir.join(mod_name).join("mod.rs");
    if nested.is_file() {
        return Some(nested);
    }
    entry_stem
        .filter(|s| !matches!(*s, "main" | "lib" | "mod"))
        .map(|s| base_dir.join(s).join(format!("{}.rs", mod_name)))
        .filter(|p| p.is_file())
}

fn run_sema_and_check(
    inv: &RustcInvocation,
    file_disp: &str,
    src: &str,
    table: &mut AstTable,
    externs: &ExternCrateTable,
) -> Result<(), CompileFailure> {
    populate_ast_view_masks(table);
    let report = if externs.is_empty() {
        SemaAnalyzer::analyze(table)
    } else {
        SemaAnalyzer::analyze_with_extern_crates(table, &externs.blobs())
    };
    if report.is_ok() {
        return Ok(());
    }
    let mut lines: Vec<String> = report
        .diagnostics
        .iter()
        .map(|d| {
            if inv.error_format == ErrorFormat::Json {
                format_json_diagnostic(file_disp, src, d, "error")
            } else {
                DiagnosticRenderer::render_sema(file_disp, src, d)
            }
        })
        .collect();
    if inv.error_format == ErrorFormat::Json {
        lines.push(format_json_message(
            "error",
            None,
            &format!("aborting due to {} previous error(s)", report.diagnostics.len()),
        ));
    }
    Err(CompileFailure { stderr_lines: lines })
}

fn build_ext_link_options(
    inv: &RustcInvocation,
    tables: &[&AstTable],
    base_inputs: Vec<ExtInput>,
) -> ExtLinkOptions {
    let mut opts = ExtLinkOptions {
        inputs: base_inputs,
        search_paths: inv.lib_dirs.iter().map(|d| d.path.clone()).collect(),
        ..ExtLinkOptions::default()
    };
    let mut push_lib = |name: String, kind: LinkLibKind| {
        if !opts.link_libs.iter().any(|(n, k)| n == &name && *k == kind) {
            opts.link_libs.push((name, kind));
        }
    };
    for spec in &inv.link_libs {
        let kind = spec.kind.as_deref().and_then(LinkLibKind::parse).unwrap_or(LinkLibKind::Dylib);
        push_lib(spec.name.clone(), kind);
    }
    for table in tables {
        for lib in table.cold.pools().ext.view().link_libs {
            push_lib(lib.name.clone(), lib.kind);
        }
    }
    opts
}

fn collect_cdylib_exports(ct: CrateType, ast: &AstTable, crate_name: &str, svh: u64, mir_mod: &MirModule) -> Vec<ExtExportSpec> {
    let mut exports = Vec::new();
    let mut seen = HashSet::new();
    for mf in &mir_mod.functions {
        if let Some(ref exp) = mf.export_symbol {
            if seen.insert(exp.clone()) {
                exports.push(ExtExportSpec {
                    export_name: exp.clone(),
                    internal_symbol: mf.symbol_name.clone(),
                    is_data: false,
                });
            }
        }
    }
    if ct == CrateType::ProcMacro {
        for pm in ast.cold.pools().proc_macro_defs {
            let macro_name = ast.symbols.resolve(pm.macro_name);
            let fn_name = ast.symbols.resolve(pm.fn_name);
            let pm_sym = format!("__rux_pm_{}", macro_name.replace('-', "_"));
            if mir_mod.name_to_fn.contains_key(fn_name) && seen.insert(pm_sym.clone()) {
                exports.push(ExtExportSpec {
                    export_name: pm_sym,
                    internal_symbol: fn_name.to_string(),
                    is_data: false,
                });
            }
        }
    }
    for (idx, func) in ast.functions.iter().enumerate() {
        let fn_name = ast.symbols.resolve(func.name);
        if func.is_generic || ast.fn_attrs(idx).is_test || fn_name == "main" {
            continue;
        }
        let exp_meta = ast.cold.pools().ext.fn_exports.iter().find(|m| m.fn_idx == idx as u32);
        let exp_name = match exp_meta {
            Some(m) if m.export_name.is_some() => m.export_name.clone().unwrap(),
            Some(m) if m.no_mangle => fn_name.to_string(),
            _ => mangle_crate_pub_symbol(svh, crate_name, "", fn_name),
        };
        if seen.insert(exp_name.clone()) && mir_mod.name_to_fn.contains_key(fn_name) {
            exports.push(ExtExportSpec {
                export_name: exp_name,
                internal_symbol: fn_name.to_string(),
                is_data: false,
            });
        }
    }
    exports
}

fn pack_staticlib_archive(obj_name: &str, obj_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let (field_name, longnames) = if obj_name.len() > 15 {
        ("/0".to_string(), format!("{}/\n", obj_name).into_bytes())
    } else {
        (format!("{}/", obj_name), Vec::new())
    };
    let make_hdr = |name: &str, len: usize| -> Result<[u8; 60], String> {
        let len_s = len.to_string();
        if name.len() > 16 || len_s.len() > 10 {
            return Err(format!("Staticlib archive header overflow for `{}`", name));
        }
        let mut h = [b' '; 60];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[16] = b'0';
        h[28] = b'0';
        h[34] = b'0';
        h[40..46].copy_from_slice(b"100644");
        h[48..48 + len_s.len()].copy_from_slice(len_s.as_bytes());
        h[58..60].copy_from_slice(b"`\n");
        Ok(h)
    };
    let mut out = Vec::with_capacity(128 + longnames.len() + obj_bytes.len());
    out.extend_from_slice(b"!<arch>\n");
    if !longnames.is_empty() {
        out.extend_from_slice(&make_hdr("//", longnames.len())?);
        out.extend_from_slice(&longnames);
        if longnames.len() % 2 == 1 {
            out.push(b'\n');
        }
    }
    out.extend_from_slice(&make_hdr(&field_name, obj_bytes.len())?);
    out.extend_from_slice(obj_bytes);
    if obj_bytes.len() % 2 == 1 {
        out.push(b'\n');
    }
    Ok(out)
}

fn write_bytes_creating_parents(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty() && !p.exists()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory `{}`: {}", parent.display(), e))?;
    }
    fs::write(path, bytes).map_err(|e| format!("Failed to write `{}`: {}", path.display(), e))
}

fn edition_code_from_cli(ed: Edition) -> u8 {
    match ed {
        Edition::E2015 => EDITION_2015,
        Edition::E2018 => EDITION_2018,
        Edition::E2021 => EDITION_2021,
        Edition::E2024 => EDITION_2024,
    }
}

fn execute_compile_invocation(inv: &RustcInvocation) -> Result<(), CompileFailure> {
    let input_path = inv.input_file.as_ref().ok_or_else(|| CompileFailure::single(inv, None, "no input filename given"))?;
    let target = inv.target.unwrap_or_else(TargetTriple::host);
    let opt = if matches!(inv.codegen.opt_level.as_str(), "" | "0") { OptLevel::O0 } else { OptLevel::O2 };
    let crate_name = derive_crate_name(inv);
    let extra = inv.codegen.extra_filename.as_deref().unwrap_or("");
    let crate_types = if inv.crate_types.is_empty() { vec![CrateType::Bin] } else { inv.crate_types.clone() };
    let primary_ct = crate_types[0];
    let out_dir = inv
        .out_dir
        .clone()
        .or_else(|| inv.out_file.as_ref().and_then(|p| p.parent()).filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));

    let cfg_env = build_cfg_env(inv, target, opt);
    let mut dep_paths = Vec::new();
    let mut link_inputs = Vec::new();
    let externs = resolve_all_externs(inv, &mut dep_paths, &mut link_inputs)?;

    let entry_disp = input_path.display().to_string();
    let entry_src = fs::read_to_string(input_path)
        .map_err(|e| CompileFailure::single(inv, None, &format!("couldn't read `{}`: {}", entry_disp, e)))?;
    dep_paths.push(input_path.clone());

    let macro_rules = extract_exported_macro_rules(&entry_src);
    let mut entry_table = parse_source_with_externs_and_cfg(inv, input_path, &entry_src, &externs, &cfg_env, &mut dep_paths)?;
    entry_table.cold.pools_mut().ext.apply_config(ExtConfigOp::SetCrateType(Some(primary_ct)));
    run_sema_and_check(inv, &entry_disp, &entry_src, &mut entry_table, &externs)?;

    let base_dir = input_path.parent().unwrap_or_else(|| Path::new("."));
    let entry_stem = input_path.file_stem().and_then(|s| s.to_str());
    let mut visited = HashSet::new();
    if let Some(stem) = entry_stem {
        visited.insert(stem.to_string());
    }
    let mut queue: Vec<String> = entry_table.imports.iter().map(|imp| entry_table.symbols.resolve(imp.module_name).to_string()).collect();
    let mut extra_modules: Vec<(String, AstTable)> = Vec::new();
    while let Some(mod_name) = queue.pop() {
        if externs.get(&mod_name).is_some() || !visited.insert(mod_name.clone()) {
            continue;
        }
        if let Some(sub_path) = resolve_rust_submodule(base_dir, entry_stem, &mod_name) {
            let sub_disp = sub_path.display().to_string();
            let sub_src = fs::read_to_string(&sub_path)
                .map_err(|e| CompileFailure::single(inv, None, &format!("couldn't read `{}`: {}", sub_disp, e)))?;
            dep_paths.push(sub_path.clone());
            let mut sub_table = parse_source_with_externs_and_cfg(inv, &sub_path, &sub_src, &externs, &cfg_env, &mut dep_paths)?;
            run_sema_and_check(inv, &sub_disp, &sub_src, &mut sub_table, &externs)?;
            for imp in &sub_table.imports {
                let dep = sub_table.symbols.resolve(imp.module_name).to_string();
                if !visited.contains(&dep) {
                    queue.push(dep);
                }
            }
            extra_modules.push((mod_name, sub_table));
        }
    }

    let ext_refs: Vec<ExternCrateRef> = externs.iter().map(|e| ExternCrateRef { name: e.crate_name.clone(), svh: e.svh }).collect();
    let rmeta_input = RmetaBuildInput {
        ast: &entry_table,
        crate_name: &crate_name,
        target,
        edition: edition_code_from_cli(inv.edition),
        metadata_flag: inv.codegen.metadata.as_deref(),
        crate_type: primary_ct,
        deps: &ext_refs,
        macro_rules: &macro_rules,
        exported_symbols: &[],
    };
    let svh = compute_input_svh(&rmeta_input);
    let rmeta_bytes = encode_rmeta_artifact(&rmeta_input);

    let mut table_refs = Vec::with_capacity(1 + extra_modules.len());
    table_refs.push(&entry_table);
    for (_, t) in &extra_modules {
        table_refs.push(t);
    }
    let ext_opts = build_ext_link_options(inv, &table_refs, link_inputs);

    let mir_mod = if extra_modules.is_empty() {
        if externs.is_empty() {
            MirLowerer::lower_module_for_target(&entry_table, opt, target)
        } else {
            let reg = ExternCrateRegistry::from_blobs(&externs.blobs()).map_err(|e| CompileFailure::single(inv, None, &e))?;
            MirLowerer::lower_module_with_extern_crates(&entry_table, &reg, opt, target)
        }
    } else {
        let mut all_mods = Vec::with_capacity(1 + extra_modules.len());
        if externs.is_empty() {
            all_mods.push(("__entry__".to_string(), entry_table.clone()));
        } else {
            let reg = ExternCrateRegistry::from_blobs(&externs.blobs()).map_err(|e| CompileFailure::single(inv, None, &e))?;
            all_mods.push(("__entry__".to_string(), prepare_extern_mono_ast(&entry_table, &reg, &[])));
        }
        all_mods.extend(extra_modules);
        MirLowerer::lower_program_for_target("__entry__", &all_mods, opt, target)
    };

    let emits = if inv.emits.is_empty() { vec![(EmitKind::Link, None)] } else { inv.emits.clone() };
    let spec = ArtifactNameSpec::new(&crate_name, primary_ct, extra, target);
    for (emit_kind, explicit_path) in &emits {
        match emit_kind {
            EmitKind::DepInfo => {
                let p = explicit_path.clone().unwrap_or_else(|| spec.dep_info_path(&out_dir));
                write_dep_info_file(&p, &p, &dep_paths).map_err(|e| CompileFailure::single(inv, None, &e))?;
                emit_artifact_notice(inv, &p, "dep-info");
            }
            EmitKind::Metadata => {
                let p = explicit_path.clone().unwrap_or_else(|| spec.metadata_path(&out_dir));
                write_bytes_creating_parents(&p, &rmeta_bytes).map_err(|e| CompileFailure::single(inv, None, &e))?;
                emit_artifact_notice(inv, &p, "metadata");
            }
            EmitKind::Obj => {
                let objects = StaticLinker::compile_module_objects(&mir_mod, target, opt);
                let pub_syms = collect_exported_fn_symbols(&entry_table, &crate_name, svh);
                let obj = emit_relocatable_object(target, &crate_name, svh, &objects, &[], &pub_syms)
                    .map_err(|e| CompileFailure::single(inv, None, &e))?;
                let ext = if target == TargetTriple::X86_64Windows { "obj" } else { "o" };
                let p = explicit_path.clone().unwrap_or_else(|| out_dir.join(format!("{}{}.{}", crate_name, extra, ext)));
                write_bytes_creating_parents(&p, &obj).map_err(|e| CompileFailure::single(inv, None, &e))?;
                emit_artifact_notice(inv, &p, "obj");
            }
            EmitKind::Link => {
                for &ct in &crate_types {
                    let ct_spec = ArtifactNameSpec::new(&crate_name, ct, extra, target);
                    let out_path = if crate_types.len() == 1 {
                        explicit_path.clone().or_else(|| inv.out_file.clone()).unwrap_or_else(|| ct_spec.output_path(&out_dir))
                    } else {
                        ct_spec.output_path(&out_dir)
                    };
                    emit_link_artifact(ct, &crate_name, svh, &entry_table, &rmeta_bytes, &mir_mod, target, opt, &ext_opts, &out_path)
                        .map_err(|e| CompileFailure::single(inv, None, &e))?;
                    emit_artifact_notice(inv, &out_path, "link");
                }
            }
            EmitKind::Asm | EmitKind::Mir => {
                let ext = if *emit_kind == EmitKind::Asm { "s" } else { "mir" };
                let p = explicit_path.clone().unwrap_or_else(|| out_dir.join(format!("{}{}.{}", crate_name, extra, ext)));
                let summary = format!("// rux {:?} summary for `{}` ({} fns)\n", emit_kind, crate_name, mir_mod.functions.len());
                write_bytes_creating_parents(&p, summary.as_bytes()).map_err(|e| CompileFailure::single(inv, None, &e))?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_link_artifact(
    ct: CrateType,
    crate_name: &str,
    svh: u64,
    entry_table: &AstTable,
    rmeta_bytes: &[u8],
    mir_mod: &MirModule,
    target: TargetTriple,
    opt: OptLevel,
    ext_opts: &ExtLinkOptions,
    out_path: &Path,
) -> Result<(), String> {
    match ct {
        CrateType::Rlib | CrateType::Lib | CrateType::Staticlib => {
            let objects = StaticLinker::compile_module_objects(mir_mod, target, opt);
            let public_mangled = collect_exported_fn_symbols(entry_table, crate_name, svh);
            let obj_bytes = emit_relocatable_object(target, crate_name, svh, &objects, &[], &public_mangled)?;
            let obj_name = default_rlib_object_name(crate_name, svh, target);
            let archive = if ct == CrateType::Staticlib {
                pack_staticlib_archive(&obj_name, &obj_bytes)?
            } else {
                pack_rlib_archive(crate_name, svh, rmeta_bytes, &obj_name, &obj_bytes, &[])?
            };
            write_bytes_creating_parents(out_path, &archive)
        }
        CrateType::Bin => {
            let img = StaticLinker::link_standalone_with_ext(mir_mod, target, opt, ext_opts)?;
            let bin = emit_binary(&img, 0, 0)?;
            write_binary_to_file(&bin, out_path)
        }
        CrateType::Dylib | CrateType::Cdylib | CrateType::ProcMacro => {
            let mut shared_opts = ext_opts.clone();
            for exp in collect_cdylib_exports(ct, entry_table, crate_name, svh, mir_mod) {
                if !shared_opts.exports.iter().any(|e| e.export_name == exp.export_name) {
                    shared_opts.exports.push(exp);
                }
            }
            let img = StaticLinker::link_standalone_with_ext(mir_mod, target, opt, &shared_opts)?;
            let out_name = out_path
                .file_name()
                .and_then(|s| s.to_str())
                .map(str::to_string)
                .unwrap_or_else(|| ArtifactNameSpec::new(crate_name, ct, "", target).file_name());
            let bin = emit_shared_library(&img, Some(&out_name))?;
            write_binary_to_file(&bin, out_path)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rux::core::rmeta::RUXM01_MAGIC;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
    struct TmpGuard(PathBuf);
    impl Drop for TmpGuard {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }
    fn make_tmp(tag: &str) -> TmpGuard {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rux_c4w1_{}_{}_{}", tag, std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TmpGuard(dir)
    }

    #[test]
    fn version_and_print_queries_match_cargo_expectations() {
        let v_txt = format_version_output(true, TargetTriple::X86_64Windows);
        assert!(v_txt.contains("rustc 1.84.0-rux"));
        assert!(v_txt.contains("binary: rux"));
        assert!(v_txt.contains("commit-hash:"));
        assert!(v_txt.contains("commit-date: 2026-12-04"));
        assert!(v_txt.contains("host: x86_64-pc-windows-msvc"));
        assert!(v_txt.contains("release: 1.84.0-rux"));
        assert!(v_txt.contains("LLVM version: 19.1.0-rux-native"));

        let tmp = make_tmp("sysroot");
        let args = vec![
            "rux".into(), "--crate-name".into(), "demo_pkg".into(), "--crate-type".into(), "rlib,bin".into(),
            "--target".into(), "x86_64-unknown-linux-gnu".into(), "--sysroot".into(), tmp.0.display().to_string(),
            "-C".into(), "extra-filename=-xyz".into(), "--cfg".into(), "feature=\"fast\"".into(),
            "--print".into(), "cfg".into(), "--print".into(), "sysroot".into(), "--print".into(), "target-libdir".into(),
            "--print".into(), "crate-name".into(), "--print".into(), "file-names".into(),
            "--print".into(), "target-list".into(), "--print".into(), "split-debuginfo".into(),
        ];
        let inv = RustcInvocation::parse(&args).unwrap();
        let out = format_print_outputs(&inv).unwrap();
        assert!(out.contains("target_os=\"linux\""));
        assert!(out.contains("feature=\"fast\""));
        assert!(out.contains("demo_pkg\n"));
        assert!(out.contains("libdemo_pkg-xyz.rlib\n"));
        assert!(out.contains("demo_pkg-xyz\n"));
        assert!(out.contains("aarch64-apple-darwin\n"));
        assert!(out.contains("off\n"));
        assert!(tmp.0.join("lib").join("rustlib").join("x86_64-unknown-linux-gnu").join("lib").is_dir());
    }

    #[test]
    fn cargo_emit_dep_info_metadata_link_and_cross_crate_build() {
        let tmp = make_tmp("cargo_pipeline");
        let deps_dir = tmp.0.join("deps");
        fs::create_dir_all(&deps_dir).unwrap();

        let lib_src = tmp.0.join("math_dep.rs");
        fs::write(&lib_src, "#[macro_export] macro_rules! add_ten { ($x:expr) => { $x + 10 }; }\npub fn mul_add(a: i32, b: i32) -> i32 { a * 2 + b }\n").unwrap();

        let lib_args = vec![
            "rux".into(), "--crate-name".into(), "math_dep".into(), "--crate-type".into(), "rlib,staticlib,cdylib".into(),
            "--emit=dep-info,metadata,link".into(), "-C".into(), "opt-level=2".into(), "-C".into(), "extra-filename=-001".into(),
            "--out-dir".into(), deps_dir.display().to_string(), lib_src.display().to_string(),
        ];
        let lib_inv = RustcInvocation::parse(&lib_args).unwrap();
        assert!(execute_compile_invocation(&lib_inv).is_ok());

        let rmeta_path = deps_dir.join("libmath_dep-001.rmeta");
        let rlib_path = deps_dir.join("libmath_dep-001.rlib");
        let dep_path = deps_dir.join("math_dep-001.d");
        let static_spec = ArtifactNameSpec::new("math_dep", CrateType::Staticlib, "-001", TargetTriple::host());
        let dylib_spec = ArtifactNameSpec::new("math_dep", CrateType::Cdylib, "-001", TargetTriple::host());
        assert!(fs::read(&rmeta_path).unwrap().starts_with(&RUXM01_MAGIC));
        assert!(fs::read(&rlib_path).unwrap().starts_with(b"!<arch>\n"));
        assert!(fs::read(static_spec.output_path(&deps_dir)).unwrap().starts_with(b"!<arch>\n"));
        assert!(dylib_spec.output_path(&deps_dir).is_file());
        assert!(fs::read_to_string(&dep_path).unwrap().contains("math_dep.rs"));

        let app_src = tmp.0.join("app_bin.rs");
        fs::write(&app_src, "use math_dep::mul_add;\nfn main() -> i32 { mul_add(math_dep::add_ten!(5), 3) }\n").unwrap();

        let bin_args = vec![
            "rux".into(), "--crate-name".into(), "app_bin".into(), "--crate-type".into(), "bin".into(),
            "--emit=dep-info,link".into(), "-L".into(), format!("dependency={}", deps_dir.display()),
            "--extern".into(), "math_dep".into(), "--out-dir".into(), tmp.0.display().to_string(), app_src.display().to_string(),
        ];
        let bin_inv = RustcInvocation::parse(&bin_args).unwrap();
        assert!(execute_compile_invocation(&bin_inv).is_ok());

        let exe_path = ArtifactNameSpec::new("app_bin", CrateType::Bin, "", TargetTriple::host()).output_path(&tmp.0);
        let exe_out = std::process::Command::new(&exe_path).output().unwrap();
        assert_eq!(exe_out.status.code(), Some(33));
    }

    #[test]
    fn json_error_format_reports_sema_errors_cleanly() {
        let tmp = make_tmp("json_err");
        let bad_src = tmp.0.join("bad.rs");
        fs::write(&bad_src, "fn main() { let a: f32 = 1.0f32; let b: f64 = a + 1.0f64; }\n").unwrap();
        let args = vec![
            "rux".into(), "--crate-name".into(), "bad".into(), "--error-format=json".into(),
            "--out-dir".into(), tmp.0.display().to_string(), bad_src.display().to_string(),
        ];
        let inv = RustcInvocation::parse(&args).unwrap();
        let err = execute_compile_invocation(&inv).err().expect("must fail sema");
        assert!(!err.stderr_lines.is_empty());
        assert!(err.stderr_lines[0].contains("\"$message_type\":\"diagnostic\""));
        assert!(err.stderr_lines[0].contains("\"E0308\""));
    }
}
