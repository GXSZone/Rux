//! Frozen `rustc`-compatible CLI argument parser and `@response_file` expander for `RUSTC=rux`.
//!
//! Defines the [`RustcInvocation`] contract shared across Cargo driver probes (`-vV`, `--print`),
//! dependency tracking (`.d`), JSON diagnostics, proc-macro/dylib container emitters, and native builds.

use rux::core::ext_meta::CrateType;
use rux::core::TargetTriple;
use rux::sema::diag::{LintConfig, LintLevel};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// `rustc --print <kind>` query target requested by Cargo during toolchain probing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrintKind {
    Cfg,
    Sysroot,
    TargetLibdir,
    CrateName,
    FileNames,
    TargetList,
    TargetSpecJson,
    NativeStaticLibs,
    SplitDebuginfo,
    Other(String),
}

impl PrintKind {
    /// Parses a `--print` selector string.
    pub fn parse(spec: &str) -> Self {
        match spec {
            "cfg" => Self::Cfg,
            "sysroot" => Self::Sysroot,
            "target-libdir" => Self::TargetLibdir,
            "crate-name" => Self::CrateName,
            "file-names" => Self::FileNames,
            "target-list" => Self::TargetList,
            "target-spec-json" => Self::TargetSpecJson,
            "native-static-libs" => Self::NativeStaticLibs,
            "split-debuginfo" => Self::SplitDebuginfo,
            other => Self::Other(other.to_string()),
        }
    }
}

/// Artifact output kind requested via `--emit=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmitKind {
    DepInfo,
    Metadata,
    Link,
    Obj,
    Asm,
    Mir,
}

impl EmitKind {
    /// Parses one comma-separated token inside `--emit=<kinds>`.
    pub fn parse(token: &str) -> Result<Self, String> {
        let base = token.split('=').next().unwrap_or(token).trim();
        match base {
            "dep-info" => Ok(Self::DepInfo),
            "metadata" => Ok(Self::Metadata),
            "link" => Ok(Self::Link),
            "obj" => Ok(Self::Obj),
            "asm" => Ok(Self::Asm),
            "llvm-ir" | "llvm-bc" | "mir" => Ok(Self::Mir),
            other => Err(format!("Unsupported `--emit` kind `{}`", other)),
        }
    }
}

/// Diagnostic formatting mode specified via `--error-format=...`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ErrorFormat {
    #[default]
    Human,
    Json,
    Short,
}

/// Rust language edition parsed from `--edition=...`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Edition {
    E2015,
    E2018,
    #[default]
    E2021,
    E2024,
}

impl Edition {
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec {
            "2015" => Ok(Self::E2015),
            "2018" => Ok(Self::E2018),
            "2021" => Ok(Self::E2021),
            "2024" => Ok(Self::E2024),
            other => Err(format!("Unsupported `--edition` `{}`", other)),
        }
    }
}

/// Library search directory scope parsed from `-L [kind=]path`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibSearchKind {
    All,
    Dependency,
    Native,
    Framework,
    Crate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibSearchDir {
    pub kind: LibSearchKind,
    pub path: PathBuf,
}

/// Native library link specification parsed from `-l [kind=]name`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkLibSpec {
    pub kind: Option<String>,
    pub name: String,
    pub modifiers: Vec<String>,
}

/// External crate specification parsed from `--extern name[=path]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternSpec {
    pub name: String,
    pub path: Option<PathBuf>,
}

/// Codegen panic strategy parsed from `-C panic=...`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum PanicStrategy {
    #[default]
    Unwind,
    Abort,
}

/// CLI lint flag parsed from `-A`/`-W`/`-D`/`-F` or `--allow`/`--warn`/`--deny`/`--forbid`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintFlag {
    pub level: LintLevel,
    pub lint: String,
}

/// Subset of `-C <key>=<value>` codegen flags recognized by Rux under Cargo.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CodegenOptions {
    pub opt_level: String,
    pub debuginfo: Option<String>,
    pub codegen_units: Option<u32>,
    pub metadata: Option<String>,
    pub extra_filename: Option<String>,
    pub panic: PanicStrategy,
    pub linker: Option<String>,
    pub link_args: Vec<String>,
    pub strip: Option<String>,
    pub split_debuginfo: Option<String>,
    pub dwarf_version: Option<u8>,
    pub lto: Option<String>,
    pub embed_bitcode: Option<bool>,
}

/// Parsed `rustc`-compatible compiler invocation produced from Cargo or CLI arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RustcInvocation {
    pub version_only: bool,
    pub verbose: bool,
    pub prints: Vec<PrintKind>,
    pub input_file: Option<PathBuf>,
    pub crate_name: Option<String>,
    pub crate_types: Vec<CrateType>,
    pub edition: Edition,
    pub emits: Vec<(EmitKind, Option<PathBuf>)>,
    pub out_dir: Option<PathBuf>,
    pub out_file: Option<PathBuf>,
    pub target: Option<TargetTriple>,
    pub target_raw: Option<String>,
    pub lib_dirs: Vec<LibSearchDir>,
    pub link_libs: Vec<LinkLibSpec>,
    pub externs: Vec<ExternSpec>,
    pub cfgs: Vec<(String, Option<String>)>,
    pub check_cfgs: Vec<String>,
    pub error_format: ErrorFormat,
    pub json_options: Vec<String>,
    pub test_mode: bool,
    pub cap_lints: Option<String>,
    pub lint_flags: Vec<LintFlag>,
    pub codegen: CodegenOptions,
    pub debuginfo: rux::core::debug_info::DebugInfoLevel,
    pub sysroot: Option<PathBuf>,
}

impl Default for RustcInvocation {
    fn default() -> Self {
        Self {
            version_only: false,
            verbose: false,
            prints: Vec::new(),
            input_file: None,
            crate_name: None,
            crate_types: Vec::new(),
            edition: Edition::E2021,
            emits: Vec::new(),
            out_dir: None,
            out_file: None,
            target: None,
            target_raw: None,
            lib_dirs: Vec::new(),
            link_libs: Vec::new(),
            externs: Vec::new(),
            cfgs: Vec::new(),
            check_cfgs: Vec::new(),
            error_format: ErrorFormat::Human,
            json_options: Vec::new(),
            test_mode: false,
            cap_lints: None,
            lint_flags: Vec::new(),
            codegen: CodegenOptions {
                opt_level: "0".to_string(),
                ..CodegenOptions::default()
            },
            debuginfo: rux::core::debug_info::DebugInfoLevel::None,
            sysroot: None,
        }
    }
}

/// Returns `true` when `args` represents a `rustc`-compatible driver invocation rather than a `rux` subcommand.
pub fn should_dispatch_rustc(args: &[String]) -> bool {
    if let Some(exe) = args.first() {
        let stem = Path::new(exe)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if stem.eq_ignore_ascii_case("rustc") {
            return true;
        }
    }
    let first = args.get(1).map(|s| s.as_str()).unwrap_or("");
    if matches!(
        first,
        "run" | "build" | "check" | "test" | "cache" | "clean" | "bloat" | "inspect" | "fuzz" | "lsp" | "bench" | "help" | "--help" | "-h"
    ) {
        return false;
    }
    args.iter().skip(1).any(|a| {
        a.starts_with('@')
            || a == "-vV"
            || a == "-V"
            || a == "--version"
            || a == "--print"
            || a.starts_with("--print=")
            || a == "--crate-name"
            || a.starts_with("--crate-name=")
            || a == "--crate-type"
            || a.starts_with("--crate-type=")
            || a == "--emit"
            || a.starts_with("--emit=")
            || a == "--out-dir"
            || a.starts_with("--out-dir=")
            || a == "--extern"
            || a.starts_with("--extern=")
            || a == "--error-format"
            || a.starts_with("--error-format=")
            || a == "--cfg"
            || a.starts_with("--cfg=")
            || a == "--check-cfg"
            || a.starts_with("--check-cfg=")
            || a == "--cap-lints"
            || a.starts_with("--cap-lints=")
            || a == "--sysroot"
            || a.starts_with("--sysroot=")
            || a == "-C"
            || a.starts_with("-C")
            || a == "-g"
            || a.ends_with(".rs")
    })
}

fn split_rsp_lines(content: &str) -> Vec<String> {
    let trimmed = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut out = Vec::new();
    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if (line.starts_with('"') && line.ends_with('"') && line.len() >= 2)
            || (line.starts_with('\'') && line.ends_with('\'') && line.len() >= 2)
        {
            out.push(line[1..line.len() - 1].to_string());
        } else {
            out.push(line.to_string());
        }
    }
    out
}

/// Recursively expands `@<response_file>` arguments (skipping `args[0]` executable name).
pub fn expand_response_files(args: &[String]) -> Result<Vec<String>, String> {
    fn expand_slice(
        slice: &[String],
        visited: &mut HashSet<PathBuf>,
        depth: usize,
        out: &mut Vec<String>,
    ) -> Result<(), String> {
        if depth > 16 {
            return Err("Response file recursion depth exceeded 16".into());
        }
        for arg in slice {
            if let Some(rsp_path) = arg.strip_prefix('@') {
                let pb = PathBuf::from(rsp_path);
                let canonical = fs::canonicalize(&pb).unwrap_or_else(|_| pb.clone());
                if !visited.insert(canonical) {
                    return Err(format!("Cyclic `@` response file reference `{}`", rsp_path));
                }
                let text = fs::read_to_string(&pb)
                    .map_err(|e| format!("Failed to read response file `{}`: {}", rsp_path, e))?;
                let nested = split_rsp_lines(&text);
                expand_slice(&nested, visited, depth + 1, out)?;
            } else {
                out.push(arg.clone());
            }
        }
        Ok(())
    }

    let mut out = Vec::with_capacity(args.len());
    if let Some(first) = args.first() {
        out.push(first.clone());
    }
    if args.len() > 1 {
        let mut visited = HashSet::new();
        expand_slice(&args[1..], &mut visited, 0, &mut out)?;
    }
    Ok(out)
}

fn take_val(args: &[String], i: &mut usize, inline: Option<&str>, flag: &str) -> Result<String, String> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    let next = *i + 1;
    if let Some(v) = args.get(next) {
        *i = next;
        Ok(v.clone())
    } else {
        Err(format!("Missing argument value after `{}`", flag))
    }
}

fn parse_cfg_atom(spec: &str) -> (String, Option<String>) {
    if let Some((k, v)) = spec.split_once('=') {
        let val = v.trim();
        let unquoted = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(val);
        (k.trim().to_string(), Some(unquoted.to_string()))
    } else {
        (spec.trim().to_string(), None)
    }
}

fn parse_lib_search(spec: &str) -> LibSearchDir {
    if let Some((k, p)) = spec.split_once('=') {
        let kind = match k {
            "native" => LibSearchKind::Native,
            "dependency" => LibSearchKind::Dependency,
            "framework" => LibSearchKind::Framework,
            "crate" => LibSearchKind::Crate,
            _ => LibSearchKind::All,
        };
        LibSearchDir { kind, path: PathBuf::from(p) }
    } else {
        LibSearchDir {
            kind: LibSearchKind::All,
            path: PathBuf::from(spec),
        }
    }
}

fn parse_link_lib(spec: &str) -> LinkLibSpec {
    let (kind, rest) = if let Some((k, r)) = spec.split_once('=') {
        (Some(k.to_string()), r)
    } else if let Some((k, r)) = spec.split_once(':') {
        let kind_base = k.split(':').next().unwrap_or(k);
        (Some(kind_base.to_string()), r)
    } else {
        (None, spec)
    };
    let mut parts = rest.split(':');
    let name = parts.next().unwrap_or(rest).to_string();
    let modifiers = parts.map(|s| s.to_string()).collect();
    LinkLibSpec { kind, name, modifiers }
}

fn parse_lint_flag_prefix(arg: &str) -> Option<(LintLevel, Option<&str>, &'static str)> {
    let long_table = [
        ("--allow", LintLevel::Allow, "--allow"),
        ("--warn", LintLevel::Warn, "--warn"),
        ("--deny", LintLevel::Deny, "--deny"),
        ("--forbid", LintLevel::Forbid, "--forbid"),
    ];
    for (prefix, level, flag) in long_table {
        if arg == prefix {
            return Some((level, None, flag));
        }
        if let Some(rest) = arg.strip_prefix(prefix).and_then(|s| s.strip_prefix('=')) {
            return Some((level, Some(rest), flag));
        }
    }
    let short_table = [
        ("-A", LintLevel::Allow, "-A"),
        ("-W", LintLevel::Warn, "-W"),
        ("-D", LintLevel::Deny, "-D"),
        ("-F", LintLevel::Forbid, "-F"),
    ];
    for (prefix, level, flag) in short_table {
        if let Some(rest) = arg.strip_prefix(prefix) {
            let inline = (!rest.is_empty()).then_some(rest);
            return Some((level, inline, flag));
        }
    }
    None
}

fn apply_codegen_flag(cg: &mut CodegenOptions, spec: &str) {
    let (key, val) = if let Some((k, v)) = spec.split_once('=') {
        (k.trim(), Some(v.trim()))
    } else {
        (spec.trim(), None)
    };
    match key {
        "opt-level" => {
            if let Some(v) = val {
                cg.opt_level = v.to_string();
            }
        }
        "debuginfo" => cg.debuginfo = val.map(|v| v.to_string()),
        "codegen-units" => cg.codegen_units = val.and_then(|v| v.parse::<u32>().ok()),
        "metadata" => cg.metadata = val.map(|v| v.to_string()),
        "extra-filename" => cg.extra_filename = val.map(|v| v.to_string()),
        "panic" => {
            if matches!(val, Some("abort")) {
                cg.panic = PanicStrategy::Abort;
            } else {
                cg.panic = PanicStrategy::Unwind;
            }
        }
        "linker" => cg.linker = val.map(|v| v.to_string()),
        "link-arg" => {
            if let Some(v) = val {
                cg.link_args.push(v.to_string());
            }
        }
        "strip" => cg.strip = val.map(|v| v.to_string()),
        "split-debuginfo" => cg.split_debuginfo = val.map(|v| v.to_string()),
        "dwarf-version" => cg.dwarf_version = val.and_then(|v| v.parse::<u8>().ok()),
        "lto" => cg.lto = val.map(|v| v.to_string()),
        "embed-bitcode" => {
            cg.embed_bitcode = Some(!matches!(val, Some("no") | Some("false")));
        }
        _ => {}
    }
}

impl RustcInvocation {
    /// Parses full `rustc`-compatible flags (expanding `@rsp` files automatically).
    pub fn parse(raw_args: &[String]) -> Result<Self, String> {
        let args = expand_response_files(raw_args)?;
        let mut inv = Self::default();
        let mut i = 1usize;
        while i < args.len() {
            let a = args[i].as_str();
            if let Some(rest) = a.strip_prefix("--crate-name=").or_else(|| (a == "--crate-name").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--crate-name")?;
                inv.crate_name = Some(v);
            } else if let Some(rest) = a.strip_prefix("--crate-type=").or_else(|| (a == "--crate-type").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--crate-type")?;
                for part in v.split(',') {
                    let ct = CrateType::parse(part.trim())
                        .ok_or_else(|| format!("Unknown `--crate-type` `{}`", part.trim()))?;
                    if !inv.crate_types.contains(&ct) {
                        inv.crate_types.push(ct);
                    }
                }
            } else if let Some(rest) = a.strip_prefix("--edition=").or_else(|| (a == "--edition").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--edition")?;
                inv.edition = Edition::parse(&v)?;
            } else if let Some(rest) = a.strip_prefix("--emit=").or_else(|| (a == "--emit").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--emit")?;
                for part in v.split(',') {
                    let ek = EmitKind::parse(part)?;
                    let out_path = part.split_once('=').map(|(_, p)| PathBuf::from(p));
                    inv.emits.push((ek, out_path));
                }
            } else if let Some(rest) = a.strip_prefix("--print=").or_else(|| (a == "--print").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--print")?;
                inv.prints.push(PrintKind::parse(&v));
            } else if let Some(rest) = a.strip_prefix("--out-dir=").or_else(|| (a == "--out-dir").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--out-dir")?;
                inv.out_dir = Some(PathBuf::from(v));
            } else if a == "-o" {
                let v = take_val(&args, &mut i, None, "-o")?;
                inv.out_file = Some(PathBuf::from(v));
            } else if let Some(rest) = a.strip_prefix("--target=").or_else(|| (a == "--target").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--target")?;
                inv.target = Some(TargetTriple::from_rustc_triple(&v)?);
                inv.target_raw = Some(v);
            } else if let Some(rest) = a.strip_prefix("--extern=").or_else(|| (a == "--extern").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--extern")?;
                if let Some((raw_name, path)) = v.split_once('=') {
                    let name = raw_name
                        .strip_prefix("priv:")
                        .or_else(|| raw_name.strip_prefix("noprelude:"))
                        .unwrap_or(raw_name)
                        .to_string();
                    inv.externs.push(ExternSpec {
                        name,
                        path: Some(PathBuf::from(path)),
                    });
                } else {
                    let name = v
                        .strip_prefix("priv:")
                        .or_else(|| v.strip_prefix("noprelude:"))
                        .unwrap_or(&v)
                        .to_string();
                    inv.externs.push(ExternSpec { name, path: None });
                }
            } else if let Some(rest) = a.strip_prefix("--cfg=").or_else(|| (a == "--cfg").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--cfg")?;
                inv.cfgs.push(parse_cfg_atom(&v));
            } else if let Some(rest) = a.strip_prefix("--check-cfg=").or_else(|| (a == "--check-cfg").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--check-cfg")?;
                inv.check_cfgs.push(v);
            } else if let Some(rest) = a.strip_prefix("--error-format=").or_else(|| (a == "--error-format").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--error-format")?;
                inv.error_format = match v.as_str() {
                    "json" => ErrorFormat::Json,
                    "short" => ErrorFormat::Short,
                    _ => ErrorFormat::Human,
                };
            } else if let Some(rest) = a.strip_prefix("--json=").or_else(|| (a == "--json").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--json")?;
                inv.json_options.push(v);
            } else if let Some(rest) = a.strip_prefix("--cap-lints=").or_else(|| (a == "--cap-lints").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--cap-lints")?;
                inv.cap_lints = Some(v);
            } else if let Some(rest) = a.strip_prefix("--sysroot=").or_else(|| (a == "--sysroot").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--sysroot")?;
                inv.sysroot = Some(PathBuf::from(v));
            } else if let Some(rest) = a.strip_prefix("--codegen=").or_else(|| (a == "--codegen").then_some("")) {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "--codegen")?;
                apply_codegen_flag(&mut inv.codegen, &v);
            } else if let Some(rest) = a.strip_prefix("-C") {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "-C")?;
                apply_codegen_flag(&mut inv.codegen, &v);
            } else if let Some(rest) = a.strip_prefix("-L") {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "-L")?;
                inv.lib_dirs.push(parse_lib_search(&v));
            } else if let Some(rest) = a.strip_prefix("-l") {
                let v = take_val(&args, &mut i, (!rest.is_empty()).then_some(rest), "-l")?;
                inv.link_libs.push(parse_link_lib(&v));
            } else if let Some((level, inline, flag)) = parse_lint_flag_prefix(a) {
                let v = take_val(&args, &mut i, inline, flag)?;
                inv.lint_flags.push(LintFlag { level, lint: v });
            } else if matches!(
                a,
                "-Z"
                    | "--color"
                    | "--diagnostic-width"
                    | "--remap-path-prefix"
                    | "--env-set"
                    | "--extern-location"
                    | "--explain"
            ) {
                let _ = take_val(&args, &mut i, None, a)?;
            } else if a == "-vV" {
                inv.version_only = true;
                inv.verbose = true;
            } else if a == "-V" || a == "--version" {
                inv.version_only = true;
            } else if a == "--verbose" || a == "-v" {
                inv.verbose = true;
            } else if a == "--test" {
                inv.test_mode = true;
            } else if a == "-O" {
                inv.codegen.opt_level = "2".to_string();
            } else if a == "-g" {
                inv.codegen.debuginfo = Some("2".to_string());
            } else if !a.starts_with('-') && inv.input_file.is_none() {
                inv.input_file = Some(PathBuf::from(a));
            }
            i += 1;
        }
        inv.debuginfo = Self::resolve_debug_info_level(&inv.codegen);
        Ok(inv)
    }

    /// Builds a resolved [`LintConfig`] from parsed `-A`/`-W`/`-D`/`-F` flags and `--cap-lints`.
    pub fn build_lint_config(
        lint_flags: &[LintFlag],
        cap_lints: Option<&str>,
    ) -> LintConfig {
        let mut cfg = LintConfig::default();
        for flag in lint_flags {
            cfg.apply_cli_flag(flag.level, &flag.lint);
        }
        if let Some(cap) = cap_lints {
            let _ = cfg.set_cap_lints_str(cap);
        }
        cfg
    }

    /// Resolves the normalized `DebugInfoLevel` from `-g` and `-C debuginfo=...`.
    pub fn resolve_debug_info_level(
        cg: &CodegenOptions,
    ) -> rux::core::debug_info::DebugInfoLevel {
        match cg.debuginfo.as_deref() {
            Some(raw) => rux::core::debug_info::DebugInfoLevel::from_rustc_arg(raw)
                .unwrap_or(rux::core::debug_info::DebugInfoLevel::None),
            None => rux::core::debug_info::DebugInfoLevel::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cargo_probe_and_full_build_flags() {
        let args = vec![
            "rux".to_string(),
            "--crate-name".to_string(),
            "demo_app".to_string(),
            "--edition=2021".to_string(),
            "src/lib.rs".to_string(),
            "--crate-type".to_string(),
            "rlib,cdylib".to_string(),
            "--emit=dep-info,metadata,link".to_string(),
            "-C".to_string(),
            "opt-level=2".to_string(),
            "-Cmetadata=abc123".to_string(),
            "-C".to_string(),
            "extra-filename=-abc123".to_string(),
            "-C".to_string(),
            "panic=abort".to_string(),
            "-L".to_string(),
            "dependency=target/release/deps".to_string(),
            "-lstatic=foo".to_string(),
            "--cfg".to_string(),
            "feature=\"fast\"".to_string(),
            "--extern".to_string(),
            "dep_a=target/release/deps/libdep_a.rlib".to_string(),
            "--error-format=json".to_string(),
            "--target".to_string(),
            "x86_64-pc-windows-msvc".to_string(),
            "--out-dir".to_string(),
            "target/release/deps".to_string(),
        ];
        assert!(should_dispatch_rustc(&args));
        let parsed = RustcInvocation::parse(&args).expect("parse flags");
        assert_eq!(parsed.crate_name.as_deref(), Some("demo_app"));
        assert_eq!(parsed.crate_types, vec![CrateType::Rlib, CrateType::Cdylib]);
        assert_eq!(parsed.emits.len(), 3);
        assert_eq!(parsed.codegen.opt_level, "2");
        assert_eq!(parsed.codegen.metadata.as_deref(), Some("abc123"));
        assert_eq!(parsed.codegen.extra_filename.as_deref(), Some("-abc123"));
        assert_eq!(parsed.codegen.panic, PanicStrategy::Abort);
        assert_eq!(parsed.target, Some(TargetTriple::X86_64Windows));
        assert_eq!(parsed.cfgs, vec![("feature".into(), Some("fast".into()))]);
        assert_eq!(parsed.externs[0].name, "dep_a");
        assert_eq!(parsed.error_format, ErrorFormat::Json);
    }

    #[test]
    fn expands_utf8_bom_quoted_response_file_and_detects_probe() {
        let dir = std::env::temp_dir().join("rux_rsp_t0_test");
        let _ = fs::create_dir_all(&dir);
        let rsp = dir.join("args.rsp");
        fs::write(&rsp, "\u{feff}\"--crate-name\"\r\nfoo\r\n--print\ncfg\n").expect("write rsp");
        let args = vec!["rux".to_string(), format!("@{}", rsp.display())];
        assert!(should_dispatch_rustc(&args));
        let inv = RustcInvocation::parse(&args).expect("parse @rsp");
        assert_eq!(inv.crate_name.as_deref(), Some("foo"));
        assert_eq!(inv.prints, vec![PrintKind::Cfg]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_debug_info_level_from_g_and_c_debuginfo_flags() {
        use rux::core::debug_info::DebugInfoLevel;

        let default_inv = RustcInvocation::parse(&["rux".into(), "main.rs".into()]).unwrap();
        assert_eq!(default_inv.debuginfo, DebugInfoLevel::None);

        let g_inv = RustcInvocation::parse(&["rux".into(), "-g".into(), "main.rs".into()]).unwrap();
        assert_eq!(g_inv.debuginfo, DebugInfoLevel::Full);

        for (flag, expected) in [
            ("debuginfo=0", DebugInfoLevel::None),
            ("debuginfo=line-tables-only", DebugInfoLevel::LineTablesOnly),
            ("debuginfo=1", DebugInfoLevel::Limited),
            ("debuginfo=limited", DebugInfoLevel::Limited),
            ("debuginfo=2", DebugInfoLevel::Full),
            ("debuginfo=full", DebugInfoLevel::Full),
        ] {
            let inv = RustcInvocation::parse(&[
                "rux".into(),
                "-C".into(),
                flag.into(),
                "main.rs".into(),
            ])
            .unwrap();
            assert_eq!(inv.debuginfo, expected, "failed for {}", flag);
        }
    }

    #[test]
    fn parses_lint_flags_and_builds_lint_config() {
        use rux::sema::diag::DiagSeverity;

        let args = vec![
            "rux".into(),
            "-D".into(),
            "warnings".into(),
            "-Aunused-variables".into(),
            "--warn=dead_code".into(),
            "-F".into(),
            "unsafe_code".into(),
            "main.rs".into(),
        ];
        let inv = RustcInvocation::parse(&args).expect("parse lint flags");
        assert_eq!(inv.lint_flags.len(), 4);
        let cfg = RustcInvocation::build_lint_config(&inv.lint_flags, inv.cap_lints.as_deref());
        assert_eq!(cfg.effective_severity("unused_variables"), None);
        assert_eq!(cfg.effective_severity("dead_code"), Some(DiagSeverity::Error));
        assert_eq!(cfg.effective_severity("unsafe_code"), Some(DiagSeverity::Error));

        let capped = RustcInvocation::parse(&[
            "rux".into(),
            "-Dwarnings".into(),
            "--cap-lints=allow".into(),
            "main.rs".into(),
        ])
        .unwrap();
        assert_eq!(
            RustcInvocation::build_lint_config(&capped.lint_flags, capped.cap_lints.as_deref())
                .effective_severity("unused_mut"),
            None
        );
    }
}
