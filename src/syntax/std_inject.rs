//! Lazy reachable `std` shard scanner and demand-driven injector for `rux::syntax`.
//!
//! Guarantees zero bloat on `#![no_std]` crates (`StdTierMode::NoStd`, `StdModuleMask::NONE`,
//! zero injected items) while transitively resolving `StdModuleMask` dependencies and
//! parsing only the required `assets/rux_std/*.rs` shards on `StdTiered` crates.

use crate::core::ext_meta::{ExtConfigOp, StdModuleMask, StdTierMode};
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use crate::syntax::state::PodParser;

pub(in crate::syntax) const SHARD_CORE_ALLOC: &str =
    include_str!("../../assets/rux_std/core_alloc.rs");
pub(in crate::syntax) const SHARD_PANIC_TLS: &str =
    include_str!("../../assets/rux_std/panic_tls.rs");
pub(in crate::syntax) const SHARD_IO_FS: &str = include_str!("../../assets/rux_std/io_fs.rs");
pub(in crate::syntax) const SHARD_ENV_PROC: &str =
    include_str!("../../assets/rux_std/env_proc.rs");
pub(in crate::syntax) const SHARD_SYNC_THREAD: &str =
    include_str!("../../assets/rux_std/sync_thread.rs");
pub(in crate::syntax) const SHARD_NET_TIME: &str =
    include_str!("../../assets/rux_std/net_time.rs");
pub(in crate::syntax) const SHARD_PROC_MACRO: &str =
    include_str!("../../assets/rux_std/proc_macro.rs");
pub(in crate::syntax) const SHARD_COLLECTIONS_EXT: &str =
    include_str!("../../assets/rux_std/collections_ext.rs");
pub(in crate::syntax) const SHARD_OS_EXT: &str =
    include_str!("../../assets/rux_std/os_ext.rs");
pub(in crate::syntax) const SHARD_SLICE_ITER_EXT: &str =
    include_str!("../../assets/rux_std/slice_iter_ext.rs");

/// Result of scanning crate tokens for `#![no_std]` and reachable `std` module requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::syntax) struct StdScanResult {
    pub has_no_std: bool,
    pub has_proc_macro: bool,
    pub has_os_ext: bool,
    pub has_slice_iter_ext: bool,
    pub mask: StdModuleMask,
    pub inject_mask: StdModuleMask,
}

/// Resolves transitive dependencies across `StdModuleMask` bits.
///
/// Dependency DAG:
/// - `PANIC_TLS` -> `CORE_ALLOC`
/// - `IO_FS` -> `CORE_ALLOC`
/// - `ENV_PROC` -> `IO_FS` -> `CORE_ALLOC`
/// - `SYNC_THREAD` -> `PANIC_TLS` -> `CORE_ALLOC`
/// - `NET_TIME` -> `IO_FS` -> `CORE_ALLOC`
pub(in crate::syntax) const fn resolve_transitive_std_mask(mut mask: StdModuleMask) -> StdModuleMask {
    if mask.contains(StdModuleMask::ENV_PROC) || mask.contains(StdModuleMask::NET_TIME) {
        mask = mask.union(StdModuleMask::IO_FS);
    }
    if mask.contains(StdModuleMask::SYNC_THREAD) {
        mask = mask.union(StdModuleMask::PANIC_TLS);
    }
    if mask.contains(StdModuleMask::PANIC_TLS)
        || mask.contains(StdModuleMask::IO_FS)
        || mask.contains(StdModuleMask::COLLECTIONS_EXT)
    {
        mask = mask.union(StdModuleMask::CORE_ALLOC);
    }
    mask
}

/// Scans `tokens` (ignoring comments/string literals) to detect `#![no_std]` and compute
/// both the logical `StdModuleMask` and the demand-driven shard `inject_mask`.
pub(in crate::syntax) fn scan_std_requirements(
    source: &str,
    tokens: &[Token],
    token_lexemes: Option<&[String]>,
) -> StdScanResult {
    let lex_at = |idx: usize| -> &str {
        if let Some(lexs) = token_lexemes {
            if let Some(s) = lexs.get(idx) {
                return s.as_str();
            }
        }
        tokens.get(idx).map(|t| t.lexeme(source)).unwrap_or("")
    };

    if has_no_std_crate_attr(tokens, &lex_at) {
        return StdScanResult {
            has_no_std: true,
            has_proc_macro: false,
            has_os_ext: false,
            has_slice_iter_ext: false,
            mask: StdModuleMask::NONE,
            inject_mask: StdModuleMask::NONE,
        };
    }

    let local_types = collect_local_type_decls(tokens, &lex_at);
    let mut has_proc_macro = false;
    let mut has_os_ext = false;
    let mut has_slice_iter_ext = false;
    let mut mask = StdModuleMask::NONE;
    let mut inject_mask = StdModuleMask::NONE;
    let mut imported_fs = false;
    let mut imported_env = false;
    let mut imported_proc = false;
    let mut imported_path = false;
    let len = tokens.len();
    let mut i = 0usize;

    while i < len {
        let tok = tokens[i];
        match tok.kind {
            TokenKind::KwPrint | TokenKind::KwPrintln => {
                if tokens.get(i + 1).is_some_and(|t| t.kind == TokenKind::Bang) {
                    mask.insert(StdModuleMask::CORE_ALLOC);
                }
            }
            TokenKind::Ident => {
                let lx = lex_at(i);
                let prev_is_dot = i > 0 && tokens[i - 1].kind == TokenKind::Dot;
                let next_is_call_or_turbo = tokens
                    .get(i + 1)
                    .is_some_and(|t| matches!(t.kind, TokenKind::LParen | TokenKind::ColonColon));
                if prev_is_dot && next_is_call_or_turbo && is_slice_str_iter_ext_method(lx) {
                    has_slice_iter_ext = true;
                    mask.insert(StdModuleMask::CORE_ALLOC);
                }
                if lx == "proc_macro"
                    && (tokens.get(i + 1).is_some_and(|t| t.kind == TokenKind::ColonColon)
                        || (i > 0 && lex_at(i - 1) == "crate"))
                {
                    has_proc_macro = true;
                    mask.insert(StdModuleMask::CORE_ALLOC);
                }
                if tokens.get(i + 1).is_some_and(|t| t.kind == TokenKind::Bang) {
                    classify_macro_std_deps(lx, &mut mask, &mut inject_mask);
                } else if lx == "std"
                    && tokens
                        .get(i + 1)
                        .is_some_and(|t| t.kind == TokenKind::ColonColon)
                {
                    let sub1 = tokens.get(i + 2).map(|_| lex_at(i + 2)).unwrap_or("");
                    let sub2 = if tokens
                        .get(i + 3)
                        .is_some_and(|t| t.kind == TokenKind::ColonColon)
                    {
                        tokens.get(i + 4).map(|_| lex_at(i + 4)).unwrap_or("")
                    } else {
                        ""
                    };
                    if sub1 == "fs" && sub2.is_empty() {
                        imported_fs = true;
                    } else if sub1 == "env" && sub2.is_empty() {
                        imported_env = true;
                    } else if sub1 == "process" && sub2.is_empty() {
                        imported_proc = true;
                    } else if sub1 == "path" {
                        imported_path = true;
                        has_os_ext = true;
                    }
                    if matches!(sub1, "slice" | "iter")
                        || (sub1 == "str" && is_slice_str_iter_ext_method(sub2))
                    {
                        has_slice_iter_ext = true;
                    }
                    if sub1 == "fs" && matches!(sub2, "read_dir" | "DirEntry" | "ReadDir") {
                        has_os_ext = true;
                    }
                    if sub1 == "fs" && sub2 == "write" && !is_literal_fs_write_call(tokens, i + 4) {
                        inject_mask.insert(StdModuleMask::IO_FS);
                    }
                    classify_std_path_deps(sub1, sub2, &mut mask, &mut inject_mask);
                    // Handle grouped imports such as `use std::fs::{File, OpenOptions};`
                    if tokens.get(i + 3).is_some_and(|t| t.kind == TokenKind::ColonColon)
                        && tokens.get(i + 4).is_some_and(|t| t.kind == TokenKind::LBrace)
                    {
                        scan_grouped_use_items(
                            tokens,
                            i + 5,
                            &lex_at,
                            sub1,
                            &mut mask,
                            &mut inject_mask,
                            &mut has_os_ext,
                            &mut has_slice_iter_ext,
                        );
                    }
                } else if tokens
                    .get(i + 1)
                    .is_some_and(|t| t.kind == TokenKind::ColonColon)
                {
                    let sub = tokens.get(i + 2).map(|_| lex_at(i + 2)).unwrap_or("");
                    let is_rt_fs_write = sub == "write" && !is_literal_fs_write_call(tokens, i + 2);
                    if lx == "fs" && imported_fs && !sub.is_empty() && (!is_legacy_builtin_fs_item(sub) || is_rt_fs_write) {
                        inject_mask.insert(StdModuleMask::IO_FS);
                        if matches!(sub, "read_dir" | "DirEntry" | "ReadDir") {
                            has_os_ext = true;
                        }
                    } else if lx == "path" && imported_path && !sub.is_empty() {
                        has_os_ext = true;
                        mask.insert(StdModuleMask::IO_FS);
                        inject_mask.insert(StdModuleMask::IO_FS);
                    } else if lx == "env" && imported_env && !sub.is_empty() && sub != "args" {
                        inject_mask.insert(StdModuleMask::ENV_PROC);
                    } else if lx == "process" && imported_proc && !sub.is_empty() && sub != "exit" {
                        if sub == "abort" {
                            mask.insert(StdModuleMask::PANIC_TLS);
                            inject_mask.insert(StdModuleMask::PANIC_TLS);
                        } else {
                            inject_mask.insert(StdModuleMask::ENV_PROC);
                        }
                    } else if matches!(lx, "str" | "String" | "slice" | "iter")
                        && is_slice_str_iter_ext_method(sub)
                    {
                        has_slice_iter_ext = true;
                        mask.insert(StdModuleMask::CORE_ALLOC);
                    } else if i > 0
                    && tokens[i - 1].kind == TokenKind::Dot
                    && (is_slice_str_iter_ext_method(lx)
                        || matches!(lx, "trim" | "starts_with" | "ends_with"))
                {
                    has_slice_iter_ext = true;
                    mask.insert(StdModuleMask::CORE_ALLOC);
                } else if !local_types.iter().any(|n| n == lx) {
                        let next_kind = tokens.get(i + 1).map(|t| t.kind);
                        classify_unqualified_std_ident(
                            lx,
                            next_kind,
                            &mut mask,
                            &mut inject_mask,
                            &mut has_os_ext,
                            &mut has_slice_iter_ext,
                        );
                    }
                } else if i > 0
                    && tokens[i - 1].kind == TokenKind::Dot
                    && (is_slice_str_iter_ext_method(lx)
                        || matches!(lx, "trim" | "starts_with" | "ends_with"))
                {
                    has_slice_iter_ext = true;
                    mask.insert(StdModuleMask::CORE_ALLOC);
                } else if !local_types.iter().any(|n| n == lx) {
                    let next_kind = tokens.get(i + 1).map(|t| t.kind);
                    classify_unqualified_std_ident(
                        lx,
                        next_kind,
                        &mut mask,
                        &mut inject_mask,
                        &mut has_os_ext,
                        &mut has_slice_iter_ext,
                    );
                }
            }
            _ => {}
        }
        i += 1;
    }

    let mask = resolve_transitive_std_mask(mask);
    let inject_mask = resolve_transitive_std_mask(inject_mask);
    if inject_mask.contains(StdModuleMask::IO_FS) {
        has_os_ext = true;
    }

    StdScanResult {
        has_no_std: false,
        has_proc_macro,
        has_os_ext,
        has_slice_iter_ext,
        mask,
        inject_mask,
    }
}

fn collect_local_type_decls<'a>(
    tokens: &[Token],
    lex_at: &impl Fn(usize) -> &'a str,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        if matches!(
            tokens[i].kind,
            TokenKind::KwStruct | TokenKind::KwEnum | TokenKind::KwTrait | TokenKind::KwUnion
        ) && tokens[i + 1].kind == TokenKind::Ident
        {
            out.push(lex_at(i + 1).to_string());
        }
        i += 1;
    }
    out
}

fn has_no_std_crate_attr<'a>(tokens: &[Token], lex_at: &impl Fn(usize) -> &'a str) -> bool {
    let mut i = 0usize;
    while i + 4 < tokens.len() {
        if tokens[i].kind == TokenKind::Hash
            && tokens[i + 1].kind == TokenKind::Bang
            && tokens[i + 2].kind == TokenKind::LBracket
            && tokens[i + 3].kind == TokenKind::Ident
            && lex_at(i + 3) == "no_std"
            && tokens[i + 4].kind == TokenKind::RBracket
        {
            return true;
        }
        i += 1;
    }
    false
}

fn classify_macro_std_deps(
    macro_name: &str,
    mask: &mut StdModuleMask,
    inject_mask: &mut StdModuleMask,
) {
    match macro_name {
        "print" | "println" | "format" | "vec" | "format_args" => {
            mask.insert(StdModuleMask::CORE_ALLOC);
        }
        "eprint" | "eprintln" | "write" | "writeln" => {
            mask.insert(StdModuleMask::IO_FS);
            inject_mask.insert(StdModuleMask::IO_FS);
        }
        "panic" | "thread_local" => {
            mask.insert(StdModuleMask::PANIC_TLS);
            inject_mask.insert(StdModuleMask::PANIC_TLS);
        }
        _ => {}
    }
}

fn is_literal_fs_write_call(tokens: &[Token], ident_idx: usize) -> bool {
    tokens.get(ident_idx + 1).is_some_and(|t| t.kind == TokenKind::LParen)
        && tokens.get(ident_idx + 2).is_some_and(|t| t.kind == TokenKind::StrLit)
        && tokens.get(ident_idx + 3).is_some_and(|t| t.kind == TokenKind::Comma)
        && tokens.get(ident_idx + 4).is_some_and(|t| t.kind == TokenKind::StrLit)
        && tokens.get(ident_idx + 5).is_some_and(|t| t.kind == TokenKind::RParen)
}

fn is_legacy_builtin_fs_item(sub2: &str) -> bool {
    matches!(sub2, "read" | "write" | "read_to_string" | "metadata_len")
}

fn is_slice_str_iter_ext_method(name: &str) -> bool {
    matches!(
        name,
        "lines"
            | "split"
            | "strip_prefix"
            | "strip_suffix"
            | "contains"
            | "replace"
            | "chars"
            | "sort"
            | "sort_by_key"
            | "windows"
            | "chunks"
            | "binary_search"
            | "zip"
            | "any"
            | "all"
            | "filter_map"
            | "collect_result"
            | "from_utf8_lossy"
    )
}

fn classify_std_path_deps(
    sub1: &str,
    sub2: &str,
    mask: &mut StdModuleMask,
    inject_mask: &mut StdModuleMask,
) {
    match sub1 {
        "boxed" | "rc" | "fmt" | "slice" | "alloc" | "iter" => {
            mask.insert(StdModuleMask::CORE_ALLOC);
            inject_mask.insert(StdModuleMask::CORE_ALLOC);
        }
        "str" => {
            mask.insert(StdModuleMask::CORE_ALLOC);
            if sub2 == "from_utf8" || is_slice_str_iter_ext_method(sub2) {
                inject_mask.insert(StdModuleMask::CORE_ALLOC);
            }
        }
        "path" => {
            mask.insert(StdModuleMask::IO_FS);
            inject_mask.insert(StdModuleMask::IO_FS);
        }
        "collections" => {
            mask.insert(StdModuleMask::CORE_ALLOC);
            if matches!(sub2, "BTreeMap" | "BTreeSet" | "VecDeque" | "HashSet") {
                mask.insert(StdModuleMask::COLLECTIONS_EXT);
                inject_mask.insert(StdModuleMask::COLLECTIONS_EXT);
            }
        }
        "option" | "result" | "vec" | "string" | "ops" | "cmp" | "mem" | "ptr" | "hint"
        | "future" | "pin" | "task" | "arch" | "intrinsics" => {
            mask.insert(StdModuleMask::CORE_ALLOC);
        }
        "panic" => {
            mask.insert(StdModuleMask::PANIC_TLS);
            inject_mask.insert(StdModuleMask::PANIC_TLS);
        }
        "io" => {
            mask.insert(StdModuleMask::IO_FS);
            inject_mask.insert(StdModuleMask::IO_FS);
        }
        "fs" => {
            mask.insert(StdModuleMask::IO_FS);
            if !sub2.is_empty() && !is_legacy_builtin_fs_item(sub2) {
                inject_mask.insert(StdModuleMask::IO_FS);
            }
        }
        "env" => {
            mask.insert(StdModuleMask::ENV_PROC);
            if !sub2.is_empty() && sub2 != "args" {
                inject_mask.insert(StdModuleMask::ENV_PROC);
            }
        }
        "process" => {
            if sub2 == "abort" {
                mask.insert(StdModuleMask::PANIC_TLS);
                inject_mask.insert(StdModuleMask::PANIC_TLS);
            } else {
                mask.insert(StdModuleMask::ENV_PROC);
                if !sub2.is_empty() && sub2 != "exit" {
                    inject_mask.insert(StdModuleMask::ENV_PROC);
                }
            }
        }
        "thread" => {
            mask.insert(StdModuleMask::SYNC_THREAD);
            inject_mask.insert(StdModuleMask::SYNC_THREAD);
        }
        "sync" => {
            if sub2 == "atomic" {
                mask.insert(StdModuleMask::CORE_ALLOC);
            } else {
                mask.insert(StdModuleMask::SYNC_THREAD);
                inject_mask.insert(StdModuleMask::SYNC_THREAD);
            }
        }
        "net" | "time" => {
            mask.insert(StdModuleMask::NET_TIME);
            inject_mask.insert(StdModuleMask::NET_TIME);
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_grouped_use_items<'a>(
    tokens: &[Token],
    start: usize,
    lex_at: &impl Fn(usize) -> &'a str,
    sub1: &str,
    mask: &mut StdModuleMask,
    inject_mask: &mut StdModuleMask,
    has_os_ext: &mut bool,
    has_slice_iter_ext: &mut bool,
) {
    let mut k = start;
    while k < tokens.len() && tokens[k].kind != TokenKind::RBrace {
        if tokens[k].kind == TokenKind::Ident {
            let item = lex_at(k);
            if sub1 == "fs" && matches!(item, "read_dir" | "DirEntry" | "ReadDir") {
                *has_os_ext = true;
            }
            if sub1 == "str" && is_slice_str_iter_ext_method(item) {
                *has_slice_iter_ext = true;
            }
            if matches!(sub1, "slice" | "iter") {
                *has_slice_iter_ext = true;
            }
            classify_std_path_deps(sub1, item, mask, inject_mask);
        }
        k += 1;
    }
}

fn classify_unqualified_std_ident(
    ident: &str,
    next_kind: Option<TokenKind>,
    mask: &mut StdModuleMask,
    inject_mask: &mut StdModuleMask,
    has_os_ext: &mut bool,
    has_slice_iter_ext: &mut bool,
) {
    let is_path_or_generic = matches!(next_kind, Some(TokenKind::ColonColon | TokenKind::Lt));
    match ident {
        "Box" | "Rc" if is_path_or_generic => {
            mask.insert(StdModuleMask::CORE_ALLOC);
            inject_mask.insert(StdModuleMask::CORE_ALLOC);
        }
        "BTreeMap" | "BTreeSet" | "VecDeque" | "HashSet" if is_path_or_generic => {
            mask.insert(StdModuleMask::COLLECTIONS_EXT);
            inject_mask.insert(StdModuleMask::COLLECTIONS_EXT);
        }
        "Path" | "PathBuf" if is_path_or_generic => {
            *has_os_ext = true;
            mask.insert(StdModuleMask::IO_FS);
            inject_mask.insert(StdModuleMask::IO_FS);
        }
        "DirEntry" | "ReadDir" | "read_dir" => {
            *has_os_ext = true;
            mask.insert(StdModuleMask::IO_FS);
            inject_mask.insert(StdModuleMask::IO_FS);
        }
        "collect_result" => {
            *has_slice_iter_ext = true;
            mask.insert(StdModuleMask::CORE_ALLOC);
        }
        "Formatter" => {
            mask.insert(StdModuleMask::CORE_ALLOC);
            inject_mask.insert(StdModuleMask::CORE_ALLOC);
        }
        "PanicInfo" | "catch_unwind" => {
            mask.insert(StdModuleMask::PANIC_TLS);
            inject_mask.insert(StdModuleMask::PANIC_TLS);
        }
        "BufReader" | "BufWriter" | "OpenOptions" | "ErrorKind" => {
            mask.insert(StdModuleMask::IO_FS);
            inject_mask.insert(StdModuleMask::IO_FS);
        }
        "Command" | "ExitStatus" | "Stdio" if is_path_or_generic => {
            mask.insert(StdModuleMask::ENV_PROC);
            inject_mask.insert(StdModuleMask::ENV_PROC);
        }
        "Arc" | "Mutex" | "RwLock" | "JoinHandle" if is_path_or_generic => {
            mask.insert(StdModuleMask::SYNC_THREAD);
            inject_mask.insert(StdModuleMask::SYNC_THREAD);
        }
        "Condvar" | "OnceLock" | "Barrier" => {
            mask.insert(StdModuleMask::SYNC_THREAD);
            inject_mask.insert(StdModuleMask::SYNC_THREAD);
        }
        "TcpListener" | "TcpStream" | "UdpSocket" | "SocketAddr" | "Ipv4Addr" | "ToSocketAddrs"
        | "Duration" | "Instant" | "SystemTime" | "UNIX_EPOCH" => {
            mask.insert(StdModuleMask::NET_TIME);
            inject_mask.insert(StdModuleMask::NET_TIME);
        }
        _ => {}
    }
}

/// Resolves a `std::...` or `core::...` `use` path into alias mappings and glob exports.
pub(in crate::syntax) fn register_std_use_aliases(
    joined: &str,
    alias: Option<&str>,
    is_glob: bool,
    std_fn_aliases: &mut std::collections::HashMap<String, &'static str>,
    use_aliases: &mut std::collections::HashMap<String, String>,
) {
    let joined = joined.strip_suffix("::self").unwrap_or(joined);
    if is_glob {
        for item in glob_items_for_std_module(joined) {
            let full = format!("{}::{}", joined, item);
            register_single_std_alias(&full, None, std_fn_aliases, use_aliases);
        }
        return;
    }
    register_single_std_alias(joined, alias, std_fn_aliases, use_aliases);
}

fn register_single_std_alias(
    joined: &str,
    alias: Option<&str>,
    std_fn_aliases: &mut std::collections::HashMap<String, &'static str>,
    use_aliases: &mut std::collections::HashMap<String, String>,
) {
    let mapped: Option<&'static str> = match joined {
        "std::fs::write" => Some("fs_write"),
        "std::process::exit" => Some("process_exit"),
        "std::fs::read_to_string" => Some("__rux_fs_read_to_string"),
        "std::fs::read" => Some("__rux_fs_read"),
        "std::env::args" => Some("__rux_env_args"),
        _ => None,
    };
    if let Some(target) = mapped {
        let key = alias
            .map(|a| a.to_string())
            .unwrap_or_else(|| joined.rsplit("::").next().unwrap_or(joined).to_string());
        std_fn_aliases.insert(key, target);
        return;
    }
    if let Some(al) = alias {
        use_aliases.insert(al.to_string(), joined.to_string());
        return;
    }
    // Preserve built-in prelude types (`Vec`, `String`, `HashMap`, `Option`, `Result`)
    // directly so `parse_type.rs` fast paths remain intact.
    if matches!(
        joined,
        "std::vec::Vec"
            | "std::string::String"
            | "std::collections::HashMap"
            | "std::option::Option"
            | "std::result::Result"
    ) {
        return;
    }
    if let Some(short) = joined.rsplit("::").next() {
        let canon = if let Some(rest) = joined.strip_prefix("core::") {
            if is_wave_c2_std_module_or_item(joined) {
                format!("std::{}", rest)
            } else {
                joined.to_string()
            }
        } else {
            joined.to_string()
        };
        use_aliases.insert(short.to_string(), canon);
    }
}

fn is_wave_c2_std_module_or_item(path: &str) -> bool {
    path.starts_with("std::")
        || path.starts_with("core::fmt")
        || path.starts_with("core::slice")
        || path.starts_with("core::str")
        || path.starts_with("core::panic")
}

fn glob_items_for_std_module(module_path: &str) -> &'static [&'static str] {
    match module_path {
        "std::io" => &[
            "Read", "Write", "BufRead", "Seek", "BufReader", "BufWriter", "Error", "ErrorKind",
            "SeekFrom", "Stdin", "Stdout", "Stderr", "stdin", "stdout", "stderr",
        ],
        "std::fs" => &[
            "File",
            "OpenOptions",
            "Metadata",
            "DirEntry",
            "ReadDir",
            "read",
            "write",
            "read_to_string",
            "read_dir",
            "metadata",
            "create_dir_all",
            "remove_file",
            "remove_dir_all",
        ],
        "std::env" => &[
            "Args",
            "Vars",
            "VarError",
            "args",
            "vars",
            "var",
            "set_var",
            "remove_var",
            "current_dir",
            "temp_dir",
            "current_exe",
        ],
        "std::path" => &["Path", "PathBuf"],
        "std::slice" => &[
            "SliceParts",
            "from_raw_parts",
            "sort",
            "sort_by_key",
            "split",
            "windows",
            "chunks",
            "binary_search",
        ],
        "std::str" => &[
            "from_utf8",
            "is_ascii_byte",
            "lines",
            "split",
            "strip_prefix",
            "contains",
            "replace",
            "chars",
        ],
        "std::iter" => &["Iter", "Enumerate", "Zip", "collect_result"],
        "std::process" => &["Command", "Child", "Output", "ExitStatus", "Stdio", "exit"],
        "std::thread" => &["Thread", "JoinHandle", "spawn", "sleep", "yield_now", "current"],
        "std::sync" => &[
            "Arc",
            "Weak",
            "Mutex",
            "MutexGuard",
            "RwLock",
            "RwLockReadGuard",
            "RwLockWriteGuard",
            "Condvar",
            "OnceLock",
            "Barrier",
            "mpsc",
        ],
        "std::boxed" => &["Box"],
        "std::rc" => &["Rc", "RcBox"],
        "std::alloc" => &["alloc", "alloc_zeroed", "realloc", "dealloc"],
        "std::collections" => &["HashMap", "HashSet", "BTreeMap", "BTreeSet", "VecDeque"],
        "std::sync::mpsc" => &["Sender", "Receiver", "ChannelState", "ChannelPair", "channel"],
        "std::net" => &[
            "TcpListener",
            "TcpStream",
            "UdpSocket",
            "SocketAddr",
            "Ipv4Addr",
            "ToSocketAddrs",
            "Incoming",
        ],
        "std::time" => &["Duration", "Instant", "SystemTime", "UNIX_EPOCH"],
        "std::fmt" => &["Display", "Debug", "Formatter", "LowerHex", "UpperHex", "Error"],
        "std::panic" => &["PanicInfo", "Location", "catch_unwind", "resume_unwind"],
        "proc_macro" => &["TokenStream"],
        _ => &[],
    }
}

/// Resolves the leading segment of a multi-segment path through `use` aliases and
/// module-local/imported struct, enum, or union declarations.
impl<'a> PodParser<'a> {
    pub(in crate::syntax) fn expand_path_prefix_for_call(&self, segs: &[String]) -> String {
        let joined_raw = segs.join("::");
        if segs.len() < 2 {
            return self.resolve_reexport_path(&joined_raw);
        }
        let tail = segs[1..].join("::");
        if let Some(prefix_alias) = self.use_aliases.get(&segs[0]) {
            let expanded = format!("{}::{}", prefix_alias, tail);
            return self.resolve_reexport_path(&expanded);
        }
        let resolved_head = self
            .lookup_struct_by_name(&segs[0])
            .map(|(_, sdef)| self.table.symbols.resolve(sdef.name))
            .or_else(|| {
                self.lookup_enum_by_name(&segs[0])
                    .map(|(_, edef)| self.table.symbols.resolve(edef.name))
            })
            .or_else(|| {
                self.lookup_union_by_name(&segs[0])
                    .map(|(_, udef)| self.table.symbols.resolve(udef.name))
            });
        if let Some(head) = resolved_head {
            let expanded = format!("{}::{}", head, tail);
            self.resolve_reexport_path(&expanded)
        } else if !self.mod_stack.is_empty() {
            let sub_mod = self.qualify_in_mod(&segs[0]);
            if self.inline_mods.contains(&sub_mod) || self.pub_reexports.contains_key(&sub_mod) {
                let expanded = format!("{}::{}", sub_mod, tail);
                return self.resolve_reexport_path(&expanded);
            }
            self.resolve_reexport_path(&joined_raw)
        } else {
            self.resolve_reexport_path(&joined_raw)
        }
    }

    /// Lazily detects `#![no_std]` or reachable `std` modules, updates `AstExtMeta`
    /// (`SetStdMode` + `SetStdMask`), and injects ONLY the needed `assets/rux_std/*.rs` shards.
    pub(in crate::syntax) fn apply_lazy_std_injection(
        &mut self,
        parse_items: fn(&mut PodParser<'_>),
    ) {
        let scan = scan_std_requirements(
            self.source,
            &self.tokens,
            self.token_lexemes.as_deref(),
        );
        if scan.has_no_std {
            let ext = &mut self.table.cold.pools_mut().ext;
            ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::NoStd)));
            ext.apply_config(ExtConfigOp::SetStdMask(StdModuleMask::NONE));
            return;
        }
        if !scan.mask.is_empty() {
            let ext = &mut self.table.cold.pools_mut().ext;
            ext.apply_config(ExtConfigOp::SetStdMode(Some(StdTierMode::StdTiered)));
            ext.apply_config(ExtConfigOp::SetStdMask(scan.mask));
        }
        if scan.inject_mask.is_empty()
            && !scan.has_proc_macro
            && !scan.has_os_ext
            && !scan.has_slice_iter_ext
        {
            return;
        }

        let need_core = scan.inject_mask.contains(StdModuleMask::CORE_ALLOC)
            || scan.has_slice_iter_ext
            || scan.has_os_ext;
        if need_core {
            self.parse_embedded_std_shard(SHARD_CORE_ALLOC, parse_items);
        }
        if scan.inject_mask.contains(StdModuleMask::COLLECTIONS_EXT) {
            self.parse_embedded_std_shard(SHARD_COLLECTIONS_EXT, parse_items);
        }
        if scan.inject_mask.contains(StdModuleMask::PANIC_TLS) {
            self.parse_embedded_std_shard(SHARD_PANIC_TLS, parse_items);
        }
        if scan.has_os_ext {
            self.parse_embedded_std_shard(SHARD_OS_EXT, parse_items);
        }
        if scan.inject_mask.contains(StdModuleMask::IO_FS) {
            self.parse_embedded_std_shard(SHARD_IO_FS, parse_items);
        }
        if scan.inject_mask.contains(StdModuleMask::ENV_PROC) {
            self.parse_embedded_std_shard(SHARD_ENV_PROC, parse_items);
        }
        if scan.inject_mask.contains(StdModuleMask::SYNC_THREAD) {
            self.parse_embedded_std_shard(SHARD_SYNC_THREAD, parse_items);
        }
        if scan.inject_mask.contains(StdModuleMask::NET_TIME) {
            self.parse_embedded_std_shard(SHARD_NET_TIME, parse_items);
        }
        if scan.has_slice_iter_ext {
            self.parse_embedded_std_shard(SHARD_SLICE_ITER_EXT, parse_items);
        }
        if scan.has_proc_macro {
            self.parse_embedded_std_shard(SHARD_PROC_MACRO, parse_items);
        }
    }

    fn parse_embedded_std_shard(
        &mut self,
        shard_src: &'static str,
        parse_items: fn(&mut PodParser<'_>),
    ) {
        let shard_tokens = SwarLexer::tokenize(shard_src);
        let saved_source = self.source;
        let saved_tokens = std::mem::replace(&mut self.tokens, shard_tokens);
        let saved_lexemes = self.token_lexemes.take();
        let saved_cursor = std::mem::replace(&mut self.cursor, 0);

        // Temporarily extend lifetime of static shard text into `PodParser<'a>` cursor.
        self.source = shard_src;
        parse_items(self);

        self.source = saved_source;
        self.tokens = saved_tokens;
        self.token_lexemes = saved_lexemes;
        self.cursor = saved_cursor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_d4_demand_driven_triggers_and_zero_bloat() {
        let bare_src = "fn main() -> i32 { 42 }";
        let bare_toks = SwarLexer::tokenize(bare_src);
        let bare = scan_std_requirements(bare_src, &bare_toks, None);
        assert!(!bare.has_os_ext && !bare.has_slice_iter_ext);
        assert_eq!(bare.inject_mask, StdModuleMask::NONE);

        let path_src = "use std::path::PathBuf;\nfn main() {}";
        let path_toks = SwarLexer::tokenize(path_src);
        let path_res = scan_std_requirements(path_src, &path_toks, None);
        assert!(path_res.has_os_ext);
        assert!(!path_res.has_slice_iter_ext);
        assert!(path_res.inject_mask.contains(StdModuleMask::IO_FS));

        let str_src = "fn f(s: &str) -> bool { s.contains(\"ok\") }";
        let str_toks = SwarLexer::tokenize(str_src);
        let str_res = scan_std_requirements(str_src, &str_toks, None);
        assert!(str_res.has_slice_iter_ext);
        assert!(!str_res.has_os_ext);
    }
}
