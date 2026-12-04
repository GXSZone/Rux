//! Native `libtest` harness synthesis for `rustc --test` and upgraded `rux test` runner.

use super::proc_macro_support::extract_exported_macro_rules;
use super::project::{die, resolve_project_root};
use rux::core::cold_meta::CrateAttrOp;
use rux::core::ext_meta::{CfgEnv, CrateType};
use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::emit_binary;
use rux::link::ext::{ExtInput, ExtLinkOptions};
use rux::link::{emit_relocatable_object_with_externs, StaticLinker};
use rux::mir::{prepare_extern_mono_ast, ExternCrateRegistry, MirLowerer, MirModule};
use rux::sema::{populate_ast_view_masks, DiagnosticRenderer, SemaAnalyzer};
use rux::service::{
    collect_exported_fn_symbols, compute_input_svh, default_rlib_object_name,
    encode_rmeta_artifact, pack_rlib_archive, RmetaBuildInput, EDITION_2021,
};
use rux::syntax::extern_crate::{
    expand_source_with_externs_in_dir, inject_extern_crate_items, render_extern_type_predecls,
    ExternCrateTable,
};
use rux::syntax::PodParser;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Parsed test metadata extracted from `AstTable` and `AstColdMeta::fn_test_attr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CollectedTestMeta {
    pub name: String,
    pub symbol_name: String,
    pub is_ignore: bool,
    pub ignore_reason: String,
    pub should_panic: bool,
    pub expected_panic: String,
}

/// Parsed `rux test` CLI invocation options and forwarded `libtest` arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCliOptions {
    pub path: String,
    pub opt: OptLevel,
    pub no_cache: bool,
    pub libtest_args: Vec<String>,
}

/// Collects concrete `#[test]` entries across `AstTable` units, reading `TestAttrMeta`
/// from `AstColdMeta::fn_test_attr` when present.
pub fn collect_tests_from_ast_tables(
    tables: &[(Option<&str>, &AstTable)],
) -> Vec<CollectedTestMeta> {
    MirLowerer::collect_test_metadata(tables)
        .into_iter()
        .map(
            |(name, symbol_name, is_ignore, ignore_reason, should_panic, expected_panic)| {
                CollectedTestMeta {
                    name,
                    symbol_name,
                    is_ignore,
                    ignore_reason,
                    should_panic,
                    expected_panic,
                }
            },
        )
        .collect()
}

fn escape_rux_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 4);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

const HARNESS_PRELUDE_SRC: &str = r#"
use std::env;
use std::process::{Command, Stdio};
use std::time::Instant;

fn __rux_test_dispatch(idx: i32) -> i32 { idx }

fn __rt_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes(); let bb = b.as_bytes();
    if ab.len() != bb.len() { return false; }
    let mut i: usize = 0usize;
    while i < ab.len() { if ab[i] != bb[i] { return false; } i += 1usize; }
    true
}
fn __rt_starts_with(s: &str, pfx: &str) -> bool {
    let sb = s.as_bytes(); let pb = pfx.as_bytes();
    if sb.len() < pb.len() { return false; }
    let mut i: usize = 0usize;
    while i < pb.len() { if sb[i] != pb[i] { return false; } i += 1usize; }
    true
}
fn __rt_contains_bytes(hb: &[u8], nb: &[u8]) -> bool {
    if nb.len() == 0usize { return true; }
    if hb.len() < nb.len() { return false; }
    let limit: usize = hb.len() - nb.len() + 1usize;
    let mut i: usize = 0usize;
    while i < limit {
        let mut j: usize = 0usize; let mut ok: bool = true;
        while j < nb.len() { if hb[i + j] != nb[j] { ok = false; break; } j += 1usize; }
        if ok { return true; }
        i += 1usize;
    }
    false
}
fn __rt_contains(hay: &str, needle: &str) -> bool { __rt_contains_bytes(hay.as_bytes(), needle.as_bytes()) }
fn __rt_bytes_contains(hb: &Vec<u8>, needle: &str) -> bool {
    let nb = needle.as_bytes();
    if nb.len() == 0usize { return true; }
    if hb.len() < nb.len() { return false; }
    let limit: usize = hb.len() - nb.len() + 1usize;
    let mut i: usize = 0usize;
    while i < limit {
        let mut j: usize = 0usize; let mut ok: bool = true;
        while j < nb.len() { if hb[i + j] != nb[j] { ok = false; break; } j += 1usize; }
        if ok { return true; }
        i += 1usize;
    }
    false
}
fn __rt_parse_nonneg_i32(s: &str) -> i32 {
    let b = s.as_bytes();
    if b.len() == 0usize { return -1; }
    let mut acc: i32 = 0; let mut i: usize = 0usize;
    while i < b.len() {
        let c: u8 = b[i];
        if c < 48u8 || c > 57u8 { return -1; }
        acc = acc * 10 + ((c - 48u8) as i32);
        i += 1usize;
    }
    acc
}
fn __rt_strip_prefix_str(s: &str, pfx_len: usize) -> String {
    let b = s.as_bytes(); let mut out = String::new(); let mut i: usize = pfx_len;
    while i < b.len() { out.push_byte(b[i]); i += 1usize; }
    out
}
fn __rt_push_json_escaped_bytes(out: &mut String, b: &[u8]) {
    let mut i: usize = 0usize;
    while i < b.len() {
        let ch: u8 = b[i];
        if ch == 34u8 { out.push_str("\\\""); }
        else if ch == 92u8 { out.push_str("\\\\"); }
        else if ch == 10u8 { out.push_str("\\n"); }
        else if ch == 13u8 { out.push_str("\\r"); }
        else if ch == 9u8 { out.push_str("\\t"); }
        else if ch >= 32u8 { out.push_byte(ch); }
        i += 1usize;
    }
}
fn __rt_push_json_escaped_vec(out: &mut String, b: &Vec<u8>) {
    let mut i: usize = 0usize;
    while i < b.len() {
        let ch: u8 = b[i];
        if ch == 34u8 { out.push_str("\\\""); }
        else if ch == 92u8 { out.push_str("\\\\"); }
        else if ch == 10u8 { out.push_str("\\n"); }
        else if ch == 13u8 { out.push_str("\\r"); }
        else if ch == 9u8 { out.push_str("\\t"); }
        else if ch >= 32u8 { out.push_byte(ch); }
        i += 1usize;
    }
}
fn __rt_bytes_to_string(b: &Vec<u8>) -> String {
    let mut out = String::new(); let mut i: usize = 0usize;
    while i < b.len() { out.push_byte(b[i]); i += 1usize; }
    out
}
fn __rt_append_bytes(dst: &mut Vec<u8>, src: &Vec<u8>) {
    let mut i: usize = 0usize;
    while i < src.len() { dst.push(src[i]); i += 1usize; }
}
fn __rt_append_str_bytes(dst: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes(); let mut i: usize = 0usize;
    while i < b.len() { dst.push(b[i]); i += 1usize; }
}
fn __rt_matches_any(name: &str, filters: &Vec<String>, exact: bool) -> bool {
    let mut i: usize = 0usize;
    while i < filters.len() {
        let f: &str = filters[i].as_str();
        if exact { if __rt_eq(name, f) { return true; } }
        else if __rt_contains(name, f) { return true; }
        i += 1usize;
    }
    false
}
fn __rt_format_elapsed_centi(ms: u64) -> String {
    let secs: u64 = ms / 1000u64; let rem: u64 = (ms % 1000u64) / 10u64;
    if rem < 10u64 { format!("{}.0{}", secs, rem) } else { format!("{}.{}", secs, rem) }
}
fn __rt_format_elapsed_millis(ms: u64) -> String {
    let secs: u64 = ms / 1000u64; let rem: u64 = ms % 1000u64;
    if rem < 10u64 { format!("{}.00{}", secs, rem) }
    else if rem < 100u64 { format!("{}.0{}", secs, rem) }
    else { format!("{}.{}", secs, rem) }
}
"#;

const HARNESS_MAIN_TAIL_SRC: &str = r#"
    match env::var("__RUX_TEST_CHILD_IDX") {
        Result::Ok(idx_str) => {
            let child_idx: i32 = __rt_parse_nonneg_i32(idx_str.as_str());
            if child_idx >= 0 { return __rux_test_dispatch(child_idx); }
        }
        Result::Err(_) => {}
    }

    let args: Vec<String> = std::env::args().collect();
    let mut list_only: bool = false;
    let mut fmt_mode: i32 = 0; // 0=pretty, 1=terse, 2=json
    let mut nocapture: bool = false;
    let mut show_output: bool = false;
    let mut exact: bool = false;
    let mut ignored_mode: i32 = 0; // 0=normal, 1=only ignored, 2=include ignored
    let mut filters: Vec<String> = Vec::new();
    let mut skip_filters: Vec<String> = Vec::new();
    let mut after_dashdash: bool = false;

    let mut ai: usize = 1usize;
    while ai < args.len() {
        let a: &str = args[ai].as_str();
        if after_dashdash { filters.push(String::from(a)); ai += 1usize; continue; }
        if __rt_eq(a, "--") { after_dashdash = true; }
        else if __rt_eq(a, "--list") { list_only = true; }
        else if __rt_eq(a, "--nocapture") { nocapture = true; }
        else if __rt_eq(a, "--show-output") { show_output = true; }
        else if __rt_eq(a, "--exact") { exact = true; }
        else if __rt_eq(a, "--ignored") { ignored_mode = 1; }
        else if __rt_eq(a, "--include-ignored") { ignored_mode = 2; }
        else if __rt_eq(a, "-q") || __rt_eq(a, "--quiet") { fmt_mode = 1; }
        else if __rt_eq(a, "--format=pretty") { fmt_mode = 0; }
        else if __rt_eq(a, "--format=terse") { fmt_mode = 1; }
        else if __rt_eq(a, "--format=json") { fmt_mode = 2; }
        else if __rt_eq(a, "--format") && ai + 1usize < args.len() {
            ai += 1usize;
            let fv: &str = args[ai].as_str();
            if __rt_eq(fv, "json") { fmt_mode = 2; }
            else if __rt_eq(fv, "terse") { fmt_mode = 1; }
            else { fmt_mode = 0; }
        } else if __rt_eq(a, "--skip") && ai + 1usize < args.len() {
            ai += 1usize; skip_filters.push(String::from(args[ai].as_str()));
        } else if __rt_starts_with(a, "--skip=") {
            skip_filters.push(__rt_strip_prefix_str(a, 7usize));
        } else if __rt_eq(a, "-Z") || __rt_eq(a, "--color") || __rt_eq(a, "--test-threads") {
            if ai + 1usize < args.len() { ai += 1usize; }
        } else if !__rt_starts_with(a, "-") {
            filters.push(String::from(a));
        }
        ai += 1usize;
    }

    let mut active_indices: Vec<usize> = Vec::new();
    let mut filtered_out: usize = 0usize;
    let mut ti: usize = 0usize;
    while ti < names.len() {
        let tname: &str = names[ti].as_str();
        let mut keep: bool = true;
        if filters.len() > 0usize && !__rt_matches_any(tname, &filters, exact) { keep = false; }
        if keep && skip_filters.len() > 0usize && __rt_matches_any(tname, &skip_filters, exact) { keep = false; }
        if keep && ignored_mode == 1 && is_ignored[ti] == 0 { keep = false; }
        if keep { active_indices.push(ti); } else { filtered_out += 1usize; }
        ti += 1usize;
    }

    if list_only {
        let mut li: usize = 0usize;
        while li < active_indices.len() {
            println!("{}: test", names[active_indices[li]].as_str());
            li += 1usize;
        }
        println!("");
        println!("{} tests, 0 benchmarks", active_indices.len());
        return 0;
    }

    let t_suite = Instant::now();
    let total_active: usize = active_indices.len();
    if fmt_mode == 2 {
        println!("{{\"type\":\"suite\",\"event\":\"started\",\"test_count\":{}}}", total_active);
    } else if total_active == 1usize {
        println!(""); println!("running 1 test");
    } else {
        println!(""); println!("running {} tests", total_active);
    }

    let exe_path: String = match env::current_exe() {
        Result::Ok(p) => p,
        Result::Err(_) => if args.len() > 0usize { String::from(args[0].as_str()) } else { String::new() },
    };

    let mut passed: usize = 0usize;
    let mut failed: usize = 0usize;
    let mut ignored_cnt: usize = 0usize;
    let mut fail_names: Vec<String> = Vec::new();
    let mut fail_outputs: Vec<String> = Vec::new();

    let mut ri: usize = 0usize;
    while ri < active_indices.len() {
        let idx: usize = active_indices[ri];
        let tname: &str = names[idx].as_str();
        if fmt_mode == 2 {
            let mut s_line = String::from("{\"type\":\"test\",\"event\":\"started\",\"name\":\"");
            __rt_push_json_escaped_bytes(&mut s_line, tname.as_bytes());
            s_line.push_str("\"}");
            println!("{}", s_line.as_str());
        }
        if is_ignored[idx] != 0 && ignored_mode == 0 {
            ignored_cnt += 1usize;
            if fmt_mode == 2 {
                let mut ig_line = String::from("{\"type\":\"test\",\"name\":\"");
                __rt_push_json_escaped_bytes(&mut ig_line, tname.as_bytes());
                ig_line.push_str("\",\"event\":\"ignored\"}");
                println!("{}", ig_line.as_str());
            } else if fmt_mode == 1 { print!("i"); }
            else { println!("test {} ... ignored", tname); }
            ri += 1usize; continue;
        }

        let idx_str = format!("{}", idx);
        env::set_var("__RUX_TEST_CHILD_IDX", idx_str.as_str());
        let mut exit_code: i32 = -1;
        let mut cap_stdout: Vec<u8> = Vec::new();
        let mut cap_stderr: Vec<u8> = Vec::new();
        let need_pipe_err: bool = !nocapture || (should_panic[idx] != 0 && !expected_panics[idx].is_empty());
        if !exe_path.is_empty() {
            let mut cmd = Command::new(exe_path.as_str());
            if !nocapture { cmd.stdout(Stdio::piped()); }
            if need_pipe_err { cmd.stderr(Stdio::piped()); }
            if !nocapture || need_pipe_err {
                match cmd.output() {
                    Result::Ok(out) => { exit_code = out.status.code(); cap_stdout = out.stdout; cap_stderr = out.stderr; }
                    Result::Err(_) => { exit_code = -1; }
                }
            } else {
                match cmd.status() {
                    Result::Ok(st) => { exit_code = st.code(); }
                    Result::Err(_) => { exit_code = -1; }
                }
            }
        }
        env::set_var("__RUX_TEST_CHILD_IDX", "");
        if nocapture && cap_stderr.len() > 0usize {
            let err_s = __rt_bytes_to_string(&cap_stderr);
            print!("{}", err_s.as_str());
        }

        let mut test_ok: bool = false;
        let mut note_str = String::new();
        if should_panic[idx] != 0 {
            if exit_code == 0 {
                note_str = String::from("note: test did not panic as expected\n");
            } else {
                let exp: &str = expected_panics[idx].as_str();
                if exp.is_empty() || __rt_bytes_contains(&cap_stderr, exp) || __rt_bytes_contains(&cap_stdout, exp) {
                    test_ok = true;
                } else {
                    note_str = format!("note: panic did not contain expected string `{}`\n", exp);
                }
            }
        } else if exit_code == 0 {
            test_ok = true;
        }

        let mut combined: Vec<u8> = Vec::new();
        __rt_append_bytes(&mut combined, &cap_stdout);
        __rt_append_bytes(&mut combined, &cap_stderr);
        if !note_str.is_empty() { __rt_append_str_bytes(&mut combined, note_str.as_str()); }

        if test_ok {
            passed += 1usize;
            if fmt_mode == 2 {
                let mut ok_line = String::from("{\"type\":\"test\",\"name\":\"");
                __rt_push_json_escaped_bytes(&mut ok_line, tname.as_bytes());
                ok_line.push_str("\",\"event\":\"ok\"}");
                println!("{}", ok_line.as_str());
            } else if fmt_mode == 1 { print!("."); }
            else {
                println!("test {} ... ok", tname);
                if show_output && combined.len() > 0usize { print!("{}", __rt_bytes_to_string(&combined).as_str()); }
            }
        } else {
            failed += 1usize;
            let captured_text = __rt_bytes_to_string(&combined);
            if fmt_mode == 2 {
                let mut f_line = String::from("{\"type\":\"test\",\"name\":\"");
                __rt_push_json_escaped_bytes(&mut f_line, tname.as_bytes());
                f_line.push_str("\",\"event\":\"failed\",\"stdout\":\"");
                __rt_push_json_escaped_vec(&mut f_line, &combined);
                f_line.push_str("\"}");
                println!("{}", f_line.as_str());
            } else if fmt_mode == 1 { print!("F"); }
            else { println!("test {} ... FAILED", tname); }
            fail_names.push(String::from(tname));
            fail_outputs.push(captured_text);
        }
        ri += 1usize;
    }

    if fmt_mode == 1 { println!(""); }
    if fmt_mode != 2 && fail_names.len() > 0usize {
        println!(""); println!("failures:");
        let mut fi: usize = 0usize;
        while fi < fail_names.len() {
            let f_out: &str = fail_outputs[fi].as_str();
            if !f_out.is_empty() { println!(""); println!("---- {} stdout ----", fail_names[fi].as_str()); print!("{}", f_out); }
            fi += 1usize;
        }
        println!(""); println!("failures:");
        let mut fni: usize = 0usize;
        while fni < fail_names.len() { println!("    {}", fail_names[fni].as_str()); fni += 1usize; }
    }

    let elapsed_ms: u64 = t_suite.elapsed().as_millis();
    if fmt_mode == 2 {
        let ev: &str = if failed == 0usize { "ok" } else { "failed" };
        let et = __rt_format_elapsed_millis(elapsed_ms);
        println!("{{\"type\":\"suite\",\"event\":\"{}\",\"passed\":{},\"failed\":{},\"ignored\":{},\"measured\":0,\"filtered_out\":{},\"exec_time\":{}}}", ev, passed, failed, ignored_cnt, filtered_out, et.as_str());
    } else {
        let st_str: &str = if failed == 0usize { "ok" } else { "FAILED" };
        let ft = __rt_format_elapsed_centi(elapsed_ms);
        println!("");
        println!("test result: {}. {} passed; {} failed; {} ignored; 0 measured; {} filtered out; finished in {}s", st_str, passed, failed, ignored_cnt, filtered_out, ft.as_str());
    }
    if failed == 0usize { 0 } else { 101 }
}
"#;

/// Renders self-contained Rux harness source defining `__rux_test_main() -> i32`.
pub fn render_rux_test_harness_source(tests: &[CollectedTestMeta]) -> String {
    let mut src = String::with_capacity(
        HARNESS_PRELUDE_SRC.len() + HARNESS_MAIN_TAIL_SRC.len() + tests.len() * 128 + 256,
    );
    src.push_str(HARNESS_PRELUDE_SRC);
    src.push_str("\nfn __rux_test_main() -> i32 {\n");
    src.push_str("    let mut names: Vec<String> = Vec::new();\n");
    src.push_str("    let mut is_ignored: Vec<i32> = Vec::new();\n");
    src.push_str("    let mut should_panic: Vec<i32> = Vec::new();\n");
    src.push_str("    let mut expected_panics: Vec<String> = Vec::new();\n");
    for t in tests {
        src.push_str(&format!(
            "    names.push(String::from(\"{}\"));\n    is_ignored.push({});\n    should_panic.push({});\n    expected_panics.push(String::from(\"{}\"));\n",
            escape_rux_str(&t.name),
            i32::from(t.is_ignore),
            i32::from(t.should_panic),
            escape_rux_str(&t.expected_panic),
        ));
    }
    src.push_str(HARNESS_MAIN_TAIL_SRC);
    src
}

/// Compiles the native `libtest` runner into MIR and merges it into `user_mir`.
pub fn attach_native_test_harness(
    user_mir: &mut MirModule,
    tables: &[(Option<&str>, &AstTable)],
    opt: OptLevel,
    target: TargetTriple,
) -> Result<(), String> {
    let tests = collect_tests_from_ast_tables(tables);
    let harness_src = render_rux_test_harness_source(&tests);
    let cfg_env = CfgEnv::new(target);
    let mut harness_table = PodParser::parse_module_with_cfg(&harness_src, &cfg_env)
        .map_err(|errs| format!("Internal test harness parse error: {:?}", errs))?;
    populate_ast_view_masks(&mut harness_table);
    let sema_report = SemaAnalyzer::analyze(&harness_table);
    if !sema_report.is_ok() {
        let rendered: Vec<String> = sema_report
            .diagnostics
            .iter()
            .map(|d| DiagnosticRenderer::render_sema("<test_harness>", &harness_src, d))
            .collect();
        return Err(format!("Internal test harness sema error:\n{}", rendered.join("\n")));
    }
    let harness_mir = MirLowerer::lower_module_for_target(&harness_table, opt, target);
    let test_symbols: Vec<String> = tests.into_iter().map(|t| t.symbol_name).collect();
    MirLowerer::synthesize_test_harness(user_mir, harness_mir, &test_symbols)
}

/// Parses `rux test [path] [--opt] [--no-cache] [-- <libtest_args>]` CLI arguments.
pub fn parse_rux_test_args(args: &[String]) -> TestCliOptions {
    let mut path: Option<String> = None;
    let mut opt = OptLevel::O0;
    let mut no_cache = false;
    let mut libtest_args = Vec::new();
    let mut after_sep = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if after_sep {
            libtest_args.push(args[i].clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_sep = true;
            i += 1;
            continue;
        }
        if matches!(a, "--opt" | "--release" | "-O2") {
            opt = OptLevel::O2;
            i += 1;
            continue;
        }
        if a == "--no-cache" {
            no_cache = true;
            i += 1;
            continue;
        }
        if matches!(
            a,
            "--list" | "--nocapture" | "--exact" | "--ignored" | "--include-ignored"
                | "--show-output" | "-q" | "--quiet"
        ) || a.starts_with("--format=")
            || a.starts_with("--skip=")
            || a.starts_with("--test-threads=")
            || a.starts_with("--color=")
        {
            libtest_args.push(args[i].clone());
            i += 1;
            continue;
        }
        if matches!(a, "--format" | "--skip" | "--test-threads" | "--color" | "-Z") {
            libtest_args.push(args[i].clone());
            if let Some(next) = args.get(i + 1) {
                libtest_args.push(next.clone());
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if !a.starts_with('-') && path.is_none() {
            let candidate = Path::new(a);
            if candidate.exists() || a.ends_with(".rs") || a.contains('/') || a.contains('\\') {
                path = Some(args[i].clone());
            } else {
                libtest_args.push(args[i].clone());
            }
            i += 1;
            continue;
        }
        libtest_args.push(args[i].clone());
        i += 1;
    }

    TestCliOptions {
        path: path.unwrap_or_else(|| ".".to_string()),
        opt,
        no_cache,
        libtest_args,
    }
}

fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        children.sort();
        for p in children {
            if p.is_dir() {
                collect_rs_files_recursive(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }
}

/// Discovers crate inline targets and recursive `tests/**/*.rs` files under `raw_path`.
pub fn discover_test_targets(raw_path: &str) -> Result<(PathBuf, Option<PathBuf>, Vec<PathBuf>), String> {
    let p = Path::new(raw_path);
    let root = resolve_project_root(raw_path);
    if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("rs") {
        return Ok((root, None, vec![p.to_path_buf()]));
    }
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    let src_dir = root.join("src");
    let lib_rs = src_dir.join("lib.rs");
    let lib_opt = lib_rs.is_file().then(|| lib_rs.clone());
    for candidate in [src_dir.join("main.rs"), lib_rs, root.join("main.rs")] {
        if candidate.is_file() && seen.insert(candidate.clone()) {
            files.push(candidate);
        }
    }
    for extra_dir in [src_dir.join("bin"), root.join("tests")] {
        if extra_dir.is_dir() {
            let mut found = Vec::new();
            collect_rs_files_recursive(&extra_dir, &mut found);
            for f in found {
                if seen.insert(f.clone()) {
                    files.push(f);
                }
            }
        }
    }
    if files.is_empty() {
        return Err(format!("No `.rs` source or test files found under `{}`", raw_path));
    }
    Ok((root, lib_opt, files))
}

fn read_package_name(project_root: &Path) -> Option<String> {
    let toml = fs::read_to_string(project_root.join("Cargo.toml")).ok()?;
    let mut in_pkg = false;
    for line in toml.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_pkg = t == "[package]";
            continue;
        }
        if in_pkg {
            if let Some(val) = t.strip_prefix("name").and_then(|r| r.trim_start().strip_prefix('=')) {
                let name = val.trim().trim_matches('"').trim_matches('\'');
                if !name.is_empty() {
                    return Some(name.replace('-', "_"));
                }
            }
        }
    }
    None
}

fn resolve_submodule_path(base_dir: &Path, entry_stem: Option<&str>, mod_name: &str) -> Option<PathBuf> {
    let direct = base_dir.join(format!("{mod_name}.rs"));
    if direct.is_file() {
        return Some(direct);
    }
    let nested = base_dir.join(mod_name).join("mod.rs");
    if nested.is_file() {
        return Some(nested);
    }
    entry_stem
        .filter(|s| !matches!(*s, "main" | "lib" | "mod"))
        .map(|s| base_dir.join(s).join(format!("{mod_name}.rs")))
        .filter(|p| p.is_file())
}

fn parse_and_sema_unit(
    path: &Path,
    cfg_env: &CfgEnv,
    externs: &ExternCrateTable,
    is_rlib: bool,
) -> Result<(String, AstTable), String> {
    let disp = path.display().to_string();
    let raw_src = fs::read_to_string(path).map_err(|e| format!("Read `{}`: {}", disp, e))?;
    let base_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let parse_src = if externs.is_empty() {
        raw_src.clone()
    } else {
        let expanded = expand_source_with_externs_in_dir(&raw_src, externs, base_dir)
            .map_err(|e| DiagnosticRenderer::render_syntax(&disp, &raw_src, e.message(), e.span()))?;
        let pre = render_extern_type_predecls(externs);
        if pre.is_empty() { expanded } else { format!("{pre}\n{expanded}") }
    };
    let mut table = PodParser::parse_module_with_cfg(&parse_src, cfg_env).map_err(|errs| {
        errs.iter()
            .map(|e| DiagnosticRenderer::render_syntax(&disp, &parse_src, &e.message, e.span))
            .collect::<Vec<_>>()
            .join("")
    })?;
    if !externs.is_empty() {
        let _ = inject_extern_crate_items(externs, &mut table);
    }
    table.cold.apply_crate_attr(CrateAttrOp::RlibCrate(is_rlib));
    populate_ast_view_masks(&mut table);
    let report = if externs.is_empty() {
        SemaAnalyzer::analyze(&table)
    } else {
        SemaAnalyzer::analyze_with_extern_crates(&table, &externs.blobs())
    };
    let mut warnings = Vec::new();
    let mut errors = Vec::new();
    for d in &report.diagnostics {
        let rendered = DiagnosticRenderer::render_sema(&disp, &parse_src, d);
        if d.severity.is_error() {
            errors.push(rendered);
        } else {
            warnings.push(rendered);
        }
    }
    for w in &warnings {
        eprint!("{}", w);
    }
    if !report.is_ok() {
        return Err(if errors.is_empty() { warnings.join("") } else { errors.join("") });
    }
    Ok((raw_src, table))
}

fn compile_single_test_binary(
    entry_file: &Path,
    opt: OptLevel,
    target: TargetTriple,
    out_exe: &Path,
    extern_rlib: Option<(&str, &Path)>,
) -> Result<(usize, PathBuf), String> {
    let mut externs = ExternCrateTable::new();
    let mut ext_opts = ExtLinkOptions::default();
    if let Some((pkg_name, rlib_path)) = extern_rlib {
        externs.insert_from_path(pkg_name, rlib_path)?;
        ext_opts.inputs.push(ExtInput::FilePath(rlib_path.to_path_buf()));
    }

    let mut cfg_env = CfgEnv::new(target);
    cfg_env.test_mode = true;
    let (_, entry_table) = parse_and_sema_unit(entry_file, &cfg_env, &externs, false)?;

    let base_dir = entry_file.parent().unwrap_or_else(|| Path::new("."));
    let entry_stem = entry_file.file_stem().and_then(|s| s.to_str());
    let mut visited = HashSet::new();
    if let Some(stem) = entry_stem {
        visited.insert(stem.to_string());
    }
    let mut queue: Vec<String> = entry_table
        .imports
        .iter()
        .map(|imp| entry_table.symbols.resolve(imp.module_name).to_string())
        .collect();
    let mut extra_mods: Vec<(String, AstTable)> = Vec::new();
    while let Some(mod_name) = queue.pop() {
        if externs.get(&mod_name).is_some() || !visited.insert(mod_name.clone()) {
            continue;
        }
        if let Some(sub_path) = resolve_submodule_path(base_dir, entry_stem, &mod_name) {
            let (_, sub_table) = parse_and_sema_unit(&sub_path, &cfg_env, &externs, false)?;
            for imp in &sub_table.imports {
                let dep = sub_table.symbols.resolve(imp.module_name).to_string();
                if !visited.contains(&dep) {
                    queue.push(dep);
                }
            }
            extra_mods.push((mod_name, sub_table));
        }
    }

    let mut all_mods = Vec::with_capacity(1 + extra_mods.len());
    let entry_for_mir = if externs.is_empty() {
        entry_table.clone()
    } else {
        let reg = ExternCrateRegistry::from_blobs(&externs.blobs())?;
        prepare_extern_mono_ast(&entry_table, &reg, &[])
    };
    all_mods.push(("__entry__".to_string(), entry_for_mir));
    all_mods.extend(extra_mods);

    let mut table_refs: Vec<(Option<&str>, &AstTable)> = Vec::with_capacity(all_mods.len());
    for (idx, (mname, tbl)) in all_mods.iter().enumerate() {
        table_refs.push((if idx == 0 { None } else { Some(mname.as_str()) }, tbl));
    }
    let test_count = collect_tests_from_ast_tables(&table_refs).len();

    let mut mir_mod = if all_mods.len() == 1 {
        MirLowerer::lower_module_for_target(&all_mods[0].1, OptLevel::O0, target)
    } else {
        MirLowerer::lower_program_for_target("__entry__", &all_mods, OptLevel::O0, target)
    };
    attach_native_test_harness(&mut mir_mod, &table_refs, OptLevel::O0, target)?;

    let img = StaticLinker::link_standalone_with_ext(&mir_mod, target, opt, &ext_opts)?;
    let bin = emit_binary(&img, 0, 0)?;
    if let Some(parent) = out_exe.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create `{}`: {}", parent.display(), e))?;
    }
    fs::write(out_exe, &bin.bytes)
        .map_err(|e| format!("Failed to write test binary `{}`: {}", out_exe.display(), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(out_exe) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(out_exe, perms);
        }
    }
    Ok((test_count, out_exe.to_path_buf()))
}

fn compile_optional_lib_rlib(
    lib_rs: &Path,
    pkg_name: &str,
    tmp_dir: &Path,
    opt: OptLevel,
) -> Result<PathBuf, String> {
    fs::create_dir_all(tmp_dir)
        .map_err(|e| format!("Failed to create `{}`: {}", tmp_dir.display(), e))?;
    let target = TargetTriple::host();
    let cfg_env = CfgEnv::new(target);
    let (raw_src, table) = parse_and_sema_unit(lib_rs, &cfg_env, &ExternCrateTable::new(), true)?;
    let macro_rules = extract_exported_macro_rules(&raw_src);
    let mir_mod = MirLowerer::lower_module_for_target(&table, opt, target);
    let rmeta_in = RmetaBuildInput {
        ast: &table,
        crate_name: pkg_name,
        target,
        edition: EDITION_2021,
        metadata_flag: None,
        crate_type: CrateType::Rlib,
        deps: &[],
        macro_rules: &macro_rules,
        exported_symbols: &[],
    };
    let svh = compute_input_svh(&rmeta_in);
    let rmeta_bytes = encode_rmeta_artifact(&rmeta_in);
    let objects = StaticLinker::compile_module_objects(&mir_mod, target, opt);
    let pub_syms = collect_exported_fn_symbols(&table, pkg_name, svh);
    let obj_bytes = emit_relocatable_object_with_externs(
        target,
        pkg_name,
        svh,
        &objects,
        &[],
        &pub_syms,
        &mir_mod.extern_imports,
    )?;
    let obj_name = default_rlib_object_name(pkg_name, svh, target);
    let archive = pack_rlib_archive(pkg_name, svh, &rmeta_bytes, &obj_name, &obj_bytes, &[])?;
    let rlib_path = tmp_dir.join(format!("lib{pkg_name}.rlib"));
    fs::write(&rlib_path, &archive)
        .map_err(|e| format!("Failed to write `{}`: {}", rlib_path.display(), e))?;
    Ok(rlib_path)
}

/// Executes `rux test [path] [--opt] [--no-cache] [-- <libtest_args>]` using native `libtest` binaries.
pub fn run_rux_test_cli(opts: &TestCliOptions) {
    let (root, lib_opt, test_files) = discover_test_targets(&opts.path).unwrap_or_else(|e| die(&e));
    let target = TargetTriple::host();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!("rux_test_run_{}_{}", std::process::id(), nanos));
    let _ = opts.no_cache;

    let pkg_name_opt = read_package_name(&root);
    let has_integration_tests = test_files
        .iter()
        .any(|p| p.strip_prefix(&root).is_ok_and(|rel| rel.starts_with("tests")));

    let extern_rlib: Option<(String, PathBuf)> =
        match (lib_opt.as_deref(), pkg_name_opt, has_integration_tests) {
            (Some(lib_path), Some(pkg_name), true) => {
                compile_optional_lib_rlib(lib_path, &pkg_name, &tmp_dir, opts.opt)
                    .ok()
                    .map(|rlib| (pkg_name, rlib))
            }
            _ => None,
        };

    let mut compiled: Vec<(usize, PathBuf)> = Vec::new();
    for (idx, file) in test_files.iter().enumerate() {
        let is_integration = file
            .strip_prefix(&root)
            .is_ok_and(|rel| rel.starts_with("tests"));
        let ext_arg = if is_integration {
            extern_rlib
                .as_ref()
                .map(|(n, p)| (n.as_str(), p.as_path()))
        } else {
            None
        };
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unit");
        let suffix = if cfg!(windows) { ".exe" } else { "" };
        let out_exe = tmp_dir.join(format!("rux_test_{idx}_{stem}{suffix}"));
        let (cnt, bin_path) = compile_single_test_binary(file, opts.opt, target, &out_exe, ext_arg)
            .unwrap_or_else(|e| {
                let _ = fs::remove_dir_all(&tmp_dir);
                die(&e)
            });
        compiled.push((cnt, bin_path));
    }

    let any_nonzero_tests = compiled.iter().any(|(cnt, _)| *cnt > 0);
    let mut final_code = 0i32;
    let mut ran_any = false;

    for (cnt, exe) in compiled {
        if any_nonzero_tests && cnt == 0 {
            continue;
        }
        if !any_nonzero_tests && ran_any {
            continue;
        }
        ran_any = true;
        let status = Command::new(&exe)
            .args(&opts.libtest_args)
            .status()
            .unwrap_or_else(|e| {
                let _ = fs::remove_dir_all(&tmp_dir);
                die(&format!("Failed to execute `{}`: {}", exe.display(), e))
            });
        let code = status.code().unwrap_or(101);
        if code != 0 {
            final_code = code;
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    if final_code != 0 {
        std::process::exit(final_code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TmpGuard(PathBuf);
    impl Drop for TmpGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_tmp(tag: &str) -> TmpGuard {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rux_d3_w2_{}_{}_{}", tag, std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TmpGuard(dir)
    }

    #[test]
    fn parse_rux_test_args_splits_path_flags_and_libtest_args() {
        let raw: Vec<String> = [
            "tests/demo.rs", "--opt", "--no-cache", "--", "--format=json", "--exact", "my_test",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let parsed = parse_rux_test_args(&raw);
        assert_eq!(parsed.path, "tests/demo.rs");
        assert_eq!(parsed.opt, OptLevel::O2);
        assert!(parsed.no_cache);
        assert_eq!(parsed.libtest_args, vec!["--format=json", "--exact", "my_test"]);
    }

    #[test]
    fn discover_test_targets_finds_nested_tests_recursively() {
        let tmp = make_tmp("discover");
        fs::create_dir_all(tmp.0.join("src")).unwrap();
        fs::create_dir_all(tmp.0.join("tests").join("nested")).unwrap();
        fs::write(tmp.0.join("src").join("lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a + b }\n").unwrap();
        fs::write(tmp.0.join("tests").join("top.rs"), "#[test] fn t1() {}\n").unwrap();
        fs::write(tmp.0.join("tests").join("nested").join("deep.rs"), "#[test] fn t2() {}\n").unwrap();

        let (root, lib_opt, files) = discover_test_targets(&tmp.0.display().to_string()).unwrap();
        assert_eq!(root, tmp.0);
        assert!(lib_opt.is_some());
        let rels: Vec<String> = files
            .iter()
            .map(|p| p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"))
            .collect();
        assert!(rels.contains(&"src/lib.rs".to_string()));
        assert!(rels.contains(&"tests/top.rs".to_string()));
        assert!(rels.contains(&"tests/nested/deep.rs".to_string()));
    }

    #[test]
    fn native_test_harness_binary_executes_libtest_protocol_end_to_end() {
        let tmp = make_tmp("e2e_harness");
        let src_path = tmp.0.join("suite.rs");
        let src = r#"
#[cfg(test)]
mod tests {
    #[test]
    fn pass_math() {
        println!("hidden_stdout_marker");
        assert_eq!(2 + 3, 5);
    }
    #[test]
    #[ignore = "slow bench"]
    fn skip_slow() { assert!(false); }
    #[test]
    #[should_panic(expected = "divide by zero")]
    fn panic_expected() { panic!("cannot divide by zero"); }
    #[test]
    #[should_panic(expected = "wrong msg")]
    fn panic_mismatch() { panic!("other error"); }
    #[test]
    fn fail_assert() { assert!(1 == 2); }
}
"#;
        fs::write(&src_path, src).unwrap();
        let out_exe = tmp.0.join(if cfg!(windows) { "suite_test.exe" } else { "suite_test" });
        let (cnt, bin_path) = compile_single_test_binary(
            &src_path,
            OptLevel::O2,
            TargetTriple::host(),
            &out_exe,
            None,
        )
        .expect("compile test harness binary");
        assert_eq!(cnt, 5);

        let list_out = Command::new(&bin_path).arg("--list").output().unwrap();
        assert_eq!(list_out.status.code(), Some(0));
        let list_txt = String::from_utf8_lossy(&list_out.stdout);
        assert!(list_txt.contains("tests::pass_math: test"));
        assert!(list_txt.contains("tests::skip_slow: test"));
        assert!(list_txt.contains("5 tests, 0 benchmarks"), "list:\n{list_txt}");

        let json_out = Command::new(&bin_path).args(["--format=json", "pass_math"]).output().unwrap();
        assert_eq!(json_out.status.code(), Some(0));
        let json_txt = String::from_utf8_lossy(&json_out.stdout);
        assert!(!json_txt.contains("hidden_stdout_marker"), "stdout must be captured");
        assert!(json_txt.contains("\"type\":\"suite\",\"event\":\"started\",\"test_count\":1"), "{json_txt}");
        assert!(json_txt.contains("\"type\":\"test\",\"name\":\"tests::pass_math\",\"event\":\"ok\""), "{json_txt}");
        assert!(json_txt.contains("\"passed\":1,\"failed\":0,\"ignored\":0,\"measured\":0,\"filtered_out\":4"), "{json_txt}");

        let nocap_out = Command::new(&bin_path)
            .args(["--nocapture", "--exact", "tests::pass_math"])
            .output()
            .unwrap();
        assert_eq!(nocap_out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&nocap_out.stdout).contains("hidden_stdout_marker"));

        let terse_out = Command::new(&bin_path)
            .args(["--format=terse", "pass_math"])
            .output()
            .unwrap();
        assert_eq!(terse_out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&terse_out.stdout).contains("running 1 test\n."));

        let exact_out = Command::new(&bin_path).args(["--exact", "tests::panic_expected"]).output().unwrap();
        assert_eq!(exact_out.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&exact_out.stdout).contains("test tests::panic_expected ... ok"));

        let ign_out = Command::new(&bin_path).arg("--ignored").output().unwrap();
        assert_eq!(ign_out.status.code(), Some(101));
        assert!(String::from_utf8_lossy(&ign_out.stdout).contains("test tests::skip_slow ... FAILED"));

        let all_out = Command::new(&bin_path).output().unwrap();
        assert_eq!(all_out.status.code(), Some(101));
        let all_txt = String::from_utf8_lossy(&all_out.stdout);
        assert!(all_txt.contains("test tests::pass_math ... ok"));
        assert!(all_txt.contains("test tests::skip_slow ... ignored"));
        assert!(all_txt.contains("test tests::panic_expected ... ok"));
        assert!(all_txt.contains("test tests::panic_mismatch ... FAILED"));
        assert!(all_txt.contains("test tests::fail_assert ... FAILED"));
        assert!(all_txt.contains("test result: FAILED. 2 passed; 2 failed; 1 ignored; 0 measured; 0 filtered out;"));
    }
}
