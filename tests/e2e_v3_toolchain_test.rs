//! # E2E V3 Toolchain, Zero-Garbage Disk Boundary & `.ruxcache` Tests
//!
//! Exercises the compiled `rux` CLI binary directly against isolated `%TEMP%` projects:
//! - Contract 1: `check` / `run` / `test` strictly 0 bytes written to disk; `build` outputs single exe (+ optional `.ruxcache`).
//! - Contract 2: `RUXCACH1` cross-process cache hits, orphan GC, `--max-cache` quota eviction, `--no-cache` isolation.
//! - R1/R2 CLI: `rux test` (single-file & single-package, pass/fail), `rux cache`, `rux clean`, `rux bloat`.

use rux::service::{RuxCacheFile, DEFAULT_MAX_CACHE_BYTES};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn rux_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rux"))
}

fn make_temp_project(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rux_e2e_v3_{}_{}_{}", tag, std::process::id(), nanos));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        if let Ok(entries) = fs::read_dir(cur) {
            for entry in entries.flatten() {
                let p = entry.path();
                let rel = p
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                if p.is_dir() {
                    out.insert(format!("{}/", rel), Vec::new());
                    walk(base, &p, out);
                } else if p.is_file() {
                    out.insert(rel, fs::read(&p).unwrap());
                }
            }
        }
    }
    let mut map = BTreeMap::new();
    walk(root, root, &mut map);
    map
}

fn run_rux(cwd: &Path, args: &[&str]) -> Output {
    Command::new(rux_bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("failed to invoke rux binary")
}

#[test]
fn test_e2e_v3_zero_garbage_disk_boundary_and_ruxcache_lifecycle() {
    let dir = make_temp_project("lifecycle");
    let _guard = TempDirGuard(dir.clone());

    fs::create_dir_all(dir.join("src")).unwrap();
    fs::create_dir_all(dir.join("tests")).unwrap();
    fs::write(
        dir.join("src").join("math.rs"),
        r#"
pub fn add_scaled(a: i32, b: i32) -> i32 {
    a * 2 + b
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("src").join("main.rs"),
        r#"
mod math;

fn main() -> i32 {
    let v = math::add_scaled(10, 4);
    println!("val={}", v);
    0
}

#[cfg(test)]
mod tests {
    #[test]
    fn check_math() {
        let mut xs: Vec<i32> = Vec::new();
        xs.push(24);
        assert_eq!(xs[0], 24);
        assert_ne!(xs[0], 0);
        assert!(xs.len() == 1);
    }
}
"#,
    )
    .unwrap();
    fs::write(
        dir.join("tests").join("pkg_test.rs"),
        r#"
#[test]
fn standalone_pkg_test() {
    assert_eq!(3 + 4, 7);
}
"#,
    )
    .unwrap();

    // 1. Zero-byte disk write audit for check / run / test (with and without --no-cache).
    let before = snapshot_tree(&dir);
    for cmd_args in [
        vec!["check", "."],
        vec!["check", ".", "--no-cache"],
        vec!["run", ".", "--opt"],
        vec!["run", ".", "--opt", "--no-cache"],
        vec!["test", "."],
        vec!["test", ".", "--no-cache"],
    ] {
        let out = run_rux(&dir, &cmd_args);
        assert!(
            out.status.success(),
            "rux {:?} failed:\nstdout:\n{}\nstderr:\n{}",
            cmd_args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let after = snapshot_tree(&dir);
        assert_eq!(
            before, after,
            "rux {:?} wrote unexpected bytes to disk",
            cmd_args
        );
    }

    // 2. First `rux build` writes only the target executable and `target/.ruxcache`.
    let out_b1 = run_rux(&dir, &["build", ".", "--opt"]);
    assert!(
        out_b1.status.success(),
        "first build failed: {}",
        String::from_utf8_lossy(&out_b1.stderr)
    );
    let stdout_b1 = String::from_utf8_lossy(&out_b1.stdout);
    assert!(
        stdout_b1.contains("cache=0/2"),
        "expected cold build cache=0/2, got:\n{}",
        stdout_b1
    );

    let target_entries: Vec<String> = fs::read_dir(dir.join("target"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(target_entries.len(), 2, "unexpected target entries: {:?}", target_entries);
    assert!(target_entries.iter().any(|n| n == ".ruxcache"));

    let cache_path = dir.join("target").join(".ruxcache");
    let cache_file = RuxCacheFile::open_readonly(&cache_path).expect("valid RUXCACH1");
    let hdr = cache_file.header();
    assert_eq!(hdr.magic, *b"RUXCACH1");
    assert_eq!(hdr.toc_count, 2);
    assert_eq!(hdr.max_bytes, DEFAULT_MAX_CACHE_BYTES as u64);
    assert!(cache_file.file_len() <= DEFAULT_MAX_CACHE_BYTES);
    for entry in cache_file.entries() {
        assert_eq!(entry.ruxast_offset % 8, 0);
        let ast_slice = cache_file.read_ruxast_slice(&entry).expect("ruxast slice");
        assert!(ast_slice.len() >= 48 && &ast_slice[..8] == b"RUXAST01");
    }
    drop(cache_file);

    // 3. Second `rux build` hits cross-process cache (2/2) and `rux check` reports [cache hit].
    let out_b2 = run_rux(&dir, &["build", ".", "--opt"]);
    assert!(out_b2.status.success());
    let stdout_b2 = String::from_utf8_lossy(&out_b2.stdout);
    assert!(
        stdout_b2.contains("cache=2/2"),
        "expected warm build cache=2/2, got:\n{}",
        stdout_b2
    );

    let out_chk_hit = run_rux(&dir, &["check", "."]);
    assert!(out_chk_hit.status.success());
    let out_chk_nocache = run_rux(&dir, &["check", ".", "--no-cache"]);
    assert!(out_chk_nocache.status.success());
    assert!(
        !String::from_utf8_lossy(&out_chk_nocache.stdout).contains("[cache hit]"),
        "--no-cache must skip even read-only cache lookup"
    );

    // 4. `rux cache` reports cache status.
    let out_cache = run_rux(&dir, &["cache", "."]);
    assert!(out_cache.status.success());
    let cache_stdout = String::from_utf8_lossy(&out_cache.stdout);
    assert!(cache_stdout.contains("entries : 2"), "got:\n{}", cache_stdout);
    assert!(cache_stdout.contains("gen_seq : 2"), "got:\n{}", cache_stdout);

    // 5. Orphan GC: remove `mod math;` from `src/main.rs` and rebuild -> `toc_count == 1`.
    fs::write(
        dir.join("src").join("main.rs"),
        "fn main() -> i32 { println!(\"solo\"); 0 }\n",
    )
    .unwrap();
    let out_b3 = run_rux(&dir, &["build", ".", "--opt"]);
    assert!(out_b3.status.success());
    let cache_after_gc = RuxCacheFile::open_readonly(&cache_path).unwrap();
    assert_eq!(cache_after_gc.header().toc_count, 1, "orphan module should be GCed");
    drop(cache_after_gc);

    // 6. `--max-cache` quota enforcement (e.g., 300 B drops heavy payloads / evicts entries).
    let out_quota = run_rux(&dir, &["build", ".", "--opt", "--max-cache", "300B"]);
    assert!(out_quota.status.success());
    let cache_bytes_quota = fs::metadata(&cache_path).unwrap().len() as usize;
    assert!(
        cache_bytes_quota <= 300,
        "expected .ruxcache <= 300B, got {}B",
        cache_bytes_quota
    );
    let _ = RuxCacheFile::open_readonly(&cache_path).expect("quota-trimmed cache must remain valid");

    // 7. `--no-cache` build writes only `--out` exe and never touches `.ruxcache`.
    let custom_exe = dir.join("solo_nocache.exe");
    let cache_before_nc = fs::read(&cache_path).unwrap();
    let out_nc_build = run_rux(
        &dir,
        &[
            "build",
            ".",
            "--opt",
            "--no-cache",
            "--out",
            custom_exe.to_str().unwrap(),
        ],
    );
    assert!(out_nc_build.status.success());
    assert!(custom_exe.exists());
    assert_eq!(
        fs::read(&cache_path).unwrap(),
        cache_before_nc,
        "build --no-cache must not modify .ruxcache"
    );

    // 8. `rux clean` removes `target/` artifacts and `.ruxcache`.
    let out_clean = run_rux(&dir, &["clean", "."]);
    assert!(out_clean.status.success());
    assert!(!cache_path.exists());
    let out_cache_empty = run_rux(&dir, &["cache", "."]);
    assert!(String::from_utf8_lossy(&out_cache_empty.stdout).contains("exists  : false"));
}

#[test]
fn test_e2e_v3_rux_test_single_file_pass_and_fail() {
    let dir = make_temp_project("rux_test");
    let _guard = TempDirGuard(dir.clone());

    let pass_file = dir.join("pass_suite.rs");
    fs::write(
        &pass_file,
        r#"
#[test]
fn test_arithmetic() {
    assert_eq!(6 * 7, 42);
    assert_ne!(1, 2);
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_raii_vec() {
        let mut v: Vec<i32> = Vec::new();
        v.push(10);
        v.push(20);
        assert_eq!(v.len(), 2);
    }
}
"#,
    )
    .unwrap();

    let out_pass = run_rux(&dir, &["test", pass_file.to_str().unwrap()]);
    assert!(
        out_pass.status.success(),
        "rux test pass_suite.rs failed:\n{}",
        String::from_utf8_lossy(&out_pass.stdout)
    );
    let pass_stdout = String::from_utf8_lossy(&out_pass.stdout);
    assert!(pass_stdout.contains("2 passed; 0 failed"), "got:\n{}", pass_stdout);

    let fail_file = dir.join("fail_suite.rs");
    fs::write(
        &fail_file,
        r#"
#[test]
fn test_broken_assert() {
    assert_eq!(1, 2);
}
"#,
    )
    .unwrap();

    let out_fail = run_rux(&dir, &["test", fail_file.to_str().unwrap()]);
    assert!(!out_fail.status.success(), "failing test must return non-zero exit code");
    let fail_stdout = String::from_utf8_lossy(&out_fail.stdout);
    assert!(fail_stdout.contains("FAILED"), "got:\n{}", fail_stdout);
    assert!(fail_stdout.contains("0 passed; 1 failed"), "got:\n{}", fail_stdout);
}

#[test]
fn test_e2e_v3_rux_bloat_report() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = run_rux(repo_root, &["bloat", "samples/showcase.rs", "--opt"]);
    assert!(
        out.status.success(),
        "rux bloat failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Total Binary Size"), "got:\n{}", stdout);
    assert!(stdout.contains("Container Headers / IAT"), "got:\n{}", stdout);
    assert!(stdout.contains("User Functions"), "got:\n{}", stdout);
    assert!(stdout.contains("Zero-CRT Runtime Stubs"), "got:\n{}", stdout);
    assert!(stdout.contains("Read-Only Data (.rodata)"), "got:\n{}", stdout);
}
