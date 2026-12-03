//! # MIT Axiomatic Design & Deep-Module Architectural Guard Suite
//!
//! Enforces machine-verifiable structural invariants directly over the `src/`, `tests/`, and `samples/` trees:
//! 1. **Independence Axiom (Lower-Triangular Design Matrix `[A]`)**:
//!    Parses every `crate::<domain>` dependency edge and rejects upward or cyclic cross-layer imports.
//! 2. **Uncoupled Diagonal Submatrices**:
//!    - `src/isa/x86_64/**` and `src/isa/aarch64/**` must never reference one another;
//!    - `src/emit/{pe, elf, macho, jit}.rs` must remain strictly orthogonal with zero sibling imports.
//! 3. **Information Axiom (Zero Redundancy & 16B POD Density)**:
//!    - `PodExpr == 16B`, `PodStmt == 16B`, `Span == 8B`, `FunctionSignature <= 64B`;
//!    - `pub fn sha256` exists in exactly one Single Source of Truth (`src/core/hash.rs`).
//! 4. **Deep Module Gate (`deslop-please`) & English-Only Code Comments**:
//!    - Forbids suppression allow-lists and asserts zero `deslop-please` structural warnings;
//!    - Verifies that all `.rs` source files in `src/`, `tests/`, and `samples/` contain strictly English comments and diagnostics.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use rux::core::pod_ast::{FunctionSignature, PodExpr, PodStmt};
use rux::core::Span;

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_files_with_ext(&p, ext, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                out.push(p);
            }
        }
    }
}

fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        let code_part = match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        };
        out.push_str(code_part);
        out.push('\n');
    }
    out
}

fn extract_crate_deps(code_without_comments: &str) -> HashSet<String> {
    let mut deps = HashSet::new();
    let known = [
        "core", "syntax", "sema", "mir", "isa", "link", "emit", "service", "verify", "cli",
    ];
    for token in
        code_without_comments.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':')
    {
        if let Some(rest) = token.strip_prefix("crate::") {
            let top = rest.split("::").next().unwrap_or("");
            if known.contains(&top) {
                deps.insert(top.to_string());
            }
        }
    }
    deps
}

#[test]
fn test_axiom_1_independence_lower_triangular_and_diagonal_matrix() {
    let allowed: HashMap<&str, HashSet<&str>> = HashMap::from([
        ("core", HashSet::from(["core"])),
        ("syntax", HashSet::from(["core", "syntax"])),
        ("sema", HashSet::from(["core", "sema"])),
        ("mir", HashSet::from(["core", "mir"])),
        ("isa", HashSet::from(["core", "mir", "isa"])),
        ("link", HashSet::from(["core", "mir", "isa", "link"])),
        ("emit", HashSet::from(["core", "link", "emit"])),
        (
            "service",
            HashSet::from(["core", "syntax", "sema", "mir", "isa", "link", "service"]),
        ),
        (
            "verify",
            HashSet::from([
                "core", "syntax", "sema", "mir", "isa", "link", "emit", "verify",
            ]),
        ),
        (
            "cli",
            HashSet::from([
                "core", "syntax", "sema", "mir", "isa", "link", "emit", "service", "verify", "cli",
            ]),
        ),
    ]);

    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_files_with_ext(&src_root, "rs", &mut files);
    assert!(!files.is_empty());

    for file in &files {
        let rel = file.strip_prefix(&src_root).unwrap();
        let comps: Vec<String> = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect();
        if comps.len() < 2 {
            continue;
        }
        let domain = comps[0].as_str();
        let Some(permitted) = allowed.get(domain) else {
            continue;
        };

        let raw_content = fs::read_to_string(file).unwrap();
        let content = strip_comments(&raw_content);
        let deps = extract_crate_deps(&content);
        for d in &deps {
            assert!(
                permitted.contains(d.as_str()),
                "[Independence Axiom Violation] `{}` (domain `{}`) illegally depends on `crate::{}`! Allowed: {:?}",
                rel.display(),
                domain,
                d,
                permitted
            );
        }

        // Diagonal submatrix D_isa: x86_64 and aarch64 must never reference each other.
        let fname = comps.last().unwrap().as_str();
        if domain == "isa"
            && (fname == "x86_64.rs" || comps.get(1).map(|s| s.as_str()) == Some("x86_64"))
        {
            assert!(
                !content.contains("aarch64"),
                "[Diagonal ISA Violation] `{}` must not reference `aarch64`",
                rel.display()
            );
        }
        if domain == "isa" && (fname == "aarch64.rs" || comps.get(1).map(|s| s.as_str()) == Some("aarch64")) {
            assert!(
                !content.contains("x86_64"),
                "[Diagonal ISA Violation] `{}` must not reference `x86_64`",
                rel.display()
            );
        }

        // Diagonal submatrix D_emit: pe / elf / macho / jit must remain mutually orthogonal.
        if domain == "emit" && !(comps.len() == 2 && fname == "mod.rs") {
            let my_stem = comps[1].trim_end_matches(".rs");
            for sibling in ["pe", "elf", "macho", "jit"] {
                if sibling != my_stem {
                    let forbidden_pat = format!("emit::{}", sibling);
                    let super_pat = format!("super::{}", sibling);
                    let crate_pat = format!("crate::emit::{}", sibling);
                    assert!(
                        !content.contains(&forbidden_pat)
                            && !content.contains(&super_pat)
                            && !content.contains(&crate_pat),
                        "[Diagonal Emit Violation] `{}` must not reference sibling `{}`",
                        rel.display(),
                        sibling
                    );
                }
            }
        }
    }
}

#[test]
fn test_axiom_2_minimal_information_pod_density_and_ssot() {
    assert_eq!(std::mem::size_of::<PodExpr>(), 16);
    assert_eq!(std::mem::size_of::<PodStmt>(), 16);
    assert_eq!(std::mem::size_of::<Span>(), 8);
    assert!(std::mem::size_of::<FunctionSignature>() <= 64);

    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_files_with_ext(&src_root, "rs", &mut files);

    let mut sha256_defs = 0usize;
    for file in &files {
        let content = fs::read_to_string(file).unwrap();
        if content.contains("pub fn sha256(") {
            sha256_defs += 1;
        }
        assert!(
            !content.contains("FlatExprRecord"),
            "[Information Axiom Violation] Dual-representation glue `FlatExprRecord` found in {}",
            file.display()
        );
        assert!(
            !content.contains("emit_llvm_ir"),
            "[Information Axiom Violation] Legacy pseudo-LLVM generator found in {}",
            file.display()
        );
    }
    assert_eq!(
        sha256_defs, 1,
        "SSOT violation: `pub fn sha256` must exist in exactly 1 place (`core/hash.rs`)"
    );
}

#[test]
fn test_axiom_3_deep_modules_and_deslop_please_zero_warnings() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            assert!(
                !name.contains("deslop"),
                "[Deep Module Violation] Debt suppression allow-list `{}` is forbidden; fix from first principles!",
                name
            );
        }
    }

    let mut bin_candidates = vec![PathBuf::from("deslop-please")];
    if let Ok(cargo_home) = std::env::var("CARGO_HOME") {
        bin_candidates.push(PathBuf::from(cargo_home).join("bin").join(if cfg!(windows) {
            "deslop-please.exe"
        } else {
            "deslop-please"
        }));
    }

    for bin in &bin_candidates {
        match std::process::Command::new(bin).current_dir(root).output() {
            Ok(out) => {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    out.status.success(),
                    "[deslop-please Architectural Lint Failed]\nstdout:\n{}\nstderr:\n{}",
                    stdout,
                    stderr
                );
                return;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => panic!("Failed to invoke `{}`: {}", bin.display(), e),
        }
    }
}

fn contains_cjk(text: &str) -> Option<(usize, char)> {
    for (line_idx, line) in text.lines().enumerate() {
        for ch in line.chars() {
            if ('\u{4E00}'..='\u{9FFF}').contains(&ch)
                || ('\u{3400}'..='\u{4DBF}').contains(&ch)
                || ('\u{3000}'..='\u{303F}').contains(&ch)
                || ('\u{FF00}'..='\u{FFEF}').contains(&ch)
            {
                return Some((line_idx + 1, ch));
            }
        }
    }
    None
}

#[test]
fn test_axiom_4_english_only_code_comments() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));

    let mut sample_rs = Vec::new();
    collect_files_with_ext(&root.join("samples"), "rs", &mut sample_rs);
    assert!(
        sample_rs.len() >= 4,
        "Expected standard `.rs` sample programs under `samples/`, found {:?}",
        sample_rs
    );

    let mut check_files = Vec::new();
    collect_files_with_ext(&root.join("src"), "rs", &mut check_files);
    collect_files_with_ext(&root.join("tests"), "rs", &mut check_files);
    check_files.extend(sample_rs);

    for file in &check_files {
        let content = fs::read_to_string(file).unwrap();
        if let Some((line_no, bad_char)) = contains_cjk(&content) {
            panic!(
                "[English-Only Code Policy Violation] Non-English CJK character `{}` found in `{}:{}`",
                bad_char,
                file.display(),
                line_no
            );
        }
    }
}
