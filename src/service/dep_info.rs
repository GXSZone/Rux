//! # `service::dep_info` -- Cargo-Compatible `.d` Makefile Dependency Info & Artifact Naming
//!
//! Generates standard Makefile dependency rules (`<artifact>: <deps...>`) with
//! Cargo-compatible space escaping on Windows/Unix, and computes exact output filenames
//! across all `--crate-type` variants and `TargetTriple` platforms.

use crate::core::ext_meta::CrateType;
use crate::core::TargetTriple;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

/// Escapes Makefile-significant characters (` `, `#`, `$`) in a filesystem path for `.d` files.
///
/// Preserves native path separators (`\` on Windows, `/` on Unix) while escaping literal spaces
/// as `\ ` so Cargo's dep-info parser handles paths with spaces on both Windows and Unix.
pub fn escape_dep_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            ' ' => out.push_str("\\ "),
            '#' => out.push_str("\\#"),
            '$' => out.push_str("$$"),
            _ => out.push(ch),
        }
    }
    out
}

/// Formats a Cargo-compatible `.d` Makefile dependency file for `artifact_path` and `dep_paths`.
///
/// Deduplicates dependencies deterministically and emits phony `<dep>:` target lines so Cargo
/// cleanly detects deleted source files or upstream crates.
pub fn emit_dep_info(artifact_path: &Path, dep_paths: &[PathBuf]) -> String {
    let mut unique = BTreeSet::new();
    for dep in dep_paths {
        let escaped = escape_dep_path(dep);
        if !escaped.is_empty() {
            unique.insert(escaped);
        }
    }

    let target = escape_dep_path(artifact_path);
    let mut out = String::with_capacity(target.len() + unique.len() * 48 + 16);
    out.push_str(&target);
    out.push(':');
    for dep in &unique {
        out.push(' ');
        out.push_str(dep);
    }
    out.push('\n');

    if !unique.is_empty() {
        out.push('\n');
        for dep in &unique {
            let _ = writeln!(out, "{}:", dep);
        }
    }
    out
}

/// Formats and writes a Cargo-compatible `.d` file to `dep_info_path`.
pub fn write_dep_info_file(
    dep_info_path: &Path,
    artifact_path: &Path,
    dep_paths: &[PathBuf],
) -> Result<(), String> {
    if let Some(parent) = dep_info_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create dep-info directory `{}`: {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }
    let body = emit_dep_info(artifact_path, dep_paths);
    fs::write(dep_info_path, body).map_err(|e| {
        format!(
            "Failed to write dep-info file `{}`: {}",
            dep_info_path.display(),
            e
        )
    })
}

/// Computes `rustc`-compatible output filenames per `--crate-type`, `--crate-name`,
/// `-C extra-filename`, and [`TargetTriple`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactNameSpec {
    pub crate_name: String,
    pub crate_type: CrateType,
    pub extra_filename: String,
    pub target: TargetTriple,
}

impl ArtifactNameSpec {
    /// Creates an artifact naming specification.
    #[inline]
    pub fn new(
        crate_name: impl Into<String>,
        crate_type: CrateType,
        extra_filename: impl Into<String>,
        target: TargetTriple,
    ) -> Self {
        Self {
            crate_name: crate_name.into(),
            crate_type,
            extra_filename: extra_filename.into(),
            target,
        }
    }

    /// Returns the crate stem used for library/binary filenames (`-` normalized to `_` for libs).
    pub fn stem(&self) -> String {
        if self.crate_type == CrateType::Bin {
            self.crate_name.clone()
        } else {
            self.crate_name.replace('-', "_")
        }
    }

    /// Computes the exact primary artifact filename for this crate type and target triple.
    pub fn file_name(&self) -> String {
        let stem = self.stem();
        let extra = self.extra_filename.as_str();
        match self.crate_type {
            CrateType::Bin => format!("{}{}{}", stem, extra, self.target.exe_suffix()),
            CrateType::Rlib | CrateType::Lib => format!("lib{}{}.rlib", stem, extra),
            CrateType::Dylib | CrateType::Cdylib | CrateType::ProcMacro => {
                let (pfx, sfx) = self.target.dylib_prefix_suffix();
                format!("{}{}{}{}", pfx, stem, extra, sfx)
            }
            CrateType::Staticlib => match self.target {
                TargetTriple::X86_64Windows => format!("{}{}.lib", stem, extra),
                TargetTriple::X86_64Linux
                | TargetTriple::AArch64Linux
                | TargetTriple::AArch64MacOS => {
                    format!("lib{}{}.a", stem, extra)
                }
            },
        }
    }

    /// Computes the `.rmeta` metadata artifact filename (`lib<crate><extra>.rmeta`).
    #[inline]
    pub fn metadata_file_name(&self) -> String {
        let stem = self.crate_name.replace('-', "_");
        format!("lib{}{}.rmeta", stem, self.extra_filename)
    }

    /// Computes the `.d` dep-info filename (`<crate><extra>.d`).
    #[inline]
    pub fn dep_info_file_name(&self) -> String {
        let stem = self.crate_name.replace('-', "_");
        format!("{}{}.d", stem, self.extra_filename)
    }

    /// Computes the full primary output path inside `out_dir`.
    #[inline]
    pub fn output_path(&self, out_dir: &Path) -> PathBuf {
        out_dir.join(self.file_name())
    }

    /// Computes the `.rmeta` metadata path inside `out_dir`.
    #[inline]
    pub fn metadata_path(&self, out_dir: &Path) -> PathBuf {
        out_dir.join(self.metadata_file_name())
    }

    /// Computes the `.d` dep-info path inside `out_dir`.
    #[inline]
    pub fn dep_info_path(&self, out_dir: &Path) -> PathBuf {
        out_dir.join(self.dep_info_file_name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dep_info_escapes_spaces_and_deduplicates_deterministically() {
        let artifact = Path::new("target/debug/deps/my app.d");
        let deps = vec![
            PathBuf::from("src/main with space.rs"),
            PathBuf::from("src/lib.rs"),
            PathBuf::from("src/lib.rs"),
            PathBuf::from("C:\\Program Files\\Rux\\dep#1$x.rlib"),
        ];
        let text = emit_dep_info(artifact, &deps);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "target/debug/deps/my\\ app.d: C:\\Program\\ Files\\Rux\\dep\\#1$$x.rlib src/lib.rs src/main\\ with\\ space.rs"
        );
        assert_eq!(lines[1], "");
        assert_eq!(
            lines[2],
            "C:\\Program\\ Files\\Rux\\dep\\#1$$x.rlib:"
        );
        assert_eq!(lines[3], "src/lib.rs:");
        assert_eq!(lines[4], "src/main\\ with\\ space.rs:");
    }

    #[test]
    fn write_dep_info_file_creates_parent_and_persists() {
        let tmp = std::env::temp_dir().join("rux_dep_info_test");
        let _ = fs::remove_dir_all(&tmp);
        let dep_file = tmp.join("nested").join("demo.d");
        let art = tmp.join("nested").join("demo.exe");
        write_dep_info_file(&dep_file, &art, &[PathBuf::from("src/main.rs")])
            .expect("write dep info");
        let read_back = fs::read_to_string(&dep_file).expect("read dep info");
        assert!(read_back.contains("demo.exe: src/main.rs"));
        assert!(read_back.contains("\nsrc/main.rs:\n"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn artifact_name_spec_matches_rustc_across_all_crate_types_and_targets() {
        let cases = [
            (TargetTriple::X86_64Windows, CrateType::Bin, "my-app-h1.exe"),
            (TargetTriple::X86_64Windows, CrateType::Rlib, "libmy_app-h1.rlib"),
            (TargetTriple::X86_64Windows, CrateType::Dylib, "my_app-h1.dll"),
            (TargetTriple::X86_64Windows, CrateType::Cdylib, "my_app-h1.dll"),
            (TargetTriple::X86_64Windows, CrateType::Staticlib, "my_app-h1.lib"),
            (TargetTriple::X86_64Windows, CrateType::ProcMacro, "my_app-h1.dll"),
            (TargetTriple::X86_64Linux, CrateType::Bin, "my-app-h1"),
            (TargetTriple::X86_64Linux, CrateType::Rlib, "libmy_app-h1.rlib"),
            (TargetTriple::X86_64Linux, CrateType::Dylib, "libmy_app-h1.so"),
            (TargetTriple::X86_64Linux, CrateType::Cdylib, "libmy_app-h1.so"),
            (TargetTriple::X86_64Linux, CrateType::Staticlib, "libmy_app-h1.a"),
            (TargetTriple::X86_64Linux, CrateType::ProcMacro, "libmy_app-h1.so"),
            (TargetTriple::AArch64MacOS, CrateType::Bin, "my-app-h1"),
            (TargetTriple::AArch64MacOS, CrateType::Rlib, "libmy_app-h1.rlib"),
            (TargetTriple::AArch64MacOS, CrateType::Dylib, "libmy_app-h1.dylib"),
            (TargetTriple::AArch64MacOS, CrateType::Cdylib, "libmy_app-h1.dylib"),
            (TargetTriple::AArch64MacOS, CrateType::Staticlib, "libmy_app-h1.a"),
            (TargetTriple::AArch64MacOS, CrateType::ProcMacro, "libmy_app-h1.dylib"),
        ];
        for (target, ct, expected) in cases {
            let spec = ArtifactNameSpec::new("my-app", ct, "-h1", target);
            assert_eq!(spec.file_name(), expected, "failed for {:?}/{:?}", target, ct);
        }
        let spec = ArtifactNameSpec::new("my-app", CrateType::Rlib, "-h1", TargetTriple::X86_64Windows);
        assert_eq!(spec.metadata_file_name(), "libmy_app-h1.rmeta");
        assert_eq!(spec.dep_info_file_name(), "my_app-h1.d");
    }
}
