//! Orthogonal debug-information CLI option resolution (`-g`, `--debug`, `-C debuginfo`,
//! `-C split-debuginfo`, `-C strip`, and `--print split-debuginfo`) and sidecar emission.

use std::fs;
use std::path::{Path, PathBuf};

use super::project::LoadedProject;
use super::rustc_args::{CodegenOptions, RustcInvocation};
pub use rux::core::debug_info::DebugInfoLevel;
use rux::core::pod_ast::AstTable;
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{
    emit_binary, emit_binary_with_debug_sidecar, write_binary_to_file, EmittedBinary,
};
use rux::link::LinkedImage;
use rux::mir::{MirLowerer, MirModule};

/// Parses a `-C debuginfo=<value>` or `--debuginfo=<value>` specification into `DebugInfoLevel`.
pub fn parse_debuginfo_level(raw: Option<&str>) -> Result<DebugInfoLevel, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(DebugInfoLevel::None),
        Some(other) => DebugInfoLevel::from_rustc_arg(other)
            .ok_or_else(|| format!("Unknown `-C debuginfo` level `{}`", other)),
    }
}

/// Split-debuginfo packaging strategy parsed from `-C split-debuginfo=...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitDebuginfoMode {
    Off,
    Packed,
    Unpacked,
}

impl SplitDebuginfoMode {
    /// Returns the default split-debuginfo mode expected by Cargo for `target`.
    pub fn default_for_target(target: TargetTriple) -> Self {
        match target {
            TargetTriple::X86_64Windows | TargetTriple::AArch64MacOS => Self::Packed,
            TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => Self::Off,
        }
    }

    /// Parses `-C split-debuginfo=<mode>` or falls back to the target default when omitted.
    pub fn parse(raw: Option<&str>, target: TargetTriple) -> Result<Self, String> {
        match raw.map(str::trim) {
            None | Some("") => Ok(Self::default_for_target(target)),
            Some("off") => Ok(Self::Off),
            Some("packed") => Ok(Self::Packed),
            Some("unpacked") => Ok(Self::Unpacked),
            Some(other) => Err(format!("Unknown `-C split-debuginfo` mode `{}`", other)),
        }
    }

    /// Returns the canonical `rustc --print split-debuginfo` string representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Packed => "packed",
            Self::Unpacked => "unpacked",
        }
    }
}

/// Symbol/debug stripping mode parsed from `-C strip=...`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum StripMode {
    #[default]
    None,
    Debuginfo,
    Symbols,
}

impl StripMode {
    /// Parses `-C strip=<mode>`.
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw.map(str::trim) {
            None | Some("") | Some("none") => Ok(Self::None),
            Some("debuginfo") => Ok(Self::Debuginfo),
            Some("symbols") => Ok(Self::Symbols),
            Some(other) => Err(format!("Unknown `-C strip` mode `{}`", other)),
        }
    }
}

/// Resolved debug-emission configuration consumed by CLI compilation and container emitters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DebugOptions {
    pub level: DebugInfoLevel,
    pub split: SplitDebuginfoMode,
    pub strip: StripMode,
    pub dwarf_version: u8,
}

impl DebugOptions {
    /// Validates and resolves debug-emission options from `-C` flags and target defaults.
    pub fn from_codegen(cg: &CodegenOptions, target: TargetTriple) -> Result<Self, String> {
        let raw_level = parse_debuginfo_level(cg.debuginfo.as_deref())?;
        Self::resolve_with_level(raw_level, cg, target)
    }

    /// Resolves debug options from a parsed [`RustcInvocation`] (honoring `inv.debuginfo` and `-C` overrides).
    pub fn from_rustc_invocation(
        inv: &RustcInvocation,
        target: TargetTriple,
    ) -> Result<Self, String> {
        let raw_level = match inv.codegen.debuginfo.as_deref() {
            Some(_) => parse_debuginfo_level(inv.codegen.debuginfo.as_deref())?,
            None => inv.debuginfo,
        };
        Self::resolve_with_level(raw_level, &inv.codegen, target)
    }

    /// Parses native `rux build` / `rux run` CLI flags (`-g`, `--debug`, `--debuginfo`, `-C ...`).
    pub fn from_cli_args(args: &[String], target: TargetTriple) -> Result<Self, String> {
        let mut cg = CodegenOptions::default();
        let mut i = 1usize;
        while i < args.len() {
            let arg = args[i].as_str();
            if matches!(
                arg,
                "--target" | "--out" | "--max-memory" | "--max-cache" | "--cases" | "--seed"
            ) {
                i += 2;
                continue;
            }
            if arg == "--args" {
                i += 3;
                continue;
            }
            if arg == "-g" || arg == "--debug" {
                cg.debuginfo = Some("2".to_string());
            } else if let Some(val) = arg.strip_prefix("--debuginfo=") {
                cg.debuginfo = Some(val.to_string());
            } else if arg == "--debuginfo" {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "Missing argument value after `--debuginfo`".to_string())?;
                cg.debuginfo = Some(val.clone());
                i += 1;
            } else if arg == "-C" {
                let spec = args
                    .get(i + 1)
                    .ok_or_else(|| "Missing argument value after `-C`".to_string())?;
                apply_debug_codegen_spec(&mut cg, spec)?;
                i += 1;
            } else if let Some(spec) = arg.strip_prefix("-C") {
                apply_debug_codegen_spec(&mut cg, spec)?;
            }
            i += 1;
        }
        Self::from_codegen(&cg, target)
    }

    /// Resolves debug flags from `std::env::args()` when executing the matching `rux <subcommand>`.
    pub fn from_env_subcommand(subcommand: &str, target: TargetTriple) -> Result<Self, String> {
        let args: Vec<String> = std::env::args().collect();
        if args.get(1).map(String::as_str) == Some(subcommand) {
            Self::from_cli_args(&args, target)
        } else {
            Self::from_codegen(&CodegenOptions::default(), target)
        }
    }

    fn resolve_with_level(
        raw_level: DebugInfoLevel,
        cg: &CodegenOptions,
        target: TargetTriple,
    ) -> Result<Self, String> {
        let split = SplitDebuginfoMode::parse(cg.split_debuginfo.as_deref(), target)?;
        let strip = StripMode::parse(cg.strip.as_deref())?;
        let dwarf_version = match cg.dwarf_version {
            None => 4,
            Some(v @ (4 | 5)) => v,
            Some(other) => {
                return Err(format!(
                    "Unsupported DWARF version `{}` (expected 4 or 5)",
                    other
                ))
            }
        };
        let level = if matches!(strip, StripMode::Debuginfo | StripMode::Symbols) {
            DebugInfoLevel::None
        } else {
            raw_level
        };
        Ok(Self {
            level,
            split,
            strip,
            dwarf_version,
        })
    }

    /// Returns `true` when any debug metadata or line tables should be emitted.
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.level.is_enabled()
    }

    /// Returns `true` if a standalone `.pdb` sidecar + PE `RSDS` record should be emitted.
    pub fn emits_pdb(self, target: TargetTriple) -> bool {
        self.level.is_enabled()
            && target == TargetTriple::X86_64Windows
            && self.split != SplitDebuginfoMode::Off
    }

    /// Returns `true` if a `.dSYM` bundle should be emitted for macOS targets.
    pub fn emits_dsym(self, target: TargetTriple) -> bool {
        self.level.is_enabled()
            && target == TargetTriple::AArch64MacOS
            && self.split != SplitDebuginfoMode::Off
    }

    /// Returns `true` if in-image DWARF sections should be emitted for ELF targets.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn emits_dwarf_sections(self, target: TargetTriple) -> bool {
        self.level.is_enabled()
            && matches!(target, TargetTriple::X86_64Linux | TargetTriple::AArch64Linux)
    }

    /// Synchronizes CLI [`DebugOptions`] (`level`, `strip`, `dwarf_version`) onto a linked image.
    pub fn apply_to_image(self, image: &mut LinkedImage) {
        if !self.is_enabled() {
            image.debug_info = None;
            return;
        }
        if let Some(dbg) = image.debug_info.as_mut() {
            dbg.level = self.level;
            // Emitters encode DWARF v4 line-program headers; keep the wire version matching the layout.
            dbg.dwarf_version = self.dwarf_version.min(4);
            if !self.level.has_variables() {
                for func in &mut dbg.functions {
                    func.locals.clear();
                }
            }
        }
    }
}

fn apply_debug_codegen_spec(cg: &mut CodegenOptions, spec: &str) -> Result<(), String> {
    let (key, val) = match spec.split_once('=') {
        Some((k, v)) => (k.trim(), Some(v.trim())),
        None => (spec.trim(), None),
    };
    match key {
        "debuginfo" => cg.debuginfo = val.map(str::to_string),
        "split-debuginfo" => cg.split_debuginfo = val.map(str::to_string),
        "strip" => cg.strip = val.map(str::to_string),
        "dwarf-version" => {
            let v = val
                .and_then(|raw| raw.parse::<u8>().ok())
                .ok_or_else(|| "Invalid `-C dwarf-version` value".to_string())?;
            cg.dwarf_version = Some(v);
        }
        _ => {}
    }
    Ok(())
}

/// Formats `--print split-debuginfo` output honoring explicit `-C split-debuginfo` overrides.
pub fn format_split_debuginfo_for_print(
    target: TargetTriple,
    cg: &CodegenOptions,
) -> Result<String, String> {
    let mode = SplitDebuginfoMode::parse(cg.split_debuginfo.as_deref(), target)?;
    Ok(mode.as_str().to_string())
}

/// Lowers a loaded CLI project to MIR, attaching source maps and line/variable metadata when enabled.
pub fn lower_project_mir_with_debug(
    proj: &LoadedProject,
    opt: OptLevel,
    target: TargetTriple,
    level: DebugInfoLevel,
) -> MirModule {
    if !level.is_enabled() {
        return proj.lower_mir(opt);
    }
    let entry_src = fs::read_to_string(&proj.resolved_entry).unwrap_or_default();
    let entry_path = proj.entry_rel_path.replace('\\', "/");
    if proj.extra_modules.is_empty() {
        return MirLowerer::lower_module_with_debug_for_target(
            &proj.entry_table,
            &entry_path,
            &entry_src,
            opt,
            target,
            level,
        );
    }
    let mut sub_sources: Vec<(String, String, String, &AstTable)> =
        Vec::with_capacity(proj.extra_modules.len());
    for unit in &proj.extra_modules {
        let abs = proj.project_root.join(&unit.rel_path);
        let src = fs::read_to_string(&abs).unwrap_or_default();
        sub_sources.push((
            unit.name.clone(),
            unit.rel_path.replace('\\', "/"),
            src,
            &unit.table,
        ));
    }
    let mut modules: Vec<(&str, &str, &str, &AstTable)> =
        Vec::with_capacity(1 + sub_sources.len());
    modules.push(("__entry__", &entry_path, &entry_src, &proj.entry_table));
    for (name, rel, src, tbl) in &sub_sources {
        modules.push((name.as_str(), rel.as_str(), src.as_str(), *tbl));
    }
    MirLowerer::lower_program_with_debug("__entry__", &modules, opt, target, level)
}

/// Lowers `rustc`-compat parsed AST modules to MIR with source-level debug metadata when enabled.
pub fn lower_rustc_mir_with_debug(
    entry_table: &AstTable,
    entry_path: &Path,
    entry_src: &str,
    extra_modules: &[(String, PathBuf, String, AstTable)],
    opt: OptLevel,
    target: TargetTriple,
    level: DebugInfoLevel,
) -> MirModule {
    let entry_norm = entry_path.to_string_lossy().replace('\\', "/");
    if extra_modules.is_empty() {
        return MirLowerer::lower_module_with_debug_for_target(
            entry_table,
            &entry_norm,
            entry_src,
            opt,
            target,
            level,
        );
    }
    let sub_norms: Vec<(String, String, &str, &AstTable)> = extra_modules
        .iter()
        .map(|(name, path, src, tbl)| {
            (
                name.clone(),
                path.to_string_lossy().replace('\\', "/"),
                src.as_str(),
                tbl,
            )
        })
        .collect();
    let mut modules: Vec<(&str, &str, &str, &AstTable)> =
        Vec::with_capacity(1 + sub_norms.len());
    modules.push(("__entry__", &entry_norm, entry_src, entry_table));
    for (name, p, src, tbl) in &sub_norms {
        modules.push((name.as_str(), p.as_str(), *src, *tbl));
    }
    MirLowerer::lower_program_with_debug("__entry__", &modules, opt, target, level)
}

/// Computes the companion `.pdb` path alongside an emitted PE32+ executable or DLL.
pub fn pdb_sidecar_path(binary_path: &Path) -> PathBuf {
    binary_path.with_extension("pdb")
}

/// Computes the `.dSYM` bundle root directory (`<binary>.dSYM`) for a Mach-O output.
pub fn dsym_bundle_dir(binary_path: &Path) -> PathBuf {
    let mut os = binary_path.as_os_str().to_os_string();
    os.push(".dSYM");
    PathBuf::from(os)
}

/// Computes the DWARF Mach-O payload path inside `<binary>.dSYM/Contents/Resources/DWARF/<name>`.
pub fn dsym_dwarf_binary_path(binary_path: &Path, bundle_name: &str) -> PathBuf {
    let bin_name = binary_path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(bundle_name);
    dsym_bundle_dir(binary_path)
        .join("Contents")
        .join("Resources")
        .join("DWARF")
        .join(bin_name)
}

/// Computes the `Contents/Info.plist` path inside `<binary>.dSYM`.
pub fn dsym_info_plist_path(binary_path: &Path) -> PathBuf {
    dsym_bundle_dir(binary_path)
        .join("Contents")
        .join("Info.plist")
}

fn render_dsym_info_plist(bundle_name: &str) -> String {
    let sanitized: String = bundle_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<!DOCTYPE plist PUBLIC \"-//Apple Computer//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
<plist version=\"1.0\">\n\
<dict>\n\
\t<key>CFBundleDevelopmentRegion</key>\n\
\t<string>English</string>\n\
\t<key>CFBundleIdentifier</key>\n\
\t<string>com.apple.xcode.dsym.{}</string>\n\
\t<key>CFBundleInfoDictionaryVersion</key>\n\
\t<string>6.0</string>\n\
\t<key>CFBundlePackageType</key>\n\
\t<string>dSYM</string>\n\
\t<key>CFBundleSignature</key>\n\
\t<string>????</string>\n\
\t<key>CFBundleShortVersionString</key>\n\
\t<string>1.0</string>\n\
\t<key>CFBundleVersion</key>\n\
\t<string>1</string>\n\
</dict>\n\
</plist>\n",
        sanitized
    )
}

fn write_file_creating_parents(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty() && !p.exists()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory `{}`: {}", parent.display(), e))?;
    }
    fs::write(path, bytes).map_err(|e| format!("Failed to write `{}`: {}", path.display(), e))
}

/// Writes generated sidecar debug artifacts (`.pdb` on Windows, `.dSYM` bundle on macOS).
pub fn write_debug_sidecar_artifacts(
    opts: DebugOptions,
    target: TargetTriple,
    binary_path: &Path,
    sidecar_bytes: Option<&[u8]>,
    bundle_name: &str,
) -> Result<Option<PathBuf>, String> {
    let Some(bytes) = sidecar_bytes.filter(|b| !b.is_empty()) else {
        return Ok(None);
    };
    if opts.emits_pdb(target) {
        let pdb_path = pdb_sidecar_path(binary_path);
        write_file_creating_parents(&pdb_path, bytes)?;
        return Ok(Some(pdb_path));
    }
    if opts.emits_dsym(target) {
        let plist_path = dsym_info_plist_path(binary_path);
        let dwarf_path = dsym_dwarf_binary_path(binary_path, bundle_name);
        let plist = render_dsym_info_plist(bundle_name);
        write_file_creating_parents(&plist_path, plist.as_bytes())?;
        write_file_creating_parents(&dwarf_path, bytes)?;
        return Ok(Some(dsym_bundle_dir(binary_path)));
    }
    Ok(None)
}

/// Emits an executable binary and persists any target debug sidecar (`.pdb` / `.dSYM`).
pub fn emit_binary_with_debug_sidecars(
    image: &LinkedImage,
    arg0: i32,
    arg1: i32,
    out_path: &Path,
    opts: DebugOptions,
    bundle_name: &str,
) -> Result<(EmittedBinary, Option<PathBuf>), String> {
    if !opts.is_enabled() || image.debug_info.is_none() {
        let bin = emit_binary(image, arg0, arg1)?;
        write_binary_to_file(&bin, out_path)?;
        return Ok((bin, None));
    }
    let pdb_path = pdb_sidecar_path(out_path);
    let pdb_name = pdb_path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("rux_module.pdb");
    let (bin, sidecar_bytes) = emit_binary_with_debug_sidecar(image, arg0, arg1, pdb_name)?;
    write_binary_to_file(&bin, out_path)?;
    let sidecar_path = write_debug_sidecar_artifacts(
        opts,
        image.target,
        out_path,
        sidecar_bytes.as_deref(),
        bundle_name,
    )?;
    Ok((bin, sidecar_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_debuginfo_levels_and_g_shorthand() {
        assert_eq!(parse_debuginfo_level(None).unwrap(), DebugInfoLevel::None);
        assert_eq!(parse_debuginfo_level(Some("0")).unwrap(), DebugInfoLevel::None);
        assert_eq!(
            parse_debuginfo_level(Some("line-tables-only")).unwrap(),
            DebugInfoLevel::LineTablesOnly
        );
        assert_eq!(
            parse_debuginfo_level(Some("1")).unwrap(),
            DebugInfoLevel::Limited
        );
        assert_eq!(parse_debuginfo_level(Some("2")).unwrap(), DebugInfoLevel::Full);
        assert_eq!(
            parse_debuginfo_level(Some("full")).unwrap(),
            DebugInfoLevel::Full
        );
        assert!(parse_debuginfo_level(Some("bogus")).is_err());

        let args = vec!["rux".to_string(), "-g".to_string(), "main.rs".to_string()];
        let inv = RustcInvocation::parse(&args).unwrap();
        let opts =
            DebugOptions::from_rustc_invocation(&inv, TargetTriple::X86_64Windows).unwrap();
        assert_eq!(opts.level, DebugInfoLevel::Full);
        assert!(opts.emits_pdb(TargetTriple::X86_64Windows));
        assert!(!opts.emits_dwarf_sections(TargetTriple::X86_64Windows));
    }

    #[test]
    fn resolves_split_debuginfo_and_strip_overrides() {
        let mut cg = CodegenOptions {
            debuginfo: Some("1".to_string()),
            split_debuginfo: Some("unpacked".to_string()),
            dwarf_version: Some(5),
            ..CodegenOptions::default()
        };
        assert_eq!(
            format_split_debuginfo_for_print(TargetTriple::X86_64Linux, &cg).unwrap(),
            "unpacked"
        );
        let linux_opts = DebugOptions::from_codegen(&cg, TargetTriple::X86_64Linux).unwrap();
        assert_eq!(linux_opts.dwarf_version, 5);
        assert!(linux_opts.emits_dwarf_sections(TargetTriple::X86_64Linux));

        cg.strip = Some("debuginfo".to_string());
        let stripped = DebugOptions::from_codegen(&cg, TargetTriple::AArch64MacOS).unwrap();
        assert_eq!(stripped.level, DebugInfoLevel::None);
        assert!(!stripped.emits_dsym(TargetTriple::AArch64MacOS));
    }

    #[test]
    fn parses_native_cli_debug_flags_and_writes_sidecars() {
        let args = vec![
            "rux".into(),
            "build".into(),
            "samples/showcase.rs".into(),
            "--opt".into(),
            "--debug".into(),
            "-C".into(),
            "split-debuginfo=packed".into(),
            "-C".into(),
            "dwarf-version=5".into(),
        ];
        let opts = DebugOptions::from_cli_args(&args, TargetTriple::X86_64Windows).unwrap();
        assert_eq!(opts.level, DebugInfoLevel::Full);
        assert_eq!(opts.split, SplitDebuginfoMode::Packed);
        assert_eq!(opts.dwarf_version, 5);
        assert!(opts.emits_pdb(TargetTriple::X86_64Windows));

        let tmp = std::env::temp_dir().join(format!("rux_dbg_sidecar_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let exe = tmp.join("demo.exe");
        let pdb = write_debug_sidecar_artifacts(
            opts,
            TargetTriple::X86_64Windows,
            &exe,
            Some(b"MSF700"),
            "demo",
        )
        .unwrap()
        .expect("pdb path");
        assert_eq!(pdb, tmp.join("demo.pdb"));
        assert_eq!(fs::read(&pdb).unwrap(), b"MSF700");

        let mac_opts = DebugOptions::from_cli_args(&args, TargetTriple::AArch64MacOS).unwrap();
        let macho = tmp.join("demo.arm64.macho");
        let dsym = write_debug_sidecar_artifacts(
            mac_opts,
            TargetTriple::AArch64MacOS,
            &macho,
            Some(b"DSYM"),
            "demo",
        )
        .unwrap()
        .expect("dsym bundle");
        assert_eq!(dsym, tmp.join("demo.arm64.macho.dSYM"));
        assert!(dsym_info_plist_path(&macho).is_file());
        assert_eq!(
            fs::read(dsym_dwarf_binary_path(&macho, "demo")).unwrap(),
            b"DSYM"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
