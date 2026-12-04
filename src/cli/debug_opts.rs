//! Orthogonal debug-information CLI option resolution (`-g`, `-C debuginfo`,
//! `-C split-debuginfo`, `-C strip`, and `--print split-debuginfo`).

use super::rustc_args::CodegenOptions;
use rux::core::TargetTriple;

/// Normalized debug-information emission level matching `rustc -C debuginfo`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DebugInfoLevel {
    #[default]
    None,
    LineTablesOnly,
    Limited,
    Full,
}

impl DebugInfoLevel {
    /// Parses a `-C debuginfo=<value>` specification into a typed `DebugInfoLevel`.
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw.map(str::trim) {
            None | Some("") | Some("0") | Some("none") | Some("false") => Ok(Self::None),
            Some("line-tables-only") | Some("line-directives-only") => Ok(Self::LineTablesOnly),
            Some("1") | Some("limited") => Ok(Self::Limited),
            Some("2") | Some("full") | Some("true") => Ok(Self::Full),
            Some(other) => Err(format!("Unknown `-C debuginfo` level `{}`", other)),
        }
    }

    /// Returns `true` when any debug metadata (line tables or symbols) should be emitted.
    #[inline]
    pub fn is_enabled(self) -> bool {
        self != Self::None
    }

    /// Returns the numeric codegen level (`0`, `1`, or `2`) for downstream emitters.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub fn as_numeric(self) -> u8 {
        match self {
            Self::None => 0,
            Self::LineTablesOnly | Self::Limited => 1,
            Self::Full => 2,
        }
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
        let raw_level = DebugInfoLevel::parse(cg.debuginfo.as_deref())?;
        let split = SplitDebuginfoMode::parse(cg.split_debuginfo.as_deref(), target)?;
        let strip = StripMode::parse(cg.strip.as_deref())?;
        let dwarf_version = match cg.dwarf_version {
            None => 4,
            Some(v @ (4 | 5)) => v,
            Some(other) => return Err(format!("Unsupported DWARF version `{}` (expected 4 or 5)", other)),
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

    /// Returns `true` if a standalone `.pdb` sidecar + PE `RSDS` record should be emitted.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn emits_pdb(self, target: TargetTriple) -> bool {
        self.level.is_enabled()
            && target == TargetTriple::X86_64Windows
            && self.split != SplitDebuginfoMode::Off
    }

    /// Returns `true` if a `.dSYM` bundle should be emitted for macOS targets.
    #[cfg_attr(not(test), allow(dead_code))]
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
}

/// Formats `--print split-debuginfo` output honoring explicit `-C split-debuginfo` overrides.
pub fn format_split_debuginfo_for_print(
    target: TargetTriple,
    cg: &CodegenOptions,
) -> Result<String, String> {
    let mode = SplitDebuginfoMode::parse(cg.split_debuginfo.as_deref(), target)?;
    Ok(mode.as_str().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::rustc_args::RustcInvocation;

    #[test]
    fn parses_debuginfo_levels_and_g_shorthand() {
        assert_eq!(DebugInfoLevel::parse(None).unwrap(), DebugInfoLevel::None);
        assert_eq!(DebugInfoLevel::parse(Some("0")).unwrap(), DebugInfoLevel::None);
        assert_eq!(DebugInfoLevel::parse(Some("line-tables-only")).unwrap(), DebugInfoLevel::LineTablesOnly);
        assert_eq!(DebugInfoLevel::parse(Some("1")).unwrap(), DebugInfoLevel::Limited);
        assert_eq!(DebugInfoLevel::parse(Some("2")).unwrap(), DebugInfoLevel::Full);
        assert_eq!(DebugInfoLevel::parse(Some("full")).unwrap().as_numeric(), 2);
        assert!(DebugInfoLevel::parse(Some("bogus")).is_err());

        let args = vec!["rux".to_string(), "-g".to_string(), "main.rs".to_string()];
        let inv = RustcInvocation::parse(&args).unwrap();
        let opts = DebugOptions::from_codegen(&inv.codegen, TargetTriple::X86_64Windows).unwrap();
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
}
