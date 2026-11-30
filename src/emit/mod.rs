//! # DP7a `emit` — Decoupled Diagonal Container Emission and Host Native JIT Domain
//!
//! Strictly enforces the diagonal design matrix $\mathbf{D_{emit}} = \text{diag}(pe, elf, macho, jit)$:
//! - Depends solely on `crate::core` and `crate::link` (never referencing `syntax`, `sema`, `mir`, `isa`, or `service`).
//! - The four backend submodules (`pe`, `elf`, `macho`, `jit`) remain mutually orthogonal with zero cross-imports.

pub mod elf;
pub mod jit;
pub mod macho;
pub mod pe;

use crate::core::TargetTriple;
use crate::link::{LinkedImage, Win64Import};
use std::fs;
use std::path::Path;

pub use elf::ElfEmitter;
pub use jit::{JitExecutor, JitRunner};
pub use macho::MachOEmitter;
pub use pe::PeEmitter;

/// Structural byte-level breakdown of an emitted standalone executable container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainerBreakdown {
    pub target: TargetTriple,
    pub header_bytes: usize,
    pub startup_stub_bytes: usize,
    pub text_section_raw: usize,
    pub idata_section_raw: usize,
    pub idata_payload_bytes: usize,
    pub rodata_bytes: usize,
    pub linkedit_bytes: usize,
    pub total_bytes: usize,
    pub active_imports: Vec<Win64Import>,
}

/// Computes the exact structural byte breakdown for `image` on its target container format.
pub fn inspect_container_breakdown(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
    match image.target {
        TargetTriple::X86_64Windows => PeEmitter::breakdown(image),
        TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => ElfEmitter::breakdown(image),
        TargetTriple::AArch64MacOS => MachOEmitter::breakdown(image),
    }
}

/// Standalone native executable binary image ready to be written to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedBinary {
    pub target: TargetTriple,
    pub bytes: Vec<u8>,
    pub entry_vaddr: u64,
}

impl EmittedBinary {
    /// Writes this binary image to `path` (automatically setting `0o755` permissions on Unix).
    #[inline]
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        write_binary_to_file(self, path)
    }
}

impl AsRef<[u8]> for EmittedBinary {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// Diagonal dispatcher packaging a relocated `LinkedImage` into the target OS executable container.
pub fn emit_binary(image: &LinkedImage, arg0: i32, arg1: i32) -> Result<EmittedBinary, String> {
    match image.target {
        TargetTriple::X86_64Windows => PeEmitter::emit(image, arg0, arg1),
        TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => {
            ElfEmitter::emit(image, arg0, arg1)
        }
        TargetTriple::AArch64MacOS => MachOEmitter::emit(image, arg0, arg1),
    }
}

/// Writes an emitted native binary image to disk and applies `rwxr-xr-x (0o755)` permissions on Unix.
pub fn write_binary_to_file(
    binary: &EmittedBinary,
    path: impl AsRef<Path>,
) -> Result<(), String> {
    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create parent directory `{}`: {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }

    fs::write(path_ref, &binary.bytes).map_err(|e| {
        format!(
            "Failed to write binary to `{}` ({} bytes): {}",
            path_ref.display(),
            binary.bytes.len(),
            e
        )
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(path_ref, perms).map_err(|e| {
            format!(
                "Failed to set executable permissions on `{}`: {}",
                path_ref.display(),
                e
            )
        })?;
    }

    Ok(())
}
