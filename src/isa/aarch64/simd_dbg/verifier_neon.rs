//! NEON instruction decode/execute helpers for `Arm64VerifierVm`.

/// Returns `true` if 32-bit `word` was handled as an A64 Advanced SIMD / NEON instruction.
#[allow(dead_code)]
pub(in crate::isa::aarch64) fn try_step_neon(
    _word: u32,
    _xregs: &mut [u64; 32],
    _vregs: &mut [[u8; 16]; 32],
    _mem: &mut [u8],
) -> Result<bool, String> {
    Ok(false)
}
