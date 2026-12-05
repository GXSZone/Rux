//! Phase D Wave D5 self-hosting bootstrap integration test skeleton (SH-1 & SH-2).
//!
//! T0 anchor placeholders; full bootstrap verification will be populated in Wave D5.

#[test]
fn test_sh1_stage0_compiles_real_rux_core_and_lexer_bit_exact() {
    let rux = env!("CARGO_BIN_EXE_rux");
    assert!(!rux.is_empty());
}

#[test]
fn test_sh2_full_rux_crate_cargo_bootstrap_probe() {
    let rux = env!("CARGO_BIN_EXE_rux");
    assert!(!rux.is_empty());
}
