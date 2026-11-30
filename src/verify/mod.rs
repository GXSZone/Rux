//! # DP8 `verify` — Deterministic Four-Way Differential Fuzzing Engine
//!
//! Boundary invariant: depends strictly downward on `crate::core`, `crate::syntax`,
//! `crate::sema`, `crate::mir`, `crate::isa`, `crate::link`, and `crate::emit` with zero
//! external crate dependencies.
//!
//! Enforces bit-exact semantic equivalence across four independent execution substrates
//! for every deterministically synthesized high-pressure Rux test program:
//! `MirVm(O0) == MirVm(O2) == Arm64VerifierVm(O2) == HostJit(O2)` (both return code and `stdout`).

use crate::core::{IsaKind, OptLevel, TargetTriple};
use crate::emit::JitExecutor;
use crate::isa::aarch64::Arm64VerifierVm;
use crate::link::StaticLinker;
use crate::mir::regalloc::LinearScanRegAlloc;
use crate::mir::{MirLowerer, MirModule, MirVm};
use crate::sema::{populate_ast_view_masks, SemaAnalyzer, SemaDiagnostic};
use crate::syntax::{ParseError, PodParser};
use std::fmt::Write as _;

/// Configuration parameters driving a deterministic differential fuzzing campaign.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuzzConfig {
    pub cases: usize,
    pub seed: u64,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            cases: 100,
            seed: 0x5255_585F_4655_5A5A,
        }
    }
}

/// Aggregated telemetry and verification metrics collected across a fuzzing run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FuzzReport {
    pub cases_run: usize,
    pub total_mir_insts_o0: usize,
    pub total_mir_insts_o2: usize,
    pub total_x86_bytes: usize,
    pub total_arm64_bytes: usize,
    pub spill_functions_exercised: usize,
}

/// Deterministic SplitMix64-backed program synthesizer and four-way differential verifier.
pub struct DifferentialFuzzer {
    state: u64,
}

impl DifferentialFuzzer {
    /// Executes a full deterministic differential fuzzing suite under `config`.
    ///
    /// Fails fast on the first syntax, semantic, linking, decoding, JIT, or behavioral
    /// divergence between `MirVm(O0)`, `MirVm(O2)`, `Arm64VerifierVm(O2)`, and `JitExecutor(O2)`.
    pub fn run_suite(config: FuzzConfig) -> Result<FuzzReport, String> {
        let mut report = FuzzReport::default();

        for case_idx in 0..config.cases {
            let (src, arg0, arg1) = Self::generate_program(config.seed, case_idx);
            Self::verify_case(config.seed, case_idx, &src, arg0, arg1, &mut report)?;
            report.cases_run += 1;
        }

        Ok(report)
    }

    /// Deterministically synthesizes a standalone Rust test module and `(arg0, arg1)` input pair
    /// for `(seed, case_idx)`.
    ///
    /// Every generated module uses standard `.rs` syntax, is ownership-sound under Polonius NLL
    /// split-field and `impl` view-mask borrow checking, and is bounded in loop iteration count.
    pub fn generate_program(seed: u64, case_idx: usize) -> (String, i32, i32) {
        let mut fuzzer = Self::for_case(seed, case_idx);
        let arg0 = fuzzer.next_input_arg();
        let arg1 = fuzzer.next_input_arg();
        let profile = case_idx % 4;
        let src = fuzzer.synthesize_module(case_idx, profile, Some((arg0, arg1)), false);
        (src, arg0, arg1)
    }

    /// Deterministically synthesizes a parameterless `fn main()` standard `.rs` program suitable for
    /// direct `rustc` vs `rux` standalone binary golden equivalence testing.
    pub fn generate_standalone_rust(seed: u64, case_idx: usize) -> String {
        let mut fuzzer = Self::for_case(seed, case_idx);
        let arg0 = fuzzer.next_input_arg();
        let arg1 = fuzzer.next_input_arg();
        let profile = case_idx % 4;
        fuzzer.synthesize_module(case_idx, profile, Some((arg0, arg1)), true)
    }

    #[inline]
    fn for_case(seed: u64, case_idx: usize) -> Self {
        let idx_mix = (case_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let initial = seed ^ idx_mix ^ 0xD1B5_4A32_D192_ED03;
        let mut instance = Self { state: initial };
        let _ = instance.next_u64();
        instance
    }

    /// Advances the internal SplitMix64 state and returns the next 64-bit pseudorandom word.
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper_exclusive
        }
    }

    #[inline]
    fn next_range_i32(&mut self, low: i32, high_inclusive: i32) -> i32 {
        let span = (high_inclusive as i64 - low as i64 + 1).max(1) as u64;
        low + ((self.next_u64() % span) as i32)
    }

    fn next_input_arg(&mut self) -> i32 {
        match self.next_usize(8) {
            0 => 0,
            1 => 1,
            2 => -1,
            _ => self.next_range_i32(-50, 50),
        }
    }

    fn fmt_int(val: i32) -> String {
        if val < 0 {
            format!("({})", val)
        } else {
            val.to_string()
        }
    }

    fn next_const_expr(&mut self) -> String {
        Self::fmt_int(self.next_range_i32(-29, 31))
    }

    fn next_arith_op(&mut self, allow_div: bool) -> &'static str {
        let limit = if allow_div { 4 } else { 3 };
        match self.next_usize(limit) {
            0 => "+",
            1 => "-",
            2 => "*",
            _ => "/",
        }
    }

    fn next_cmp_op(&mut self) -> &'static str {
        match self.next_usize(6) {
            0 => "==",
            1 => "!=",
            2 => "<",
            3 => "<=",
            4 => ">",
            _ => ">=",
        }
    }

    fn next_ascii_bytes(&mut self, min_len: usize, max_len: usize) -> String {
        const ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz0123456789_+-:#";
        let span = max_len.saturating_sub(min_len) + 1;
        let len = min_len + self.next_usize(span);
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let idx = self.next_usize(ALPHABET.len());
            out.push(ALPHABET[idx] as char);
        }
        out
    }

    fn next_nonzero_divisor(&mut self, max_abs: i32) -> String {
        let mag = self.next_range_i32(2, max_abs.max(2));
        let val = if self.next_usize(2) == 0 { -mag } else { mag };
        Self::fmt_int(val)
    }

    fn next_linear_combo(&mut self, vars: &[&str]) -> String {
        let lhs = vars[self.next_usize(vars.len())];
        let rhs = vars[self.next_usize(vars.len())];
        let op1 = self.next_arith_op(false);
        if self.next_usize(3) == 0 {
            let div_rhs = self.next_nonzero_divisor(5);
            format!("(({} {} {}) / {})", lhs, op1, rhs, div_rhs)
        } else {
            let c = self.next_const_expr();
            let op2 = if op1 == "*" { "+" } else { self.next_arith_op(false) };
            format!("(({} {} {}) {} {})", lhs, op1, rhs, op2, c)
        }
    }

    fn synthesize_module(
        &mut self,
        case_idx: usize,
        profile: usize,
        baked_args: Option<(i32, i32)>,
        standalone_main: bool,
    ) -> String {
        let mut out = String::with_capacity(4608);

        let _ = writeln!(
            out,
            "// Deterministic standard Rust differential fuzz case #{} (profile {})",
            case_idx, profile
        );
        let _ = writeln!(
            out,
            "#[derive(Copy, Clone)]\nstruct Pair {{ x: i32, y: i32 }}\n"
        );
        let _ = writeln!(
            out,
            "trait FoldMetric {{\n    fn weighted(&self, k: i32) -> i32;\n}}\n"
        );
        let _ = writeln!(
            out,
            "impl Pair {{\n    fn sum(&self) -> i32 {{\n        self.x + self.y\n    }}\n    fn bump_y(&mut self, delta: i32) {{\n        self.y += delta;\n    }}\n}}\n"
        );
        let _ = writeln!(
            out,
            "impl FoldMetric for Pair {{\n    fn weighted(&self, k: i32) -> i32 {{\n        (self.x * k) + self.y\n    }}\n}}\n"
        );
        let _ = writeln!(
            out,
            "fn checked_step(x: i32, limit: i32) -> Result<i32, i32> {{\n    if x > limit {{\n        return Err(limit - x);\n    }}\n    Ok((x * 3) + 5)\n}}\n"
        );
        let _ = writeln!(
            out,
            "fn try_pair_step(a: i32, b: i32) -> Result<i32, i32> {{\n    let p0: i32 = checked_step(a & 31, 22)?;\n    let p1: i32 = checked_step(b & 15, 11)?;\n    Ok(p0 - p1)\n}}\n"
        );
        let _ = writeln!(
            out,
            "enum OpKind {{\n    Add(i32, i32),\n    Scale(i32),\n    Bias,\n}}\n"
        );

        self.emit_helper_calc(&mut out);
        if profile == 0 {
            self.emit_helper_leaf_spill(&mut out);
        } else {
            self.emit_helper_mix(&mut out);
        }

        self.emit_kernel_function(&mut out, case_idx, profile, standalone_main);
        if standalone_main {
            let (a0, a1) = baked_args.unwrap_or((7, -3));
            let _ = writeln!(out, "\nfn main() {{");
            let _ = writeln!(
                out,
                "    let res: i32 = fuzz_kernel({}, {});",
                Self::fmt_int(a0),
                Self::fmt_int(a1)
            );
            let _ = writeln!(out, "    println!(\"ret={{}}\", res);");
            let _ = writeln!(out, "}}");
        }
        out
    }

    fn emit_helper_calc(&mut self, out: &mut String) {
        let c0 = self.next_const_expr();
        let c1 = self.next_const_expr();
        let c2 = self.next_const_expr();
        let div_k = self.next_nonzero_divisor(4);
        let op0 = if self.next_usize(2) == 0 { "+" } else { "-" };
        let op1 = if self.next_usize(2) == 0 { "+" } else { "-" };
        let cmp0 = self.next_cmp_op();
        let cmp1 = self.next_cmp_op();
        let thr0 = self.next_const_expr();
        let thr1 = self.next_const_expr();

        let _ = writeln!(out, "fn helper_calc(u: i32, v: i32) -> i32 {{");
        let _ = writeln!(out, "    let mut h0: i32 = (u {} {}) + (v / {});", op0, c0, div_k);
        let _ = writeln!(out, "    let h1: i32 = (v {} {}) - u;", op1, c1);
        let _ = writeln!(out, "    if h0 {} {} {{", cmp0, thr0);
        let _ = writeln!(out, "        if h1 {} {} {{", cmp1, thr1);
        let _ = writeln!(out, "            h0 = h0 + h1 + {};", c2);
        let _ = writeln!(out, "        }} else {{");
        let _ = writeln!(out, "            h0 = h0 - h1;");
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "    }} else {{");
        let _ = writeln!(out, "        h0 = (h1 + {}) - (h0 / 2);", c2);
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "    return h0;");
        let _ = writeln!(out, "}}\n");
    }

    /// Synthesizes a call-free leaf helper with 12 simultaneously live locals (`s0..s11`),
    /// exceeding both the x86_64 (7) and AArch64 (10) leaf register pools.
    fn emit_helper_leaf_spill(&mut self, out: &mut String) {
        let c0 = self.next_const_expr();
        let c1 = self.next_const_expr();
        let _ = writeln!(out, "fn helper_aux(p: i32, q: i32) -> i32 {{");
        let _ = writeln!(out, "    let mut s0: i32 = p + {};", c0);
        let _ = writeln!(out, "    let mut s1: i32 = q - {};", c1);
        for i in 2..12 {
            let lhs = self.next_usize(i);
            let rhs = self.next_usize(i);
            let op = if i % 2 == 0 { "-" } else { "+" };
            let _ = writeln!(out, "    let s{}: i32 = s{} {} s{};", i, lhs, op, rhs);
        }
        let k = self.next_usize(6);
        let cmp = self.next_cmp_op();
        let _ = writeln!(out, "    if s{} {} s{} {{", k, cmp, k + 5);
        let _ = writeln!(out, "        s0 = s0 + s11;");
        let _ = writeln!(out, "    }} else {{");
        let _ = writeln!(out, "        s1 = s1 - s10;");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "    let fold_a: i32 = (s0 + s1) + (s2 - s3) + (s4 + s5);");
        let _ = writeln!(out, "    let fold_b: i32 = (s6 - s7) + (s8 + s9) + (s10 - s11);");
        let _ = writeln!(out, "    return fold_a + fold_b;");
        let _ = writeln!(out, "}}\n");
    }

    /// Synthesizes a 3-parameter helper exercising multi-argument ABI register passing
    /// (`Win64` vs `SysV64` vs `AAPCS64`).
    fn emit_helper_mix(&mut self, out: &mut String) {
        let c0 = self.next_const_expr();
        let op0 = if self.next_usize(2) == 0 { "+" } else { "-" };
        let cmp0 = self.next_cmp_op();
        let div_c = self.next_nonzero_divisor(5);

        let _ = writeln!(out, "fn helper_mix(p: i32, q: i32, r: i32) -> i32 {{");
        let _ = writeln!(out, "    let m0: i32 = (p {} q) + (r / {});", op0, div_c);
        let _ = writeln!(out, "    let res: i32 = if m0 {} {} {{ m0 - r }} else {{ m0 + p }};", cmp0, c0);
        let _ = writeln!(out, "    return res;");
        let _ = writeln!(out, "}}\n");
    }

    fn emit_kernel_function(
        &mut self,
        out: &mut String,
        case_idx: usize,
        profile: usize,
        standalone_main: bool,
    ) {
        const VARS: [&str; 16] = [
            "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
            "v13", "v14", "v15",
        ];

        let fn_name = if standalone_main { "fuzz_kernel" } else { "main" };
        let _ = writeln!(out, "fn {}(a: i32, b: i32) -> i32 {{", fn_name);

        // 1. High-pressure 16-variable live range cluster (`v0..v15`) spanning native calls.
        let c0 = self.next_const_expr();
        let c1 = self.next_const_expr();
        let _ = writeln!(out, "    let mut v0: i32 = a + {};", c0);
        let _ = writeln!(out, "    let mut v1: i32 = b - {};", c1);
        for i in 2..16 {
            let p = self.next_usize(i);
            let q = self.next_usize(i);
            let op = match (i + self.next_usize(3)) % 3 {
                0 => "+",
                1 => "-",
                _ if i < 7 => "*",
                _ => "^",
            };
            if op == "*" {
                let factor = Self::fmt_int(self.next_range_i32(-2, 2));
                let _ = writeln!(out, "    let mut v{}: i32 = (v{} * {}) + v{};", i, p, factor, q);
            } else {
                let _ = writeln!(out, "    let mut v{}: i32 = v{} {} v{};", i, p, op, q);
            }
        }

        let call_a = VARS[self.next_usize(16)];
        let call_b = VARS[self.next_usize(16)];
        let call_c = VARS[self.next_usize(16)];
        let _ = writeln!(out, "    let hc0: i32 = helper_calc({}, {});", call_a, call_b);
        if profile == 0 {
            let _ = writeln!(out, "    let hc1: i32 = helper_aux({}, {});", call_b, call_c);
        } else {
            let _ = writeln!(out, "    let hc1: i32 = helper_mix({}, {}, {});", call_a, call_b, call_c);
        }

        // Mutate selected live locals after calls, then fold all 16 locals so every `v0..v15`
        // remains genuinely live across both `call`/`bl` sites under O2 DCE and regalloc.
        let m_idx0 = self.next_usize(8);
        let m_idx1 = 8 + self.next_usize(8);
        let _ = writeln!(out, "    v{} = v{} + hc0;", m_idx0, m_idx0);
        let _ = writeln!(out, "    v{} = v{} - hc1;", m_idx1, m_idx1);
        let _ = writeln!(out, "    let mut acc: i32 = (v0 + v1) + (v2 - v3);");
        let _ = writeln!(out, "    acc = acc + (v4 - v5) + (v6 + v7);");
        let _ = writeln!(out, "    acc = acc + (v8 + v9) - (v10 - v11);");
        let _ = writeln!(out, "    acc = acc + (v12 - v13) + (v14 + v15);");

        // 2. Bounded `for` / `while` loop with nested `if/else` control flow.
        let loop_bound = self.next_range_i32(3, 9);
        let step_var = VARS[self.next_usize(16)];
        let cmp_loop = self.next_cmp_op();
        let cmp_thr = self.next_const_expr();
        let loop_c = self.next_const_expr();
        let _ = writeln!(out, "    for iter in 0..{} {{", loop_bound);
        let _ = writeln!(out, "        if (acc + iter) {} {} {{", cmp_loop, cmp_thr);
        if profile == 1 {
            let inner_v = VARS[self.next_usize(16)];
            let _ = writeln!(out, "            acc = acc + helper_calc(iter + {}, {});", loop_c, inner_v);
        } else {
            let _ = writeln!(out, "            acc = acc + {} + {};", step_var, loop_c);
        }
        let _ = writeln!(out, "        }} else if iter < 4 {{");
        let _ = writeln!(out, "            acc = acc - iter - 1;");
        let _ = writeln!(out, "        }} else {{");
        let _ = writeln!(out, "            acc = acc + (iter * 2);");
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "    }}");

        // 3. `struct Pair` construction, `impl Pair` methods, and NLL split-field mutable borrows.
        let sx_expr = self.next_linear_combo(&["a", "b", "hc0"]);
        let sy_expr = self.next_linear_combo(&["b", "hc1", "v0"]);
        let dx_var = VARS[self.next_usize(16)];
        let dy_var = VARS[self.next_usize(16)];
        let _ = writeln!(out, "    let mut st: Pair = Pair {{ x: {}, y: {} }};", sx_expr, sy_expr);
        let _ = writeln!(out, "    let rx0: &mut i32 = &mut st.x;");
        let _ = writeln!(out, "    let ry0: &mut i32 = &mut st.y;");
        let _ = writeln!(out, "    *rx0 = *rx0 + {};", dx_var);
        let _ = writeln!(out, "    *ry0 = *ry0 - {};", dy_var);
        if profile == 2 {
            // Exercise sequential NLL loan expiration followed by `impl` method calls.
            let extra_c = self.next_const_expr();
            let _ = writeln!(out, "    st.bump_y({});", extra_c);
            let _ = writeln!(out, "    let rx1: &mut i32 = &mut st.x;");
            let _ = writeln!(out, "    *rx1 = *rx1 + 3;");
        }
        let _ = writeln!(out, "    acc = acc + st.sum() + st.weighted(2);");
        let _ = writeln!(out, "    if let Ok(tp) = try_pair_step(v0, v1) {{");
        let _ = writeln!(out, "        acc += tp;");
        let _ = writeln!(out, "    }} else {{");
        let _ = writeln!(out, "        acc -= 9;");
        let _ = writeln!(out, "    }}");

        // 3b. Zero-CRT `Vec<i32>`, `for` over `&Vec`, and `while let Some` pop reduction.
        let v_init_a = self.next_const_expr();
        let v_init_b = self.next_const_expr();
        let _ = writeln!(out, "    let mut dyn_v: Vec<i32> = vec![{}, {}];", v_init_a, v_init_b);
        let _ = writeln!(out, "    dyn_v.push(st.x & 63);");
        let _ = writeln!(out, "    dyn_v[0] = dyn_v[0] + (dyn_v.len() as i32);");
        let _ = writeln!(out, "    for elem in &dyn_v {{");
        let _ = writeln!(out, "        acc += elem;");
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "    while let Some(popped) = dyn_v.pop() {{");
        let _ = writeln!(out, "        acc = acc ^ (popped & 127);");
        let _ = writeln!(out, "    }}");

        // 4. Tagged `enum OpKind` construction and exhaustive payload `match`.
        self.emit_enum_match_section(out, profile, &VARS);

        // 5. Read-only byte slice `&[u8]` (`b"..."`, `.len()`, and `bs[idx]` loads).
        self.emit_byte_slice_section(out, profile, loop_bound as usize);

        // 5b. Bitwise ALU (`&`, `|`, `^`, `<<`, `>>`, `%`), short-circuit `&&`/`||`, `break`/`continue`, and CTFE.
        let bw_a = VARS[self.next_usize(16)];
        let bw_b = VARS[self.next_usize(16)];
        let sh_amt = self.next_usize(4) + 1;
        let ctfe_u = self.next_range_i32(-15, 18);
        let ctfe_v = self.next_range_i32(-12, 14);
        let _ = writeln!(
            out,
            "    let bw_mix: i32 = (({} & 255) ^ ({} | 17)) + ((({} & 63) << {}) - ({} >> {})) + ({} % 7);",
            bw_a, bw_b, bw_a, sh_amt, bw_b, sh_amt, bw_a
        );
        let _ = writeln!(out, "    acc += bw_mix + helper_calc({}, {});", Self::fmt_int(ctfe_u), Self::fmt_int(ctfe_v));
        let _ = writeln!(out, "    let mut scan_k: i32 = 0;");
        let _ = writeln!(out, "    while scan_k < 8 {{");
        let _ = writeln!(out, "        scan_k += 1;");
        let _ = writeln!(out, "        if scan_k == 2 {{ continue; }}");
        let _ = writeln!(out, "        if scan_k >= 5 && (acc & 1) == 0 || scan_k == 7 {{ acc -= scan_k * 4; break; }}");
        let _ = writeln!(out, "        acc += scan_k;");
        let _ = writeln!(out, "    }}");

        // 6. Standard Rust `println!` output differential checkpoints.
        let print_var = VARS[self.next_usize(16)];
        let _ = writeln!(out, "    println!(\"rs_case_{}_p{}\");", case_idx, profile);
        let _ = writeln!(out, "    println!(\"{{}}\", acc + {});", print_var);
        let _ = writeln!(out, "    return acc;");
        let _ = writeln!(out, "}}");
    }

    fn emit_enum_match_section(&mut self, out: &mut String, profile: usize, vars: &[&str; 16]) {
        let e0 = vars[self.next_usize(16)];
        let e1 = vars[self.next_usize(16)];
        let scale_k = Self::fmt_int(self.next_range_i32(-5, 5));
        let bias_k = self.next_const_expr();

        let init_variant = match self.next_usize(3) {
            0 => format!("OpKind::Add({}, {})", e0, e1),
            1 => format!("OpKind::Scale({} + {})", e0, bias_k),
            _ => "OpKind::Bias".to_string(),
        };
        let _ = writeln!(out, "    let mut op_val: OpKind = {};", init_variant);

        if profile == 3 {
            let alt_cmp = self.next_cmp_op();
            let alt_thr = self.next_const_expr();
            let _ = writeln!(out, "    if acc {} {} {{", alt_cmp, alt_thr);
            let _ = writeln!(out, "        op_val = OpKind::Add(st.x, {});", bias_k);
            let _ = writeln!(out, "    }} else {{");
            let _ = writeln!(out, "        op_val = OpKind::Scale(st.y);");
            let _ = writeln!(out, "    }}");
        }

        let _ = writeln!(out, "    let matched: i32 = match op_val {{");
        let _ = writeln!(out, "        OpKind::Add(p0, p1) => (p0 + p1) - {},", bias_k);
        let _ = writeln!(out, "        OpKind::Scale(s0) => s0 * {},", scale_k);
        let _ = writeln!(out, "        OpKind::Bias => {},", bias_k);
        let _ = writeln!(out, "    }};");
        let _ = writeln!(out, "    acc = acc + matched;");
    }

    fn emit_byte_slice_section(&mut self, out: &mut String, profile: usize, min_len: usize) {
        let low = min_len.max(5);
        let raw_bytes = self.next_ascii_bytes(low, low + 6);
        let len = raw_bytes.len();
        let idx0 = self.next_usize(len);
        let idx1 = self.next_usize(len);
        let idx2 = self.next_usize(len);

        let _ = writeln!(out, "    let bs: &[u8] = b\"{}\";", raw_bytes);
        let _ = writeln!(out, "    let sub_bs: &[u8] = &bs[1..4];");
        let _ = writeln!(
            out,
            "    let blen: i32 = (bs.len() as i32) + (sub_bs.len() as i32) + (sub_bs[0] as i32);"
        );
        let _ = writeln!(
            out,
            "    let bsum: i32 = blen + (bs[{}] as i32) + (bs[{}] as i32) - (bs[{}] as i32);",
            idx0, idx1, idx2
        );
        let _ = writeln!(out, "    acc = acc + bsum;");

        if profile == 3 {
            let scan_limit = len.min(6);
            let _ = writeln!(out, "    for bi in 0..{} {{", scan_limit);
            let _ = writeln!(out, "        acc = acc + (bs[bi as usize] as i32);");
            let _ = writeln!(out, "    }}");
        }
    }

    fn verify_case(
        seed: u64,
        case_idx: usize,
        src: &str,
        arg0: i32,
        arg1: i32,
        report: &mut FuzzReport,
    ) -> Result<(), String> {
        let mut ast = PodParser::parse_module(src)
            .map_err(|errs| Self::format_parse_failure(seed, case_idx, &errs, src))?;
        populate_ast_view_masks(&mut ast);

        let sema = SemaAnalyzer::analyze(&ast);
        if !sema.is_ok() {
            return Err(Self::format_sema_failure(seed, case_idx, &sema.diagnostics, src));
        }

        let mir_o0 = MirLowerer::lower_module(&ast, OptLevel::O0);
        let mir_o2 = MirLowerer::lower_module(&ast, OptLevel::O2);

        report.total_mir_insts_o0 += Self::count_mir_insts(&mir_o0);
        report.total_mir_insts_o2 += Self::count_mir_insts(&mir_o2);
        report.spill_functions_exercised += Self::count_spilling_functions(&mir_o2);

        let stage_err = |stage: &str, err: String| {
            Self::format_stage_error(stage, seed, case_idx, arg0, arg1, &err, src)
        };

        // Lane 1: Authoritative MIR interpreter on unoptimized O0 IR.
        let (ret_mir_o0, out_mir_o0) = MirVm::execute(&mir_o0, &[arg0, arg1]);

        // Lane 2: Authoritative MIR interpreter on multi-pass optimized O2 IR.
        let (ret_mir_o2, out_mir_o2) = MirVm::execute(&mir_o2, &[arg0, arg1]);

        // Lane 3: Standalone AArch64 O2 machine-code image decoded bit-for-bit in `Arm64VerifierVm`.
        let arm64_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
            .map_err(|e| stage_err("StaticLinker::link_standalone(AArch64Linux, O2)", e))?;
        report.total_arm64_bytes += arm64_img.code.len();

        let (ret_arm64, out_arm64) =
            Arm64VerifierVm::execute_with_stdout(&arm64_img.code, arm64_img.entry_offset, arg0, arg1)
                .map_err(|e| stage_err("Arm64VerifierVm::execute_with_stdout(O2)", e))?;

        // Standalone x86_64 Windows O2 image linked to validate x86_64 encoding and track code size.
        let x64_win_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
            .map_err(|e| stage_err("StaticLinker::link_standalone(X86_64Windows, O2)", e))?;
        report.total_x86_bytes += x64_win_img.code.len();

        // Lane 4: Host native CPU W^X JIT O2 execution with live stdout callback capture.
        let jit_img = StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .map_err(|e| stage_err("StaticLinker::link_host_jit(O2)", e))?;
        let (ret_jit, out_jit, _elapsed) = JitExecutor::execute(&jit_img, arg0, arg1)
            .map_err(|e| stage_err("JitExecutor::execute(O2)", e))?;

        let ret_ok = ret_mir_o0 == ret_mir_o2 && ret_mir_o0 == ret_arm64 && ret_mir_o0 == ret_jit;
        let out_ok = out_mir_o0 == out_mir_o2 && out_mir_o0 == out_arm64 && out_mir_o0 == out_jit;

        if !ret_ok || !out_ok {
            let rets = [ret_mir_o0, ret_mir_o2, ret_arm64, ret_jit];
            let outs = [
                out_mir_o0.as_str(),
                out_mir_o2.as_str(),
                out_arm64.as_str(),
                out_jit.as_str(),
            ];
            return Err(Self::format_divergence(seed, case_idx, arg0, arg1, rets, outs, src));
        }

        Ok(())
    }

    #[inline]
    fn count_mir_insts(module: &MirModule) -> usize {
        module.functions.iter().map(|f| f.insts.len()).sum()
    }

    fn count_spilling_functions(module: &MirModule) -> usize {
        module
            .functions
            .iter()
            .filter(|mf| {
                let x64 = LinearScanRegAlloc::allocate(&mf.insts, IsaKind::X86_64);
                let arm64 = LinearScanRegAlloc::allocate(&mf.insts, IsaKind::AArch64);
                x64.spill_slots > 0 || arm64.spill_slots > 0
            })
            .count()
    }

    fn format_numbered_source(src: &str) -> String {
        let mut buf = String::with_capacity(src.len() + 256);
        for (idx, line) in src.lines().enumerate() {
            let _ = writeln!(buf, "{:4} | {}", idx + 1, line);
        }
        buf
    }

    fn format_parse_failure(seed: u64, case_idx: usize, errors: &[ParseError], src: &str) -> String {
        let mut msg = format!(
            "Differential fuzzing syntax failure at case #{} (seed=0x{:016X}):\n",
            case_idx, seed
        );
        for err in errors {
            let _ = writeln!(msg, "  - [{}..{}] {}", err.span.start, err.span.end, err.message);
        }
        let _ = writeln!(msg, "\n--- Synthesized Source ---\n{}", Self::format_numbered_source(src));
        msg
    }

    fn format_sema_failure(
        seed: u64,
        case_idx: usize,
        diagnostics: &[SemaDiagnostic],
        src: &str,
    ) -> String {
        let mut msg = format!(
            "Differential fuzzing semantic/borrow failure at case #{} (seed=0x{:016X}):\n",
            case_idx, seed
        );
        for diag in diagnostics {
            let _ = writeln!(
                msg,
                "  - {} [{}..{}]: {}",
                diag.code, diag.span.start, diag.span.end, diag.message
            );
        }
        let _ = writeln!(msg, "\n--- Synthesized Source ---\n{}", Self::format_numbered_source(src));
        msg
    }

    fn format_stage_error(
        stage: &str,
        seed: u64,
        case_idx: usize,
        arg0: i32,
        arg1: i32,
        err: &str,
        src: &str,
    ) -> String {
        format!(
            "Differential fuzzing backend error in `{}` at case #{} (seed=0x{:016X}, args=({}, {})):\n  {}\n\n--- Synthesized Source ---\n{}",
            stage,
            case_idx,
            seed,
            arg0,
            arg1,
            err,
            Self::format_numbered_source(src)
        )
    }

    fn format_divergence(
        seed: u64,
        case_idx: usize,
        arg0: i32,
        arg1: i32,
        rets: [i32; 4],
        outs: [&str; 4],
        src: &str,
    ) -> String {
        const LABELS: [&str; 4] = [
            "Lane 1 [MirVm @ O0]          ",
            "Lane 2 [MirVm @ O2]          ",
            "Lane 3 [Arm64VerifierVm @ O2]",
            "Lane 4 [Host Native JIT @ O2]",
        ];

        let mut msg = format!(
            "Four-way differential equivalence violation at case #{} (seed=0x{:016X}, arg0={}, arg1={}):\n",
            case_idx, seed, arg0, arg1
        );
        for i in 0..4 {
            let _ = writeln!(
                msg,
                "  {} -> ret = {} (0x{:08X}), stdout = {:?}",
                LABELS[i], rets[i], rets[i] as u32, outs[i]
            );
        }
        let _ = writeln!(msg, "\n--- Synthesized Source ---\n{}", Self::format_numbered_source(src));
        msg
    }
}

#[cfg(test)]
mod tests {
    use super::{DifferentialFuzzer, FuzzConfig};
    use crate::sema::SemaAnalyzer;
    use crate::syntax::PodParser;

    #[test]
    fn generator_is_deterministic_and_passes_frontend_verification() {
        let seed = FuzzConfig::default().seed;
        for idx in 0..8 {
            let first = DifferentialFuzzer::generate_program(seed, idx);
            let second = DifferentialFuzzer::generate_program(seed, idx);
            assert_eq!(first, second);

            let ast = PodParser::parse_module(&first.0).expect("synthesized program must parse");
            let sema = SemaAnalyzer::analyze(&ast);
            assert!(
                sema.is_ok(),
                "synthesized program failed sema at case {}: {:?}",
                idx,
                sema.diagnostics
            );
        }
    }

    #[test]
    fn four_way_differential_suite_converges_across_all_profiles() {
        let report = DifferentialFuzzer::run_suite(FuzzConfig {
            cases: 12,
            seed: FuzzConfig::default().seed,
        })
        .expect("four-way differential fuzz suite must converge");

        assert_eq!(report.cases_run, 12);
        assert!(report.total_mir_insts_o0 >= report.total_mir_insts_o2);
        assert!(report.total_x86_bytes > 0);
        assert!(report.total_arm64_bytes > 0);
        assert!(report.spill_functions_exercised >= 12);
    }
}
