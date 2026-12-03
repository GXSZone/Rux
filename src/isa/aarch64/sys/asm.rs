//! Deterministic micro-assembler for `MirInst::InlineAsm` on `isa::aarch64`.

use super::super::enc::{
    emit_load_imm_w, emit_load_imm_x, emit_sp_add, emit_sp_sub, enc_add_w_imm12, enc_add_w_reg,
    enc_add_x_imm12, enc_add_x_reg, enc_eor_w, enc_eor_x, enc_ldr_x_sp, enc_mov_w, enc_mov_x,
    enc_str_x_sp, enc_sub_w_imm12, enc_sub_w_reg, enc_sub_x_imm12, enc_sub_x_reg, phys_of,
    push_inst, read_vreg_into_64, write_vreg_from_64, SCRATCH0,
};
use crate::core::cold_meta::AsmDir;
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::MirAsmSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedA64Reg {
    hw: u8,
    is_64: bool,
    is_zr: bool,
}

fn parse_a64_reg(name: &str) -> Option<ParsedA64Reg> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "xzr" => Some(ParsedA64Reg { hw: 31, is_64: true, is_zr: true }),
        "wzr" => Some(ParsedA64Reg { hw: 31, is_64: false, is_zr: true }),
        "lr" => Some(ParsedA64Reg { hw: 30, is_64: true, is_zr: false }),
        _ => {
            let (is_64, rest) = if let Some(r) = lower.strip_prefix('x') {
                (true, r)
            } else if let Some(r) = lower.strip_prefix('w') {
                (false, r)
            } else {
                return None;
            };
            let idx = rest.parse::<u8>().ok()?;
            if idx <= 30 {
                Some(ParsedA64Reg { hw: idx, is_64, is_zr: false })
            } else {
                None
            }
        }
    }
}

fn format_a64_reg(hw: u8, is_64: bool) -> String {
    if hw >= 31 {
        if is_64 { "xzr".to_string() } else { "wzr".to_string() }
    } else if is_64 {
        format!("x{}", hw)
    } else {
        format!("w{}", hw)
    }
}

fn parse_imm(token: &str) -> Option<i64> {
    let s = token.trim().strip_prefix('#').unwrap_or(token.trim()).trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(neg_hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(neg_hex, 16).ok().map(|v| -v)
    } else {
        s.parse::<i64>().ok()
    }
}

fn format_template_line(line: &str, bindings: &[(u8, bool)]) -> Result<String, String> {
    let mut out = String::with_capacity(line.len() + 16);
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                out.push('{');
                i += 2;
                continue;
            }
            let Some(close_rel) = line[i + 1..].find('}') else {
                return Err(format!("unclosed '{{' in inline asm template `{}`", line));
            };
            let inner = &line[i + 1..i + 1 + close_rel];
            let (idx_str, mod_str) = match inner.split_once(':') {
                Some((a, b)) => (a.trim(), Some(b.trim())),
                None => (inner.trim(), None),
            };
            let idx = idx_str.parse::<usize>().map_err(|_| {
                format!(
                    "unresolved inline asm placeholder `{{{}}}` in `{}`",
                    inner, line
                )
            })?;
            let &(hw, default_64) = bindings.get(idx).ok_or_else(|| {
                format!(
                    "inline asm placeholder `{{{}}}` out of range (operands={})",
                    idx,
                    bindings.len()
                )
            })?;
            let is_64 = match mod_str {
                None => default_64,
                Some("w") => false,
                Some("x") | Some("r") => true,
                Some(other) => {
                    return Err(format!(
                        "unsupported inline asm operand modifier `:{}` in `{}`",
                        other, line
                    ));
                }
            };
            out.push_str(&format_a64_reg(hw, is_64));
            i += close_rel + 2;
        } else if bytes[i] == b'}' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                out.push('}');
                i += 2;
            } else {
                return Err(format!("stray '}}' in inline asm template `{}`", line));
            }
        } else {
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn encode_single_line(code: &mut Vec<u8>, raw_line: &str) -> Result<(), String> {
    let line = raw_line.split("//").next().unwrap_or("").trim();
    if line.is_empty() {
        return Ok(());
    }
    let mut parts = line.splitn(2, char::is_whitespace);
    let mnemonic = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim();

    match mnemonic.as_str() {
        "nop" if rest.is_empty() => {
            push_inst(code, 0xD503_201F);
            return Ok(());
        }
        "yield" if rest.is_empty() => {
            push_inst(code, 0xD503_203F);
            return Ok(());
        }
        "wfe" if rest.is_empty() => {
            push_inst(code, 0xD503_205F);
            return Ok(());
        }
        "wfi" if rest.is_empty() => {
            push_inst(code, 0xD503_207F);
            return Ok(());
        }
        "sev" if rest.is_empty() => {
            push_inst(code, 0xD503_209F);
            return Ok(());
        }
        "isb" if rest.is_empty() || rest.eq_ignore_ascii_case("sy") => {
            push_inst(code, 0xD503_3FDF);
            return Ok(());
        }
        "dmb" => {
            let inst = match rest.to_ascii_lowercase().as_str() {
                "ish" => 0xD503_3BBF,
                "ishld" => 0xD503_39BF,
                "ishst" => 0xD503_3ABF,
                "sy" => 0xD503_3FBF,
                _ => {
                    return Err(format!(
                        "unsupported AArch64 dmb barrier domain `{}` in `{}`",
                        rest, line
                    ));
                }
            };
            push_inst(code, inst);
            return Ok(());
        }
        "dsb" => {
            let inst = match rest.to_ascii_lowercase().as_str() {
                "sy" => 0xD503_3F9F,
                "ish" => 0xD503_3B9F,
                _ => {
                    return Err(format!(
                        "unsupported AArch64 dsb barrier domain `{}` in `{}`",
                        rest, line
                    ));
                }
            };
            push_inst(code, inst);
            return Ok(());
        }
        "mrs" => {
            let ops: Vec<&str> = rest.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
            if ops.len() != 2 || !ops[1].eq_ignore_ascii_case("cntvct_el0") {
                return Err(format!("unsupported AArch64 mrs instruction `{}`", line));
            }
            let rd = parse_a64_reg(ops[0]).filter(|r| r.is_64 && !r.is_zr).ok_or_else(|| {
                format!("mrs cntvct_el0 expects 64-bit x-register, got `{}`", ops[0])
            })?;
            push_inst(code, 0xD53B_E040 | (rd.hw as u32));
            return Ok(());
        }
        "mov" => {
            let ops: Vec<&str> = rest.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
            if ops.len() != 2 {
                return Err(format!("AArch64 mov expects 2 operands in `{}`", line));
            }
            let rd = parse_a64_reg(ops[0]).filter(|r| !r.is_zr).ok_or_else(|| {
                format!("invalid destination register `{}` in `{}`", ops[0], line)
            })?;
            if let Some(rm) = parse_a64_reg(ops[1]) {
                push_inst(
                    code,
                    if rd.is_64 {
                        enc_mov_x(rd.hw, rm.hw)
                    } else {
                        enc_mov_w(rd.hw, rm.hw)
                    },
                );
            } else if let Some(imm) = parse_imm(ops[1]) {
                if rd.is_64 {
                    emit_load_imm_x(code, rd.hw, imm);
                } else {
                    emit_load_imm_w(code, rd.hw, imm as i32);
                }
            } else {
                return Err(format!("unsupported mov source `{}` in `{}`", ops[1], line));
            }
            return Ok(());
        }
        "add" | "sub" | "eor" | "xor" => {
            let ops: Vec<&str> = rest.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
            if ops.len() != 2 && ops.len() != 3 {
                return Err(format!(
                    "AArch64 `{}` expects 2 or 3 operands in `{}`",
                    mnemonic, line
                ));
            }
            let rd = parse_a64_reg(ops[0]).filter(|r| !r.is_zr).ok_or_else(|| {
                format!("invalid destination register `{}` in `{}`", ops[0], line)
            })?;
            let (rn, op_src) = if ops.len() == 2 {
                (rd, ops[1])
            } else {
                let rn = parse_a64_reg(ops[1]).ok_or_else(|| {
                    format!("invalid source register `{}` in `{}`", ops[1], line)
                })?;
                (rn, ops[2])
            };
            if let Some(rm) = parse_a64_reg(op_src) {
                let inst = match (mnemonic.as_str(), rd.is_64) {
                    ("add", true) => enc_add_x_reg(rd.hw, rn.hw, rm.hw),
                    ("add", false) => enc_add_w_reg(rd.hw, rn.hw, rm.hw),
                    ("sub", true) => enc_sub_x_reg(rd.hw, rn.hw, rm.hw),
                    ("sub", false) => enc_sub_w_reg(rd.hw, rn.hw, rm.hw),
                    ("eor" | "xor", true) => enc_eor_x(rd.hw, rn.hw, rm.hw),
                    ("eor" | "xor", false) => enc_eor_w(rd.hw, rn.hw, rm.hw),
                    _ => unreachable!(),
                };
                push_inst(code, inst);
                return Ok(());
            } else if let Some(imm) = parse_imm(op_src) {
                if (mnemonic == "add" || mnemonic == "sub") && (0..4096).contains(&imm) {
                    let inst = match (mnemonic.as_str(), rd.is_64) {
                        ("add", true) => enc_add_x_imm12(rd.hw, rn.hw, imm as u16),
                        ("add", false) => enc_add_w_imm12(rd.hw, rn.hw, imm as u16),
                        ("sub", true) => enc_sub_x_imm12(rd.hw, rn.hw, imm as u16),
                        ("sub", false) => enc_sub_w_imm12(rd.hw, rn.hw, imm as u16),
                        _ => unreachable!(),
                    };
                    push_inst(code, inst);
                    return Ok(());
                }
                return Err(format!(
                    "unsupported immediate `{}` for AArch64 `{}` in `{}`",
                    op_src, mnemonic, line
                ));
            }
            return Err(format!(
                "unsupported operand `{}` in AArch64 inline asm `{}`",
                op_src, line
            ));
        }
        _ => {}
    }

    Err(format!(
        "unsupported AArch64 inline asm instruction `{}`",
        line
    ))
}

/// Emits AArch64 machine code for `MirInst::InlineAsm`.
pub(in super::super) fn emit_inline_asm(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[(u8, bool)],
    spill_word_base: usize,
    spec: &MirAsmSpec,
) {
    const SCRATCH_CANDIDATES: [u8; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 17];

    let mut used_hw: Vec<u8> = spec
        .operands
        .iter()
        .filter_map(|op| op.fixed_reg.as_deref().and_then(parse_a64_reg).map(|r| r.hw))
        .collect();

    let mut bindings: Vec<(u8, bool)> = Vec::with_capacity(spec.operands.len());
    for op in &spec.operands {
        if let Some(ref reg_name) = op.fixed_reg {
            let parsed = parse_a64_reg(reg_name).unwrap_or_else(|| {
                panic!(
                    "unsupported AArch64 fixed register `{}` in inline asm `{}`",
                    reg_name, spec.template
                )
            });
            bindings.push((parsed.hw, parsed.is_64));
        } else {
            let hw = SCRATCH_CANDIDATES
                .iter()
                .copied()
                .find(|c| !used_hw.contains(c))
                .unwrap_or_else(|| {
                    panic!(
                        "exhausted AArch64 scratch registers for inline asm `{}`",
                        spec.template
                    )
                });
            used_hw.push(hw);
            bindings.push((hw, plan.is_wide_vreg(op.vreg)));
        }
    }

    // Load `in` / `inout` operands into their bound registers safely via a temporary aligned stack area when needed.
    let in_ops: Vec<(u16, u8)> = spec
        .operands
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op.dir, AsmDir::In | AsmDir::InOut))
        .map(|(idx, op)| (op.vreg, bindings[idx].0))
        .collect();
    if in_ops.len() == 1 {
        read_vreg_into_64(code, plan, pool, spill_word_base, in_ops[0].0, in_ops[0].1);
    } else if in_ops.len() > 1 {
        let frame = ((in_ops.len() * 8) + 15) & !15;
        let shifted_spill_base = spill_word_base + frame / 4;
        emit_sp_sub(code, frame);
        for (i, &(vreg, _)) in in_ops.iter().enumerate() {
            read_vreg_into_64(code, plan, pool, shifted_spill_base, vreg, SCRATCH0);
            push_inst(code, enc_str_x_sp(SCRATCH0, i as u16));
        }
        for (i, &(_, dst_hw)) in in_ops.iter().enumerate() {
            push_inst(code, enc_ldr_x_sp(dst_hw, i as u16));
        }
        emit_sp_add(code, frame);
    }

    for raw_line in spec.template.split(['\n', ';']) {
        let formatted = format_template_line(raw_line, &bindings).unwrap_or_else(|e| panic!("{}", e));
        encode_single_line(code, &formatted).unwrap_or_else(|e| panic!("{}", e));
    }

    let out_ops: Vec<(u16, u8)> = spec
        .operands
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op.dir, AsmDir::Out | AsmDir::LateOut | AsmDir::InOut))
        .map(|(idx, op)| (op.vreg, bindings[idx].0))
        .collect();
    if out_ops.len() == 1 {
        let (vreg, src_hw) = out_ops[0];
        if let RegLocation::Phys(idx) = plan.loc_of(vreg) {
            let dst_hw = phys_of(pool, idx);
            if dst_hw != src_hw {
                push_inst(
                    code,
                    if plan.is_wide_vreg(vreg) {
                        enc_mov_x(dst_hw, src_hw)
                    } else {
                        enc_mov_w(dst_hw, src_hw)
                    },
                );
            }
        } else {
            write_vreg_from_64(code, plan, pool, spill_word_base, vreg, src_hw);
        }
    } else if out_ops.len() > 1 {
        let frame = ((out_ops.len() * 8) + 15) & !15;
        let shifted_spill_base = spill_word_base + frame / 4;
        emit_sp_sub(code, frame);
        for (i, &(_, src_hw)) in out_ops.iter().enumerate() {
            push_inst(code, enc_str_x_sp(src_hw, i as u16));
        }
        for (i, &(vreg, _)) in out_ops.iter().enumerate() {
            push_inst(code, enc_ldr_x_sp(SCRATCH0, i as u16));
            write_vreg_from_64(code, plan, pool, shifted_spill_base, vreg, SCRATCH0);
        }
        emit_sp_add(code, frame);
    }
}
