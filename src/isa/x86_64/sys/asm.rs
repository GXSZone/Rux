//! Deterministic micro-assembler for `MirInst::InlineAsm` on `isa::x86_64`.

use super::super::enc::{
    emit_mov_reg_imm32, emit_mov_reg_imm64, emit_mov_rr32, emit_mov_rr64, emit_pop64, emit_push64,
    load_vreg_wide, store_vreg_wide, PhysReg, EAX, EBX, ECX, EDI, EDX, ESI, R10D, R11D, R12D,
    R13D, R14D, R15D, R8D, R9D,
};
use crate::core::cold_meta::AsmDir;
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use crate::mir::MirAsmSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedX64Reg {
    phys: PhysReg,
    bits: u8,
    low_rex_needed: bool,
}

fn parse_x64_reg(name: &str) -> Option<ParsedX64Reg> {
    let lower = name.trim().to_ascii_lowercase();
    let reg = match lower.as_str() {
        "rax" => ParsedX64Reg { phys: EAX, bits: 64, low_rex_needed: false },
        "eax" => ParsedX64Reg { phys: EAX, bits: 32, low_rex_needed: false },
        "ax" => ParsedX64Reg { phys: EAX, bits: 16, low_rex_needed: false },
        "al" => ParsedX64Reg { phys: EAX, bits: 8, low_rex_needed: false },
        "rcx" => ParsedX64Reg { phys: ECX, bits: 64, low_rex_needed: false },
        "ecx" => ParsedX64Reg { phys: ECX, bits: 32, low_rex_needed: false },
        "cx" => ParsedX64Reg { phys: ECX, bits: 16, low_rex_needed: false },
        "cl" => ParsedX64Reg { phys: ECX, bits: 8, low_rex_needed: false },
        "rdx" => ParsedX64Reg { phys: EDX, bits: 64, low_rex_needed: false },
        "edx" => ParsedX64Reg { phys: EDX, bits: 32, low_rex_needed: false },
        "dx" => ParsedX64Reg { phys: EDX, bits: 16, low_rex_needed: false },
        "dl" => ParsedX64Reg { phys: EDX, bits: 8, low_rex_needed: false },
        "rbx" => ParsedX64Reg { phys: EBX, bits: 64, low_rex_needed: false },
        "ebx" => ParsedX64Reg { phys: EBX, bits: 32, low_rex_needed: false },
        "bx" => ParsedX64Reg { phys: EBX, bits: 16, low_rex_needed: false },
        "bl" => ParsedX64Reg { phys: EBX, bits: 8, low_rex_needed: false },
        "rsi" => ParsedX64Reg { phys: ESI, bits: 64, low_rex_needed: true },
        "esi" => ParsedX64Reg { phys: ESI, bits: 32, low_rex_needed: true },
        "si" => ParsedX64Reg { phys: ESI, bits: 16, low_rex_needed: true },
        "sil" => ParsedX64Reg { phys: ESI, bits: 8, low_rex_needed: true },
        "rdi" => ParsedX64Reg { phys: EDI, bits: 64, low_rex_needed: true },
        "edi" => ParsedX64Reg { phys: EDI, bits: 32, low_rex_needed: true },
        "di" => ParsedX64Reg { phys: EDI, bits: 16, low_rex_needed: true },
        "dil" => ParsedX64Reg { phys: EDI, bits: 8, low_rex_needed: true },
        "r8" => ParsedX64Reg { phys: R8D, bits: 64, low_rex_needed: false },
        "r8d" => ParsedX64Reg { phys: R8D, bits: 32, low_rex_needed: false },
        "r9" => ParsedX64Reg { phys: R9D, bits: 64, low_rex_needed: false },
        "r9d" => ParsedX64Reg { phys: R9D, bits: 32, low_rex_needed: false },
        "r10" => ParsedX64Reg { phys: R10D, bits: 64, low_rex_needed: false },
        "r10d" => ParsedX64Reg { phys: R10D, bits: 32, low_rex_needed: false },
        "r11" => ParsedX64Reg { phys: R11D, bits: 64, low_rex_needed: false },
        "r11d" => ParsedX64Reg { phys: R11D, bits: 32, low_rex_needed: false },
        "r12" => ParsedX64Reg { phys: R12D, bits: 64, low_rex_needed: false },
        "r12d" => ParsedX64Reg { phys: R12D, bits: 32, low_rex_needed: false },
        "r13" => ParsedX64Reg { phys: R13D, bits: 64, low_rex_needed: false },
        "r13d" => ParsedX64Reg { phys: R13D, bits: 32, low_rex_needed: false },
        "r14" => ParsedX64Reg { phys: R14D, bits: 64, low_rex_needed: false },
        "r14d" => ParsedX64Reg { phys: R14D, bits: 32, low_rex_needed: false },
        "r15" => ParsedX64Reg { phys: R15D, bits: 64, low_rex_needed: false },
        "r15d" => ParsedX64Reg { phys: R15D, bits: 32, low_rex_needed: false },
        _ => return None,
    };
    Some(reg)
}

fn reg_name_for_bits(phys: PhysReg, bits: u8) -> &'static str {
    match (phys.ext, phys.hw, bits) {
        (false, 0, 64) => "rax",
        (false, 0, _) => "eax",
        (false, 1, 64) => "rcx",
        (false, 1, _) => "ecx",
        (false, 2, 64) => "rdx",
        (false, 2, _) => "edx",
        (false, 3, 64) => "rbx",
        (false, 3, _) => "ebx",
        (false, 6, 64) => "rsi",
        (false, 6, _) => "esi",
        (false, 7, 64) => "rdi",
        (false, 7, _) => "edi",
        (true, 0, 64) => "r8",
        (true, 0, _) => "r8d",
        (true, 1, 64) => "r9",
        (true, 1, _) => "r9d",
        (true, 2, 64) => "r10",
        (true, 2, _) => "r10d",
        (true, 3, 64) => "r11",
        (true, 3, _) => "r11d",
        (true, 4, 64) => "r12",
        (true, 4, _) => "r12d",
        (true, 5, 64) => "r13",
        (true, 5, _) => "r13d",
        (true, 6, 64) => "r14",
        (true, 6, _) => "r14d",
        (true, 7, 64) => "r15",
        (true, 7, _) => "r15d",
        _ => "rax",
    }
}

#[inline]
fn same_phys(a: PhysReg, b: PhysReg) -> bool {
    a.hw == b.hw && a.ext == b.ext
}

fn parse_imm(token: &str) -> Option<i64> {
    let s = token.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(neg_hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i64::from_str_radix(neg_hex, 16).ok().map(|v| -v)
    } else {
        s.parse::<i64>().ok()
    }
}

fn format_template_line(line: &str, bindings: &[(PhysReg, u8)]) -> Result<String, String> {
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
            let &(phys, default_bits) = bindings.get(idx).ok_or_else(|| {
                format!(
                    "inline asm placeholder `{{{}}}` out of range (operands={})",
                    idx,
                    bindings.len()
                )
            })?;
            let bits = match mod_str {
                None => default_bits,
                Some("e") => 32,
                Some("r") | Some("x") | Some("q") => 64,
                Some(other) => {
                    return Err(format!(
                        "unsupported inline asm operand modifier `:{}` in `{}`",
                        other, line
                    ));
                }
            };
            out.push_str(reg_name_for_bits(phys, bits));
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

fn emit_alu_rr(code: &mut Vec<u8>, opcode: u8, dst: ParsedX64Reg, src: ParsedX64Reg) {
    let bits = dst.bits.max(src.bits);
    let rex = (if bits == 64 { 0x08 } else { 0 })
        | (if src.phys.ext { 0x04 } else { 0 })
        | (if dst.phys.ext { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.push(opcode);
    code.push(0xC0 | (src.phys.hw << 3) | dst.phys.hw);
}

fn emit_alu_ri(
    code: &mut Vec<u8>,
    subop: u8,
    dst: ParsedX64Reg,
    imm: i64,
) -> Result<(), String> {
    let imm32 = i32::try_from(imm)
        .map_err(|_| format!("immediate `{}` exceeds 32-bit x86_64 ALU operand", imm))?;
    let rex = (if dst.bits == 64 { 0x08 } else { 0 }) | (if dst.phys.ext { 0x01 } else { 0 });
    if rex != 0 {
        code.push(0x40 | rex);
    }
    if let Ok(imm8) = i8::try_from(imm32) {
        code.extend_from_slice(&[0x83, 0xC0 | (subop << 3) | dst.phys.hw, imm8 as u8]);
    } else {
        code.extend_from_slice(&[0x81, 0xC0 | (subop << 3) | dst.phys.hw]);
        code.extend_from_slice(&imm32.to_le_bytes());
    }
    Ok(())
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
            code.push(0x90);
            return Ok(());
        }
        "pause" if rest.is_empty() => {
            code.extend_from_slice(&[0xF3, 0x90]);
            return Ok(());
        }
        "mfence" if rest.is_empty() => {
            code.extend_from_slice(&[0x0F, 0xAE, 0xF0]);
            return Ok(());
        }
        "lfence" if rest.is_empty() => {
            code.extend_from_slice(&[0x0F, 0xAE, 0xE8]);
            return Ok(());
        }
        "sfence" if rest.is_empty() => {
            code.extend_from_slice(&[0x0F, 0xAE, 0xF8]);
            return Ok(());
        }
        "rdtsc" if rest.is_empty() => {
            code.extend_from_slice(&[0x0F, 0x31]);
            return Ok(());
        }
        "mov" | "add" | "sub" | "xor" | "xchg" => {}
        _ => {
            return Err(format!(
                "unsupported x86_64 inline asm instruction `{}`",
                line
            ));
        }
    }

    let ops: Vec<&str> = rest.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    if ops.len() != 2 {
        return Err(format!(
            "x86_64 inline asm instruction `{}` expects 2 operands, got {}",
            line,
            ops.len()
        ));
    }

    let dst = parse_x64_reg(ops[0]).ok_or_else(|| {
        format!(
            "unsupported destination operand `{}` in x86_64 inline asm `{}`",
            ops[0], line
        )
    })?;
    if dst.low_rex_needed && dst.bits == 8 {
        return Err(format!(
            "8-bit SIL/DIL operand `{}` is unsupported in `{}`",
            ops[0], line
        ));
    }

    if let Some(src) = parse_x64_reg(ops[1]) {
        match mnemonic.as_str() {
            "mov" => {
                if dst.bits == 64 || src.bits == 64 {
                    emit_mov_rr64(code, dst.phys, src.phys);
                } else {
                    emit_mov_rr32(code, dst.phys, src.phys);
                }
            }
            "add" => emit_alu_rr(code, 0x01, dst, src),
            "sub" => emit_alu_rr(code, 0x29, dst, src),
            "xor" => emit_alu_rr(code, 0x31, dst, src),
            "xchg" => {
                let bits = dst.bits.max(src.bits);
                let rex = (if bits == 64 { 0x08 } else { 0 })
                    | (if src.phys.ext { 0x04 } else { 0 })
                    | (if dst.phys.ext { 0x01 } else { 0 });
                if rex != 0 {
                    code.push(0x40 | rex);
                }
                code.push(0x87);
                code.push(0xC0 | (src.phys.hw << 3) | dst.phys.hw);
            }
            _ => unreachable!(),
        }
        return Ok(());
    }

    if let Some(imm) = parse_imm(ops[1]) {
        match mnemonic.as_str() {
            "mov" => {
                if dst.bits == 64 {
                    emit_mov_reg_imm64(code, dst.phys, imm as u64);
                } else {
                    emit_mov_reg_imm32(code, dst.phys, imm as i32);
                }
            }
            "add" => emit_alu_ri(code, 0, dst, imm)?,
            "sub" => emit_alu_ri(code, 5, dst, imm)?,
            "xor" => emit_alu_ri(code, 6, dst, imm)?,
            "xchg" => {
                return Err(format!(
                    "xchg does not accept immediate operand `{}` in `{}`",
                    ops[1], line
                ));
            }
            _ => unreachable!(),
        }
        return Ok(());
    }

    Err(format!(
        "unsupported operand `{}` in x86_64 inline asm `{}`",
        ops[1], line
    ))
}

/// Emits x86-64 machine code for `MirInst::InlineAsm`.
pub(in crate::isa::x86_64) fn emit_inline_asm(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    cs_bytes: i32,
    spec: &MirAsmSpec,
) {
    const SCRATCH_CANDIDATES: [PhysReg; 7] = [EAX, ECX, EDX, ESI, EDI, R8D, R9D];

    let mut used_fixed: Vec<PhysReg> = spec
        .operands
        .iter()
        .filter_map(|op| op.fixed_reg.as_deref().and_then(parse_x64_reg).map(|r| r.phys))
        .collect();

    let mut bindings: Vec<(PhysReg, u8)> = Vec::with_capacity(spec.operands.len());
    for op in &spec.operands {
        if let Some(ref reg_name) = op.fixed_reg {
            let parsed = parse_x64_reg(reg_name).unwrap_or_else(|| {
                panic!(
                    "unsupported x86_64 fixed register `{}` in inline asm `{}`",
                    reg_name, spec.template
                )
            });
            bindings.push((parsed.phys, parsed.bits));
        } else {
            let phys = SCRATCH_CANDIDATES
                .iter()
                .copied()
                .find(|cand| !used_fixed.iter().any(|&u| same_phys(u, *cand)))
                .unwrap_or_else(|| {
                    panic!(
                        "exhausted x86_64 scratch registers for inline asm `{}`",
                        spec.template
                    )
                });
            used_fixed.push(phys);
            let bits = if plan.is_wide_vreg(op.vreg) { 64 } else { 32 };
            bindings.push((phys, bits));
        }
    }

    // Load all `in`/`inout` operands into their bound registers without clobbering pool/peer regs.
    let in_ops: Vec<(usize, u16, PhysReg)> = spec
        .operands
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op.dir, AsmDir::In | AsmDir::InOut))
        .map(|(idx, op)| (idx, op.vreg, bindings[idx].0))
        .collect();
    if in_ops.len() == 1 {
        load_vreg_wide(code, plan, pool, cs_bytes, in_ops[0].2, in_ops[0].1);
    } else if in_ops.len() > 1 {
        for &(_, vreg, _) in &in_ops {
            load_vreg_wide(code, plan, pool, cs_bytes, EAX, vreg);
            emit_push64(code, EAX);
        }
        for &(_, _, target_phys) in in_ops.iter().rev() {
            emit_pop64(code, target_phys);
        }
    }

    // Decode and emit each template statement separated by `\n` or `;`.
    for raw_line in spec.template.split(['\n', ';']) {
        let formatted = format_template_line(raw_line, &bindings).unwrap_or_else(|e| panic!("{}", e));
        encode_single_line(code, &formatted).unwrap_or_else(|e| panic!("{}", e));
    }

    // Store all `out`/`lateout`/`inout` operands back to their MIR virtual registers.
    let out_ops: Vec<(u16, PhysReg)> = spec
        .operands
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op.dir, AsmDir::Out | AsmDir::LateOut | AsmDir::InOut))
        .map(|(idx, op)| (op.vreg, bindings[idx].0))
        .collect();
    if out_ops.len() == 1 {
        let (vreg, src_phys) = out_ops[0];
        if same_phys(src_phys, EAX) {
            store_vreg_wide(code, plan, pool, cs_bytes, vreg, EAX);
        } else {
            if let RegLocation::Phys(idx) = plan.loc_of(vreg) {
                if plan.is_wide_vreg(vreg) {
                    emit_mov_rr64(code, pool[idx as usize], src_phys);
                } else {
                    emit_mov_rr32(code, pool[idx as usize], src_phys);
                }
            } else {
                store_vreg_wide(code, plan, pool, cs_bytes, vreg, src_phys);
            }
        }
    } else if out_ops.len() > 1 {
        for &(_, src_phys) in &out_ops {
            emit_push64(code, src_phys);
        }
        for &(vreg, _) in out_ops.iter().rev() {
            emit_pop64(code, EAX);
            store_vreg_wide(code, plan, pool, cs_bytes, vreg, EAX);
        }
    }
}
