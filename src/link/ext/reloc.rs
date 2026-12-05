//! Shared ISA and external COFF/ELF machine-code relocation patchers.
//!
//! Centralizes x86_64 and AArch64 instruction encoding patches for both native
//! Rux `ObjectCode` relocations and external `.obj`/`.o` section relocations.

use super::ExtRelocKind;
use crate::core::IsaKind;

/// Patches an x86_64 or AArch64 packed 32-bit `(rodata_off << 16) | len` byte-slice handle.
pub(in crate::link) fn patch_byte_slice_handle(
    code: &mut [u8],
    isa: IsaKind,
    patch_pos: usize,
    str_off: usize,
    str_len: usize,
) -> Result<(), String> {
    if str_off > 0xFFFF {
        return Err(format!(
            "Read-only string pool offset {} exceeds 16-bit slice handle limit (65535)",
            str_off
        ));
    }
    if str_len > 0xFFFF {
        return Err(format!(
            "Read-only string length {} exceeds 16-bit slice handle limit (65535)",
            str_len
        ));
    }

    match isa {
        IsaKind::X86_64 => {
            if patch_pos + 4 > code.len() {
                return Err(format!(
                    "x86_64 ByteSliceHandle relocation at {} exceeds code size {}",
                    patch_pos,
                    code.len()
                ));
            }
            let packed: u32 = (((str_off & 0xFFFF) << 16) | (str_len & 0xFFFF)) as u32;
            code[patch_pos..patch_pos + 4].copy_from_slice(&packed.to_le_bytes());
            Ok(())
        }
        IsaKind::AArch64 => {
            if patch_pos + 8 > code.len() {
                return Err(format!(
                    "AArch64 ByteSliceHandle movz/movk pair at {} exceeds code size {}",
                    patch_pos,
                    code.len()
                ));
            }
            let orig = u32::from_le_bytes([
                code[patch_pos],
                code[patch_pos + 1],
                code[patch_pos + 2],
                code[patch_pos + 3],
            ]);
            let rd = orig & 0x1F;
            let movz = 0x5280_0000 | (((str_len as u32) & 0xFFFF) << 5) | rd;
            let movk = 0x72A0_0000 | (((str_off as u32) & 0xFFFF) << 5) | rd;
            code[patch_pos..patch_pos + 4].copy_from_slice(&movz.to_le_bytes());
            code[patch_pos + 4..patch_pos + 8].copy_from_slice(&movk.to_le_bytes());
            Ok(())
        }
    }
}

/// Patches an x86_64 `CALL rel32` (`E8`) or AArch64 `BL imm26` (`0x94000000`).
pub(in crate::link) fn patch_call_reloc(
    code: &mut [u8],
    isa: IsaKind,
    call_pos: usize,
    target_off: usize,
) -> Result<(), String> {
    match isa {
        IsaKind::X86_64 => {
            if call_pos + 5 > code.len() {
                return Err(format!(
                    "x86_64 CALL relocation at {} exceeds code size {}",
                    call_pos,
                    code.len()
                ));
            }
            let rel64 = (target_off as i64) - ((call_pos + 5) as i64);
            let rel32 = i32::try_from(rel64)
                .map_err(|_| format!("x86_64 CALL rel32 displacement overflow: {}", rel64))?;
            code[call_pos] = 0xE8;
            code[call_pos + 1..call_pos + 5].copy_from_slice(&rel32.to_le_bytes());
            Ok(())
        }
        IsaKind::AArch64 => {
            if call_pos + 4 > code.len() {
                return Err(format!(
                    "AArch64 BL relocation at {} exceeds code size {}",
                    call_pos,
                    code.len()
                ));
            }
            let delta = (target_off as i64) - (call_pos as i64);
            if delta % 4 != 0 {
                return Err(format!(
                    "AArch64 BL target misalignment: call_pos={}, target_off={}",
                    call_pos, target_off
                ));
            }
            let rel_words = delta / 4;
            if !(-(1 << 25)..(1 << 25)).contains(&rel_words) {
                return Err(format!(
                    "AArch64 BL imm26 displacement overflow: {} words",
                    rel_words
                ));
            }
            let inst = 0x9400_0000 | (((rel_words as i32) as u32) & 0x03FF_FFFF);
            code[call_pos..call_pos + 4].copy_from_slice(&inst.to_le_bytes());
            Ok(())
        }
    }
}

/// Patches a PC-relative address load (`LEA [rip+disp32]` on x86_64, `ADR`/`ADRP+ADD` on AArch64).
pub(in crate::link) fn patch_pc_rel_addr(
    code: &mut [u8],
    isa: IsaKind,
    load_pos: usize,
    target_off: usize,
) -> Result<(), String> {
    match isa {
        IsaKind::X86_64 => {
            if load_pos + 7 > code.len() {
                return Err(format!(
                    "x86_64 LEA PC-relative relocation at {} exceeds code size {}",
                    load_pos,
                    code.len()
                ));
            }
            let disp64 = (target_off as i64) - ((load_pos + 7) as i64);
            let disp32 = i32::try_from(disp64).map_err(|_| {
                format!("x86_64 LEA RIP disp32 displacement overflow: {}", disp64)
            })?;
            code[load_pos + 3..load_pos + 7].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        IsaKind::AArch64 => {
            if load_pos + 4 > code.len() {
                return Err(format!(
                    "AArch64 ADR PC-relative relocation at {} exceeds code size {}",
                    load_pos,
                    code.len()
                ));
            }
            let orig = u32::from_le_bytes([
                code[load_pos],
                code[load_pos + 1],
                code[load_pos + 2],
                code[load_pos + 3],
            ]);
            let rd = orig & 0x1F;
            let delta = (target_off as i64) - (load_pos as i64);
            if (-(1 << 20)..(1 << 20)).contains(&delta) {
                let u = (delta as i32) as u32;
                let inst = 0x1000_0000 | ((u & 3) << 29) | (((u >> 2) & 0x7FFFF) << 5) | rd;
                code[load_pos..load_pos + 4].copy_from_slice(&inst.to_le_bytes());
                return Ok(());
            }
            if load_pos + 8 <= code.len() {
                let next_inst = u32::from_le_bytes([
                    code[load_pos + 4],
                    code[load_pos + 5],
                    code[load_pos + 6],
                    code[load_pos + 7],
                ]);
                let is_nop = next_inst == 0xD503_201F;
                let is_add_self =
                    (next_inst & 0xFFC0_03FF) == (0x9100_0000 | (rd << 5) | rd);
                if is_nop || is_add_self {
                    let pc_page = (load_pos as i64) >> 12;
                    let target_page = (target_off as i64) >> 12;
                    let page_delta = target_page - pc_page;
                    if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                        return Err(format!(
                            "AArch64 ADRP page displacement overflow: {} pages",
                            page_delta
                        ));
                    }
                    let pu = (page_delta as i32) as u32;
                    let adrp = 0x9000_0000
                        | ((pu & 3) << 29)
                        | (((pu >> 2) & 0x7FFFF) << 5)
                        | rd;
                    let imm12 = (target_off & 0xFFF) as u32;
                    let add = 0x9100_0000 | (imm12 << 10) | (rd << 5) | rd;
                    code[load_pos..load_pos + 4].copy_from_slice(&adrp.to_le_bytes());
                    code[load_pos + 4..load_pos + 8].copy_from_slice(&add.to_le_bytes());
                    return Ok(());
                }
            }
            Err(format!(
                "AArch64 ADR imm21 displacement overflow: {} bytes",
                delta
            ))
        }
    }
}

/// Patches a float constant pool reference (`disp32` on x86_64, `ADR`/`LDR literal` on AArch64).
pub(in crate::link) fn patch_float_const_reloc(
    code: &mut [u8],
    isa: IsaKind,
    call_pos: usize,
    addr_load_pos: Option<usize>,
    target_off: usize,
) -> Result<(), String> {
    let pos = addr_load_pos.unwrap_or(call_pos);
    match isa {
        IsaKind::X86_64 => {
            if pos + 4 > code.len() {
                return Err(format!(
                    "x86_64 FloatConst disp32 at {} exceeds code size {}",
                    pos,
                    code.len()
                ));
            }
            let disp64 = (target_off as i64) - ((pos + 4) as i64);
            let disp32 = i32::try_from(disp64).map_err(|_| {
                format!("x86_64 FloatConst RIP disp32 overflow: {}", disp64)
            })?;
            code[pos..pos + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        IsaKind::AArch64 => {
            if pos + 4 > code.len() {
                return Err(format!(
                    "AArch64 FloatConst instruction at {} exceeds code size {}",
                    pos,
                    code.len()
                ));
            }
            let orig = u32::from_le_bytes([
                code[pos],
                code[pos + 1],
                code[pos + 2],
                code[pos + 3],
            ]);
            if (orig & 0x9F00_0000) == 0x1000_0000 {
                patch_pc_rel_addr(code, isa, pos, target_off)
            } else if (orig & 0x3F00_0000) == 0x1C00_0000 {
                let delta = (target_off as i64) - (pos as i64);
                if delta % 4 != 0 {
                    return Err(format!(
                        "AArch64 LDR literal target misalignment: pos={}, target_off={}",
                        pos, target_off
                    ));
                }
                let words = delta / 4;
                if !(-(1 << 18)..(1 << 18)).contains(&words) {
                    return Err(format!(
                        "AArch64 LDR literal imm19 overflow: {} words",
                        words
                    ));
                }
                let patched = (orig & 0xFF00_001F) | ((((words as i32) as u32) & 0x7FFFF) << 5);
                code[pos..pos + 4].copy_from_slice(&patched.to_le_bytes());
                Ok(())
            } else {
                Err(format!(
                    "Unsupported AArch64 FloatConst instruction 0x{:08X} at {}",
                    orig, pos
                ))
            }
        }
    }
}

/// Applies an external COFF or ELF64 static relocation inside `buf` at virtual base `buf_vbase`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_ext_static_reloc(
    buf: &mut [u8],
    patch_off: usize,
    patch_vaddr: usize,
    kind: ExtRelocKind,
    sym_vaddr: usize,
    sym_sec_vbase: usize,
    sym_coff_sec_num: u16,
    addend: i64,
    is_coff: bool,
) -> Result<(), String> {
    let s = sym_vaddr as i64;
    let p = patch_vaddr as i64;
    let implicit_i32 = || -> Result<i64, String> {
        if !is_coff {
            return Ok(0);
        }
        let sl = buf
            .get(patch_off..patch_off + 4)
            .ok_or_else(|| format!("COFF reloc32 out of bounds at {}", patch_off))?;
        Ok(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]) as i64)
    };
    let implicit_i64 = || -> Result<i64, String> {
        if !is_coff {
            return Ok(0);
        }
        let sl = buf
            .get(patch_off..patch_off + 8)
            .ok_or_else(|| format!("COFF reloc64 out of bounds at {}", patch_off))?;
        Ok(i64::from_le_bytes([
            sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7],
        ]))
    };

    match kind {
        ExtRelocKind::Abs64 => {
            if patch_off + 8 > buf.len() {
                return Err(format!("Abs64 reloc at {} out of bounds", patch_off));
            }
            let val = s.wrapping_add(addend).wrapping_add(implicit_i64()?);
            buf[patch_off..patch_off + 8].copy_from_slice(&(val as u64).to_le_bytes());
            Ok(())
        }
        ExtRelocKind::Abs32 | ExtRelocKind::Addr32Nb => {
            if patch_off + 4 > buf.len() {
                return Err(format!("Abs32/Addr32Nb reloc at {} out of bounds", patch_off));
            }
            let val = s + addend + implicit_i32()?;
            let v32 = u32::try_from(val)
                .map_err(|_| format!("32-bit unsigned relocation overflow: {}", val))?;
            buf[patch_off..patch_off + 4].copy_from_slice(&v32.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::Abs32Signed => {
            if patch_off + 4 > buf.len() {
                return Err(format!("Abs32S reloc at {} out of bounds", patch_off));
            }
            let val = s + addend;
            let v32 = i32::try_from(val)
                .map_err(|_| format!("32-bit signed relocation overflow: {}", val))?;
            buf[patch_off..patch_off + 4].copy_from_slice(&v32.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::Prel32 | ExtRelocKind::X64Pc32 | ExtRelocKind::X64Plt32 => {
            if patch_off + 4 > buf.len() {
                return Err(format!("PC32/PLT32 reloc at {} out of bounds", patch_off));
            }
            let val = s + addend - p;
            let v32 = i32::try_from(val)
                .map_err(|_| format!("PC32/PLT32 displacement overflow: {}", val))?;
            buf[patch_off..patch_off + 4].copy_from_slice(&v32.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::Pc64 => {
            if patch_off + 8 > buf.len() {
                return Err(format!("PC64 reloc at {} out of bounds", patch_off));
            }
            let val = s
                .wrapping_add(addend)
                .wrapping_add(implicit_i64()?)
                .wrapping_sub(p);
            buf[patch_off..patch_off + 8].copy_from_slice(&(val as u64).to_le_bytes());
            Ok(())
        }
        ExtRelocKind::X64CoffRel32 { adjust } => {
            if patch_off + 4 > buf.len() {
                return Err(format!("COFF REL32 reloc at {} out of bounds", patch_off));
            }
            let next_rip = p + 4 + (adjust as i64);
            let val = s + implicit_i32()? - next_rip;
            let v32 = i32::try_from(val)
                .map_err(|_| format!("COFF REL32_{} displacement overflow: {}", adjust, val))?;
            buf[patch_off..patch_off + 4].copy_from_slice(&v32.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::CoffSecRel32 => {
            if patch_off + 4 > buf.len() {
                return Err(format!("COFF SECREL reloc at {} out of bounds", patch_off));
            }
            let sec_off = (s - (sym_sec_vbase as i64)) + implicit_i32()?;
            let v32 = u32::try_from(sec_off)
                .map_err(|_| format!("COFF SECREL overflow: {}", sec_off))?;
            buf[patch_off..patch_off + 4].copy_from_slice(&v32.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::CoffSectionIdx => {
            if patch_off + 2 > buf.len() {
                return Err(format!("COFF SECTION reloc at {} out of bounds", patch_off));
            }
            buf[patch_off..patch_off + 2].copy_from_slice(&sym_coff_sec_num.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::X64GotPcRel { .. } => {
            // Defined symbol relaxed `mov [rip+disp32]` (0x8B) -> `lea [rip+disp32]` (0x8D),
            // or `call [rip+disp32]` (FF 15) -> `nop; call rel32` (90 E8).
            if patch_off >= 2 && patch_off + 4 <= buf.len() {
                let op2 = buf[patch_off - 2];
                let op1 = buf[patch_off - 1];
                if op2 == 0x8B {
                    buf[patch_off - 2] = 0x8D;
                } else if op2 == 0xFF && op1 == 0x15 {
                    buf[patch_off - 2] = 0x90;
                    buf[patch_off - 1] = 0xE8;
                } else if op2 == 0xFF && op1 == 0x25 {
                    buf[patch_off - 2] = 0x90;
                    buf[patch_off - 1] = 0xE9;
                }
            }
            if patch_off + 4 > buf.len() {
                return Err(format!("GOTPCREL reloc at {} out of bounds", patch_off));
            }
            let val = s + addend - p;
            let v32 = i32::try_from(val)
                .map_err(|_| format!("GOTPCREL relaxed displacement overflow: {}", val))?;
            buf[patch_off..patch_off + 4].copy_from_slice(&v32.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::AArch64Call26 | ExtRelocKind::AArch64Jump26 => {
            if patch_off + 4 > buf.len() {
                return Err(format!("AArch64 CALL26/JUMP26 at {} out of bounds", patch_off));
            }
            let delta = s + addend - p;
            if delta % 4 != 0 {
                return Err(format!("AArch64 branch target misaligned: {}", delta));
            }
            let words = delta / 4;
            if !(-(1 << 25)..(1 << 25)).contains(&words) {
                return Err(format!("AArch64 imm26 overflow: {} words", words));
            }
            let orig = u32::from_le_bytes(buf[patch_off..patch_off + 4].try_into().unwrap());
            let final_inst = if (orig & 0x7C00_0000) == 0x1400_0000 {
                (orig & 0xFC00_0000) | (((words as i32) as u32) & 0x03FF_FFFF)
            } else if matches!(kind, ExtRelocKind::AArch64Call26) {
                0x9400_0000 | (((words as i32) as u32) & 0x03FF_FFFF)
            } else {
                0x1400_0000 | (((words as i32) as u32) & 0x03FF_FFFF)
            };
            buf[patch_off..patch_off + 4].copy_from_slice(&final_inst.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::AArch64AdrLo21 => {
            if patch_off + 4 > buf.len() {
                return Err(format!("AArch64 ADR_LO21 at {} out of bounds", patch_off));
            }
            let delta = s + addend - p;
            if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                return Err(format!("AArch64 ADR imm21 overflow: {}", delta));
            }
            let orig = u32::from_le_bytes(buf[patch_off..patch_off + 4].try_into().unwrap());
            let u = (delta as i32) as u32;
            let patched = (orig & 0x9F00_001F) | ((u & 3) << 29) | (((u >> 2) & 0x7FFFF) << 5);
            buf[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::AArch64AdrpPgHi21 | ExtRelocKind::AArch64AdrpGotPage => {
            if patch_off + 4 > buf.len() {
                return Err(format!("AArch64 ADRP at {} out of bounds", patch_off));
            }
            let target_page = (s + addend) >> 12;
            let pc_page = p >> 12;
            let page_delta = target_page - pc_page;
            if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                return Err(format!("AArch64 ADRP page delta overflow: {}", page_delta));
            }
            let orig = u32::from_le_bytes(buf[patch_off..patch_off + 4].try_into().unwrap());
            let pu = (page_delta as i32) as u32;
            let patched = (orig & 0x9F00_001F) | ((pu & 3) << 29) | (((pu >> 2) & 0x7FFFF) << 5);
            buf[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::AArch64AddLo12 => {
            if patch_off + 4 > buf.len() {
                return Err(format!("AArch64 ADD_LO12 at {} out of bounds", patch_off));
            }
            let orig = u32::from_le_bytes(buf[patch_off..patch_off + 4].try_into().unwrap());
            let imm12 = ((s + addend) as u32) & 0xFFF;
            let patched = (orig & 0xFFC0_03FF) | (imm12 << 10);
            buf[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        ExtRelocKind::AArch64LdstLo12 { shift } => {
            patch_a64_ldst_lo12(buf, patch_off, s, addend, shift)
        }
        ExtRelocKind::AArch64Ld64GotLo12 => {
            patch_a64_ldst_lo12(buf, patch_off, s, addend, 3)
        }
    }
}

fn patch_a64_ldst_lo12(
    buf: &mut [u8],
    patch_off: usize,
    s: i64,
    addend: i64,
    eff_shift: u8,
) -> Result<(), String> {
    if patch_off + 4 > buf.len() {
        return Err(format!("AArch64 LDST_LO12 at {} out of bounds", patch_off));
    }
    let orig = u32::from_le_bytes(buf[patch_off..patch_off + 4].try_into().unwrap());
    let imm12 = (((s + addend) as u32) & 0xFFF) >> eff_shift;
    let patched = (orig & 0xFFC0_03FF) | (imm12 << 10);
    buf[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
    Ok(())
}
