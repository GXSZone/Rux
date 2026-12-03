//! VFP floating-point (`f32`/`f64`) execution semantics for `Arm64VerifierVm`.

use std::cmp::Ordering;

/// Minimal host interface implemented by the AArch64 verifier CPU so `verifier_fp`
/// depends on no sibling module.
pub(in super::super) trait FpVmHost {
    fn pc(&self) -> usize;
    fn advance_pc(&mut self);
    fn read_x_zr(&self, reg: u8) -> u64;
    fn write_x_zr(&mut self, reg: u8, val: u64);
    fn read_w_zr(&self, reg: u8) -> u32;
    fn write_w_zr(&mut self, reg: u8, val: u32);
    fn read_x_sp(&self, reg: u8) -> u64;
    fn write_x_sp(&mut self, reg: u8, val: u64);
    fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool);
    fn mem_read(&self, addr: u64, size: usize) -> Result<u64, String>;
    fn mem_write(&mut self, addr: u64, size: usize, val: u64) -> Result<(), String>;
    fn read_d_reg(&self, reg: u8) -> u64;
    fn write_d_reg(&mut self, reg: u8, val: u64);
}

#[inline(always)]
fn sign_extend_bits(val: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val << shift) as i64) >> shift
}

#[inline(always)]
fn extend_reg_bits(val: u64, option: u32, shift: u32) -> u64 {
    let ext = match option & 7 {
        0 => (val as u8) as u64,
        1 => (val as u16) as u64,
        2 => (val as u32) as u64,
        3 => val,
        4 => ((val as i8) as i64) as u64,
        5 => ((val as i16) as i64) as u64,
        6 => ((val as i32) as i64) as u64,
        _ => val,
    };
    ext << shift.min(4)
}

#[inline(always)]
fn read_s_bits<H: FpVmHost>(host: &H, reg: u8) -> u32 {
    host.read_d_reg(reg & 0x1F) as u32
}

#[inline(always)]
fn write_s_bits<H: FpVmHost>(host: &mut H, reg: u8, bits: u32) {
    host.write_d_reg(reg & 0x1F, bits as u64);
}

#[inline(always)]
fn read_f32<H: FpVmHost>(host: &H, reg: u8) -> f32 {
    f32::from_bits(read_s_bits(host, reg))
}

#[inline(always)]
fn write_f32<H: FpVmHost>(host: &mut H, reg: u8, val: f32) {
    write_s_bits(host, reg, val.to_bits());
}

#[inline(always)]
fn read_f64<H: FpVmHost>(host: &H, reg: u8) -> f64 {
    f64::from_bits(host.read_d_reg(reg & 0x1F))
}

#[inline(always)]
fn write_f64<H: FpVmHost>(host: &mut H, reg: u8, val: f64) {
    host.write_d_reg(reg & 0x1F, val.to_bits());
}

fn set_fp_cmp_flags<H: FpVmHost>(host: &mut H, ord: Option<Ordering>) {
    match ord {
        Some(Ordering::Less) => host.set_nzcv(true, false, false, false),
        Some(Ordering::Equal) => host.set_nzcv(false, true, true, false),
        Some(Ordering::Greater) => host.set_nzcv(false, false, true, false),
        // Unordered (NaN): NZCV = 0011.
        None => host.set_nzcv(false, false, true, true),
    }
}

/// Decodes and executes a VFP / SIMD scalar FP instruction against `host`.
/// Returns `Ok(true)` if handled (advancing `pc`), or `Ok(false)` otherwise.
pub(in super::super) fn step_fp_inst<H: FpVmHost>(host: &mut H, inst: u32) -> Result<bool, String> {
    let pc = host.pc();

    // 1. FP Load/Store Pair: STP / LDP (S/D)
    if (inst & 0x3E00_0000) == 0x2C00_0000 {
        let opc = (inst >> 30) & 0x3;
        let mode = (inst >> 23) & 0x7;
        let is_load = ((inst >> 22) & 1) != 0;
        let rt2 = ((inst >> 10) & 0x1F) as u8;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rt = (inst & 0x1F) as u8;

        let scale = match opc {
            0 => 4usize,
            1 => 8usize,
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FP LDP/STP opc={} at 0x{:X}",
                    opc, pc
                ));
            }
        };
        let offset = sign_extend_bits(((inst >> 15) & 0x7F) as u64, 7) * (scale as i64);
        let base = host.read_x_sp(rn);
        let addr = match mode {
            1 => base,
            2 | 3 => (base as i64).wrapping_add(offset) as u64,
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FP LDP/STP mode at 0x{:X}: 0x{:08X}",
                    pc, inst
                ));
            }
        };
        if is_load {
            let v1 = host.mem_read(addr, scale)?;
            let v2 = host.mem_read(addr.wrapping_add(scale as u64), scale)?;
            if scale == 8 {
                host.write_d_reg(rt, v1);
                host.write_d_reg(rt2, v2);
            } else {
                write_s_bits(host, rt, v1 as u32);
                write_s_bits(host, rt2, v2 as u32);
            }
        } else if scale == 8 {
            host.mem_write(addr, 8, host.read_d_reg(rt))?;
            host.mem_write(addr.wrapping_add(8), 8, host.read_d_reg(rt2))?;
        } else {
            host.mem_write(addr, 4, read_s_bits(host, rt) as u64)?;
            host.mem_write(addr.wrapping_add(4), 4, read_s_bits(host, rt2) as u64)?;
        }
        if mode == 1 || mode == 3 {
            host.write_x_sp(rn, (base as i64).wrapping_add(offset) as u64);
        }
        host.advance_pc();
        return Ok(true);
    }

    // 2. FP Load/Store Register (unsigned imm12, reg-offset, unscaled/pre/post imm9)
    if (inst & 0x3E00_0000) == 0x3C00_0000 {
        let size_code = (inst >> 30) & 0x3;
        let opc = (inst >> 22) & 0x3;
        let byte_size = match size_code {
            2 => 4usize,
            3 => 8usize,
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FP load/store size={} opc={} at 0x{:X}",
                    size_code, opc, pc
                ));
            }
        };
        if (opc & 2) != 0 {
            return Err(format!(
                "Arm64VerifierVm: unsupported 128-bit FP load/store at 0x{:X}: 0x{:08X}",
                pc, inst
            ));
        }
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rt = (inst & 0x1F) as u8;
        let base = host.read_x_sp(rn);
        let mut writeback: Option<u64> = None;

        let addr = if ((inst >> 24) & 1) != 0 {
            base.wrapping_add((((inst >> 10) & 0x0FFF) as u64) * (byte_size as u64))
        } else if ((inst >> 21) & 1) != 0 && ((inst >> 10) & 0x3) == 0x2 {
            let rm = ((inst >> 16) & 0x1F) as u8;
            let shift = if ((inst >> 12) & 1) != 0 {
                size_code
            } else {
                0
            };
            base.wrapping_add(extend_reg_bits(host.read_x_zr(rm), (inst >> 13) & 0x7, shift))
        } else {
            let simm = sign_extend_bits(((inst >> 12) & 0x1FF) as u64, 9);
            let computed = (base as i64).wrapping_add(simm) as u64;
            match (inst >> 10) & 0x3 {
                0 => computed,
                1 => {
                    writeback = Some(computed);
                    base
                }
                3 => {
                    writeback = Some(computed);
                    computed
                }
                _ => {
                    return Err(format!(
                        "Arm64VerifierVm: invalid FP load/store mode at 0x{:X}: 0x{:08X}",
                        pc, inst
                    ));
                }
            }
        };

        if opc == 0 {
            let val = if byte_size == 8 {
                host.read_d_reg(rt)
            } else {
                read_s_bits(host, rt) as u64
            };
            host.mem_write(addr, byte_size, val)?;
        } else {
            let raw = host.mem_read(addr, byte_size)?;
            if byte_size == 8 {
                host.write_d_reg(rt, raw);
            } else {
                write_s_bits(host, rt, raw as u32);
            }
        }
        if let Some(wb) = writeback {
            host.write_x_sp(rn, wb);
        }
        host.advance_pc();
        return Ok(true);
    }

    // 3. FP Data-Processing (1-source): FMOV / FABS / FNEG / FSQRT / FCVT / FRINT*
    if (inst & 0x5F20_7C00) == 0x1E20_4000 {
        let ftype = (inst >> 22) & 0x3;
        let opcode = (inst >> 15) & 0x3F;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rd = (inst & 0x1F) as u8;

        match (ftype, opcode) {
            (0, 0x00) => write_s_bits(host, rd, read_s_bits(host, rn)),
            (1, 0x00) => host.write_d_reg(rd, host.read_d_reg(rn)),
            (0, 0x01) => write_s_bits(host, rd, read_s_bits(host, rn) & 0x7FFF_FFFF),
            (1, 0x01) => host.write_d_reg(rd, host.read_d_reg(rn) & 0x7FFF_FFFF_FFFF_FFFF),
            (0, 0x02) => write_s_bits(host, rd, read_s_bits(host, rn) ^ 0x8000_0000),
            (1, 0x02) => host.write_d_reg(rd, host.read_d_reg(rn) ^ 0x8000_0000_0000_0000),
            (0, 0x03) => write_f32(host, rd, read_f32(host, rn).sqrt()),
            (1, 0x03) => write_f64(host, rd, read_f64(host, rn).sqrt()),
            (0, 0x05) => write_f64(host, rd, read_f32(host, rn) as f64),
            (1, 0x04) => write_f32(host, rd, read_f64(host, rn) as f32),
            (0, 0x08) => write_f32(host, rd, read_f32(host, rn).round_ties_even()),
            (1, 0x08) => write_f64(host, rd, read_f64(host, rn).round_ties_even()),
            (0, 0x09) => write_f32(host, rd, read_f32(host, rn).ceil()),
            (1, 0x09) => write_f64(host, rd, read_f64(host, rn).ceil()),
            (0, 0x0A) => write_f32(host, rd, read_f32(host, rn).floor()),
            (1, 0x0A) => write_f64(host, rd, read_f64(host, rn).floor()),
            (0, 0x0B) => write_f32(host, rd, read_f32(host, rn).trunc()),
            (1, 0x0B) => write_f64(host, rd, read_f64(host, rn).trunc()),
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FP 1-src op (ftype={}, op=0x{:X}) at 0x{:X}",
                    ftype, opcode, pc
                ));
            }
        }
        host.advance_pc();
        return Ok(true);
    }

    // 4. FP Compare: FCMP Sn/Dn, Sm/Dm | FCMP Sn/Dn, #0.0
    if (inst & 0x5F20_3C00) == 0x1E20_2000 {
        let ftype = (inst >> 22) & 0x3;
        let rm = ((inst >> 16) & 0x1F) as u8;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let cmp_zero = ((inst >> 3) & 1) != 0;
        match ftype {
            0 => {
                let a = read_f32(host, rn);
                let b = if cmp_zero { 0.0f32 } else { read_f32(host, rm) };
                set_fp_cmp_flags(host, a.partial_cmp(&b));
            }
            1 => {
                let a = read_f64(host, rn);
                let b = if cmp_zero { 0.0f64 } else { read_f64(host, rm) };
                set_fp_cmp_flags(host, a.partial_cmp(&b));
            }
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FCMP ftype={} at 0x{:X}",
                    ftype, pc
                ));
            }
        }
        host.advance_pc();
        return Ok(true);
    }

    // 5. FP Data-Processing (2-source): FMUL / FDIV / FADD / FSUB / FMAX / FMIN / FNMUL
    if (inst & 0x5F20_0C00) == 0x1E20_0800 {
        let ftype = (inst >> 22) & 0x3;
        let rm = ((inst >> 16) & 0x1F) as u8;
        let opcode = (inst >> 12) & 0xF;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rd = (inst & 0x1F) as u8;

        match ftype {
            0 => {
                let (a, b) = (read_f32(host, rn), read_f32(host, rm));
                let r = match opcode {
                    0 => a * b,
                    1 => a / b,
                    2 => a + b,
                    3 => a - b,
                    4 => a.max(b),
                    5 => a.min(b),
                    8 => -(a * b),
                    _ => {
                        return Err(format!(
                            "Arm64VerifierVm: unsupported f32 2-src op={} at 0x{:X}",
                            opcode, pc
                        ));
                    }
                };
                write_f32(host, rd, r);
            }
            1 => {
                let (a, b) = (read_f64(host, rn), read_f64(host, rm));
                let r = match opcode {
                    0 => a * b,
                    1 => a / b,
                    2 => a + b,
                    3 => a - b,
                    4 => a.max(b),
                    5 => a.min(b),
                    8 => -(a * b),
                    _ => {
                        return Err(format!(
                            "Arm64VerifierVm: unsupported f64 2-src op={} at 0x{:X}",
                            opcode, pc
                        ));
                    }
                };
                write_f64(host, rd, r);
            }
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FP 2-src ftype={} at 0x{:X}",
                    ftype, pc
                ));
            }
        }
        host.advance_pc();
        return Ok(true);
    }

    // 6. FP <-> Integer Conversions & Bit-Transfers: SCVTF / UCVTF / FCVTZS / FCVTZU / FMOV
    if (inst & 0x5F20_FC00) == 0x1E20_0000 {
        let sf = (inst >> 31) & 1;
        let ftype = (inst >> 22) & 0x3;
        let rmode = (inst >> 19) & 0x3;
        let opcode = (inst >> 16) & 0x7;
        let rn = ((inst >> 5) & 0x1F) as u8;
        let rd = (inst & 0x1F) as u8;

        match (sf, ftype, rmode, opcode) {
            (0, 0, 0, 2) => write_f32(host, rd, (host.read_w_zr(rn) as i32) as f32),
            (0, 1, 0, 2) => write_f64(host, rd, (host.read_w_zr(rn) as i32) as f64),
            (1, 0, 0, 2) => write_f32(host, rd, (host.read_x_zr(rn) as i64) as f32),
            (1, 1, 0, 2) => write_f64(host, rd, (host.read_x_zr(rn) as i64) as f64),
            (0, 0, 0, 3) => write_f32(host, rd, host.read_w_zr(rn) as f32),
            (0, 1, 0, 3) => write_f64(host, rd, host.read_w_zr(rn) as f64),
            (1, 0, 0, 3) => write_f32(host, rd, host.read_x_zr(rn) as f32),
            (1, 1, 0, 3) => write_f64(host, rd, host.read_x_zr(rn) as f64),
            (0, 0, 3, 0) => host.write_w_zr(rd, (read_f32(host, rn) as i32) as u32),
            (0, 1, 3, 0) => host.write_w_zr(rd, (read_f64(host, rn) as i32) as u32),
            (1, 0, 3, 0) => host.write_x_zr(rd, (read_f32(host, rn) as i64) as u64),
            (1, 1, 3, 0) => host.write_x_zr(rd, (read_f64(host, rn) as i64) as u64),
            (0, 0, 3, 1) => host.write_w_zr(rd, read_f32(host, rn) as u32),
            (0, 1, 3, 1) => host.write_w_zr(rd, read_f64(host, rn) as u32),
            (1, 0, 3, 1) => host.write_x_zr(rd, read_f32(host, rn) as u64),
            (1, 1, 3, 1) => host.write_x_zr(rd, read_f64(host, rn) as u64),
            (0, 0, 0, 6) => host.write_w_zr(rd, read_s_bits(host, rn)),
            (1, 1, 0, 6) => host.write_x_zr(rd, host.read_d_reg(rn)),
            (0, 0, 0, 7) => write_s_bits(host, rd, host.read_w_zr(rn)),
            (1, 1, 0, 7) => host.write_d_reg(rd, host.read_x_zr(rn)),
            _ => {
                return Err(format!(
                    "Arm64VerifierVm: unsupported FP/int op (sf={}, ftype={}, rmode={}, op={}) at 0x{:X}",
                    sf, ftype, rmode, opcode, pc
                ));
            }
        }
        host.advance_pc();
        return Ok(true);
    }

    Ok(false)
}
