//! NEON instruction decode/execute helpers for `Arm64VerifierVm`.

#[inline]
fn read_x_zr(xregs: &[u64; 32], reg: u8) -> u64 {
    let r = reg & 0x1F;
    if r >= 31 { 0 } else { xregs[r as usize] }
}

#[inline]
fn write_w_zr(xregs: &mut [u64; 32], reg: u8, val: u32) {
    let r = reg & 0x1F;
    if r < 31 {
        xregs[r as usize] = val as u64;
    }
}

#[inline]
fn read_x_sp(xregs: &[u64; 32], reg: u8) -> u64 {
    xregs[(reg & 0x1F) as usize]
}

#[inline]
fn write_x_sp(xregs: &mut [u64; 32], reg: u8, val: u64) {
    xregs[(reg & 0x1F) as usize] = val;
}

#[inline]
fn sign_extend_9(val: u32) -> i64 {
    let raw = (val & 0x1FF) as i64;
    (raw << 55) >> 55
}

pub(in crate::isa::aarch64) trait NeonMem {
    fn read_bytes(&mut self, addr: u64, dst: &mut [u8]) -> Result<(), String>;
    fn write_bytes(&mut self, addr: u64, src: &[u8]) -> Result<(), String>;
}

#[cfg(test)]
struct SliceMem<'a>(&'a mut [u8]);

#[cfg(test)]
impl NeonMem for SliceMem<'_> {
    fn read_bytes(&mut self, addr: u64, dst: &mut [u8]) -> Result<(), String> {
        let off = usize::try_from(addr)
            .map_err(|_| format!("NEON memory read address overflow: 0x{:X}", addr))?;
        let end = off
            .checked_add(dst.len())
            .filter(|&e| e <= self.0.len())
            .ok_or_else(|| {
                format!(
                    "NEON memory read out of bounds: 0x{:X}+{} (len={})",
                    addr,
                    dst.len(),
                    self.0.len()
                )
            })?;
        dst.copy_from_slice(&self.0[off..end]);
        Ok(())
    }

    fn write_bytes(&mut self, addr: u64, src: &[u8]) -> Result<(), String> {
        let off = usize::try_from(addr)
            .map_err(|_| format!("NEON memory write address overflow: 0x{:X}", addr))?;
        let end = off
            .checked_add(src.len())
            .filter(|&e| e <= self.0.len())
            .ok_or_else(|| {
                format!(
                    "NEON memory write out of bounds: 0x{:X}+{} (len={})",
                    addr,
                    src.len(),
                    self.0.len()
                )
            })?;
        self.0[off..end].copy_from_slice(src);
        Ok(())
    }
}

#[inline]
fn read_lanes_i32(v: &[u8; 16]) -> [i32; 4] {
    [
        i32::from_le_bytes([v[0], v[1], v[2], v[3]]),
        i32::from_le_bytes([v[4], v[5], v[6], v[7]]),
        i32::from_le_bytes([v[8], v[9], v[10], v[11]]),
        i32::from_le_bytes([v[12], v[13], v[14], v[15]]),
    ]
}

#[inline]
fn write_lanes_i32(v: &mut [u8; 16], lanes: [i32; 4]) {
    for (k, &lane) in lanes.iter().enumerate() {
        v[k * 4..k * 4 + 4].copy_from_slice(&lane.to_le_bytes());
    }
}

#[inline]
fn read_lanes_f32(v: &[u8; 16]) -> [f32; 4] {
    let i = read_lanes_i32(v);
    [
        f32::from_bits(i[0] as u32),
        f32::from_bits(i[1] as u32),
        f32::from_bits(i[2] as u32),
        f32::from_bits(i[3] as u32),
    ]
}

#[inline]
fn write_lanes_f32(v: &mut [u8; 16], lanes: [f32; 4]) {
    write_lanes_i32(
        v,
        [
            lanes[0].to_bits() as i32,
            lanes[1].to_bits() as i32,
            lanes[2].to_bits() as i32,
            lanes[3].to_bits() as i32,
        ],
    );
}

#[inline]
fn read_lane_u32(v: &[u8; 16], idx: usize) -> u32 {
    let off = (idx & 3) * 4;
    u32::from_le_bytes([v[off], v[off + 1], v[off + 2], v[off + 3]])
}

fn step_simd_mem_uoff<M: NeonMem>(
    word: u32,
    xregs: &mut [u64; 32],
    vregs: &mut [[u8; 16]; 32],
    mem: &mut M,
) -> Result<bool, String> {
    let size_code = (word >> 30) & 0x3;
    let opc = (word >> 22) & 0x3;
    let byte_size: usize = match (size_code, opc) {
        (0, 2) | (0, 3) => 16, // STR/LDR Qt
        (2, 0) | (2, 1) => 4,  // STR/LDR St
        (3, 0) | (3, 1) => 8,  // STR/LDR Dt
        _ => return Ok(false),
    };
    let is_load = (opc & 1) != 0;
    let rn = ((word >> 5) & 0x1F) as u8;
    let rt = (word & 0x1F) as usize;
    let base = read_x_sp(xregs, rn);

    let mut writeback: Option<u64> = None;
    let addr = if ((word >> 24) & 1) != 0 {
        let imm12 = ((word >> 10) & 0x0FFF) as u64;
        base.wrapping_add(imm12 * (byte_size as u64))
    } else if ((word >> 21) & 1) == 0 {
        let simm9 = sign_extend_9(word >> 12);
        let computed = (base as i64).wrapping_add(simm9) as u64;
        match (word >> 10) & 0x3 {
            0 => computed,
            1 => {
                writeback = Some(computed);
                base
            }
            3 => {
                writeback = Some(computed);
                computed
            }
            _ => return Ok(false),
        }
    } else {
        return Ok(false);
    };

    if is_load {
        vregs[rt] = [0u8; 16];
        mem.read_bytes(addr, &mut vregs[rt][..byte_size])?;
    } else {
        mem.write_bytes(addr, &vregs[rt][..byte_size])?;
    }

    if let Some(wb) = writeback {
        write_x_sp(xregs, rn, wb);
    }
    Ok(true)
}

/// Returns `true` if 32-bit `word` was handled as an A64 Advanced SIMD / NEON instruction.
#[cfg(test)]
pub(in crate::isa::aarch64) fn try_step_neon(
    word: u32,
    xregs: &mut [u64; 32],
    vregs: &mut [[u8; 16]; 32],
    mem: &mut [u8],
) -> Result<bool, String> {
    try_step_neon_inner(word, xregs, vregs, &mut SliceMem(mem))
}

/// Dispatches an A64 NEON instruction against `Arm64VerifierVm`'s segmented memory.
pub(in crate::isa::aarch64) fn try_step_neon_host<M: NeonMem>(
    word: u32,
    xregs31: &mut [u64; 31],
    sp: &mut u64,
    vregs: &mut [[u8; 16]; 32],
    mem: &mut M,
) -> Result<bool, String> {
    let mut xregs = [0u64; 32];
    xregs[..31].copy_from_slice(xregs31);
    xregs[31] = *sp;
    let handled = try_step_neon_inner(word, &mut xregs, vregs, mem)?;
    if handled {
        xregs31.copy_from_slice(&xregs[..31]);
        *sp = xregs[31];
    }
    Ok(handled)
}

fn try_step_neon_inner<M: NeonMem>(
    word: u32,
    xregs: &mut [u64; 32],
    vregs: &mut [[u8; 16]; 32],
    mem: &mut M,
) -> Result<bool, String> {
    // 1. SIMD&FP Load/Store (Q/D/S unsigned immediate or unscaled/pre/post imm9).
    if (word & 0x3E00_0000) == 0x3C00_0000 {
        return step_simd_mem_uoff(word, xregs, vregs, mem);
    }

    let rd = (word & 0x1F) as usize;
    let rn = ((word >> 5) & 0x1F) as usize;
    let rm = ((word >> 16) & 0x1F) as usize;

    // 2. Integer/FP Three-Same Vector `.4S` ops.
    match word & 0xFFE0_FC00 {
        // ADD Vd.4S, Vn.4S, Vm.4S
        0x4EA0_8400 => {
            let a = read_lanes_i32(&vregs[rn]);
            let b = read_lanes_i32(&vregs[rm]);
            write_lanes_i32(
                &mut vregs[rd],
                [
                    a[0].wrapping_add(b[0]),
                    a[1].wrapping_add(b[1]),
                    a[2].wrapping_add(b[2]),
                    a[3].wrapping_add(b[3]),
                ],
            );
            return Ok(true);
        }
        // SUB Vd.4S, Vn.4S, Vm.4S
        0x6EA0_8400 => {
            let a = read_lanes_i32(&vregs[rn]);
            let b = read_lanes_i32(&vregs[rm]);
            write_lanes_i32(
                &mut vregs[rd],
                [
                    a[0].wrapping_sub(b[0]),
                    a[1].wrapping_sub(b[1]),
                    a[2].wrapping_sub(b[2]),
                    a[3].wrapping_sub(b[3]),
                ],
            );
            return Ok(true);
        }
        // MUL Vd.4S, Vn.4S, Vm.4S
        0x4EA0_9C00 => {
            let a = read_lanes_i32(&vregs[rn]);
            let b = read_lanes_i32(&vregs[rm]);
            write_lanes_i32(
                &mut vregs[rd],
                [
                    a[0].wrapping_mul(b[0]),
                    a[1].wrapping_mul(b[1]),
                    a[2].wrapping_mul(b[2]),
                    a[3].wrapping_mul(b[3]),
                ],
            );
            return Ok(true);
        }
        // MLA Vd.4S, Vn.4S, Vm.4S
        0x4EA0_9400 => {
            let acc = read_lanes_i32(&vregs[rd]);
            let a = read_lanes_i32(&vregs[rn]);
            let b = read_lanes_i32(&vregs[rm]);
            write_lanes_i32(
                &mut vregs[rd],
                [
                    acc[0].wrapping_add(a[0].wrapping_mul(b[0])),
                    acc[1].wrapping_add(a[1].wrapping_mul(b[1])),
                    acc[2].wrapping_add(a[2].wrapping_mul(b[2])),
                    acc[3].wrapping_add(a[3].wrapping_mul(b[3])),
                ],
            );
            return Ok(true);
        }
        // MLS Vd.4S, Vn.4S, Vm.4S
        0x6EA0_9400 => {
            let acc = read_lanes_i32(&vregs[rd]);
            let a = read_lanes_i32(&vregs[rn]);
            let b = read_lanes_i32(&vregs[rm]);
            write_lanes_i32(
                &mut vregs[rd],
                [
                    acc[0].wrapping_sub(a[0].wrapping_mul(b[0])),
                    acc[1].wrapping_sub(a[1].wrapping_mul(b[1])),
                    acc[2].wrapping_sub(a[2].wrapping_mul(b[2])),
                    acc[3].wrapping_sub(a[3].wrapping_mul(b[3])),
                ],
            );
            return Ok(true);
        }
        // FADD Vd.4S, Vn.4S, Vm.4S
        0x4E20_D400 => {
            let a = read_lanes_f32(&vregs[rn]);
            let b = read_lanes_f32(&vregs[rm]);
            write_lanes_f32(&mut vregs[rd], [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]);
            return Ok(true);
        }
        // FSUB Vd.4S, Vn.4S, Vm.4S
        0x4EA0_D400 => {
            let a = read_lanes_f32(&vregs[rn]);
            let b = read_lanes_f32(&vregs[rm]);
            write_lanes_f32(&mut vregs[rd], [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]);
            return Ok(true);
        }
        // FMUL Vd.4S, Vn.4S, Vm.4S
        0x6E20_DC00 => {
            let a = read_lanes_f32(&vregs[rn]);
            let b = read_lanes_f32(&vregs[rm]);
            write_lanes_f32(&mut vregs[rd], [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]);
            return Ok(true);
        }
        // FADDP Vd.4S, Vn.4S, Vm.4S
        0x6E20_D400 => {
            let a = read_lanes_f32(&vregs[rn]);
            let b = read_lanes_f32(&vregs[rm]);
            write_lanes_f32(&mut vregs[rd], [a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3]]);
            return Ok(true);
        }
        // FMLA Vd.4S, Vn.4S, Vm.4S
        0x4E20_CC00 => {
            let acc = read_lanes_f32(&vregs[rd]);
            let a = read_lanes_f32(&vregs[rn]);
            let b = read_lanes_f32(&vregs[rm]);
            write_lanes_f32(
                &mut vregs[rd],
                [
                    acc[0] + a[0] * b[0],
                    acc[1] + a[1] * b[1],
                    acc[2] + a[2] * b[2],
                    acc[3] + a[3] * b[3],
                ],
            );
            return Ok(true);
        }
        _ => {}
    }

    // 3. ADDV Sd, Vn.4S
    if (word & 0xFFFF_FC00) == 0x4EB1_B800 {
        let a = read_lanes_i32(&vregs[rn]);
        let sum = a[0].wrapping_add(a[1]).wrapping_add(a[2]).wrapping_add(a[3]);
        vregs[rd] = [0u8; 16];
        vregs[rd][..4].copy_from_slice(&sum.to_le_bytes());
        return Ok(true);
    }

    // 4. DUP Vd.4S, Wn
    if (word & 0xFFFF_FC00) == 0x4E04_0C00 {
        let val = read_x_zr(xregs, rn as u8) as u32 as i32;
        write_lanes_i32(&mut vregs[rd], [val; 4]);
        return Ok(true);
    }

    // 5. DUP Vd.4S, Vn.S[idx]
    if (word & 0xFFE7_FC00) == 0x4E04_0400 {
        let idx = ((word >> 19) & 0x3) as usize;
        let val = read_lane_u32(&vregs[rn], idx) as i32;
        write_lanes_i32(&mut vregs[rd], [val; 4]);
        return Ok(true);
    }

    // 6. UMOV Wd, Vn.S[idx]
    if (word & 0xFFE7_FC00) == 0x0E04_3C00 {
        let idx = ((word >> 19) & 0x3) as usize;
        let val = read_lane_u32(&vregs[rn], idx);
        write_w_zr(xregs, rd as u8, val);
        return Ok(true);
    }

    // 7. Scalar single-precision FMOV helpers (`FMOV Wd, Sn`, `FMOV Sd, Wn`, `FMOV Sd, Sn`).
    match word & 0xFFFF_FC00 {
        0x1E26_0000 => {
            let val = read_lane_u32(&vregs[rn], 0);
            write_w_zr(xregs, rd as u8, val);
            return Ok(true);
        }
        0x1E27_0000 => {
            let val = read_x_zr(xregs, rn as u8) as u32;
            vregs[rd] = [0u8; 16];
            vregs[rd][..4].copy_from_slice(&val.to_le_bytes());
            return Ok(true);
        }
        0x1E20_4000 => {
            let val = read_lane_u32(&vregs[rn], 0);
            vregs[rd] = [0u8; 16];
            vregs[rd][..4].copy_from_slice(&val.to_le_bytes());
            return Ok(true);
        }
        _ => {}
    }

    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::aarch64::simd_dbg::simd::{
        enc_add_4s, enc_addv_4s, enc_dup_4s_elem0, enc_dup_4s_gp, enc_fadd_4s, enc_faddp_4s,
        enc_fmov_s_reg, enc_fmov_w_s, enc_fmul_4s, enc_ldr_q_uoff, enc_mla_4s, enc_mul_4s,
        enc_str_q_uoff, enc_sub_4s,
    };

    #[test]
    fn test_neon_decoder_integer_and_memory_roundtrip() {
        let mut xregs = [0u64; 32];
        let mut vregs = [[0u8; 16]; 32];
        let mut mem = vec![0u8; 128];
        xregs[1] = 16; // base addr
        xregs[2] = -99i32 as u32 as u64;

        // Splat -99 via DUP V0.4S, W2, store at [x1], reload to V1, add/sub/mul/mla.
        assert!(try_step_neon(enc_dup_4s_gp(0, 2), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert!(try_step_neon(enc_str_q_uoff(0, 1, 0), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert!(try_step_neon(enc_ldr_q_uoff(1, 1, 0), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_i32(&vregs[1]), [-99; 4]);

        write_lanes_i32(&mut vregs[2], [1, 2, 3, 4]);
        assert!(try_step_neon(enc_add_4s(3, 1, 2), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_i32(&vregs[3]), [-98, -97, -96, -95]);

        assert!(try_step_neon(enc_sub_4s(4, 3, 2), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_i32(&vregs[4]), [-99; 4]);

        assert!(try_step_neon(enc_mul_4s(5, 2, 2), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_i32(&vregs[5]), [1, 4, 9, 16]);

        assert!(try_step_neon(enc_mla_4s(5, 2, 2), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_i32(&vregs[5]), [2, 8, 18, 32]);

        assert!(try_step_neon(enc_addv_4s(6, 5), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert!(try_step_neon(enc_fmov_w_s(7, 6), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(xregs[7] as i32, 60);
    }

    #[test]
    fn test_neon_decoder_float_and_error_cases() {
        let mut xregs = [0u64; 32];
        let mut vregs = [[0u8; 16]; 32];
        let mut mem = vec![0u8; 64];

        vregs[8][..4].copy_from_slice(&2.5f32.to_bits().to_le_bytes());
        assert!(try_step_neon(enc_dup_4s_elem0(0, 8), &mut xregs, &mut vregs, &mut mem).unwrap());
        write_lanes_f32(&mut vregs[1], [1.0, 2.0, 3.0, 4.0]);

        // v2 = v0 * v1 = [2.5, 5.0, 7.5, 10.0], v3 = v2 + v0 = [5.0, 7.5, 10.0, 12.5]
        assert!(try_step_neon(enc_fmul_4s(2, 0, 1), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert!(try_step_neon(enc_fadd_4s(3, 2, 0), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_f32(&vregs[3]), [5.0, 7.5, 10.0, 12.5]);

        // Horizontal sum via two FADDP.4S + FMOV S.
        assert!(try_step_neon(enc_faddp_4s(3, 3, 3), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert!(try_step_neon(enc_faddp_4s(3, 3, 3), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert!(try_step_neon(enc_fmov_s_reg(4, 3), &mut xregs, &mut vregs, &mut mem).unwrap());
        assert_eq!(read_lanes_f32(&vregs[4])[0], 35.0f32);
        assert_eq!(read_lanes_i32(&vregs[4])[1..], [0, 0, 0]);

        // Unhandled scalar instruction returns Ok(false); OOB Q load returns Err.
        assert!(!try_step_neon(0xD503_201F, &mut xregs, &mut vregs, &mut mem).unwrap());
        xregs[1] = 60;
        assert!(try_step_neon(enc_ldr_q_uoff(0, 1, 0), &mut xregs, &mut vregs, &mut mem).is_err());
    }
}
