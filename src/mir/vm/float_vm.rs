//! IEEE-754 floating-point execution engine for [`super::MirVm`].

use crate::mir::{FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp};

#[inline]
pub(super) fn float_max_vreg(fop: MirFloatOp) -> usize {
    match fop {
        MirFloatOp::LoadConst { dst, .. } | MirFloatOp::LoadParam { dst, .. } => dst as usize,
        MirFloatOp::Bin { dst, lhs, rhs, .. } | MirFloatOp::Cmp { dst, lhs, rhs, .. } => {
            (dst as usize).max(lhs as usize).max(rhs as usize)
        }
        MirFloatOp::Neg { dst, src, .. } | MirFloatOp::Cvt { dst, src, .. } => {
            (dst as usize).max(src as usize)
        }
        MirFloatOp::StackLoad { dst, index_reg, .. } => (dst as usize).max(index_reg as usize),
        MirFloatOp::StackStore { index_reg, src, .. } => (index_reg as usize).max(src as usize),
        MirFloatOp::Print { src, .. } => src as usize,
    }
}

pub(super) struct VmRegFile {
    pub(super) regs: Vec<i32>,
    pub(super) fp_regs: Vec<u64>,
    pub(super) is_fp: Vec<bool>,
    pub(super) gp64_regs: Vec<i64>,
    pub(super) has_gp64: Vec<bool>,
}

impl VmRegFile {
    pub(super) fn new(len: usize) -> Self {
        Self {
            regs: vec![0i32; len],
            fp_regs: vec![0u64; len],
            is_fp: vec![false; len],
            gp64_regs: vec![0i64; len],
            has_gp64: vec![false; len],
        }
    }

    #[inline]
    pub(super) fn set_gp32(&mut self, dst: u16, val: i32) {
        let d = dst as usize;
        self.regs[d] = val;
        self.is_fp[d] = false;
        self.has_gp64[d] = false;
    }

    #[inline]
    pub(super) fn set_gp64(&mut self, dst: u16, val: i64) {
        let d = dst as usize;
        self.regs[d] = val as i32;
        self.gp64_regs[d] = val;
        self.has_gp64[d] = true;
        self.is_fp[d] = false;
    }

    #[inline]
    pub(super) fn set_fp(&mut self, dst: u16, bits: u64) {
        let d = dst as usize;
        self.fp_regs[d] = bits;
        self.is_fp[d] = true;
        self.has_gp64[d] = false;
    }

    #[inline]
    pub(super) fn copy_reg(&mut self, dst: u16, src: u16) {
        let (d, s) = (dst as usize, src as usize);
        self.regs[d] = self.regs[s];
        self.fp_regs[d] = self.fp_regs[s];
        self.is_fp[d] = self.is_fp[s];
        self.gp64_regs[d] = self.gp64_regs[s];
        self.has_gp64[d] = self.has_gp64[s];
    }

    #[inline]
    pub(super) fn read_i64(&self, src: u16) -> i64 {
        let s = src as usize;
        if self.has_gp64[s] {
            self.gp64_regs[s]
        } else {
            self.regs[s] as i64
        }
    }

    #[inline]
    pub(super) fn read_u64(&self, src: u16) -> u64 {
        let s = src as usize;
        if self.has_gp64[s] {
            self.gp64_regs[s] as u64
        } else {
            self.regs[s] as u32 as u64
        }
    }

    pub(super) fn exec_float_op(
        &mut self,
        fop: MirFloatOp,
        float_consts: &[u64],
        args: &[i64],
        frame_slice: &mut [i32],
        stdout: &mut String,
    ) {
        let stack_cap = frame_slice.len();
        match fop {
            MirFloatOp::LoadConst {
                dst,
                pool_idx,
                is_f64,
            } => {
                let raw = float_consts.get(pool_idx as usize).copied().unwrap_or(0);
                let bits = if is_f64 { raw } else { (raw as u32) as u64 };
                self.set_fp(dst, bits);
            }
            MirFloatOp::LoadParam {
                dst,
                param_idx,
                is_f64,
            } => {
                let raw = args.get(param_idx as usize).copied().unwrap_or(0) as u64;
                let bits = if is_f64 { raw } else { (raw as u32) as u64 };
                self.set_fp(dst, bits);
            }
            MirFloatOp::Bin {
                op,
                is_f64,
                dst,
                lhs,
                rhs,
            } => {
                let bits = if is_f64 {
                    let l = f64::from_bits(self.fp_regs[lhs as usize]);
                    let r = f64::from_bits(self.fp_regs[rhs as usize]);
                    let res = match op {
                        FloatBinOp::Add => l + r,
                        FloatBinOp::Sub => l - r,
                        FloatBinOp::Mul => l * r,
                        FloatBinOp::Div => l / r,
                        FloatBinOp::Rem => l % r,
                    };
                    res.to_bits()
                } else {
                    let l = f32::from_bits(self.fp_regs[lhs as usize] as u32);
                    let r = f32::from_bits(self.fp_regs[rhs as usize] as u32);
                    let res = match op {
                        FloatBinOp::Add => l + r,
                        FloatBinOp::Sub => l - r,
                        FloatBinOp::Mul => l * r,
                        FloatBinOp::Div => l / r,
                        FloatBinOp::Rem => l % r,
                    };
                    res.to_bits() as u64
                };
                self.set_fp(dst, bits);
            }
            MirFloatOp::Cmp {
                op,
                is_f64,
                dst,
                lhs,
                rhs,
            } => {
                let res = if is_f64 {
                    let l = f64::from_bits(self.fp_regs[lhs as usize]);
                    let r = f64::from_bits(self.fp_regs[rhs as usize]);
                    match op {
                        FloatCmpOp::Eq => l == r,
                        FloatCmpOp::Ne => l != r,
                        FloatCmpOp::Lt => l < r,
                        FloatCmpOp::Le => l <= r,
                        FloatCmpOp::Gt => l > r,
                        FloatCmpOp::Ge => l >= r,
                    }
                } else {
                    let l = f32::from_bits(self.fp_regs[lhs as usize] as u32);
                    let r = f32::from_bits(self.fp_regs[rhs as usize] as u32);
                    match op {
                        FloatCmpOp::Eq => l == r,
                        FloatCmpOp::Ne => l != r,
                        FloatCmpOp::Lt => l < r,
                        FloatCmpOp::Le => l <= r,
                        FloatCmpOp::Gt => l > r,
                        FloatCmpOp::Ge => l >= r,
                    }
                };
                self.set_gp32(dst, i32::from(res));
            }
            MirFloatOp::Neg { is_f64, dst, src } => {
                let bits = if is_f64 {
                    (-f64::from_bits(self.fp_regs[src as usize])).to_bits()
                } else {
                    (-f32::from_bits(self.fp_regs[src as usize] as u32)).to_bits() as u64
                };
                self.set_fp(dst, bits);
            }
            MirFloatOp::Cvt { kind, dst, src } => {
                let s = src as usize;
                match kind {
                    FloatCvtKind::I32ToF32 => {
                        self.set_fp(dst, (self.regs[s] as f32).to_bits() as u64);
                    }
                    FloatCvtKind::U32ToF32 => {
                        self.set_fp(dst, ((self.regs[s] as u32) as f32).to_bits() as u64);
                    }
                    FloatCvtKind::I64ToF32 => {
                        self.set_fp(dst, (self.read_i64(src) as f32).to_bits() as u64);
                    }
                    FloatCvtKind::U64ToF32 => {
                        self.set_fp(dst, (self.read_u64(src) as f32).to_bits() as u64);
                    }
                    FloatCvtKind::I32ToF64 => {
                        self.set_fp(dst, (self.regs[s] as f64).to_bits());
                    }
                    FloatCvtKind::U32ToF64 => {
                        self.set_fp(dst, ((self.regs[s] as u32) as f64).to_bits());
                    }
                    FloatCvtKind::I64ToF64 => {
                        self.set_fp(dst, (self.read_i64(src) as f64).to_bits());
                    }
                    FloatCvtKind::U64ToF64 => {
                        self.set_fp(dst, (self.read_u64(src) as f64).to_bits());
                    }
                    FloatCvtKind::F32ToF64 => {
                        let v = f32::from_bits(self.fp_regs[s] as u32);
                        self.set_fp(dst, (v as f64).to_bits());
                    }
                    FloatCvtKind::F64ToF32 => {
                        let v = f64::from_bits(self.fp_regs[s]);
                        self.set_fp(dst, (v as f32).to_bits() as u64);
                    }
                    FloatCvtKind::F32FromBits => {
                        self.set_fp(dst, self.regs[s] as u32 as u64);
                    }
                    FloatCvtKind::F64FromBits => {
                        self.set_fp(dst, self.read_u64(src));
                    }
                    // Rust 2021 saturating float-to-int casts (`NaN -> 0`, out-of-range -> MIN/MAX).
                    FloatCvtKind::F32ToI32 => {
                        self.set_gp32(dst, f32::from_bits(self.fp_regs[s] as u32) as i32);
                    }
                    FloatCvtKind::F64ToI32 => {
                        self.set_gp32(dst, f64::from_bits(self.fp_regs[s]) as i32);
                    }
                    FloatCvtKind::F32ToU32 => {
                        self.set_gp32(dst, (f32::from_bits(self.fp_regs[s] as u32) as u32) as i32);
                    }
                    FloatCvtKind::F64ToU32 => {
                        self.set_gp32(dst, (f64::from_bits(self.fp_regs[s]) as u32) as i32);
                    }
                    FloatCvtKind::F32ToI64 => {
                        self.set_gp64(dst, f32::from_bits(self.fp_regs[s] as u32) as i64);
                    }
                    FloatCvtKind::F64ToI64 => {
                        self.set_gp64(dst, f64::from_bits(self.fp_regs[s]) as i64);
                    }
                    FloatCvtKind::F32ToU64 => {
                        self.set_gp64(dst, (f32::from_bits(self.fp_regs[s] as u32) as u64) as i64);
                    }
                    FloatCvtKind::F64ToU64 => {
                        self.set_gp64(dst, (f64::from_bits(self.fp_regs[s]) as u64) as i64);
                    }
                    FloatCvtKind::F32ToBits => {
                        self.set_gp32(dst, self.fp_regs[s] as u32 as i32);
                    }
                    FloatCvtKind::F64ToBits => {
                        self.set_gp64(dst, self.fp_regs[s] as i64);
                    }
                }
            }
            MirFloatOp::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
                is_f64,
            } => {
                let off = if has_index {
                    self.regs[index_reg as usize].max(0) as usize
                } else {
                    0
                };
                let bits = if is_f64 {
                    let slot = (base_slot as usize + off).min(stack_cap.saturating_sub(2));
                    let lo = frame_slice[slot] as u32 as u64;
                    let hi = frame_slice[slot + 1] as u32 as u64;
                    lo | (hi << 32)
                } else {
                    let slot = (base_slot as usize + off).min(stack_cap - 1);
                    frame_slice[slot] as u32 as u64
                };
                self.set_fp(dst, bits);
            }
            MirFloatOp::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
                is_f64,
            } => {
                let off = if has_index {
                    self.regs[index_reg as usize].max(0) as usize
                } else {
                    0
                };
                let bits = self.fp_regs[src as usize];
                if is_f64 {
                    let slot = (base_slot as usize + off).min(stack_cap.saturating_sub(2));
                    frame_slice[slot] = (bits & 0xFFFF_FFFF) as u32 as i32;
                    frame_slice[slot + 1] = (bits >> 32) as u32 as i32;
                } else {
                    let slot = (base_slot as usize + off).min(stack_cap - 1);
                    frame_slice[slot] = (bits as u32) as i32;
                }
            }
            MirFloatOp::Print {
                src,
                is_f64,
                newline,
            } => {
                if is_f64 {
                    stdout.push_str(&format!("{}", f64::from_bits(self.fp_regs[src as usize])));
                } else {
                    stdout.push_str(&format!(
                        "{}",
                        f32::from_bits(self.fp_regs[src as usize] as u32)
                    ));
                }
                if newline {
                    stdout.push('\n');
                }
            }
        }
    }
}
