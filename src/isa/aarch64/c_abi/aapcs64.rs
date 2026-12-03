//! Pure AAPCS64 (Linux & Apple Darwin) C ABI parameter and return layout planner.

use crate::core::c_abi::{CAbiArgClass, CAbiSignature};
use crate::core::TargetTriple;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::CallArgEntry;

/// Physical AAPCS64 placement for a single C ABI parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Aapcs64ArgLoc {
    /// Zero-sized argument occupying no register or stack storage.
    Ignore,
    /// Scalar or `<= 8B` composite passed in GP register `x{reg}`.
    DirectGp { reg: u8, bytes: u8 },
    /// Scalar `f32`/`f64` passed in FP register `s{reg}`/`d{reg}`.
    DirectFp { reg: u8, is_f64: bool },
    /// `9..=16B` non-HFA composite passed in consecutive GP registers `x{lo_reg}..=x{lo_reg+1}`.
    PairGp {
        lo_reg: u8,
        lo_bytes: u8,
        hi_bytes: u8,
    },
    /// Homogeneous Floating-point Aggregate (`1..=4` `f32`/`f64`) in consecutive `s`/`d` registers.
    HfaReg {
        start_reg: u8,
        is_f64: bool,
        count: u8,
    },
    /// Homogeneous Floating-point Aggregate spilled contiguously onto the stack.
    HfaStack {
        stack_off: usize,
        is_f64: bool,
        count: u8,
    },
    /// `> 16B` composite passed by pointer to caller copy in GP register `x{reg}`.
    ByValPtrGp { reg: u8, size: u32, align: u32 },
    /// `> 16B` composite passed by 8-byte pointer on the stack.
    ByValPtrStack {
        stack_off: usize,
        size: u32,
        align: u32,
    },
    /// Scalar or `<= 16B` composite stored directly at `[sp + stack_off]`.
    StackBytes { stack_off: usize, size: u32 },
}

/// Complete call-site AAPCS64 argument placement plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Aapcs64CallPlan {
    pub(super) arg_locs: Vec<Aapcs64ArgLoc>,
    pub(super) total_stack_bytes: usize,
}

#[derive(Default)]
struct Aapcs64Cursor {
    gp_idx: u8,
    fp_idx: u8,
    stack_bytes: usize,
}

#[inline]
const fn darwin_small_align(bytes: u8) -> u32 {
    if bytes == 0 {
        1
    } else {
        let pow = 1u8 << bytes.trailing_zeros();
        if pow > 8 {
            8
        } else {
            pow as u32
        }
    }
}

fn alloc_stack(stack_bytes: &mut usize, size: u32, align: u32, is_darwin: bool) -> usize {
    let raw_size = (size as usize).max(1);
    if is_darwin {
        let eff_align = (align as usize).clamp(1, 16);
        let aligned = (*stack_bytes + eff_align - 1) & !(eff_align - 1);
        *stack_bytes = aligned + raw_size;
        aligned
    } else {
        let eff_align = (align as usize).clamp(8, 16);
        let aligned = (*stack_bytes + eff_align - 1) & !(eff_align - 1);
        *stack_bytes = aligned + raw_size.div_ceil(8) * 8;
        aligned
    }
}

fn place_class(
    cursor: &mut Aapcs64Cursor,
    cls: CAbiArgClass,
    is_darwin: bool,
) -> Aapcs64ArgLoc {
    match cls {
        CAbiArgClass::Ignore | CAbiArgClass::IndirectSret { .. } => Aapcs64ArgLoc::Ignore,
        CAbiArgClass::DirectGp { bytes } => {
            if cursor.gp_idx < 8 {
                let reg = cursor.gp_idx;
                cursor.gp_idx += 1;
                Aapcs64ArgLoc::DirectGp { reg, bytes }
            } else {
                let align = darwin_small_align(bytes);
                let stack_off = alloc_stack(&mut cursor.stack_bytes, bytes as u32, align, is_darwin);
                Aapcs64ArgLoc::StackBytes {
                    stack_off,
                    size: bytes as u32,
                }
            }
        }
        CAbiArgClass::DirectFp { is_f64 } => {
            if cursor.fp_idx < 8 {
                let reg = cursor.fp_idx;
                cursor.fp_idx += 1;
                Aapcs64ArgLoc::DirectFp { reg, is_f64 }
            } else {
                let sz = if is_f64 { 8 } else { 4 };
                let stack_off = alloc_stack(&mut cursor.stack_bytes, sz, sz, is_darwin);
                Aapcs64ArgLoc::StackBytes {
                    stack_off,
                    size: sz,
                }
            }
        }
        CAbiArgClass::PairGp { lo_bytes, hi_bytes } => {
            if cursor.gp_idx + 2 <= 8 {
                let lo_reg = cursor.gp_idx;
                cursor.gp_idx += 2;
                Aapcs64ArgLoc::PairGp {
                    lo_reg,
                    lo_bytes,
                    hi_bytes,
                }
            } else {
                cursor.gp_idx = 8;
                let total = (lo_bytes as u32) + (hi_bytes as u32);
                let stack_off = alloc_stack(&mut cursor.stack_bytes, total, 8, is_darwin);
                Aapcs64ArgLoc::StackBytes {
                    stack_off,
                    size: total,
                }
            }
        }
        CAbiArgClass::MixedGpFp { .. } => {
            if cursor.gp_idx + 2 <= 8 {
                let lo_reg = cursor.gp_idx;
                cursor.gp_idx += 2;
                Aapcs64ArgLoc::PairGp {
                    lo_reg,
                    lo_bytes: 8,
                    hi_bytes: 8,
                }
            } else {
                cursor.gp_idx = 8;
                let stack_off = alloc_stack(&mut cursor.stack_bytes, 16, 8, is_darwin);
                Aapcs64ArgLoc::StackBytes {
                    stack_off,
                    size: 16,
                }
            }
        }
        CAbiArgClass::Hfa { is_f64, count } => {
            if cursor.fp_idx + count <= 8 {
                let start_reg = cursor.fp_idx;
                cursor.fp_idx += count;
                Aapcs64ArgLoc::HfaReg {
                    start_reg,
                    is_f64,
                    count,
                }
            } else {
                cursor.fp_idx = 8;
                let elem = if is_f64 { 8 } else { 4 };
                let stack_off =
                    alloc_stack(&mut cursor.stack_bytes, (count as u32) * elem, elem, is_darwin);
                Aapcs64ArgLoc::HfaStack {
                    stack_off,
                    is_f64,
                    count,
                }
            }
        }
        CAbiArgClass::IndirectByVal { size, align } => {
            if size <= 16 {
                // `9..=16B` non-HFA aggregate spilled to stack because fewer than 2 GP regs remained.
                cursor.gp_idx = 8;
                let stack_off = alloc_stack(&mut cursor.stack_bytes, size, align, is_darwin);
                Aapcs64ArgLoc::StackBytes { stack_off, size }
            } else if cursor.gp_idx < 8 {
                let reg = cursor.gp_idx;
                cursor.gp_idx += 1;
                Aapcs64ArgLoc::ByValPtrGp { reg, size, align }
            } else {
                let stack_off = alloc_stack(&mut cursor.stack_bytes, 8, 8, is_darwin);
                Aapcs64ArgLoc::ByValPtrStack {
                    stack_off,
                    size,
                    align,
                }
            }
        }
    }
}

fn place_variadic_arg(
    cursor: &mut Aapcs64Cursor,
    entry: CallArgEntry,
    plan: &RegAllocPlan,
    is_darwin: bool,
) -> Aapcs64ArgLoc {
    let fp_kind = if entry.is_stack_slot() {
        None
    } else if entry.is_fp() {
        Some(entry.is_wide64())
    } else {
        plan.vreg_float_kind(entry.reg_or_slot)
    };

    // Darwin AAPCS64 passes all anonymous variadic arguments on the stack in 8-byte slots.
    if is_darwin {
        let sz = match fp_kind {
            Some(false) => 4,
            _ => 8,
        };
        let stack_off = alloc_stack(&mut cursor.stack_bytes, 8, 8, false);
        return Aapcs64ArgLoc::StackBytes {
            stack_off,
            size: sz,
        };
    }

    if let Some(is_f64) = fp_kind {
        place_class(cursor, CAbiArgClass::DirectFp { is_f64 }, false)
    } else {
        let bytes = if entry.is_stack_slot()
            || entry.is_wide64()
            || plan.is_wide_vreg(entry.reg_or_slot)
        {
            8
        } else {
            4
        };
        place_class(cursor, CAbiArgClass::DirectGp { bytes }, false)
    }
}

/// Computes call-site AAPCS64 locations for all user arguments (fixed + optional variadic tail).
pub(super) fn plan_aapcs64_call(
    sig: &CAbiSignature,
    target: TargetTriple,
    user_args: &[CallArgEntry],
    plan: &RegAllocPlan,
) -> Aapcs64CallPlan {
    let is_darwin = target == TargetTriple::AArch64MacOS;
    let mut cursor = Aapcs64Cursor::default();
    let mut arg_locs = Vec::with_capacity(user_args.len());

    if user_args.len() >= sig.params.len() {
        for (idx, &entry) in user_args.iter().enumerate() {
            let loc = if idx < sig.params.len() {
                place_class(&mut cursor, sig.params[idx], is_darwin)
            } else {
                place_variadic_arg(&mut cursor, entry, plan, is_darwin)
            };
            arg_locs.push(loc);
        }
    } else {
        let mut non_ignored = sig
            .params
            .iter()
            .copied()
            .filter(|c| !matches!(c, CAbiArgClass::Ignore));
        for &entry in user_args {
            let loc = match non_ignored.next() {
                Some(cls) => place_class(&mut cursor, cls, is_darwin),
                None => place_variadic_arg(&mut cursor, entry, plan, is_darwin),
            };
            arg_locs.push(loc);
        }
    }

    Aapcs64CallPlan {
        arg_locs,
        total_stack_bytes: cursor.stack_bytes,
    }
}

/// Computes callee-side AAPCS64 parameter locations for `sig.params`.
pub(super) fn plan_aapcs64_params(sig: &CAbiSignature, target: TargetTriple) -> Vec<Aapcs64ArgLoc> {
    let is_darwin = target == TargetTriple::AArch64MacOS;
    let mut cursor = Aapcs64Cursor::default();
    sig.params
        .iter()
        .copied()
        .map(|cls| place_class(&mut cursor, cls, is_darwin))
        .collect()
}

/// Synthesizes a fallback [`CAbiSignature`] when `CallExtern` has no external signature context.
pub(super) fn fallback_sig_from_entries(
    user_args: &[CallArgEntry],
    has_sret: bool,
    ret_flags: u8,
    plan: &RegAllocPlan,
) -> CAbiSignature {
    let params = user_args
        .iter()
        .map(|&entry| {
            if entry.is_stack_slot() {
                CAbiArgClass::DirectGp { bytes: 8 }
            } else if entry.is_fp() {
                CAbiArgClass::DirectFp {
                    is_f64: entry.is_wide64(),
                }
            } else if let Some(is_f64) = plan.vreg_float_kind(entry.reg_or_slot) {
                CAbiArgClass::DirectFp { is_f64 }
            } else if entry.is_wide64() || plan.is_wide_vreg(entry.reg_or_slot) {
                CAbiArgClass::DirectGp { bytes: 8 }
            } else {
                CAbiArgClass::DirectGp { bytes: 4 }
            }
        })
        .collect::<Vec<_>>();
    let fixed_param_count = u16::try_from(params.len()).unwrap_or(u16::MAX);
    let ret = if has_sret {
        CAbiArgClass::IndirectSret {
            size: 16,
            align: 8,
        }
    } else if (ret_flags & CallArgEntry::IS_FP) != 0 {
        CAbiArgClass::DirectFp {
            is_f64: (ret_flags & CallArgEntry::IS_WIDE64) != 0,
        }
    } else {
        CAbiArgClass::DirectGp {
            bytes: if (ret_flags & CallArgEntry::IS_WIDE64) != 0 {
                8
            } else {
                4
            },
        }
    };
    CAbiSignature {
        abi: crate::core::ext_meta::ExternAbi::C,
        ret,
        params,
        is_variadic: false,
        fixed_param_count,
    }
}
