//! # DP1 `core::c_abi` — Pure Target-Independent C ABI Signature Classifier
//!
//! Deterministically classifies C ABI argument and return passing strategies across
//! Win64, System V AMD64, and AAPCS64 (Linux & macOS Darwin) from pure layout descriptors.

use crate::core::ext_meta::ExternAbi;
use crate::core::{AbiKind, TargetTriple};

/// Scalar field classification inside a C-ABI-eligible composite layout.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CFieldKind {
    #[default]
    None = 0,
    Int = 1,
    F32 = 2,
    F64 = 3,
}

/// Flattened scalar field descriptor for aggregate ABI inspection (SysV64 eightbytes & AAPCS64 HFA).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CFieldDesc {
    pub offset: u8,
    pub size: u8,
    pub kind: CFieldKind,
}

/// SysV AMD64 per-eightbyte classification state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CEightbyteClass {
    #[default]
    NoClass = 0,
    Integer = 1,
    Sse = 2,
    Memory = 3,
}

impl CEightbyteClass {
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::NoClass, x) | (x, Self::NoClass) => x,
            (Self::Memory, _) | (_, Self::Memory) => Self::Memory,
            (Self::Integer, _) | (_, Self::Integer) => Self::Integer,
            (Self::Sse, Self::Sse) => Self::Sse,
        }
    }
}

/// Compact layout summary passed to [`classify_c_abi`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CTypeLayout {
    pub size: u32,
    pub align: u32,
    pub is_fp: bool,
    pub is_aggregate: bool,
    pub hfa_f64: bool,
    pub hfa_count: u8,
    pub eightbytes: [CEightbyteClass; 2],
}

impl CTypeLayout {
    /// Zero-sized `()` / `void` layout.
    #[inline]
    pub const fn void() -> Self {
        Self {
            size: 0,
            align: 1,
            is_fp: false,
            is_aggregate: false,
            hfa_f64: false,
            hfa_count: 0,
            eightbytes: [CEightbyteClass::NoClass; 2],
        }
    }

    /// Scalar integer or pointer layout of `size` bytes (`1, 2, 4, 8`).
    #[inline]
    pub const fn scalar_int(size: u32, align: u32) -> Self {
        Self {
            size,
            align,
            is_fp: false,
            is_aggregate: false,
            hfa_f64: false,
            hfa_count: 0,
            eightbytes: [CEightbyteClass::Integer, CEightbyteClass::NoClass],
        }
    }

    /// Scalar IEEE-754 floating-point layout (`f32` or `f64`).
    #[inline]
    pub const fn scalar_fp(is_f64: bool) -> Self {
        let bytes = if is_f64 { 8 } else { 4 };
        Self {
            size: bytes,
            align: bytes,
            is_fp: true,
            is_aggregate: false,
            hfa_f64: false,
            hfa_count: 0,
            eightbytes: [CEightbyteClass::Sse, CEightbyteClass::NoClass],
        }
    }

    /// Composite struct/array/union layout summarized from flattened scalar fields.
    pub fn aggregate(size: u32, align: u32, fields: &[CFieldDesc]) -> Self {
        if size == 0 {
            return Self {
                is_aggregate: true,
                ..Self::void()
            };
        }
        let (hfa_f64, hfa_count) = detect_hfa(size, fields);
        let eightbytes = classify_eightbytes(size, align, fields);
        Self {
            size,
            align,
            is_fp: false,
            is_aggregate: true,
            hfa_f64,
            hfa_count,
            eightbytes,
        }
    }
}

fn detect_hfa(size: u32, fields: &[CFieldDesc]) -> (bool, u8) {
    if fields.is_empty() || fields.len() > 4 {
        return (false, 0);
    }
    let first_kind = fields[0].kind;
    let elem_size = match first_kind {
        CFieldKind::F32 => 4u32,
        CFieldKind::F64 => 8u32,
        _ => return (false, 0),
    };
    if size != elem_size * fields.len() as u32 {
        return (false, 0);
    }
    for (idx, field) in fields.iter().enumerate() {
        if field.kind != first_kind
            || field.size as u32 != elem_size
            || field.offset as u32 != idx as u32 * elem_size
        {
            return (false, 0);
        }
    }
    (first_kind == CFieldKind::F64, fields.len() as u8)
}

fn classify_eightbytes(size: u32, align: u32, fields: &[CFieldDesc]) -> [CEightbyteClass; 2] {
    if size > 16 || align == 0 {
        return [CEightbyteClass::Memory; 2];
    }
    if fields.is_empty() {
        return if size > 8 {
            [CEightbyteClass::Integer, CEightbyteClass::Integer]
        } else {
            [CEightbyteClass::Integer, CEightbyteClass::NoClass]
        };
    }
    let mut ebs = [CEightbyteClass::NoClass; 2];
    for field in fields {
        if field.size == 0 || field.kind == CFieldKind::None {
            continue;
        }
        let start = field.offset as u32;
        let end = start + field.size as u32;
        if end > size || !start.is_multiple_of(field.size as u32) {
            return [CEightbyteClass::Memory; 2];
        }
        let cls = match field.kind {
            CFieldKind::F32 | CFieldKind::F64 => CEightbyteClass::Sse,
            CFieldKind::Int => CEightbyteClass::Integer,
            CFieldKind::None => CEightbyteClass::NoClass,
        };
        let lo_eb = (start / 8) as usize;
        let hi_eb = ((end - 1) / 8) as usize;
        if lo_eb >= 2 || hi_eb >= 2 {
            return [CEightbyteClass::Memory; 2];
        }
        if lo_eb != hi_eb {
            ebs[lo_eb] = CEightbyteClass::Memory;
            ebs[hi_eb] = CEightbyteClass::Memory;
        } else {
            ebs[lo_eb] = ebs[lo_eb].merge(cls);
        }
    }
    ebs
}

/// Target ABI passing strategy for a single parameter or return value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CAbiArgClass {
    DirectGp { bytes: u8 },
    DirectFp { is_f64: bool },
    PairGp { lo_bytes: u8, hi_bytes: u8 },
    MixedGpFp { first_is_fp: bool, second_is_fp: bool },
    Hfa { is_f64: bool, count: u8 },
    IndirectByVal { size: u32, align: u32 },
    IndirectSret { size: u32, align: u32 },
    Ignore,
}

/// Complete classified C ABI signature for a target calling convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CAbiSignature {
    pub abi: ExternAbi,
    pub ret: CAbiArgClass,
    pub params: Vec<CAbiArgClass>,
    pub is_variadic: bool,
    pub fixed_param_count: u16,
}

impl CAbiSignature {
    /// Returns `true` when the return value is passed via a hidden `sret` pointer.
    #[inline]
    pub const fn has_sret(&self) -> bool {
        matches!(self.ret, CAbiArgClass::IndirectSret { .. })
    }
}

fn classify_scalar(ty: CTypeLayout) -> Option<CAbiArgClass> {
    if ty.size == 0 {
        return Some(CAbiArgClass::Ignore);
    }
    if ty.is_aggregate {
        return None;
    }
    if ty.is_fp {
        Some(CAbiArgClass::DirectFp {
            is_f64: ty.size == 8,
        })
    } else {
        Some(CAbiArgClass::DirectGp {
            bytes: ty.size.min(8) as u8,
        })
    }
}

fn classify_win64(ty: CTypeLayout, is_ret: bool) -> CAbiArgClass {
    if let Some(scalar) = classify_scalar(ty) {
        return scalar;
    }
    if matches!(ty.size, 1 | 2 | 4 | 8) {
        CAbiArgClass::DirectGp {
            bytes: ty.size as u8,
        }
    } else if is_ret {
        CAbiArgClass::IndirectSret {
            size: ty.size,
            align: ty.align,
        }
    } else {
        CAbiArgClass::IndirectByVal {
            size: ty.size,
            align: ty.align,
        }
    }
}

fn classify_sysv64_aggregate(
    ty: CTypeLayout,
    is_ret: bool,
    gp_avail: &mut u8,
    fp_avail: &mut u8,
) -> CAbiArgClass {
    let eb0 = ty.eightbytes[0];
    let eb1 = ty.eightbytes[1];
    if ty.size > 16 || eb0 == CEightbyteClass::Memory || eb1 == CEightbyteClass::Memory {
        if is_ret {
            *gp_avail = gp_avail.saturating_sub(1);
            return CAbiArgClass::IndirectSret {
                size: ty.size,
                align: ty.align,
            };
        }
        return CAbiArgClass::IndirectByVal {
            size: ty.size,
            align: ty.align,
        };
    }
    if ty.size <= 8 {
        if eb0 == CEightbyteClass::Sse {
            if !is_ret && *fp_avail == 0 {
                return CAbiArgClass::IndirectByVal {
                    size: ty.size,
                    align: ty.align,
                };
            }
            if !is_ret {
                *fp_avail -= 1;
            }
            return CAbiArgClass::DirectFp {
                is_f64: ty.size > 4,
            };
        }
        if !is_ret && *gp_avail == 0 {
            return CAbiArgClass::IndirectByVal {
                size: ty.size,
                align: ty.align,
            };
        }
        if !is_ret {
            *gp_avail -= 1;
        }
        return CAbiArgClass::DirectGp {
            bytes: ty.size as u8,
        };
    }
    let need_gp = u8::from(eb0 == CEightbyteClass::Integer)
        + u8::from(eb1 == CEightbyteClass::Integer);
    let need_fp =
        u8::from(eb0 == CEightbyteClass::Sse) + u8::from(eb1 == CEightbyteClass::Sse);
    if !is_ret && (*gp_avail < need_gp || *fp_avail < need_fp) {
        return CAbiArgClass::IndirectByVal {
            size: ty.size,
            align: ty.align,
        };
    }
    if !is_ret {
        *gp_avail -= need_gp;
        *fp_avail -= need_fp;
    }
    match (eb0, eb1) {
        (CEightbyteClass::Integer, CEightbyteClass::Integer) => CAbiArgClass::PairGp {
            lo_bytes: 8,
            hi_bytes: (ty.size - 8) as u8,
        },
        (first, second) => CAbiArgClass::MixedGpFp {
            first_is_fp: first == CEightbyteClass::Sse,
            second_is_fp: second == CEightbyteClass::Sse,
        },
    }
}

fn classify_aapcs64_type(
    ty: CTypeLayout,
    is_ret: bool,
    gp_avail: &mut u8,
    fp_avail: &mut u8,
) -> CAbiArgClass {
    if let Some(scalar) = classify_scalar(ty) {
        if !is_ret {
            match scalar {
                CAbiArgClass::DirectFp { .. } => {
                    *fp_avail = fp_avail.saturating_sub(1);
                }
                CAbiArgClass::DirectGp { .. } => {
                    *gp_avail = gp_avail.saturating_sub(1);
                }
                _ => {}
            }
        }
        return scalar;
    }
    if ty.hfa_count > 0 {
        if !is_ret {
            if *fp_avail >= ty.hfa_count {
                *fp_avail -= ty.hfa_count;
            } else {
                *fp_avail = 0;
            }
        }
        return CAbiArgClass::Hfa {
            is_f64: ty.hfa_f64,
            count: ty.hfa_count,
        };
    }
    if ty.size <= 8 {
        if !is_ret {
            *gp_avail = gp_avail.saturating_sub(1);
        }
        return CAbiArgClass::DirectGp {
            bytes: ty.size as u8,
        };
    }
    if ty.size <= 16 {
        if !is_ret && *gp_avail < 2 {
            *gp_avail = 0;
            return CAbiArgClass::IndirectByVal {
                size: ty.size,
                align: ty.align,
            };
        }
        if !is_ret {
            *gp_avail -= 2;
        }
        return CAbiArgClass::PairGp {
            lo_bytes: 8,
            hi_bytes: (ty.size - 8) as u8,
        };
    }
    if is_ret {
        // AAPCS64 passes indirect result pointer in x8 without consuming x0..x7.
        CAbiArgClass::IndirectSret {
            size: ty.size,
            align: ty.align,
        }
    } else {
        *gp_avail = gp_avail.saturating_sub(1);
        CAbiArgClass::IndirectByVal {
            size: ty.size,
            align: ty.align,
        }
    }
}

/// Pure deterministic C ABI signature classifier for Win64, SysV AMD64, and AAPCS64.
pub fn classify_c_abi(
    abi: ExternAbi,
    target: TargetTriple,
    params: &[CTypeLayout],
    ret: CTypeLayout,
    is_variadic: bool,
) -> CAbiSignature {
    let fixed_param_count = u16::try_from(params.len()).unwrap_or(u16::MAX);
    let mut classified_params = Vec::with_capacity(params.len());

    let classified_ret = match target.abi() {
        AbiKind::Win64 => {
            for &p in params {
                classified_params.push(classify_win64(p, false));
            }
            classify_win64(ret, true)
        }
        AbiKind::SysV64 => {
            let mut gp_avail = 6u8;
            let mut fp_avail = 8u8;
            let ret_cls = match classify_scalar(ret) {
                Some(s) => s,
                None => classify_sysv64_aggregate(ret, true, &mut gp_avail, &mut fp_avail),
            };
            for &p in params {
                let cls = match classify_scalar(p) {
                    Some(s) => {
                        match s {
                            CAbiArgClass::DirectFp { .. } => fp_avail = fp_avail.saturating_sub(1),
                            CAbiArgClass::DirectGp { .. } => gp_avail = gp_avail.saturating_sub(1),
                            _ => {}
                        }
                        s
                    }
                    None => classify_sysv64_aggregate(p, false, &mut gp_avail, &mut fp_avail),
                };
                classified_params.push(cls);
            }
            ret_cls
        }
        AbiKind::Aapcs64 => {
            let mut gp_avail = 8u8;
            let mut fp_avail = 8u8;
            let ret_cls = classify_aapcs64_type(ret, true, &mut gp_avail, &mut fp_avail);
            for &p in params {
                classified_params.push(classify_aapcs64_type(p, false, &mut gp_avail, &mut fp_avail));
            }
            ret_cls
        }
    };

    CAbiSignature {
        abi,
        ret: classified_ret,
        params: classified_params,
        is_variadic,
        fixed_param_count,
    }
}
