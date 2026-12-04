use super::*;
use crate::mir::{FloatBinOp, FloatCmpOp};

#[test]
fn test_a1_dual_regalloc_separates_gp_and_fp_pools_and_print_has_calls() {
    let mir = vec![
        MirInst::LoadImm { dst: 0, imm: 1 },
        MirInst::FloatOp(MirFloatOp::LoadConst {
            dst: 1,
            pool_idx: 0,
            is_f64: false,
        }),
        MirInst::FloatOp(MirFloatOp::LoadParam {
            dst: 2,
            param_idx: 1,
            is_f64: true,
        }),
        MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::F32ToF64,
            dst: 3,
            src: 1,
        }),
        MirInst::FloatOp(MirFloatOp::Bin {
            op: FloatBinOp::Add,
            is_f64: true,
            dst: 4,
            lhs: 2,
            rhs: 3,
        }),
        MirInst::FloatOp(MirFloatOp::Cmp {
            op: FloatCmpOp::Lt,
            is_f64: true,
            dst: 5,
            lhs: 4,
            rhs: 2,
        }),
        MirInst::FloatOp(MirFloatOp::Cvt {
            kind: FloatCvtKind::F64ToI32,
            dst: 6,
            src: 4,
        }),
        MirInst::FloatOp(MirFloatOp::StackStore {
            base_slot: 0,
            index_reg: 0,
            has_index: true,
            src: 4,
            is_f64: true,
        }),
        MirInst::FloatOp(MirFloatOp::Print {
            src: 4,
            is_f64: true,
            newline: true,
        }),
        MirInst::Ret { src: 6 },
    ];

    let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
    assert!(plan.has_calls, "Print must mark function non-leaf");
    assert_eq!(plan.vreg_float_kind(1), Some(false));
    assert_eq!(plan.vreg_float_kind(2), Some(true));
    assert_eq!(plan.vreg_float_kind(3), Some(true));
    assert_eq!(plan.vreg_float_kind(4), Some(true));
    assert_eq!(plan.vreg_float_kind(5), None);
    assert_eq!(plan.vreg_float_kind(6), None);
    assert_eq!(plan.vreg_float_kind(0), None);

    for fp_r in [1u16, 2, 3, 4] {
        assert!(!plan.locations.contains_key(&fp_r));
        assert!(plan.fp_locations.contains_key(&fp_r));
    }
    for gp_r in [0u16, 5, 6] {
        assert!(plan.locations.contains_key(&gp_r));
        assert!(!plan.fp_locations.contains_key(&gp_r));
    }
    let mut sorted = plan.used_fp_pool_indices.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(plan.used_fp_pool_indices, sorted);
}

#[test]
fn test_a1_dual_regalloc_fp_pool_limits_and_independent_spills() {
    let build_pressure = |count: u16, with_print: bool| {
        let mut mir = Vec::new();
        for i in 0..count {
            mir.push(MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: i,
                pool_idx: 0,
                is_f64: true,
            }));
        }
        let acc_start = count;
        mir.push(MirInst::FloatOp(MirFloatOp::LoadConst {
            dst: acc_start,
            pool_idx: 0,
            is_f64: true,
        }));
        for i in 0..count {
            let dst = acc_start + 1 + i;
            mir.push(MirInst::FloatOp(MirFloatOp::Bin {
                op: FloatBinOp::Add,
                is_f64: true,
                dst,
                lhs: acc_start + i,
                rhs: i,
            }));
        }
        let last = acc_start + count;
        if with_print {
            mir.push(MirInst::FloatOp(MirFloatOp::Print {
                src: last,
                is_f64: true,
                newline: true,
            }));
        }
        mir.push(MirInst::Ret { src: last });
        mir
    };

    let x64_leaf = LinearScanRegAlloc::allocate(&build_pressure(14, false), IsaKind::X86_64);
    assert!(!x64_leaf.has_calls);
    assert!(x64_leaf.used_fp_pool_indices.len() <= 12);
    assert!(x64_leaf.fp_spill_slots > 0);
    assert_eq!(x64_leaf.spill_slots, 0);

    let x64_call = LinearScanRegAlloc::allocate(&build_pressure(12, true), IsaKind::X86_64);
    assert!(x64_call.has_calls);
    assert!(x64_call.used_fp_pool_indices.len() <= 10);
    assert!(x64_call.fp_spill_slots > 0);

    let a64_leaf = LinearScanRegAlloc::allocate(&build_pressure(23, false), IsaKind::AArch64);
    assert!(!a64_leaf.has_calls);
    assert!(a64_leaf.used_fp_pool_indices.len() <= 21);
    assert!(a64_leaf.fp_spill_slots > 0);

    let a64_call = LinearScanRegAlloc::allocate(&build_pressure(10, true), IsaKind::AArch64);
    assert!(a64_call.has_calls);
    assert!(a64_call.used_fp_pool_indices.len() <= 8);
    assert!(a64_call.fp_spill_slots > 0);
}

#[test]
fn test_a3_wide_vreg_tracking_and_zero_bloat_on_32bit_programs() {
    let pure_32 = vec![
        MirInst::LoadImm { dst: 0, imm: 10 },
        MirInst::LoadImm { dst: 1, imm: 20 },
        MirInst::BinOp {
            op: crate::core::BinaryOp::Add,
            dst: 2,
            lhs: 0,
            rhs: 1,
        },
        MirInst::Ret { src: 2 },
    ];
    let plan_32 = LinearScanRegAlloc::allocate(&pure_32, IsaKind::X86_64);
    assert!(!plan_32.has_64bit_vreg);
    assert!(plan_32.wide_vregs.is_empty());
    assert!(!plan_32.is_wide_vreg(2));

    let mixed_64 = vec![
        MirInst::LoadImm { dst: 0, imm: 1 },
        MirInst::LoadImm64 { dst: 1, lo: 42, hi: 1 },
        MirInst::LoadParam64 { dst: 2, param_idx: 0 },
        MirInst::BinOp64 {
            op: crate::core::BinaryOp::Add,
            dst: 3,
            lhs: 1,
            rhs: 2,
        },
        MirInst::BinOp64 {
            op: crate::core::BinaryOp::Lt,
            dst: 4,
            lhs: 3,
            rhs: 1,
        },
        MirInst::IntCvt {
            dst: 5,
            src: 0,
            src_bits: 32,
            dst_bits: 64,
            signed: true,
        },
        MirInst::AtomicOp(MirAtomicOp::Cas {
            dst_old: 6,
            dst_ok: 7,
            ptr_slot: 0,
            expected_reg: 3,
            new_reg: 5,
            width_bytes: 8,
            ord_pair: MirAtomicOp::pack_cas_ord(
                crate::mir::AtomicOrdering::SeqCst,
                crate::mir::AtomicOrdering::Acquire,
            ),
        }),
        MirInst::AtomicOp(MirAtomicOp::Load {
            dst: 8,
            ptr_slot: 2,
            width_bytes: 4,
            ordering: crate::mir::AtomicOrdering::Acquire,
        }),
        MirInst::PrintInt64 {
            src: 6,
            signed: true,
            newline: true,
        },
        MirInst::Ret { src: 7 },
    ];
    let plan_64 = LinearScanRegAlloc::allocate(&mixed_64, IsaKind::AArch64);
    assert!(plan_64.has_64bit_vreg);
    assert!(plan_64.has_calls);
    for wide_r in [1u16, 2, 3, 5, 6] {
        assert!(plan_64.is_wide_vreg(wide_r), "vreg {} should be wide", wide_r);
    }
    for narrow_r in [0u16, 4, 7, 8] {
        assert!(!plan_64.is_wide_vreg(narrow_r), "vreg {} should be narrow", narrow_r);
    }
}

#[test]
fn test_a6_loop_depth_weighted_spill_keeps_hot_loop_vars_in_regs() {
    let mut mir = Vec::new();
    for c in 0..8u16 {
        mir.push(MirInst::LoadImm { dst: c, imm: c as i32 });
    }
    mir.push(MirInst::LoadImm { dst: 8, imm: 10 });
    mir.push(MirInst::LoadImm { dst: 9, imm: 20 });
    mir.push(MirInst::Label(0));
    mir.push(MirInst::Label(1));
    mir.push(MirInst::BinOp {
        op: crate::core::BinaryOp::Add,
        dst: 10,
        lhs: 8,
        rhs: 9,
    });
    mir.push(MirInst::BinOp {
        op: crate::core::BinaryOp::Add,
        dst: 11,
        lhs: 10,
        rhs: 8,
    });
    mir.push(MirInst::JumpIfZero { cond_reg: 11, target_label: 1 });
    mir.push(MirInst::JumpIfZero { cond_reg: 10, target_label: 0 });
    for c in 0..8u16 {
        mir.push(MirInst::PrintInt { src: c, newline: false });
    }
    mir.push(MirInst::Ret { src: 11 });

    let plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
    assert!(plan.spilled_count >= 3, "expected cold outer vregs to spill");
    for hot in [8u16, 9, 10, 11] {
        assert!(
            matches!(plan.loc_of(hot), RegLocation::Phys(_)),
            "hot loop vreg {} should remain in Phys reg, got {:?}",
            hot,
            plan.loc_of(hot)
        );
    }
}
