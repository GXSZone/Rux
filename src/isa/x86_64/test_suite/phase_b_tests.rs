use super::super::*;
use super::{imm64, make_test_fn};
use crate::core::SymbolId;
use crate::mir::MirOptStats;

#[test]
fn test_x86_64_wave_a3_64bit_plan_zero_bloat_div_cvt_atomic_and_asm() {
    use crate::core::pod_ast::{AsmDir, AsmOptions};
    use crate::mir::{
        AtomicOrdering, AtomicRmwOp, MirAsmOperand, MirAsmSpec, MirAtomicOp,
    };

    // Pure 32-bit function must never flip `has_64bit_vreg` (zero stack bloat).
    let fn32 = make_test_fn(vec![
        MirInst::LoadImm { dst: 0, imm: 10 },
        MirInst::LoadImm { dst: 1, imm: 20 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 2,
            lhs: 0,
            rhs: 1,
        },
        MirInst::Ret { src: 2 },
    ]);
    let plan32 = build_spill_only_plan(&fn32.insts);
    assert!(!plan32.has_64bit_vreg);
    let obj32 = emit_object(&fn32, AbiKind::Win64, true);
    assert!(!obj32.regalloc.has_64bit_vreg);

    let asm_spec = MirAsmSpec {
        template: "nop; pause\nrdtsc; mfence; mov {0}, 7".to_string(),
        operands: vec![MirAsmOperand {
            dir: AsmDir::Out,
            fixed_reg: Some("rax".to_string()),
            vreg: 9,
        }],
        options: AsmOptions::default(),
    };

    let mf = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "wave_a3_fn".to_string(),
        agg_slots: 6,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            imm64(0, i64::MIN),
            imm64(1, -1),
            MirInst::BinOp64 {
                op: BinaryOp::Div,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::StackStore64 {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 2,
            },
            MirInst::StackLoad64 {
                dst: 3,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::IntCvt {
                dst: 4,
                src: 1,
                src_bits: 64,
                dst_bits: 8,
                signed: false,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 2,
                base_slot: 4,
                index_reg: 0,
                has_index: false,
            }),
            imm64(6, 5),
            MirInst::AtomicOp(MirAtomicOp::Store {
                ptr_slot: 2,
                val_reg: 6,
                width_bytes: 8,
                ordering: AtomicOrdering::Release,
            }),
            MirInst::AtomicOp(MirAtomicOp::Rmw {
                op: AtomicRmwOp::Add,
                dst_old: 7,
                ptr_slot: 2,
                val_reg: 6,
                width_bytes: 8,
                ordering: AtomicOrdering::SeqCst,
            }),
            MirInst::AtomicOp(MirAtomicOp::Cas {
                dst_old: 8,
                dst_ok: 10,
                ptr_slot: 2,
                expected_reg: 6,
                new_reg: 7,
                width_bytes: 8,
                ord_pair: MirAtomicOp::pack_cas_ord(
                    AtomicOrdering::SeqCst,
                    AtomicOrdering::Acquire,
                ),
            }),
            MirInst::AtomicOp(MirAtomicOp::Fence {
                ordering: AtomicOrdering::SeqCst,
                compiler_only: false,
            }),
            MirInst::InlineAsm { spec_idx: 0 },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 11,
                lhs: 3,
                rhs: 9,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 12,
                lhs: 11,
                rhs: 4,
            },
            MirInst::Ret { src: 12 },
        ],
        inline_asms: vec![asm_spec],
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let o0 = super::super::wide64::build_spill_only_plan(&mf.insts, &mf.inline_asms, &mf.call_args_pool);
    assert!(o0.has_64bit_vreg);
    assert!(o0.is_wide_vreg(0));
    assert!(o0.is_wide_vreg(9));
    assert!(o0.is_wide_vreg(12));

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&mf, abi, o2);
            assert!(obj.regalloc.has_64bit_vreg);
            // `cqo` (48 99) for 64-bit signed division.
            assert!(obj.code.windows(2).any(|w| w == [0x48, 0x99]));
            // `lock xadd` (F0 .. 0F C1) and `lock cmpxchg` (F0 .. 0F B1).
            assert!(obj.code.windows(2).any(|w| w == [0x0F, 0xC1]));
            assert!(obj.code.windows(2).any(|w| w == [0x0F, 0xB1]));
            // `mfence` (0F AE F0) and `rdtsc` (0F 31).
            assert!(obj.code.windows(3).any(|w| w == [0x0F, 0xAE, 0xF0]));
            assert!(obj.code.windows(2).any(|w| w == [0x0F, 0x31]));
        }
    }
}

#[test]
fn test_x86_64_wave_a6_p2_inplace_physreg_select_bce_slotfield_and_shrink_wrap() {
    use super::super::enc::{
        CALL_POOL, EAX, EBX, ECX, EDI, ESI, LEAF_POOL, R10D, R11D, R12D, R13D, R14D, R15D, R8D, R9D,
    };

    assert_eq!(LEAF_POOL.len(), 11);
    assert_eq!(
        LEAF_POOL,
        [R10D, R11D, EBX, R12D, R13D, R14D, R15D, ESI, EDI, R8D, R9D]
    );
    assert_eq!(CALL_POOL, [EBX, R12D, R13D, R14D, R15D]);
    let _ = (EAX, ECX);

    // 1. LoadImm uses mov r32, imm32 (no push imm8; pop), in-place BinOp, and const-shift fusion.
    let alu_fn = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "alu_fast".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::LoadImm { dst: 1, imm: 5 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 0,
                lhs: 0,
                rhs: 1,
            },
            MirInst::LoadImm { dst: 2, imm: 3 },
            MirInst::BinOp {
                op: BinaryOp::Shl,
                dst: 0,
                lhs: 0,
                rhs: 2,
            },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut alu_plan = build_spill_only_plan(&alu_fn.insts);
    alu_plan.locations.insert(0, RegLocation::Phys(0)); // r10d
    alu_plan.locations.insert(1, RegLocation::Phys(7)); // esi
    alu_plan.locations.insert(2, RegLocation::Phys(8)); // edi
    alu_plan.used_pool_indices = vec![0, 7, 8];
    let alu_obj = emit_object_with_plan(&alu_fn, AbiKind::Win64, true, alu_plan);
    // No `push imm8` (0x6A 0x2A) for LoadImm(42), uses `mov r10d, 42` (41 BA 2A 00 00 00).
    assert!(!alu_obj.code.windows(2).any(|w| w == [0x6A, 42]));
    assert!(alu_obj
        .code
        .windows(6)
        .any(|w| w == [0x41, 0xBA, 42, 0, 0, 0]));
    // In-place `add r10d, esi` (`41 01 F2`) and fused immediate shift `shl r10d, 3` (`41 C1 E2 03`).
    assert!(alu_obj.code.windows(3).any(|w| w == [0x41, 0x01, 0xF2]));
    assert!(alu_obj
        .code
        .windows(4)
        .any(|w| w == [0x41, 0xC1, 0xE2, 0x03]));

    // 2. Entry LoadParam parallel scheduling prevents clobbering `rsi`/`rdi`/`r8`/`r9`.
    let swap_params_fn = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "swap_params".to_string(),
        agg_slots: 0,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // SysV rdi -> phys esi
            MirInst::LoadParam { dst: 1, param_idx: 1 }, // SysV rsi -> phys edi
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 0,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut swap_plan = build_spill_only_plan(&swap_params_fn.insts);
    swap_plan.locations.insert(0, RegLocation::Phys(7)); // esi
    swap_plan.locations.insert(1, RegLocation::Phys(8)); // edi
    swap_plan.used_pool_indices = vec![7, 8];
    let swap_obj = emit_object_with_plan(&swap_params_fn, AbiKind::SysV64, true, swap_plan);
    // Must save `edi` via `eax` (`89 F8`) before overwriting `edi` (`89 F7`).
    assert!(swap_obj.code.windows(2).any(|w| w == [0x89, 0xF8]));
    assert!(swap_obj.code.windows(2).any(|w| w == [0x89, 0xF7]));

    // 3. Select, GetUnchecked, SetUnchecked, GetSlotField, SetSlotField, BinOp64 cmp+jcc, Push shrink-wrap.
    let fast_fn = MirFunction {
        name_sym: SymbolId(2),
        symbol_name: "fast_ops".to_string(),
        agg_slots: 8,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::Select {
                dst: 3,
                cond_reg: 2,
                true_val: 0,
                false_val: 1,
            },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 3,
            }),
            MirInst::LoadImm { dst: 4, imm: 0 },
            MirInst::VecOp(MirVecOp::SetUnchecked {
                base_slot: 0,
                index_reg: 4,
                val_reg: 1,
            }),
            MirInst::VecOp(MirVecOp::GetUnchecked {
                dst: 5,
                base_slot: 0,
                index_reg: 4,
            }),
            MirInst::VecOp(MirVecOp::SetSlotField {
                base_slot: 0,
                index_reg: 4,
                src: 0,
                stride_slots: 4,
                field_offset_slots: 2,
            }),
            MirInst::VecOp(MirVecOp::GetSlotField {
                dst: 6,
                base_slot: 0,
                index_reg: 4,
                stride_slots: 4,
                field_offset_slots: 2,
            }),
            MirInst::LoadImm64 {
                dst: 7,
                lo: 5,
                hi: 0,
            },
            MirInst::LoadImm64 {
                dst: 8,
                lo: 5,
                hi: 0,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Eq,
                dst: 9,
                lhs: 7,
                rhs: 8,
            },
            MirInst::JumpIfZero {
                cond_reg: 9,
                target_label: 0,
            },
            MirInst::Label(0),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 10,
                lhs: 5,
                rhs: 6,
            },
            MirInst::Ret { src: 10 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    let mut fast_plan = build_spill_only_plan(&fast_fn.insts);
    // Simulate Middle releasing `has_calls = false` on `Push` and assigning expanded leaf pool.
    fast_plan.has_calls = false;
    fast_plan.locations.insert(0, RegLocation::Phys(0)); // r10d
    fast_plan.locations.insert(1, RegLocation::Phys(7)); // esi
    fast_plan.locations.insert(2, RegLocation::Phys(8)); // edi
    fast_plan.locations.insert(3, RegLocation::Phys(9)); // r8d
    fast_plan.locations.insert(4, RegLocation::Phys(10)); // r9d
    fast_plan.locations.insert(5, RegLocation::Phys(1)); // r11d
    fast_plan.locations.insert(6, RegLocation::Phys(2)); // ebx
    fast_plan.used_pool_indices = vec![0, 1, 2, 7, 8, 9, 10];
    let fast_obj = emit_object_with_plan(&fast_fn, AbiKind::Win64, true, fast_plan);
    // `cmovne` (`0F 45`) emitted for Select.
    assert!(fast_obj.code.windows(2).any(|w| w == [0x0F, 0x45]));
    // Cold-path shrink-wrapping pushes caller-saved `r10` (`41 52`) and allocates >= 32B Win64 shadow.
    assert!(fast_obj.code.windows(2).any(|w| w == [0x41, 0x52]));
    assert!(fast_obj.code.windows(2).any(|w| w == [0x41, 0x5A]));
    // `shl rcx, 4` (`48 C1 E1 04`) emitted for `stride_slots == 4` in Get/SetSlotField.
    assert!(fast_obj
        .code
        .windows(4)
        .any(|w| w == [0x48, 0xC1, 0xE1, 0x04]));
    // `BinOp64` cmp+jcc fusion emits 64-bit `cmp` (`48 39` or `48 3B`), no `setcc` (`0F 94`).
    assert!(!fast_obj.code.windows(2).any(|w| w == [0x0F, 0x94]));

    // 4. Non-commutative `Sub` where `dst == rhs != lhs`, Win64 4-param conflict (`r8d/r9d`),
    //    and leaf `AtomicOp` preserving `edi` (`Phys(8)`).
    use crate::mir::{AtomicOrdering, MirAtomicOp};
    let edge_fn = MirFunction {
        name_sym: SymbolId(3),
        symbol_name: "edge_phys".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: Vec::new(),
        float_consts: Vec::new(),
        insts: vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 }, // rcx -> r8d
            MirInst::LoadParam { dst: 1, param_idx: 1 }, // rdx -> r9d
            MirInst::LoadParam { dst: 2, param_idx: 2 }, // r8  -> r10d
            MirInst::LoadParam { dst: 3, param_idx: 3 }, // r9  -> edi
            // v3 = v2 - v3 (dst == rhs == edi != lhs == r10d)
            MirInst::BinOp {
                op: BinaryOp::Sub,
                dst: 3,
                lhs: 2,
                rhs: 3,
            },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 0,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::AtomicOp(MirAtomicOp::Store {
                ptr_slot: 0,
                val_reg: 3,
                width_bytes: 4,
                ordering: AtomicOrdering::Release,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 0,
                lhs: 0,
                rhs: 3,
            },
            MirInst::Ret { src: 0 },
        ],
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut edge_plan = build_spill_only_plan(&edge_fn.insts);
    edge_plan.has_calls = false;
    edge_plan.locations.insert(0, RegLocation::Phys(9)); // r8d
    edge_plan.locations.insert(1, RegLocation::Phys(10)); // r9d
    edge_plan.locations.insert(2, RegLocation::Phys(0)); // r10d
    edge_plan.locations.insert(3, RegLocation::Phys(8)); // edi
    edge_plan.used_pool_indices = vec![0, 8, 9, 10];
    let edge_obj = emit_object_with_plan(&edge_fn, AbiKind::Win64, true, edge_plan);
    // Win64 moves r8d->r10d (`45 89 C2`) and r9d->edi (`44 89 CF`) BEFORE overwriting r8d/r9d!
    let pos_r10 = edge_obj
        .code
        .windows(3)
        .position(|w| w == [0x45, 0x89, 0xC2])
        .expect("missing r8d->r10d move");
    let pos_r8 = edge_obj
        .code
        .windows(3)
        .position(|w| w == [0x41, 0x89, 0xC8])
        .expect("missing ecx->r8d move");
    assert!(pos_r10 < pos_r8);
    // Non-commutative `Sub` saves `edi` into `eax` (`89 F8`) before loading `r10d` into `edi`.
    assert!(edge_obj.code.windows(2).any(|w| w == [0x89, 0xF8]));
    // Leaf `AtomicOp::Store` preserves `edi` via `push rdi` (`57`) and `pop rdi` (`5F`).
    assert!(edge_obj.code.contains(&0x57));
    assert!(edge_obj.code.contains(&0x5F));
}
