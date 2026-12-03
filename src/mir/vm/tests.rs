    use super::*;
    use crate::core::SymbolId;
    use crate::mir::MirOptStats;

    fn wrap_main(insts: Vec<MirInst>) -> MirModule {
        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 16,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            insts,
            inline_asms: Vec::new(),
            opt_stats: MirOptStats::default(),
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        }
    }

    #[test]
    fn test_mir_vm_heap_audit_reports_zero_leak_for_raii_vec_and_growth() {
        // Push 1025 elements to force initial allocation (1024) + growth (2048), then Free.
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::LoadImm { dst: 1, imm: 1025 },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp {
                op: BinaryOp::Lt,
                dst: 3,
                lhs: 0,
                rhs: 1,
            },
            MirInst::JumpIfZero {
                cond_reg: 3,
                target_label: 1,
            },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 0,
                lhs: 0,
                rhs: 2,
            },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 4,
            }),
            MirInst::LoadImm { dst: 4, imm: 42 },
            MirInst::Ret { src: 4 },
        ];
        let (ret, _, audit) = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap();
        assert_eq!(ret, 42);
        assert_eq!(audit.total_allocs, 2);
        assert_eq!(audit.total_frees, 2);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }

    #[test]
    fn test_mir_vm_heap_audit_detects_missing_free_as_live_leak() {
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::Ret { src: 0 },
        ];
        let (ret, _, audit) = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap();
        assert_eq!(ret, 7);
        assert_eq!(audit.total_allocs, 1);
        assert_eq!(audit.total_frees, 0);
        assert_eq!(audit.live_allocs, 1);
        assert_eq!(audit.live_bytes, 4096);
    }

    #[test]
    fn test_mir_vm_heap_audit_tracks_alloc_zero_and_free() {
        let insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::VecOp(MirVecOp::AllocZero {
                base_slot: 0,
                stride_slots: 6,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 24,
            }),
            MirInst::Ret { src: 0 },
        ];
        let (ret, _, audit) = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap();
        assert_eq!(ret, 0);
        assert_eq!(audit.total_allocs, 1);
        assert_eq!(audit.total_frees, 1);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }

    #[test]
    fn test_mir_vm_heap_audit_detects_double_free() {
        // Copy descriptor from slot 0..4 to slot 4..8, then free both without zeroing.
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::StackLoad {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 4,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 4,
                elem_bytes: 4,
            }),
            MirInst::Ret { src: 0 },
        ];
        let err = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap_err();
        assert!(err.contains("1 double-free(s)"), "unexpected error: {}", err);
    }

    #[test]
    fn test_mir_vm_heap_audit_detects_use_after_free() {
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 99 },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            // Copy descriptor to slot 4..8 (including ptr and len), then free slot 0..4.
            MirInst::StackLoad {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::StackLoad {
                dst: 2,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 6,
                index_reg: 0,
                has_index: false,
                src: 2,
            },
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 4,
            }),
            MirInst::LoadImm { dst: 3, imm: 0 },
            MirInst::VecOp(MirVecOp::Get {
                dst: 4,
                base_slot: 4,
                index_reg: 3,
            }),
            MirInst::Ret { src: 4 },
        ];
        let err = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap_err();
        assert!(err.contains("1 use-after-free(s)"), "unexpected error: {}", err);
    }

    #[test]
    fn test_mir_vm_init_static_str_print_get_byte_free_cap0_and_over_64kb() {
        use crate::mir::opt::MirOptimizer;

        let big_prefix = "P".repeat(70_000);
        let insts = vec![
            // Keep string 0 (`big_prefix`) live in the module, then load string 1 beyond 64KB.
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 1,
            }),
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 1,
            }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 0 }),
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 2,
                base_slot: 0,
                index_reg: 0,
            }),
            MirInst::LoadImm { dst: 3, imm: 9 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 4,
                base_slot: 0,
                index_reg: 3,
            }),
            MirInst::LoadImm { dst: 5, imm: 10 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 6,
                base_slot: 0,
                index_reg: 5,
            }),
            // Copy static descriptor to slot 4..8 and free both (cap == 0 must not double-free).
            MirInst::StackLoad { dst: 7, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 4, index_reg: 0, has_index: false, src: 7 },
            MirInst::StackLoad { dst: 8, base_slot: 1, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 8 },
            MirInst::StackLoad { dst: 9, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 6, index_reg: 0, has_index: false, src: 9 },
            MirInst::StackLoad { dst: 10, base_slot: 3, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 7, index_reg: 0, has_index: false, src: 10 },
            MirInst::VecOp(MirVecOp::Free { base_slot: 0, elem_bytes: 1 }),
            MirInst::VecOp(MirVecOp::Free { base_slot: 4, elem_bytes: 1 }),
            // Mix with heap-allocated DynString to confirm real heap alloc/free audit stays exact.
            MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
            MirInst::LoadImm { dst: 11, imm: b'X' as i32 },
            MirInst::VecOp(MirVecOp::PushByte { base_slot: 8, byte_reg: 11 }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 8 }),
            MirInst::VecOp(MirVecOp::Free { base_slot: 8, elem_bytes: 1 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 12, lhs: 1, rhs: 2 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 13, lhs: 12, rhs: 4 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 14, lhs: 13, rhs: 6 },
            MirInst::Ret { src: 14 },
        ];

        for use_opt in [false, true] {
            let final_insts = if use_opt {
                MirOptimizer::optimize(&insts).0
            } else {
                insts.clone()
            };
            let mut mf = wrap_main(final_insts);
            mf.functions[0].strings = vec![big_prefix.clone(), "RuxStatic!".to_string()];
            let (ret, stdout, audit) = MirVm::execute_audited(&mf, &[]).unwrap();
            // 'P'(80) + 'R'(82) + '!'(33) + oob(0) = 195
            assert_eq!(ret, 195, "use_opt={}", use_opt);
            assert_eq!(stdout, "RuxStatic!X", "use_opt={}", use_opt);
            assert_eq!(audit.total_allocs, 1);
            assert_eq!(audit.total_frees, 1);
            assert_eq!(audit.live_allocs, 0);
            assert_eq!(audit.live_bytes, 0);
            assert_eq!(audit.double_frees, 0);
            assert_eq!(audit.use_after_frees, 0);
        }
    }

    #[test]
    fn test_mir_opt_init_static_str_invalidates_slot_cache() {
        use crate::mir::opt::MirOptimizer;

        let raw = vec![
            MirInst::LoadImm { dst: 0, imm: 999 },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::StackLoad {
                dst: 1,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::Ret { src: 1 },
        ];
        let (opt, _) = MirOptimizer::optimize(&raw);
        let mut mf = wrap_main(opt);
        mf.functions[0].strings = vec!["abc".to_string()];
        let (ret, _, _) = MirVm::execute_audited(&mf, &[]).unwrap();
        assert_eq!(ret, 0);
    }

    #[test]
    fn test_r21_vm_null_ptr_guard_vs_main_slot_zero() {
        let null_insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
            MirInst::StackStore { base_slot: 1, index_reg: 0, has_index: false, src: 0 },
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 1,
            }),
            MirInst::StackLoad { dst: 1, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::Ret { src: 1 },
        ];
        let mf_null = wrap_main(null_insts);
        let err = MirVm::execute_audited(&mf_null, &[]).unwrap_err();
        assert!(
            err.contains("null pointer dereference"),
            "expected null pointer guard error, got: {err}"
        );

        // Main frame slot 0 gets VM_STACK_PTR_TAG (-1) and must copy legitimately.
        let valid_insts = vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 2,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 4,
                ptr_slot: 2,
                slot_count: 1,
            }),
            MirInst::LoadImm { dst: 1, imm: 77 },
            MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 1 },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 2,
                src_slot: 5,
                slot_count: 1,
            }),
            MirInst::StackLoad { dst: 2, base_slot: 4, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 3, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::BinOp { op: BinaryOp::Add, dst: 4, lhs: 2, rhs: 3 },
            MirInst::Ret { src: 4 },
        ];
        let mf_ok = wrap_main(valid_insts);
        let (ret, _, _) = MirVm::execute_audited(&mf_ok, &[]).unwrap();
        assert_eq!(ret, 119);
    }

#[test]
fn test_a1_vm_ieee754_ops_saturating_casts_and_display() {
    use crate::mir::{FloatBinOp, FloatCmpOp, FloatCvtKind, MirFloatOp};
    let pool = vec![
        (-0.0f64).to_bits(),
        2.5f64.to_bits(),
        1e30f64.to_bits(),
        (-1e30f64).to_bits(),
        f64::NAN.to_bits(),
        (-1.5f32).to_bits() as u64,
    ];
    let insts = vec![
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 1, pool_idx: 0, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 2, pool_idx: 1, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 3, pool_idx: 2, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 4, pool_idx: 3, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 5, pool_idx: 4, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 6, pool_idx: 5, is_f64: false }),
        MirInst::FloatOp(MirFloatOp::Print { src: 1, is_f64: true, newline: true }),
        MirInst::FloatOp(MirFloatOp::Print { src: 2, is_f64: true, newline: true }),
        MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Rem, is_f64: true, dst: 7, lhs: 2, rhs: 2 }),
        MirInst::FloatOp(MirFloatOp::Print { src: 7, is_f64: true, newline: true }),
        MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 2, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::StackLoad { dst: 8, base_slot: 0, index_reg: 0, has_index: false, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::Cmp { op: FloatCmpOp::Eq, is_f64: true, dst: 9, lhs: 8, rhs: 2 }),
        MirInst::PrintInt { src: 9, newline: true },
        MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI32, dst: 10, src: 5 }),
        MirInst::PrintInt { src: 10, newline: true },
        MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI32, dst: 11, src: 3 }),
        MirInst::PrintInt { src: 11, newline: true },
        MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI32, dst: 12, src: 4 }),
        MirInst::PrintInt { src: 12, newline: true },
        MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F32ToU32, dst: 13, src: 6 }),
        MirInst::PrintInt { src: 13, newline: true },
        MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::F64ToI64, dst: 14, src: 3 }),
        MirInst::FloatOp(MirFloatOp::Cvt { kind: FloatCvtKind::I64ToF64, dst: 15, src: 14 }),
        MirInst::FloatOp(MirFloatOp::Cmp { op: FloatCmpOp::Gt, is_f64: true, dst: 16, lhs: 15, rhs: 1 }),
        MirInst::Ret { src: 16 },
    ];
    let mut mf = wrap_main(insts);
    mf.functions[0].float_consts = pool;
    let (ret, out, _) = MirVm::execute_audited(&mf, &[]).unwrap();
    assert_eq!(ret, 1);
    assert_eq!(
        out,
        format!("-0\n2.5\n0\n1\n0\n{}\n{}\n0\n", i32::MAX, i32::MIN)
    );
}
