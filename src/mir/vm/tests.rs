    use super::*;
    use crate::core::SymbolId;
    use crate::mir::{MirFunction, MirOptStats};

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
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(), is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(), source_files: None,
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

#[test]
fn test_a3_vm_int64_arith_casts_stack64_and_print64() {
    let hi_val: i64 = (0x1234_5678i64 << 32) | 0x9ABC_DEF0i64;
    let insts = vec![
        MirInst::LoadImm64 {
            dst: 1,
            lo: hi_val as u32,
            hi: (hi_val >> 32) as u32,
        },
        MirInst::LoadImm64 { dst: 2, lo: 16, hi: 0 },
        MirInst::BinOp64 {
            op: BinaryOp::Add,
            dst: 3,
            lhs: 1,
            rhs: 2,
        },
        MirInst::StackStore64 {
            base_slot: 0,
            index_reg: 0,
            has_index: false,
            src: 3,
        },
        MirInst::StackLoad64 {
            dst: 4,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        MirInst::LoadImm64 { dst: 5, lo: 32, hi: 0 },
        MirInst::BinOp64 {
            op: BinaryOp::UShr,
            dst: 6,
            lhs: 4,
            rhs: 5,
        },
        MirInst::IntCvt {
            dst: 7,
            src: 6,
            src_bits: 64,
            dst_bits: 32,
            signed: true,
        },
        // u32(0xFFFF_FFFF) zero-extended to i64 must be +4294967295
        MirInst::LoadImm { dst: 8, imm: -1 },
        MirInst::IntCvt {
            dst: 9,
            src: 8,
            src_bits: 32,
            dst_bits: 64,
            signed: false,
        },
        MirInst::PrintInt64 {
            src: 9,
            signed: true,
            newline: true,
        },
        MirInst::LoadImm64 {
            dst: 10,
            lo: u32::MAX,
            hi: u32::MAX,
        },
        MirInst::PrintInt64 {
            src: 10,
            signed: false,
            newline: true,
        },
        MirInst::Ret { src: 7 },
    ];
    let mf = wrap_main(insts);
    let (ret, out, _) = MirVm::execute_audited(&mf, &[]).unwrap();
    assert_eq!(ret, 0x1234_5678);
    assert_eq!(out, format!("4294967295\n{}\n", u64::MAX));
}

#[test]
fn test_a3_vm_atomics_cas_rmw_and_opt_barrier() {
    use crate::mir::opt::MirOptimizer;
    use crate::mir::{AtomicOrdering, AtomicRmwOp, MirAtomicOp, MirPtrOp};

    let raw = vec![
        MirInst::PtrOp(MirPtrOp::AddrOfSlot {
            ptr_slot: 2,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        }),
        MirInst::LoadImm { dst: 1, imm: 10 },
        MirInst::StackStore {
            base_slot: 0,
            index_reg: 0,
            has_index: false,
            src: 1,
        },
        // Atomic barrier must prevent forwarding constant `10` across Fence/Rmw
        MirInst::LoadImm { dst: 2, imm: 5 },
        MirInst::AtomicOp(MirAtomicOp::Rmw {
            op: AtomicRmwOp::Add,
            dst_old: 3,
            ptr_slot: 2,
            val_reg: 2,
            width_bytes: 4,
            ordering: AtomicOrdering::SeqCst,
        }),
        MirInst::StackLoad {
            dst: 4,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        MirInst::LoadImm { dst: 5, imm: 15 },
        MirInst::LoadImm { dst: 6, imm: 42 },
        MirInst::AtomicOp(MirAtomicOp::Cas {
            dst_old: 7,
            dst_ok: 8,
            ptr_slot: 2,
            expected_reg: 5,
            new_reg: 6,
            width_bytes: 4,
            ord_pair: MirAtomicOp::pack_cas_ord(AtomicOrdering::AcqRel, AtomicOrdering::Acquire),
        }),
        MirInst::AtomicOp(MirAtomicOp::Fence {
            ordering: AtomicOrdering::SeqCst,
            compiler_only: false,
        }),
        MirInst::AtomicOp(MirAtomicOp::Load {
            dst: 9,
            ptr_slot: 2,
            width_bytes: 4,
            ordering: AtomicOrdering::Acquire,
        }),
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 10,
            lhs: 3,
            rhs: 4,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 11,
            lhs: 10,
            rhs: 9,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 12,
            lhs: 11,
            rhs: 8,
        },
        MirInst::Ret { src: 12 },
    ];

    let (opt, _) = MirOptimizer::optimize(&raw);
    assert!(opt.iter().any(|i| matches!(i, MirInst::AtomicOp(MirAtomicOp::Fence { .. }))));
    assert!(opt.iter().any(|i| matches!(i, MirInst::AtomicOp(MirAtomicOp::Cas { .. }))));

    let (r0, _, _) = MirVm::execute_audited(&wrap_main(raw), &[]).unwrap();
    let (r2, _, _) = MirVm::execute_audited(&wrap_main(opt), &[]).unwrap();
    // old(10) + mid(15) + final(42) + ok(1) = 68
    assert_eq!(r0, 68);
    assert_eq!(r2, 68);
}

#[test]
fn test_a3_vm_inline_asm_sim_and_opt_barrier() {
    use crate::core::cold_meta::{AsmDir, AsmOptions};
    use crate::mir::opt::MirOptimizer;
    use crate::mir::{MirAsmOperand, MirAsmSpec};

    let mut asms = vec![MirAsmSpec {
        template: "nop; mfence; add $0, $1".to_string(),
        operands: vec![
            MirAsmOperand {
                dir: AsmDir::InOut,
                fixed_reg: None,
                vreg: 20,
            },
            MirAsmOperand {
                dir: AsmDir::In,
                fixed_reg: None,
                vreg: 21,
            },
        ],
        options: AsmOptions::default(),
    }];
    let raw = vec![
        MirInst::LoadImm64 { dst: 20, lo: 30, hi: 1 },
        MirInst::LoadImm64 { dst: 21, lo: 12, hi: 0 },
        MirInst::InlineAsm { spec_idx: 0 },
        MirInst::StackStore64 {
            base_slot: 0,
            index_reg: 0,
            has_index: false,
            src: 20,
        },
        MirInst::StackLoad64 {
            dst: 22,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        MirInst::IntCvt {
            dst: 23,
            src: 22,
            src_bits: 64,
            dst_bits: 32,
            signed: true,
        },
        MirInst::Ret { src: 23 },
    ];
    let mut fconsts = Vec::new();
    let (opt, _) = MirOptimizer::optimize_with_asms(&raw, &mut fconsts, &mut asms);
    let mut mf = wrap_main(opt);
    mf.functions[0].inline_asms = asms;
    let (ret, _, _) = MirVm::execute_audited(&mf, &[]).unwrap();
    assert_eq!(ret, 42);
}

#[test]
fn test_wave_a6_part2_vm_fast_path_ops_and_select() {
    use crate::mir::opt::MirOptimizer;

    let raw = vec![
        // Vec<i32> at slot 0: push 10, 20; SetUnchecked[1] = 25; GetUnchecked[0..1] -> 10, 25
        MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
        MirInst::LoadImm { dst: 1, imm: 10 },
        MirInst::LoadImm { dst: 2, imm: 20 },
        MirInst::VecOp(MirVecOp::Push {
            base_slot: 0,
            val_reg: 1,
        }),
        MirInst::VecOp(MirVecOp::Push {
            base_slot: 0,
            val_reg: 2,
        }),
        MirInst::LoadImm { dst: 3, imm: 1 },
        MirInst::LoadImm { dst: 4, imm: 25 },
        MirInst::VecOp(MirVecOp::SetUnchecked {
            base_slot: 0,
            index_reg: 3,
            val_reg: 4,
        }),
        MirInst::LoadImm { dst: 5, imm: 0 },
        MirInst::VecOp(MirVecOp::GetUnchecked {
            dst: 6,
            base_slot: 0,
            index_reg: 5,
        }),
        MirInst::VecOp(MirVecOp::GetUnchecked {
            dst: 7,
            base_slot: 0,
            index_reg: 3,
        }),
        MirInst::VecOp(MirVecOp::Free {
            base_slot: 0,
            elem_bytes: 4,
        }),
        // Vec<Struct(2 slots)> at slot 4: AllocZero(stride=2), SetSlotField(idx=1, field=1, 7), GetSlotField -> 7
        MirInst::VecOp(MirVecOp::AllocZero {
            base_slot: 4,
            stride_slots: 2,
        }),
        MirInst::LoadImm { dst: 8, imm: 7 },
        MirInst::VecOp(MirVecOp::SetSlotField {
            base_slot: 4,
            index_reg: 3,
            src: 8,
            stride_slots: 2,
            field_offset_slots: 1,
        }),
        MirInst::VecOp(MirVecOp::GetSlotField {
            dst: 9,
            base_slot: 4,
            index_reg: 3,
            stride_slots: 2,
            field_offset_slots: 1,
        }),
        MirInst::VecOp(MirVecOp::Free {
            base_slot: 4,
            elem_bytes: 8,
        }),
        // Select: cond = param0; if cond != 0 { 6 (10) } else { 7 (25) } -> + 9 (7)
        MirInst::LoadParam {
            dst: 10,
            param_idx: 0,
        },
        MirInst::Select {
            dst: 11,
            cond_reg: 10,
            true_val: 6,
            false_val: 7,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 12,
            lhs: 11,
            rhs: 9,
        },
        MirInst::Ret { src: 12 },
    ];

    for use_opt in [false, true] {
        let insts = if use_opt {
            MirOptimizer::optimize(&raw).0
        } else {
            raw.clone()
        };
        let mf = wrap_main(insts);
        let (r_true, _, audit_t) = MirVm::execute_audited(&mf, &[1]).unwrap();
        assert_eq!(r_true, 17, "use_opt={use_opt}");
        assert_eq!(audit_t.live_allocs, 0);
        let (r_false, _, audit_f) = MirVm::execute_audited(&mf, &[0]).unwrap();
        assert_eq!(r_false, 32, "use_opt={use_opt}");
        assert_eq!(audit_f.live_allocs, 0);
    }
}
