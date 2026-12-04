use crate::core::{BinaryOp, IsaKind, SymbolId};
use crate::mir::opt::MirOptimizer;
use crate::mir::regalloc::LinearScanRegAlloc;
use crate::mir::vm::MirVm;
use crate::mir::{MirFunction, MirInst, MirModule, MirOptStats};
use std::collections::HashMap;

fn run_single_fn(insts: Vec<MirInst>, strings: Vec<String>, args: &[i32]) -> (i32, String) {
    let mf = MirFunction {
        name_sym: SymbolId(1),
        symbol_name: "main".to_string(),
        agg_slots: 16,
        strings,
        callees: Vec::new(),
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None,
        export_symbol: None,
        c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let module = MirModule {
        functions: vec![mf],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
        vtables: Vec::new(),
        extern_imports: Vec::new(),
        c_abi_sigs: Vec::new(), source_files: None,
    };
    MirVm::execute(&module, args)
}

#[test]
fn test_opt_local_cse_eliminates_duplicate_pure_ops_and_preserves_self_update() {
    let raw = vec![
        MirInst::LoadParam { dst: 10, param_idx: 0 },
        MirInst::LoadParam { dst: 11, param_idx: 1 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 12,
            lhs: 10,
            rhs: 11,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 13,
            lhs: 11,
            rhs: 10,
        },
        MirInst::LoadByteSlice {
            dst: 14,
            str_idx: 0,
        },
        MirInst::LoadByteSlice {
            dst: 15,
            str_idx: 0,
        },
        MirInst::SliceLen { dst: 16, src: 14 },
        MirInst::SliceLen { dst: 17, src: 15 },
        MirInst::LoadImm { dst: 18, imm: 7 },
        MirInst::LoadImm { dst: 19, imm: 7 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 10,
            lhs: 10,
            rhs: 18,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 20,
            lhs: 10,
            rhs: 19,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 21,
            lhs: 12,
            rhs: 13,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 22,
            lhs: 16,
            rhs: 17,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 23,
            lhs: 21,
            rhs: 22,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 24,
            lhs: 23,
            rhs: 20,
        },
        MirInst::Ret { src: 24 },
    ];

    let (opt, _) = MirOptimizer::optimize(&raw);
    let load_imm_7 = opt
        .iter()
        .filter(|i| matches!(i, MirInst::LoadImm { imm: 7, .. }))
        .count();
    let load_slices = opt
        .iter()
        .filter(|i| matches!(i, MirInst::LoadByteSlice { .. }))
        .count();
    let slice_lens = opt
        .iter()
        .filter(|i| matches!(i, MirInst::SliceLen { .. }))
        .count();
    assert_eq!(load_imm_7, 1, "duplicate LoadImm 7 should be eliminated: {:?}", opt);
    assert_eq!(load_slices, 1, "duplicate LoadByteSlice should be eliminated: {:?}", opt);
    assert_eq!(slice_lens, 1, "duplicate SliceLen should be eliminated: {:?}", opt);

    let r0 = run_single_fn(raw, vec!["abc".to_string()], &[3, 4]);
    let r2 = run_single_fn(opt, vec!["abc".to_string()], &[3, 4]);
    assert_eq!(r0, r2);
    assert_eq!(r0.0, 37);
}

#[test]
fn test_opt_canonical_renumber_makes_isomorphic_generics_identical() {
    let insts_a = vec![
        MirInst::LoadParam { dst: 40, param_idx: 0 },
        MirInst::LoadImm { dst: 41, imm: 10 },
        MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: 42,
            lhs: 40,
            rhs: 41,
        },
        MirInst::JumpIfZero {
            cond_reg: 42,
            target_label: 77,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 43,
            lhs: 40,
            rhs: 41,
        },
        MirInst::Ret { src: 43 },
        MirInst::Label(77),
        MirInst::Ret { src: 40 },
    ];
    let insts_b = vec![
        MirInst::LoadParam { dst: 5, param_idx: 0 },
        MirInst::LoadImm { dst: 120, imm: 10 },
        MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: 99,
            lhs: 5,
            rhs: 120,
        },
        MirInst::JumpIfZero {
            cond_reg: 99,
            target_label: 305,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 201,
            lhs: 5,
            rhs: 120,
        },
        MirInst::Ret { src: 201 },
        MirInst::Label(305),
        MirInst::Ret { src: 5 },
    ];

    let (opt_a, _) = MirOptimizer::optimize(&insts_a);
    let (opt_b, _) = MirOptimizer::optimize(&insts_b);
    assert_eq!(opt_a, opt_b, "Canonical renumbering must produce identical MIR");
    assert_eq!(
        LinearScanRegAlloc::allocate(&opt_a, IsaKind::X86_64).locations,
        LinearScanRegAlloc::allocate(&opt_b, IsaKind::X86_64).locations
    );
    assert_eq!(opt_a[0], MirInst::LoadParam { dst: 0, param_idx: 0 });
    assert_eq!(opt_a[1], MirInst::LoadImm { dst: 1, imm: 10 });
    assert!(opt_a.iter().any(|i| matches!(i, MirInst::Label(0))));
}
