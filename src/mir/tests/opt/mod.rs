mod passes;
mod std_rt;

use super::MirOptimizer;
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BinaryOp, BorrowKind, ExprId, IsaKind, OptLevel, Span, SymbolId, TypeId};
use crate::mir::regalloc::{LinearScanRegAlloc, RegLocation};
use crate::mir::{
    CallArgEntry, MirFunction, MirInst, MirLowerer, MirModule, MirOptStats, MirVecOp, MirVm,
};
use std::collections::{HashMap, HashSet};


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
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let module = MirModule {
        functions: vec![mf],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };
    MirVm::execute(&module, args)
}

#[test]
fn test_opt_eliminates_redundant_stack_loads_and_preserves_invalidation() {
    let raw = vec![
        MirInst::LoadParam { dst: 1, param_idx: 0 },
        // Store-to-load forwarding (non-constant)
        MirInst::StackStore {
            base_slot: 0,
            index_reg: 0,
            has_index: false,
            src: 1,
        },
        MirInst::StackLoad {
            dst: 2,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        // Redundant second load from slot 0
        MirInst::StackLoad {
            dst: 3,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        // Load-load forwarding on slot 1 (no preceding store)
        MirInst::StackLoad {
            dst: 4,
            base_slot: 1,
            index_reg: 0,
            has_index: false,
        },
        MirInst::StackLoad {
            dst: 5,
            base_slot: 1,
            index_reg: 0,
            has_index: false,
        },
        // Dynamic indexed store must invalidate slot 0 & slot 1
        MirInst::LoadImm { dst: 6, imm: 0 },
        MirInst::LoadImm { dst: 7, imm: 99 },
        MirInst::StackStore {
            base_slot: 0,
            index_reg: 6,
            has_index: true,
            src: 7,
        },
        // Must reload slot 0 after dynamic indexed store
        MirInst::StackLoad {
            dst: 8,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 9,
            lhs: 2,
            rhs: 3,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 10,
            lhs: 4,
            rhs: 5,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 11,
            lhs: 9,
            rhs: 10,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 12,
            lhs: 11,
            rhs: 8,
        },
        MirInst::Ret { src: 12 },
    ];

    let (opt, _stats) = MirOptimizer::optimize(&raw);
    let raw_loads = raw
        .iter()
        .filter(|i| matches!(i, MirInst::StackLoad { .. }))
        .count();
    let opt_loads = opt
        .iter()
        .filter(|i| matches!(i, MirInst::StackLoad { .. }))
        .count();
    assert_eq!(raw_loads, 5);
    // Only slot 1 initial load and slot 0 post-indexed-store reload remain.
    assert_eq!(opt_loads, 2, "optimized MIR: {:?}", opt);

    let r0 = run_single_fn(raw, vec![], &[15]);
    let r2 = run_single_fn(opt, vec![], &[15]);
    assert_eq!(r0, r2);
    // 15 + 15 + 0 + 0 + 99 = 129
    assert_eq!(r0.0, 129);
}

#[test]
fn test_opt_stack_load_invalidated_across_call_and_label_join() {
    let mut pool = vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)];
    let raw = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 },
        MirInst::StackStore {
            base_slot: 0,
            index_reg: 0,
            has_index: false,
            src: 0,
        },
        MirInst::Call {
            dst: 1,
            callee_idx: 0,
            arg_start: 0,
            arg_count: 1,
            ret_flags: 0,
        },
        // Must NOT forward slot 0 across a Call boundary
        MirInst::StackLoad {
            dst: 2,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        MirInst::JumpIfZero {
            cond_reg: 1,
            target_label: 5,
        },
        MirInst::Label(5),
        // Must NOT forward slot 0 across a Label join
        MirInst::StackLoad {
            dst: 3,
            base_slot: 0,
            index_reg: 0,
            has_index: false,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 4,
            lhs: 2,
            rhs: 3,
        },
        MirInst::Ret { src: 4 },
    ];
    let mut fc = Vec::new();
    let (opt, _) = MirOptimizer::optimize_with_pools(&raw, &mut fc, &mut [], &mut pool, &[]);
    let load_cnt = opt
        .iter()
        .filter(|i| matches!(i, MirInst::StackLoad { .. }))
        .count();
    assert_eq!(load_cnt, 2, "Both StackLoads after Call and Label must remain: {:?}", opt);
}

#[test]
fn test_opt_lowered_isomorphic_generic_instances_converge_to_identical_mir() {
    use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef};
    use crate::core::{OptLevel, Span, TypeId};
    use crate::mir::MirLowerer;

    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    // Two isomorphic structs with different type params/fields (`BoxI32 { v: i32 }` and `BoxU32 { v: u32 }`)
    let s1 = t.symbols.intern("BoxI32");
    let s2 = t.symbols.intern("BoxU32");
    let fv = t.symbols.intern("v");
    t.structs.push(StructDef {
        name: s1,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: fv,
            ty: TypeId::I32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: sp,
    });
    t.structs.push(StructDef {
        name: s2,
        name_span: sp,
        fields: vec![StructFieldDef {
            name: fv,
            ty: TypeId::U32,
            offset_bytes: 0,
            slot_index: 0,
            span: sp,
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: sp,
    });

    // Build two functions doing identical stack struct init + field load + arithmetic,
    // offset by different unused dummy locals so pre-opt vreg/label IDs differ.
    let build_fn = |t: &mut AstTable, fn_name: &str, sname: SymbolId, sty: TypeId, dummy: usize| {
        let p_sym = t.symbols.intern("x");
        let b_sym = t.symbols.intern("b");
        let mut stmts = Vec::new();
        for d in 0..dummy {
            let d_sym = t.symbols.intern(&format!("d_{}_{}", fn_name, d));
            let dv = t.pod.push_expr(ExprView::IntLit(100 + d as i32), sp);
            stmts.push((StmtView::Let { name: d_sym, mutable: false, ty: TypeId::I32, init: dv }, sp));
        }
        let pv = t.pod.push_expr(ExprView::Var(p_sym), sp);
        let (ls, ll) = t.pod.push_expr_list(&[pv]);
        let sinit = t.pod.push_expr(ExprView::StructInit { struct_name: sname, list_start: ls, list_len: ll }, sp);
        stmts.push((StmtView::Let { name: b_sym, mutable: false, ty: sty, init: sinit }, sp));
        let bv = t.pod.push_expr(ExprView::Var(b_sym), sp);
        let fa = t.pod.push_expr(ExprView::FieldAccess { base: bv, field: fv }, sp);
        let c3 = t.pod.push_expr(ExprView::IntLit(3), sp);
        let sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: fa, rhs: c3 }, sp);
        stmts.push((StmtView::Return(sum), sp));
        let (ss, sl) = t.pod.push_stmts(&stmts);
        let f_sym = t.symbols.intern(fn_name);
        t.functions.push(FunctionDef {
            name: f_sym, name_span: sp, params: vec![(p_sym, TypeId::I32)],
            return_ty: TypeId::I32, is_generic: false, receiver_struct: None, receiver_borrow: None,
            self_read_mask: 0, self_write_mask: 0, stmt_start: ss, stmt_len: sl, span: sp,
        });
    };

    build_fn(&mut t, "read_i32", s1, TypeId::struct_type(0), 0);
    build_fn(&mut t, "read_u32", s2, TypeId::struct_type(1), 5);

    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    assert_eq!(m2.functions[0].insts, m2.functions[1].insts);
}

#[test]
fn test_a1_opt_folds_float_consts_preserves_neg_zero_nan_and_side_effects() {
    use crate::mir::{FloatBinOp, FloatCmpOp, MirFloatOp};
    let neg_zero_bits = (-0.0f64).to_bits();
    let nan_bits = f64::NAN.to_bits();
    let two_bits = 2.0f64.to_bits();
    let mut pool = vec![neg_zero_bits, nan_bits, two_bits];

    // 1) Pure constant expressions: -0.0 + (-0.0) == -0.0, NaN != NaN == 1, Print/StackStore kept, dead bin removed
    let mir = vec![
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 10, pool_idx: 0, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 11, pool_idx: 0, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Add, is_f64: true, dst: 12, lhs: 10, rhs: 11 }),
        // Dead op (should be DCE'd)
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 13, pool_idx: 2, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::Bin { op: FloatBinOp::Mul, is_f64: true, dst: 14, lhs: 13, rhs: 13 }),
        // NaN comparison
        MirInst::FloatOp(MirFloatOp::LoadConst { dst: 15, pool_idx: 1, is_f64: true }),
        MirInst::FloatOp(MirFloatOp::Cmp { op: FloatCmpOp::Ne, is_f64: true, dst: 16, lhs: 15, rhs: 15 }),
        // Side effects preserved
        MirInst::FloatOp(MirFloatOp::Print { src: 12, is_f64: true, newline: false }),
        MirInst::FloatOp(MirFloatOp::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 12, is_f64: true }),
        MirInst::Ret { src: 16 },
    ];

    let (opt, stats) = MirOptimizer::optimize_with_floats(&mir, &mut pool);
    assert!(stats.constants_folded >= 2);
    assert!(stats.dead_insts_removed >= 2);
    // Must contain Print, StackStore, Ret with LoadImm 1 (NaN != NaN) and LoadConst for -0.0
    assert!(opt.iter().any(|i| matches!(i, MirInst::FloatOp(MirFloatOp::Print { .. }))));
    assert!(opt.iter().any(|i| matches!(i, MirInst::FloatOp(MirFloatOp::StackStore { .. }))));
    assert!(opt.iter().any(|i| matches!(i, MirInst::LoadImm { imm: 1, .. })));
    let loaded_neg_zero = opt.iter().find_map(|i| match *i {
        MirInst::FloatOp(MirFloatOp::LoadConst { pool_idx, is_f64: true, .. }) => Some(pool[pool_idx as usize]),
        _ => None,
    });
    assert_eq!(loaded_neg_zero, Some(neg_zero_bits));
    // Canonical renumbering starts at vreg 0.
    assert!(opt.iter().all(|i| match *i {
        MirInst::FloatOp(MirFloatOp::LoadConst { dst, .. }) => dst < 5,
        _ => true,
    }));
}
fn run_a6_fn(insts: Vec<MirInst>, args: &[i32]) -> (i32, String) {
    run_single_fn(insts, Vec::new(), args)
}

#[test]
fn test_a6_magic_and_pow2_div_rem_bit_exact_across_signed_unsigned_extremes() {
    let samples: Vec<i32> = vec![
        0, 1, -1, 2, -2, 3, -3, 4,
        -4, 7, -7, 8, -8, 11, -11, 13,
        -13, 42, -42, 97, -97, 1023, -1023, 1024,
        -1024, 65535, -65535, 0x4000_0000, -0x4000_0000, i32::MAX, i32::MAX - 1, i32::MIN,
        i32::MIN + 1, i32::MIN + 7,
    ];

    let signed_divisors = [
        -1, 2, -2, 3, -3, 4, -4, 7,
        -7, 8, -8, 10, -10, 11, -11, 13,
        -13, 97, -97, 1000, -1000, 1 << 20, -(1 << 20), i32::MAX,
        i32::MIN + 1, i32::MIN,
    ];

    for &d in &signed_divisors {
        // Test standalone Div, standalone Rem, and combined div+rem with dst==lhs reuse.
        let raw_div = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: d },
            MirInst::BinOp {
                op: BinaryOp::Div,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 2 },
        ];
        let (opt_div, _) = MirOptimizer::optimize(&raw_div);
        assert!(
            !opt_div
                .iter()
                .any(|i| matches!(i, MirInst::BinOp { op: BinaryOp::Div, .. })),
            "Div by {} should be reduced: {:?}",
            d,
            opt_div
        );

        let raw_rem = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: d },
            MirInst::BinOp {
                op: BinaryOp::Rem,
                dst: 0, // in-place overwrite dst == lhs
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 0 },
        ];
        let (opt_rem, _) = MirOptimizer::optimize(&raw_rem);
        assert!(
            !opt_rem
                .iter()
                .any(|i| matches!(i, MirInst::BinOp { op: BinaryOp::Rem, .. })),
            "Rem by {} should be reduced: {:?}",
            d,
            opt_rem
        );

        let raw_pair = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: d },
            MirInst::BinOp {
                op: BinaryOp::Div,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::BinOp {
                op: BinaryOp::Rem,
                dst: 3,
                lhs: 0,
                rhs: 1,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ];
        let (opt_pair, _) = MirOptimizer::optimize(&raw_pair);

        for &x in &samples {
            let exp_q = x.wrapping_div(d);
            let exp_r = if x == i32::MIN && d == -1 {
                0
            } else {
                x.wrapping_rem(d)
            };
            assert_eq!(
                run_a6_fn(opt_div.clone(), &[x]).0,
                exp_q,
                "signed div mismatch for {} / {}",
                x,
                d
            );
            assert_eq!(
                run_a6_fn(opt_rem.clone(), &[x]).0,
                exp_r,
                "signed rem mismatch for {} % {}",
                x,
                d
            );
            assert_eq!(
                run_a6_fn(opt_pair.clone(), &[x]).0,
                exp_q.wrapping_add(exp_r),
                "signed div+rem pair mismatch for {} /% {}",
                x,
                d
            );
        }
    }

    let unsigned_divisors: [u32; 14] = [
        2, 3, 4, 5, 7, 8, 10, 11,
        13, 97, 1024, 0x8000_0000, u32::MAX - 1, u32::MAX,
    ];
    for &du in &unsigned_divisors {
        let d = du as i32;
        let raw_udiv = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: d },
            MirInst::BinOp {
                op: BinaryOp::UDiv,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 2 },
        ];
        let (opt_udiv, _) = MirOptimizer::optimize(&raw_udiv);
        assert!(
            !opt_udiv
                .iter()
                .any(|i| matches!(i, MirInst::BinOp { op: BinaryOp::UDiv, .. })),
            "UDiv by {} should be reduced: {:?}",
            du,
            opt_udiv
        );

        let raw_urem = vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: d },
            MirInst::BinOp {
                op: BinaryOp::URem,
                dst: 0,
                lhs: 0,
                rhs: 1,
            },
            MirInst::Ret { src: 0 },
        ];
        let (opt_urem, _) = MirOptimizer::optimize(&raw_urem);
        assert!(
            !opt_urem
                .iter()
                .any(|i| matches!(i, MirInst::BinOp { op: BinaryOp::URem, .. })),
            "URem by {} should be reduced: {:?}",
            du,
            opt_urem
        );

        for &x in &samples {
            let xu = x as u32;
            assert_eq!(
                run_a6_fn(opt_udiv.clone(), &[x]).0 as u32,
                xu.wrapping_div(du),
                "unsigned div mismatch for {} / {}",
                xu,
                du
            );
            assert_eq!(
                run_a6_fn(opt_urem.clone(), &[x]).0 as u32,
                xu.wrapping_rem(du),
                "unsigned rem mismatch for {} % {}",
                xu,
                du
            );
        }
    }
}

#[test]
fn test_a6_regalloc_11_x64_and_14_a64_pools_with_push_and_load_param_protection() {
    let mut mir = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 },
        MirInst::LoadParam { dst: 1, param_idx: 1 },
        MirInst::LoadParam { dst: 2, param_idx: 2 },
        MirInst::LoadParam { dst: 3, param_idx: 3 },
    ];
    for r in 4..14u16 {
        mir.push(MirInst::LoadImm {
            dst: r,
            imm: r as i32 + 10,
        });
    }
    mir.push(MirInst::VecOp(MirVecOp::Init { base_slot: 0 }));
    mir.push(MirInst::VecOp(MirVecOp::Push {
        base_slot: 0,
        val_reg: 0,
    }));
    mir.push(MirInst::BinOp {
        op: BinaryOp::Add,
        dst: 0,
        lhs: 0,
        rhs: 1,
    });
    for r in 2..14u16 {
        mir.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 0,
            lhs: 0,
            rhs: r,
        });
    }
    mir.push(MirInst::Ret { src: 0 });

    let x64_plan = LinearScanRegAlloc::allocate(&mir, IsaKind::X86_64);
    assert!(
        !x64_plan.has_calls,
        "VecOp::Push must NOT mark function as has_calls"
    );
    assert_eq!(x64_plan.used_pool_indices.len(), 11);

    let a64_plan = LinearScanRegAlloc::allocate(&mir, IsaKind::AArch64);
    assert!(!a64_plan.has_calls);
    assert_eq!(a64_plan.used_pool_indices.len(), 14);
    assert_eq!(a64_plan.spilled_count, 0);

    // LoadParam protection: dead/early LoadParams must never share a physical reg at entry.
    let param_mir = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 },
        MirInst::LoadParam { dst: 1, param_idx: 1 },
        MirInst::LoadParam { dst: 2, param_idx: 2 },
        MirInst::LoadParam { dst: 3, param_idx: 3 },
        MirInst::LoadParam { dst: 4, param_idx: 4 },
        MirInst::LoadParam { dst: 5, param_idx: 5 },
        MirInst::Ret { src: 5 },
    ];
    let p_plan = LinearScanRegAlloc::allocate(&param_mir, IsaKind::X86_64);
    let mut param_locs = HashSet::new();
    for r in 0..6u16 {
        if let RegLocation::Phys(pr) = p_plan.loc_of(r) {
            assert!(
                param_locs.insert(pr),
                "LoadParam vreg {} collided on Phys({})",
                r,
                pr
            );
        }
    }
    assert_eq!(param_locs.len(), 6);
}

#[test]
fn test_a6_short_loop_unroll_fib_40_o0_eq_o2_and_zero_branches() {
    // fib_loop with 40 iterations and dynamic initial seed (so unroll is observable without pure const collapse)
    let raw = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 }, // a = param0
        MirInst::LoadImm { dst: 1, imm: 1 },         // b = 1
        MirInst::LoadImm { dst: 2, imm: 0 },         // i = 0
        MirInst::LoadImm { dst: 3, imm: 40 },        // limit = 40
        MirInst::LoadImm { dst: 4, imm: 1 },         // one = 1
        MirInst::Label(0),
        MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: 5,
            lhs: 2,
            rhs: 3,
        },
        MirInst::JumpIfZero {
            cond_reg: 5,
            target_label: 1,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 6,
            lhs: 0,
            rhs: 1,
        },
        MirInst::MoveReg { dst: 0, src: 1 },
        MirInst::MoveReg { dst: 1, src: 6 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 2,
            lhs: 2,
            rhs: 4,
        },
        MirInst::Jump(0),
        MirInst::Label(1),
        MirInst::Ret { src: 0 },
    ];

    let (opt, _) = MirOptimizer::optimize(&raw);
    assert!(
        !opt.iter()
            .any(|i| matches!(i, MirInst::Jump(_) | MirInst::JumpIfZero { .. })),
        "40-iteration scalar loop must fully unroll into straight-line code: {:?}",
        opt
    );
    assert_eq!(run_a6_fn(raw.clone(), &[0]).0, 102_334_155);
    assert_eq!(
        run_a6_fn(raw.clone(), &[0]),
        run_a6_fn(opt.clone(), &[0])
    );
    assert_eq!(run_a6_fn(raw, &[3]), run_a6_fn(opt, &[3]));
}

#[test]
fn test_a6_licm_and_bce_hoist_vec_len_and_eliminate_bounds_checks() {
    // Long loop (100 iterations, > 40 unroll cap):
    // let mut sum = 0; let mut i = 0; while i < v.len() { sum += v[i]; i += 1; }
    let raw = vec![
        MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
        MirInst::LoadImm { dst: 10, imm: 0 },
        MirInst::LoadImm { dst: 11, imm: 100 },
        MirInst::LoadImm { dst: 12, imm: 1 },
        // Populate vec in setup loop (Label 0..1)
        MirInst::Label(0),
        MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: 13,
            lhs: 10,
            rhs: 11,
        },
        MirInst::JumpIfZero {
            cond_reg: 13,
            target_label: 1,
        },
        MirInst::VecOp(MirVecOp::Push {
            base_slot: 0,
            val_reg: 10,
        }),
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 10,
            lhs: 10,
            rhs: 12,
        },
        MirInst::Jump(0),
        MirInst::Label(1),
        // Read-only iteration loop (Label 2..3): LICM should hoist StackLoad(slot=2) and BCE should emit GetUnchecked
        MirInst::LoadImm { dst: 0, imm: 0 }, // sum = 0
        MirInst::LoadImm { dst: 1, imm: 0 }, // i = 0
        MirInst::Label(2),
        MirInst::StackLoad {
            dst: 2,
            base_slot: 2, // vec.len
            index_reg: 0,
            has_index: false,
        },
        MirInst::BinOp {
            op: BinaryOp::Lt,
            dst: 3,
            lhs: 1,
            rhs: 2,
        },
        MirInst::JumpIfZero {
            cond_reg: 3,
            target_label: 3,
        },
        MirInst::LoadImm { dst: 9, imm: 3 }, // invariant LoadImm inside loop
        MirInst::VecOp(MirVecOp::Get {
            dst: 4,
            base_slot: 0,
            index_reg: 1,
        }),
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 5,
            lhs: 4,
            rhs: 9,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 0,
            lhs: 0,
            rhs: 5,
        },
        MirInst::LoadImm { dst: 6, imm: 1 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 1,
            lhs: 1,
            rhs: 6,
        },
        MirInst::Jump(2),
        MirInst::Label(3),
        MirInst::VecOp(MirVecOp::Free {
            base_slot: 0,
            elem_bytes: 4,
        }),
        MirInst::Ret { src: 0 },
    ];

    let (opt, _) = MirOptimizer::optimize(&raw);
    assert!(
        opt.iter()
            .any(|i| matches!(i, MirInst::VecOp(MirVecOp::GetUnchecked { .. }))),
        "Expected BCE GetUnchecked in loop: {:?}",
        opt
    );
    // Setup loop still has Push (never hoisted), read-only loop has GetUnchecked and its StackLoad(base_slot: 2) hoisted before loop header.
    let mut seen_get_unchecked = false;
    let mut stack_load_after_last_label = false;
    for (idx, &inst) in opt.iter().enumerate() {
        if matches!(inst, MirInst::VecOp(MirVecOp::GetUnchecked { .. })) {
            seen_get_unchecked = true;
            // Walk back to the loop header Label and confirm no StackLoad(base_slot: 2) is inside the loop.
            for k in (0..idx).rev() {
                if matches!(opt[k], MirInst::Label(_)) {
                    break;
                }
                if matches!(
                    opt[k],
                    MirInst::StackLoad {
                        base_slot: 2,
                        has_index: false,
                        ..
                    }
                ) {
                    stack_load_after_last_label = true;
                }
            }
        }
    }
    assert!(seen_get_unchecked);
    assert!(
        !stack_load_after_last_label,
        "vec.len StackLoad should be hoisted out of read-only loop: {:?}",
        opt
    );

    let r0 = run_a6_fn(raw, &[]);
    let r2 = run_a6_fn(opt, &[]);
    assert_eq!(r0, r2);
    // sum_{i=0..99} (i + 3) = 4950 + 300 = 5250
    assert_eq!(r0.0, 5250);
}

#[test]
fn test_a6_branchless_select_transforms_filter_and_diamond_o0_eq_o2() {
    // 1) Single-sided filter: if (x & 1) == 0 { acc += x; }
    let raw_filter = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 }, // x
        MirInst::LoadParam { dst: 1, param_idx: 1 }, // acc
        MirInst::LoadImm { dst: 2, imm: 1 },
        MirInst::BinOp {
            op: BinaryOp::BitAnd,
            dst: 3,
            lhs: 0,
            rhs: 2,
        },
        MirInst::LoadImm { dst: 4, imm: 0 },
        MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 5,
            lhs: 3,
            rhs: 4,
        },
        MirInst::JumpIfZero {
            cond_reg: 5,
            target_label: 0,
        },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 6,
            lhs: 1,
            rhs: 0,
        },
        MirInst::MoveReg { dst: 1, src: 6 },
        MirInst::Label(0),
        MirInst::Ret { src: 1 },
    ];
    let (opt_filter, _) = MirOptimizer::optimize(&raw_filter);
    assert!(
        opt_filter
            .iter()
            .any(|i| matches!(i, MirInst::Select { .. }))
            && !opt_filter
                .iter()
                .any(|i| matches!(i, MirInst::JumpIfZero { .. })),
        "Filter if should convert to branchless Select: {:?}",
        opt_filter
    );
    for (x, acc) in [(4, 10), (5, 10), (0, -3), (-7, 20), (-8, 20)] {
        assert_eq!(
            run_a6_fn(raw_filter.clone(), &[x, acc]),
            run_a6_fn(opt_filter.clone(), &[x, acc])
        );
    }

    // 2) Two-sided diamond: if cond > 0 { x + 7 } else { x - 3 }
    let raw_diamond = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 },
        MirInst::LoadImm { dst: 1, imm: 0 },
        MirInst::BinOp {
            op: BinaryOp::Gt,
            dst: 2,
            lhs: 0,
            rhs: 1,
        },
        MirInst::JumpIfZero {
            cond_reg: 2,
            target_label: 10,
        },
        MirInst::LoadImm { dst: 3, imm: 7 },
        MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 4,
            lhs: 0,
            rhs: 3,
        },
        MirInst::Jump(11),
        MirInst::Label(10),
        MirInst::LoadImm { dst: 5, imm: 3 },
        MirInst::BinOp {
            op: BinaryOp::Sub,
            dst: 4,
            lhs: 0,
            rhs: 5,
        },
        MirInst::Label(11),
        MirInst::Ret { src: 4 },
    ];
    let (opt_diamond, _) = MirOptimizer::optimize(&raw_diamond);
    assert!(
        opt_diamond
            .iter()
            .any(|i| matches!(i, MirInst::Select { .. }))
            && !opt_diamond
                .iter()
                .any(|i| matches!(i, MirInst::Jump(_) | MirInst::JumpIfZero { .. })),
        "Diamond if-else should convert to branchless Select: {:?}",
        opt_diamond
    );
    for x in [-10, -1, 0, 1, 15] {
        assert_eq!(
            run_a6_fn(raw_diamond.clone(), &[x]),
            run_a6_fn(opt_diamond.clone(), &[x])
        );
    }
}

#[test]
fn test_a6_multi_round_inlining_and_cost_model_cap() {
    // 3-level call chain: leaf -> mid -> main
    let make_fn = |name: &str, callees: Vec<String>, insts: Vec<MirInst>, pool: Vec<CallArgEntry>| {
        MirFunction {
            name_sym: SymbolId(1),
            symbol_name: name.to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees,
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: pool,
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(), is_cold: false,
            c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
        }
    };

    // leaf(x): returns x * 3 + 1
    let leaf = make_fn(
        "leaf",
        vec![],
        vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::LoadImm { dst: 1, imm: 3 },
            MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            MirInst::LoadImm { dst: 3, imm: 1 },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ],
        vec![],
    );
    // mid(x): calls leaf(x) + 5 (45 insts padded with harmless adds so > 36 old limit!)
    let mut mid_insts = vec![
        MirInst::LoadParam { dst: 0, param_idx: 0 },
        MirInst::Call {
            dst: 1,
            callee_idx: 0,
            arg_start: 0,
            arg_count: 1,
            ret_flags: 0,
        },
        MirInst::LoadImm { dst: 2, imm: 1 },
    ];
    for _ in 0..42 {
        mid_insts.push(MirInst::BinOp {
            op: BinaryOp::Add,
            dst: 1,
            lhs: 1,
            rhs: 2,
        });
    }
    mid_insts.push(MirInst::Ret { src: 1 });
    let mid = make_fn(
        "mid",
        vec!["leaf".to_string()],
        mid_insts,
        vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)],
    );
    // main(x): calls mid(x)
    let main_fn = make_fn(
        "main",
        vec!["mid".to_string()],
        vec![
            MirInst::LoadParam { dst: 0, param_idx: 0 },
            MirInst::Call {
                dst: 1,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::Ret { src: 1 },
        ],
        vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)],
    );

    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("leaf".to_string(), 0);
    name_to_fn.insert("mid".to_string(), 1);
    name_to_fn.insert("main".to_string(), 2);
    let mut module = MirModule {
        functions: vec![leaf, mid, main_fn],
        entry_index: 2,
        sym_to_fn: HashMap::new(),
        name_to_fn, vtables: Vec::new(),
        extern_imports: Vec::new(), c_abi_sigs: Vec::new(), source_files: None,
    };

    let expected = MirVm::execute(&module, &[10]);
    super::optimize_mir_module(&mut module);
    let actual = MirVm::execute(&module, &[10]);
    assert_eq!(expected, actual);
    assert_eq!(actual.0, 10 * 3 + 1 + 42);
    assert!(
        !module.functions[2]
            .insts
            .iter()
            .any(|i| matches!(i, MirInst::Call { .. })),
        "Multi-round inlining must inline leaf -> mid -> main: {:?}",
        module.functions[2].insts
    );
}

#[test]
fn test_a6_hashmap_uses_single_slot_field_ops_zero_get_set_slots_and_zero_leak() {
    let sp = Span::new(0, 1);
    let mut t = AstTable::default();
    let call_e = |t: &mut AstTable, name: &str, args: &[ExprId]| -> ExprId {
        let sym = t.symbols.intern(name);
        let (ls, ll) = t.pod.push_expr_list(args);
        t.pod.push_expr(
            ExprView::Call {
                callee: sym,
                list_start: ls,
                arg_count: ll,
            },
            sp,
        )
    };

    let m_sym = t.symbols.intern("m");
    let m_var = t.pod.push_expr(ExprView::Var(m_sym), sp);
    let m_ref = t.pod.push_expr(
        ExprView::Borrow {
            target: m_sym,
            kind: BorrowKind::Shared,
        },
        sp,
    );
    let m_new = call_e(&mut t, "HashMap::new", &[]);
    let k1 = t.pod.push_expr(ExprView::IntLit(7), sp);
    let k2 = t.pod.push_expr(ExprView::IntLit(19), sp);
    let v1 = t.pod.push_expr(ExprView::IntLit(100), sp);
    let v2 = t.pod.push_expr(ExprView::IntLit(200), sp);
    let v3 = t.pod.push_expr(ExprView::IntLit(300), sp);
    let ins1 = call_e(&mut t, "HashMap::insert", &[m_var, k1, v1]);
    let ins2 = call_e(&mut t, "HashMap::insert", &[m_var, k2, v2]);
    let ins3 = call_e(&mut t, "HashMap::insert", &[m_var, k1, v3]);
    let rem2 = call_e(&mut t, "HashMap::remove", &[m_var, k2]);
    let has1 = call_e(&mut t, "HashMap::contains_key", &[m_ref, k1]);
    let has2 = call_e(&mut t, "HashMap::contains_key", &[m_ref, k2]);
    let idx1 = call_e(&mut t, "HashMap::index", &[m_ref, k1]);
    let sum1 = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: idx1,
            rhs: has1,
        },
        sp,
    );
    let res = t.pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Sub,
            lhs: sum1,
            rhs: has2,
        },
        sp,
    );

    let stmts = vec![
        (
            StmtView::Let {
                name: m_sym,
                mutable: true,
                ty: TypeId::map_of(TypeId::I32, TypeId::I32),
                init: m_new,
            },
            sp,
        ),
        (StmtView::Expr(ins1), sp),
        (StmtView::Expr(ins2), sp),
        (StmtView::Expr(ins3), sp),
        (StmtView::Expr(rem2), sp),
        (StmtView::Return(res), sp),
    ];
    let (ss, sl) = t.pod.push_stmts(&stmts);
    let main_sym = t.symbols.intern("main");
    t.functions.push(FunctionDef {
        name: main_sym,
        name_span: sp,
        params: vec![],
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp,
    });

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    let insts = &m2.functions[0].insts;
    assert!(
        !insts.iter().any(|i| matches!(i, MirInst::VecOp(MirVecOp::GetSlots { .. } | MirVecOp::SetSlots { .. }))),
        "HashMap must use GetSlotField/SetSlotField instead of GetSlots/SetSlots"
    );
    assert!(
        insts.iter().any(|i| matches!(i, MirInst::VecOp(MirVecOp::GetSlotField { .. })))
            && insts.iter().any(|i| matches!(i, MirInst::VecOp(MirVecOp::SetSlotField { .. }))),
        "Expected GetSlotField and SetSlotField in HashMap MIR"
    );

    let (r0, _, a0) = MirVm::execute_audited(&m0, &[]).unwrap();
    let (r2, _, a2) = MirVm::execute_audited(&m2, &[]).unwrap();
    assert_eq!(r0, 301);
    assert_eq!(r0, r2);
    assert_eq!(a0.live_allocs, 0);
    assert_eq!(a2.live_allocs, 0);
    assert_eq!(a0.double_frees, 0);
    assert_eq!(a2.double_frees, 0);
}
