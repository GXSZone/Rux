use super::MirOptimizer;
use crate::core::{BinaryOp, SymbolId};
use crate::mir::{CallArgEntry, MirFunction, MirInst, MirModule, MirOptStats, MirVm};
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
        inline_hint: Default::default(), is_cold: false,
    };
    let mut name_to_fn = HashMap::new();
    name_to_fn.insert("main".to_string(), 0);
    let module = MirModule {
        functions: vec![mf],
        entry_index: 0,
        sym_to_fn: HashMap::new(),
        name_to_fn,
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
