use crate::core::cold_meta::{FnColdAttr, CrateAttrOp, Const64Kind};
use crate::core::cold_meta::{InlineHint, LangItem};
use crate::core::pod_ast::{
    AstTable, ExprView, FunctionDef, StmtView, StructDef, StructFieldDef,
};
use crate::core::{BinaryOp, ExprId, IsaKind, OptLevel, Span, TypeId};
use crate::mir::regalloc::LinearScanRegAlloc;
use crate::mir::{BitIntrinsicKind, MirInst, MirIntrinsicOp, MirLowerer, MirVm};

fn sp() -> Span {
    Span::new(0, 1)
}

fn push_call(table: &mut AstTable, callee: &str, args: &[ExprId]) -> ExprId {
    let csym = table.symbols.intern(callee);
    let (ls, ac) = table.pod.push_expr_list(args);
    table.pod.push_expr(
        ExprView::Call {
            callee: csym,
            list_start: ls,
            arg_count: ac,
        },
        sp(),
    )
}

fn push_fn(
    table: &mut AstTable,
    name: &str,
    params: Vec<(&str, TypeId)>,
    return_ty: TypeId,
    stmts: &[(StmtView, Span)],
) -> usize {
    let p = params
        .into_iter()
        .map(|(n, ty)| (table.symbols.intern(n), ty))
        .collect();
    let (ss, sl) = table.pod.push_stmts(stmts);
    let idx = table.functions.len();
    table.functions.push(FunctionDef {
        name: table.symbols.intern(name),
        name_span: sp(),
        params: p,
        return_ty,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ss,
        stmt_len: sl,
        span: sp(),
    });
    idx
}

#[test]
fn test_a5_mir_transmute_lowering_and_vm_execution() {
    let mut t = AstTable::default();
    let pair16 = t.symbols.intern("Pair16");
    let fa = t.symbols.intern("a");
    let fb = t.symbols.intern("b");
    let pair_ty = TypeId::struct_type(0);
    t.structs.push(StructDef {
        name: pair16,
        name_span: sp(),
        fields: vec![
            StructFieldDef { name: fa, ty: TypeId::U16, offset_bytes: 0, slot_index: 0, span: sp() },
            StructFieldDef { name: fb, ty: TypeId::U16, offset_bytes: 2, slot_index: 0, span: sp() },
        ],
        size_bytes: 4,
        align_bytes: 2,
        total_slots: 1,
        is_copy: true,
        span: sp(),
    });

    let f32_bits_1_5 = t.cold.intern_const64(Const64Kind::Float, 1.5f32.to_bits() as u64);
    let f64_bits_n2_25 = t.cold.intern_const64(Const64Kind::Float, (-2.25f64).to_bits());
    let e_f32 = t.pod.push_expr(ExprView::FloatLit { is_f64: false, pool_idx: f32_bits_1_5 }, sp());
    let e_f64 = t.pod.push_expr(ExprView::FloatLit { is_f64: true, pool_idx: f64_bits_n2_25 }, sp());
    let tm_f32_u32 = t.pod.push_expr(ExprView::Transmute { expr: e_f32, target_ty: TypeId::U32 }, sp());
    let tm_f64_u64 = t.pod.push_expr(ExprView::Transmute { expr: e_f64, target_ty: TypeId::U64 }, sp());

    let mk_u8 = |tbl: &mut AstTable, v: i32| {
        let lit = tbl.pod.push_expr(ExprView::IntLit(v), sp());
        tbl.pod.push_expr(ExprView::Cast { expr: lit, ty: TypeId::U8 }, sp())
    };
    let b0 = mk_u8(&mut t, 0x78);
    let b1 = mk_u8(&mut t, 0x56);
    let b2 = mk_u8(&mut t, 0x34);
    let b3 = mk_u8(&mut t, 0x12);
    let (als, all) = t.pod.push_expr_list(&[b0, b1, b2, b3]);
    let arr_lit = t.pod.push_expr(ExprView::ArrayLit { list_start: als, list_len: all }, sp());
    let arr_sym = t.symbols.intern("arr");
    let e_arr = t.pod.push_expr(ExprView::Var(arr_sym), sp());
    let tm_arr_u32 = t.pod.push_expr(ExprView::Transmute { expr: e_arr, target_ty: TypeId::U32 }, sp());

    let u32_val = t.pod.push_expr(ExprView::IntLit(0x1122_3344), sp());
    let tm_u32_pair = t.pod.push_expr(ExprView::Transmute { expr: u32_val, target_ty: pair_ty }, sp());
    let pair_sym = t.symbols.intern("pair");
    let e_pair = t.pod.push_expr(ExprView::Var(pair_sym), sp());
    let e_pair_a = t.pod.push_expr(ExprView::FieldAccess { base: e_pair, field: fa }, sp());
    let e_pair_b = t.pod.push_expr(ExprView::FieldAccess { base: e_pair, field: fb }, sp());

    let x_sym = t.symbols.intern("x");
    let e_99 = t.pod.push_expr(ExprView::IntLit(99), sp());
    let e_vx = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let e_px = t.pod.push_expr(ExprView::RawAddrOf { is_mut: false, target: e_vx }, sp());
    let tm_ptr_usize = t.pod.push_expr(ExprView::Transmute { expr: e_px, target_ty: TypeId::USIZE }, sp());
    let addr_sym = t.symbols.intern("addr");
    let e_addr = t.pod.push_expr(ExprView::Var(addr_sym), sp());
    let tm_usize_ptr = t.pod.push_expr(
        ExprView::Transmute { expr: e_addr, target_ty: TypeId::raw_ptr_of(TypeId::I32, false) },
        sp(),
    );
    let ptr_sym = t.symbols.intern("p2");
    let e_p2 = t.pod.push_expr(ExprView::Var(ptr_sym), sp());
    let e_deref_p2 = t.pod.push_expr(ExprView::Deref(e_p2), sp());

    let u32_sym = t.symbols.intern("u32_bits");
    let u64_sym = t.symbols.intern("u64_bits");
    let w_sym = t.symbols.intern("w");
    let c32 = t.pod.push_expr(ExprView::IntLit(32), sp());
    let e_u64v = t.pod.push_expr(ExprView::Var(u64_sym), sp());
    let u64_hi = t.pod.push_expr(ExprView::Binary { op: BinaryOp::UShr, lhs: e_u64v, rhs: c32 }, sp());
    let u64_hi32 = t.pod.push_expr(ExprView::Cast { expr: u64_hi, ty: TypeId::I32 }, sp());

    let e_u32v = t.pod.push_expr(ExprView::Var(u32_sym), sp());
    let c_3fc0 = t.pod.push_expr(ExprView::IntLit(0x3FC0_0000), sp());
    let ok1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: e_u32v, rhs: c_3fc0 }, sp());

    let c_c002 = t.pod.push_expr(ExprView::IntLit(0xC002_0000u32 as i32), sp());
    let ok2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: u64_hi32, rhs: c_c002 }, sp());

    let e_wv = t.pod.push_expr(ExprView::Var(w_sym), sp());
    let c_1234 = t.pod.push_expr(ExprView::IntLit(0x1234_5678), sp());
    let ok3 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: e_wv, rhs: c_1234 }, sp());

    let c_3344 = t.pod.push_expr(ExprView::IntLit(0x3344), sp());
    let ok4 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: e_pair_a, rhs: c_3344 }, sp());

    let c_1122 = t.pod.push_expr(ExprView::IntLit(0x1122), sp());
    let ok5 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: e_pair_b, rhs: c_1122 }, sp());

    let ok6 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: e_deref_p2, rhs: e_99 }, sp());

    let p12 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: ok1, rhs: ok2 }, sp());
    let p34 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: ok3, rhs: ok4 }, sp());
    let p56 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: ok5, rhs: ok6 }, sp());
    let p1234 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: p12, rhs: p34 }, sp());
    let all_ok = t.pod.push_expr(ExprView::Binary { op: BinaryOp::BitAnd, lhs: p1234, rhs: p56 }, sp());

    let stmts = vec![
        (StmtView::Let { name: arr_sym, mutable: false, ty: TypeId::array_of(TypeId::U8, 4), init: arr_lit }, sp()),
        (StmtView::Let { name: u32_sym, mutable: false, ty: TypeId::U32, init: tm_f32_u32 }, sp()),
        (StmtView::Let { name: u64_sym, mutable: false, ty: TypeId::U64, init: tm_f64_u64 }, sp()),
        (StmtView::Let { name: w_sym, mutable: false, ty: TypeId::U32, init: tm_arr_u32 }, sp()),
        (StmtView::Let { name: pair_sym, mutable: false, ty: pair_ty, init: tm_u32_pair }, sp()),
        (StmtView::Let { name: x_sym, mutable: false, ty: TypeId::I32, init: e_99 }, sp()),
        (StmtView::Let { name: addr_sym, mutable: false, ty: TypeId::USIZE, init: tm_ptr_usize }, sp()),
        (StmtView::Let { name: ptr_sym, mutable: false, ty: TypeId::raw_ptr_of(TypeId::I32, false), init: tm_usize_ptr }, sp()),
        (StmtView::Return(all_ok), sp()),
    ];
    push_fn(&mut t, "main", Vec::new(), TypeId::I32, &stmts);

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    assert_eq!(MirVm::execute(&m0, &[]).0, 1);
    assert_eq!(MirVm::execute(&m2, &[]).0, 1);
}

#[test]
fn test_a5_mir_intrinsics_mem_bit_blackbox_needs_drop_and_abort() {
    let mut t = AstTable::default();
    let md_sym = t.symbols.intern("MyManuallyDrop");
    let md_ty = TypeId::struct_type(0);
    t.structs.push(StructDef {
        name: md_sym,
        name_span: sp(),
        fields: vec![StructFieldDef {
            name: t.symbols.intern("val"),
            ty: TypeId::STRING,
            offset_bytes: 0,
            slot_index: 0,
            span: sp(),
        }],
        size_bytes: 16,
        align_bytes: 8,
        total_slots: 4,
        is_copy: false,
        span: sp(),
    });
    t.cold.apply_crate_attr(CrateAttrOp::LangItem(LangItem::ManuallyDrop, md_sym));

    let arr_sym = t.symbols.intern("buf");
    let mk_i = |tbl: &mut AstTable, v: i32| tbl.pod.push_expr(ExprView::IntLit(v), sp());
    let e0 = mk_i(&mut t, 0);
    let e1 = mk_i(&mut t, 1);
    let e2 = mk_i(&mut t, 2);
    let e3 = mk_i(&mut t, 3);
    let e10 = mk_i(&mut t, 10);
    let e20 = mk_i(&mut t, 20);
    let e30 = mk_i(&mut t, 30);
    let e40 = mk_i(&mut t, 40);
    let (als, all) = t.pod.push_expr_list(&[e10, e20, e30, e40]);
    let arr_init = t.pod.push_expr(ExprView::ArrayLit { list_start: als, list_len: all }, sp());

    let dst_arr_sym = t.symbols.intern("dst");
    let (dls, dll) = t.pod.push_expr_list(&[e0, e0, e0, e0]);
    let dst_init = t.pod.push_expr(ExprView::ArrayLit { list_start: dls, list_len: dll }, sp());

    let idx_dst0 = t.pod.push_expr(ExprView::ArrayIndex { base: dst_arr_sym, index: e0 }, sp());
    let e_dst0 = t.pod.push_expr(ExprView::RawAddrOf { is_mut: true, target: idx_dst0 }, sp());
    let idx_src0 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: e0 }, sp());
    let e_src0 = t.pod.push_expr(ExprView::RawAddrOf { is_mut: true, target: idx_src0 }, sp());
    let idx_src1 = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: e1 }, sp());
    let e_src1 = t.pod.push_expr(ExprView::RawAddrOf { is_mut: true, target: idx_src1 }, sp());

    let e_wb_byte = mk_i(&mut t, 0x01);
    let c_wb = push_call(&mut t, "intrinsic::write_bytes", &[e_dst0, e_wb_byte, e1]);
    let c_copy_no = push_call(&mut t, "intrinsic::copy_nonoverlapping", &[e_src0, e_dst0, e2]);
    let c_copy_ov = push_call(&mut t, "intrinsic::copy", &[e_src0, e_src1, e3]);

    let e_val32 = mk_i(&mut t, 0x1234_5678);
    let e_8 = mk_i(&mut t, 8);
    let e_pop_in = mk_i(&mut t, 0b101101);
    let e_rol_in = mk_i(&mut t, 0x8000_0001u32 as i32);
    let c_ctlz0 = push_call(&mut t, "intrinsic::ctlz", &[e0]);
    let c_cttz8 = push_call(&mut t, "intrinsic::cttz", &[e_8]);
    let c_pop = push_call(&mut t, "intrinsic::ctpop", &[e_pop_in]);
    let c_bswap = push_call(&mut t, "intrinsic::bswap", &[e_val32]);
    let c_rol = push_call(&mut t, "intrinsic::rol", &[e_rol_in, e1]);
    let c_ror = push_call(&mut t, "intrinsic::ror", &[e3, e1]);

    let p64 = t.cold.intern_const64(Const64Kind::Int, 0x0102_0304_0506_0708u64);
    let p64_0 = t.cold.intern_const64(Const64Kind::Int, 0);
    let e64 = t.pod.push_expr(ExprView::Int64Lit { is_unsigned: true, pool_idx: p64 }, sp());
    let z64 = t.pod.push_expr(ExprView::Int64Lit { is_unsigned: true, pool_idx: p64_0 }, sp());
    let c_ctlz64_0 = push_call(&mut t, "intrinsic::ctlz", &[z64]);
    let c_bswap64 = push_call(&mut t, "intrinsic::bswap", &[e64]);
    let c_bswap64_lo = t.pod.push_expr(ExprView::Cast { expr: c_bswap64, ty: TypeId::I32 }, sp());

    let e_42 = mk_i(&mut t, 42);
    let c_bb = push_call(&mut t, "intrinsic::black_box", &[e_42]);
    let e_true = t.pod.push_expr(ExprView::BoolLit(true), sp());
    let c_lk = push_call(&mut t, "intrinsic::likely", &[e_true]);
    let cast_i32 = t.pod.push_expr(ExprView::Cast { expr: e0, ty: TypeId::I32 }, sp());
    let nd_i32 = push_call(&mut t, "intrinsic::needs_drop", &[cast_i32]);
    let cast_str = t.pod.push_expr(ExprView::Cast { expr: e0, ty: TypeId::STRING }, sp());
    let nd_str = push_call(&mut t, "intrinsic::needs_drop", &[cast_str]);
    let cast_md = t.pod.push_expr(ExprView::Cast { expr: e0, ty: md_ty }, sp());
    let nd_md = push_call(&mut t, "intrinsic::needs_drop", &[cast_md]);

    let d1 = t.pod.push_expr(ExprView::ArrayIndex { base: dst_arr_sym, index: e1 }, sp());
    let b3_elem = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: e3 }, sp());
    let b2_elem = t.pod.push_expr(ExprView::ArrayIndex { base: arr_sym, index: e2 }, sp());

    let mut sum = d1;
    for term in [
        b2_elem, b3_elem, c_ctlz0, c_cttz8, c_pop, c_rol, c_ctlz64_0, c_bb, c_lk, nd_i32, nd_str,
        nd_md,
    ] {
        sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum, rhs: term }, sp());
    }
    let exp_bswap32 = mk_i(&mut t, 0x7856_3412);
    let ok_bswap = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: c_bswap, rhs: exp_bswap32 }, sp());
    let exp_bswap64 = mk_i(&mut t, 0x0403_0201);
    let ok_bswap64 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: c_bswap64_lo, rhs: exp_bswap64 }, sp());
    let ok_ror = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Eq, lhs: c_ror, rhs: e_rol_in }, sp());
    sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum, rhs: ok_bswap }, sp());
    sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum, rhs: ok_bswap64 }, sp());
    sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: sum, rhs: ok_ror }, sp());

    let stmts = vec![
        (StmtView::Let { name: arr_sym, mutable: true, ty: TypeId::array_i32(4), init: arr_init }, sp()),
        (StmtView::Let { name: dst_arr_sym, mutable: true, ty: TypeId::array_i32(4), init: dst_init }, sp()),
        (StmtView::Expr(c_wb), sp()),
        (StmtView::Expr(c_copy_no), sp()),
        (StmtView::Expr(c_copy_ov), sp()),
        (StmtView::Return(sum), sp()),
    ];
    push_fn(&mut t, "main", Vec::new(), TypeId::I32, &stmts);

    let m0 = MirLowerer::lower_module(&t, OptLevel::O0);
    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    assert_eq!(MirVm::execute(&m0, &[]).0, 223);
    assert_eq!(MirVm::execute(&m2, &[]).0, 223);
    assert!(
        m2.functions[0].insts.iter().any(|i| matches!(i, MirInst::Intrinsic(MirIntrinsicOp::BlackBox { .. }))),
        "BlackBox must survive O2 optimization without folding/DCE"
    );
    assert!(
        m2.functions[0].insts.iter().any(|i| matches!(i, MirInst::Intrinsic(MirIntrinsicOp::MemCopy { nonoverlapping: false, .. }))),
        "MemCopy must survive O2 optimization"
    );

    let mut ta = AstTable::default();
    let e_abort = push_call(&mut ta, "intrinsic::abort", &[]);
    push_fn(&mut ta, "main", Vec::new(), TypeId::I32, &[(StmtView::Expr(e_abort), sp())]);
    let ma = MirLowerer::lower_module(&ta, OptLevel::O2);
    assert_eq!(MirVm::execute(&ma, &[]).0, 101);
    let plan = LinearScanRegAlloc::allocate_fn(&ma.functions[0], IsaKind::X86_64);
    assert!(plan.has_calls);
}

#[test]
fn test_a5_mir_inline_hint_is_cold_and_regalloc_wide64() {
    let mut t = AstTable::default();
    let a = t.symbols.intern("a");
    let b = t.symbols.intern("b");
    let va = t.pod.push_expr(ExprView::Var(a), sp());
    let vb = t.pod.push_expr(ExprView::Var(b), sp());
    let sum = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: va, rhs: vb }, sp());

    let never_idx = push_fn(&mut t, "never_fn", vec![("a", TypeId::I32), ("b", TypeId::I32)], TypeId::I32, &[(StmtView::Return(sum), sp())]);
    t.cold.set_fn_attr(never_idx, FnColdAttr::Inline(InlineHint::Never));

    let cold_idx = push_fn(&mut t, "cold_fn", vec![("a", TypeId::I32), ("b", TypeId::I32)], TypeId::I32, &[(StmtView::Return(sum), sp())]);
    t.cold.set_fn_attr(cold_idx, FnColdAttr::Cold(true));

    let mut always_stmts = Vec::new();
    let acc_sym = t.symbols.intern("acc");
    let e_a = t.pod.push_expr(ExprView::Var(a), sp());
    always_stmts.push((StmtView::Let { name: acc_sym, mutable: true, ty: TypeId::I32, init: e_a }, sp()));
    for _ in 0..45 {
        let cur = t.pod.push_expr(ExprView::Var(acc_sym), sp());
        let one = t.pod.push_expr(ExprView::IntLit(1), sp());
        let next = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: cur, rhs: one }, sp());
        always_stmts.push((StmtView::Assign { target: acc_sym, value: next }, sp()));
    }
    let e_acc = t.pod.push_expr(ExprView::Var(acc_sym), sp());
    always_stmts.push((StmtView::Return(e_acc), sp()));
    let always_idx = push_fn(&mut t, "always_fn", vec![("a", TypeId::I32)], TypeId::I32, &always_stmts);
    t.cold.set_fn_attr(always_idx, FnColdAttr::Inline(InlineHint::Always));

    let x_sym = t.symbols.intern("x");
    let vx = t.pod.push_expr(ExprView::Var(x_sym), sp());
    let c_never = push_call(&mut t, "never_fn", &[vx, vx]);
    let c_cold = push_call(&mut t, "cold_fn", &[vx, vx]);
    let c_always = push_call(&mut t, "always_fn", &[vx]);
    let s1 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: c_never, rhs: c_cold }, sp());
    let s2 = t.pod.push_expr(ExprView::Binary { op: BinaryOp::Add, lhs: s1, rhs: c_always }, sp());
    let main_idx = push_fn(&mut t, "main", vec![("x", TypeId::I32)], TypeId::I32, &[(StmtView::Return(s2), sp())]);

    let m2 = MirLowerer::lower_module(&t, OptLevel::O2);
    assert_eq!(m2.functions[never_idx].inline_hint, InlineHint::Never);
    assert!(m2.functions[cold_idx].is_cold);
    assert_eq!(m2.functions[always_idx].inline_hint, InlineHint::Always);

    let main_fn = &m2.functions[main_idx];
    let remaining_calls: Vec<&str> = main_fn
        .insts
        .iter()
        .filter_map(|inst| match inst {
            MirInst::Call { callee_idx, .. } => main_fn.callees.get(*callee_idx as usize).map(|s| s.as_str()),
            _ => None,
        })
        .collect();
    assert!(remaining_calls.contains(&"never_fn"), "InlineHint::Never must NOT be inlined: {:?}", remaining_calls);
    assert!(remaining_calls.contains(&"cold_fn"), "is_cold must NOT be inlined: {:?}", remaining_calls);
    assert!(!remaining_calls.contains(&"always_fn"), "InlineHint::Always MUST be inlined: {:?}", remaining_calls);
    assert_eq!(MirVm::execute(&m2, &[5]).0, (5 + 5) + (5 + 5) + (5 + 45));

    let insts = vec![
        MirInst::LoadImm64 { dst: 0, lo: 0x0102_0304, hi: 0x0506_0708 },
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctlz,
            is_64: true,
            dst: 1,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Bswap,
            is_64: true,
            dst: 2,
            src: 0,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BlackBox { dst: 3, src: 2, is_64: true }),
        MirInst::Ret { src: 3 },
    ];
    let plan = LinearScanRegAlloc::allocate(&insts, IsaKind::X86_64);
    assert!(plan.has_64bit_vreg);
    assert!(plan.is_wide_vreg(0));
    assert!(!plan.is_wide_vreg(1), "ctlz/cttz/ctpop dst is always u32");
    assert!(plan.is_wide_vreg(2));
    assert!(plan.is_wide_vreg(3));
}
