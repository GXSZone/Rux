use super::*;
use crate::core::cold_meta::{AstColdMeta, FnColdAttr, InlineHint};
use crate::core::ext_meta::ExternAbi;
use crate::core::pod_ast::{ExprView, StmtView, StructDef};
use crate::core::pod_pool::PodPool;
use crate::core::rmeta::{
    compute_crate_svh, encode_cold_meta_snapshot, mangle_crate_pub_symbol, CrateExportEntry,
    CrateMetadataBlob, ExportItemKind, RmetaHeader, RUXM01_MAGIC, RUXM01_VERSION,
};
use crate::core::{BinaryOp, Span, StructFieldDef, SymbolInterner};
use crate::mir::ir::MirInst;

fn build_upstream_unit() -> UpstreamCrateUnit {
    let mut syms = SymbolInterner::default();
    let mut pod = PodPool::default();
    let mut cold = AstColdMeta::new();

    // Generic fn `id<T>(x: T) -> T { return x; }`
    let id_sym = syms.intern("id");
    let x_sym = syms.intern("x");
    let x_expr = pod.push_expr(ExprView::Var(x_sym), Span::new(1, 2));
    let (id_s, id_l) = pod.push_stmts(&[(StmtView::Return(x_expr), Span::new(1, 3))]);

    // #[inline(always)] fn `add_one(v: i32) -> i32 { return v + 1; }`
    let add1_sym = syms.intern("add_one");
    let v_sym = syms.intern("v");
    let v_e = pod.push_expr(ExprView::Var(v_sym), Span::new(4, 5));
    let one_e = pod.push_expr(ExprView::IntLit(1), Span::new(6, 7));
    let sum_e = pod.push_expr(
        ExprView::Binary {
            op: BinaryOp::Add,
            lhs: v_e,
            rhs: one_e,
        },
        Span::new(4, 7),
    );
    let (a1_s, a1_l) = pod.push_stmts(&[(StmtView::Return(sum_e), Span::new(4, 8))]);
    cold.set_fn_attr(1, FnColdAttr::Inline(InlineHint::Always));

    // Non-generic pub fn `ext_mul(a: i32, b: i32) -> i32`
    let mul_sym = syms.intern("ext_mul");
    let a_sym = syms.intern("a");
    let b_sym = syms.intern("b");

    // Generic struct `Boxed<T> { val: T }`
    let boxed_sym = syms.intern("Boxed");
    let val_sym = syms.intern("val");
    let structs = vec![StructDef {
        name: boxed_sym,
        name_span: Span::default(),
        fields: vec![StructFieldDef {
            name: val_sym,
            ty: TypeId::GENERIC_T,
            offset_bytes: 0,
            slot_index: 0,
            span: Span::default(),
        }],
        size_bytes: 4,
        align_bytes: 4,
        total_slots: 1,
        is_copy: true,
        span: Span::default(),
    }];

    // Generic fn `wrap<T>(x: T) -> Boxed<T> { return Boxed { val: x }; }`
    let wrap_sym = syms.intern("wrap");
    let wx_e = pod.push_expr(ExprView::Var(x_sym), Span::new(8, 9));
    let (w_ls, w_ll) = pod.push_expr_list(&[wx_e]);
    let st_init = pod.push_expr(
        ExprView::StructInit {
            struct_name: boxed_sym,
            list_start: w_ls,
            list_len: w_ll,
        },
        Span::new(8, 10),
    );
    let (wr_s, wr_l) = pod.push_stmts(&[(StmtView::Return(st_init), Span::new(8, 11))]);

    let functions = vec![
        FunctionDef {
            name: id_sym,
            name_span: Span::default(),
            params: vec![(x_sym, TypeId::GENERIC_T)],
            return_ty: TypeId::GENERIC_T,
            is_generic: true,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: id_s,
            stmt_len: id_l,
            span: Span::default(),
        },
        FunctionDef {
            name: add1_sym,
            name_span: Span::default(),
            params: vec![(v_sym, TypeId::I32)],
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: a1_s,
            stmt_len: a1_l,
            span: Span::default(),
        },
        FunctionDef {
            name: mul_sym,
            name_span: Span::default(),
            params: vec![(a_sym, TypeId::I32), (b_sym, TypeId::I32)],
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: 0,
            stmt_len: 0,
            span: Span::default(),
        },
        FunctionDef {
            name: wrap_sym,
            name_span: Span::default(),
            params: vec![(x_sym, TypeId::GENERIC_T)],
            return_ty: TypeId::struct_type(0),
            is_generic: true,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: wr_s,
            stmt_len: wr_l,
            span: Span::default(),
        },
    ];

    let svh = compute_crate_svh("math_dep", None, &[], &[]);
    let exports = vec![
        CrateExportEntry {
            kind: ExportItemKind::Function,
            item_idx: 0,
            name_sym: id_sym,
            link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "id"),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: true,
            sig_hash: 101,
        },
        CrateExportEntry {
            kind: ExportItemKind::Function,
            item_idx: 1,
            name_sym: add1_sym,
            link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "add_one"),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::Always,
            is_generic: false,
            sig_hash: 102,
        },
        CrateExportEntry {
            kind: ExportItemKind::Function,
            item_idx: 2,
            name_sym: mul_sym,
            link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "ext_mul"),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: 103,
        },
        CrateExportEntry {
            kind: ExportItemKind::Function,
            item_idx: 3,
            name_sym: wrap_sym,
            link_name: mangle_crate_pub_symbol(svh, "math_dep", "", "wrap"),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: true,
            sig_hash: 104,
        },
    ];
    let ruxast_bytes = pod.encode_ruxast_full_snapshot();
    let cold_bytes = encode_cold_meta_snapshot(&cold);
    let blob = CrateMetadataBlob {
        header: RmetaHeader {
            magic: RUXM01_MAGIC,
            version: RUXM01_VERSION,
            target_id: 0,
            crate_type: 2,
            edition: 21,
            flags: 0,
            crate_svh: svh,
            crate_name_off: 64,
            crate_name_len: 8,
            exports_off: 0,
            exports_len: 0,
            ruxast_off: 0,
            ruxast_len: ruxast_bytes.len() as u32,
            cold_off: 0,
            cold_len: cold_bytes.len() as u32,
            header_checksum: 0,
        },
        crate_name: "math_dep".to_string(),
        deps: Vec::new(),
        link_libs: Vec::new(),
        symbols: syms.iter_strings().to_vec(),
        exports,
        functions,
        fn_attrs: Vec::new(),
        structs,
        enums: Vec::new(),
        traits: Vec::new(),
        trait_impls: Vec::new(),
        constants: Vec::new(),
        imports: Vec::new(),
        macro_rules: Vec::new(),
        fn_param_borrows: Vec::new(),
        fn_param_muts: Vec::new(),
        fn_ret_borrows: Vec::new(),
        struct_has_drop: Vec::new(),
        struct_field_borrows: Vec::new(),
        ruxast_bytes,
        cold_bytes,
        type_arena: crate::core::snapshot_type_arena(),
    };
    UpstreamCrateUnit::from_blob(blob).expect("decode unit")
}

#[test]
fn cross_crate_generic_inline_mono_and_extern_pub_lowering() {
    let unit = build_upstream_unit();
    let reg = ExternCrateRegistry::from_blobs(&[unit.blob.clone()]).expect("registry");

    let mut downstream = AstTable::default();
    let id_sym = downstream.symbols.intern("math_dep::id");
    let add1_sym = downstream.symbols.intern("math_dep::add_one");
    let mul_sym = downstream.symbols.intern("math_dep::ext_mul");
    let main_sym = downstream.symbols.intern("main");

    let c10 = downstream
        .pod
        .push_expr(ExprView::IntLit(10), Span::default());
    let (a0_s, a0_c) = downstream.pod.push_expr_list(&[c10]);
    let call_id_i32 = downstream.pod.push_expr(
        ExprView::Call {
            callee: id_sym,
            list_start: a0_s,
            arg_count: a0_c,
        },
        Span::default(),
    );

    let (a1_s, a1_c) = downstream.pod.push_expr_list(&[call_id_i32]);
    let call_add1 = downstream.pod.push_expr(
        ExprView::Call {
            callee: add1_sym,
            list_start: a1_s,
            arg_count: a1_c,
        },
        Span::default(),
    );

    let c2 = downstream
        .pod
        .push_expr(ExprView::IntLit(2), Span::default());
    let (a2_s, a2_c) = downstream.pod.push_expr_list(&[call_add1, c2]);
    let call_mul = downstream.pod.push_expr(
        ExprView::Call {
            callee: mul_sym,
            list_start: a2_s,
            arg_count: a2_c,
        },
        Span::default(),
    );

    let (ms, ml) = downstream
        .pod
        .push_stmts(&[(StmtView::Return(call_mul), Span::default())]);
    downstream.functions.push(FunctionDef {
        name: main_sym,
        name_span: Span::default(),
        params: Vec::new(),
        return_ty: TypeId::I32,
        is_generic: false,
        receiver_struct: None,
        receiver_borrow: None,
        self_read_mask: 0,
        self_write_mask: 0,
        stmt_start: ms,
        stmt_len: ml,
        span: Span::default(),
    });

    let extra = [
        MonoInstantiationRequest {
            crate_name: "math_dep".into(),
            item_name: "wrap".into(),
            concrete_type_args: vec![TypeId::I32],
        },
        MonoInstantiationRequest {
            crate_name: "math_dep".into(),
            item_name: "wrap".into(),
            concrete_type_args: vec![TypeId::BOOL],
        },
    ];
    let mir = lower_with_extern_crates(&downstream, &reg, &extra, OptLevel::O0, TargetTriple::X86_64Linux);

    let mono_id = mir
        .functions
        .iter()
        .find(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("id"))
        .expect("monomorphized _RM_* id function");
    let mono_add1 = mir
        .functions
        .iter()
        .find(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("add_one"))
        .expect("monomorphized _RM_* add_one function");
    let mono_wraps: Vec<&MirFunction> = mir
        .functions
        .iter()
        .filter(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("wrap"))
        .collect();
    assert_eq!(
        mono_wraps.len(),
        2,
        "distinct concrete type instantiations must produce distinct _RM_* symbols"
    );
    assert_ne!(mono_wraps[0].symbol_name, mono_wraps[1].symbol_name);
    assert!(mono_id.symbol_name.starts_with("_RM_"));
    assert!(mono_add1.symbol_name.starts_with("_RM_"));

    let ext_imp = mir
        .extern_imports
        .iter()
        .find(|imp| imp.link_name.contains("ext_mul"))
        .expect("MirExternImport for non-generic pub fn");
    assert!(ext_imp.link_name.starts_with("_R"));
    assert_eq!(ext_imp.abi, ExternAbi::Rust);

    let main_fn = &mir.functions[mir.entry_index];
    assert!(main_fn
        .insts
        .iter()
        .any(|inst| matches!(inst, MirInst::CallExtern { .. })));

    let solo = instantiate_cross_crate_fn(&unit, "id", &[TypeId::I32], OptLevel::O0).expect("solo");
    assert_eq!(solo.symbol_name, mono_id.symbol_name);
}
