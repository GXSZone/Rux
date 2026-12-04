//! Out-of-line debug source-location and local-variable mapping for MIR lowering.

use crate::core::debug_info::{
    DebugInfoLevel, DebugLocalVar, DebugSpanRef, MirFnDebugMeta, SourceFileTable,
};
use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{ExprId, Span, StmtId, SymbolId, TypeId, TypeKind};
use crate::mir::ir::{MirFunction, MirInst, MirModule};
use std::cell::RefCell;
use std::collections::HashSet;

thread_local! {
    static DEBUG_SPAN_STACK: RefCell<Vec<Vec<(u32, Span)>>> = const { RefCell::new(Vec::new()) };
}

/// Pushes a fresh per-function span-recording frame onto the thread-local stack.
#[inline]
pub(in crate::mir::lower) fn enter_span_frame() {
    DEBUG_SPAN_STACK.with(|stk| stk.borrow_mut().push(Vec::with_capacity(32)));
}

/// Pops and returns the active span-recording frame.
#[inline]
pub(in crate::mir::lower) fn exit_span_frame() -> Vec<(u32, Span)> {
    DEBUG_SPAN_STACK.with(|stk| stk.borrow_mut().pop().unwrap_or_default())
}

/// Records an `(inst_idx, span)` transition in the active span-recording frame.
#[inline]
pub(in crate::mir::lower) fn record_span_event(inst_idx: u32, span: Span) {
    if span.start == 0 && span.end == 0 {
        return;
    }
    DEBUG_SPAN_STACK.with(|stk| {
        let mut borrow = stk.borrow_mut();
        let Some(top) = borrow.last_mut() else {
            return;
        };
        if let Some(last) = top.last_mut() {
            if last.0 == inst_idx {
                last.1 = span;
                return;
            }
            if last.1 == span {
                return;
            }
        }
        top.push((inst_idx, span));
    });
}

/// Attaches a `SourceFileTable` to `mir_mod` when `level.is_enabled()`; no-op otherwise.
pub fn attach_source_table(
    mir_mod: &mut MirModule,
    files: &[(&str, &str)],
    level: DebugInfoLevel,
) {
    if !level.is_enabled() || files.is_empty() {
        return;
    }
    let table = mir_mod.source_files.get_or_insert_with(SourceFileTable::new);
    for &(path, src) in files {
        let _ = table.register_file(path, src);
    }
}

/// Builds sparse `MirFnDebugMeta` from recorded `(inst_idx, Span)` pairs and local descriptors.
///
/// Fast-path returns `None` with zero allocation when `level == DebugInfoLevel::None`.
pub fn collect_fn_debug_meta(
    _table: &AstTable,
    func: &FunctionDef,
    file_id: u16,
    level: DebugInfoLevel,
    inst_spans: &[(u32, Span)],
    locals: &[DebugLocalVar],
) -> Option<MirFnDebugMeta> {
    if !level.is_enabled() {
        return None;
    }
    let mut meta = MirFnDebugMeta {
        file_id,
        decl_span: DebugSpanRef::from_span(file_id, func.span),
        locs: Vec::with_capacity(inst_spans.len()),
        locals: if level.has_variables() {
            locals.to_vec()
        } else {
            Vec::new()
        },
    };
    let mut sorted = inst_spans.to_vec();
    sorted.sort_by_key(|&(inst_idx, _)| inst_idx);
    for (inst_idx, span) in sorted {
        meta.record_loc(inst_idx, DebugSpanRef::from_span(file_id, span));
    }
    Some(meta)
}

/// Attaches `MirFnDebugMeta` directly to `mf` when `level.is_enabled()`.
pub fn attach_fn_debug_meta(
    mf: &mut MirFunction,
    table: &AstTable,
    func: &FunctionDef,
    file_id: u16,
    level: DebugInfoLevel,
    inst_spans: &[(u32, Span)],
    locals: &[DebugLocalVar],
) {
    mf.debug_meta =
        collect_fn_debug_meta(table, func, file_id, level, inst_spans, locals).map(Box::new);
}

fn format_type_name(table: &AstTable, ty: TypeId) -> String {
    match ty.classify() {
        TypeKind::Primitive(name) => name.to_string(),
        TypeKind::Struct(idx) => table
            .structs
            .get(idx)
            .map(|s| table.symbols.resolve(s.name).to_string())
            .unwrap_or_else(|| "struct".to_string()),
        TypeKind::Enum(idx) => table
            .enums
            .get(idx)
            .map(|e| table.symbols.resolve(e.name).to_string())
            .unwrap_or_else(|| "enum".to_string()),
        TypeKind::Union(idx) => format!("union_{}", idx),
        TypeKind::ArrayI32(n) => format!("[i32; {}]", n),
        TypeKind::Array(elem, n) => format!("[{}; {}]", format_type_name(table, elem), n),
        TypeKind::Vec(elem) => format!("Vec<{}>", format_type_name(table, elem)),
        TypeKind::Map(k, v) => format!(
            "HashMap<{}, {}>",
            format_type_name(table, k),
            format_type_name(table, v)
        ),
        TypeKind::RawPtr { inner, mutable } => {
            if mutable {
                format!("*mut {}", format_type_name(table, inner))
            } else {
                format!("*const {}", format_type_name(table, inner))
            }
        }
    }
}

fn scan_stmt_locals<F, T>(
    table: &AstTable,
    start: usize,
    len: usize,
    file_id: u16,
    slot_of: &F,
    ty_of: &T,
    seen: &mut HashSet<SymbolId>,
    out: &mut Vec<DebugLocalVar>,
) where
    F: Fn(SymbolId) -> u32,
    T: Fn(SymbolId) -> Option<TypeId>,
{
    let end = start.saturating_add(len);
    for idx in start..end {
        let Some((stmt, sp)) = table.pod.stmt_node(StmtId(idx as u32)) else {
            break;
        };
        match stmt {
            StmtView::Let { name, ty, init, .. } => {
                let name_str = table.symbols.resolve(name);
                if !name_str.starts_with("__") && seen.insert(name) {
                    let resolved_ty = ty_of(name).unwrap_or(ty);
                    out.push(DebugLocalVar {
                        name: name_str.to_string(),
                        slot: slot_of(name),
                        type_name: format_type_name(table, resolved_ty),
                        is_param: false,
                        span: DebugSpanRef::from_span(file_id, sp),
                    });
                }
                scan_expr_block_locals(table, init, file_id, slot_of, ty_of, seen, out);
            }
            StmtView::IfStmt {
                then_start,
                then_len,
                else_len,
                ..
            } => {
                scan_stmt_locals(
                    table,
                    then_start as usize,
                    then_len as usize,
                    file_id,
                    slot_of,
                    ty_of,
                    seen,
                    out,
                );
                if else_len > 0 {
                    scan_stmt_locals(
                        table,
                        then_start as usize + then_len as usize,
                        else_len as usize,
                        file_id,
                        slot_of,
                        ty_of,
                        seen,
                        out,
                    );
                }
            }
            StmtView::While {
                body_start,
                body_len,
                ..
            } => {
                scan_stmt_locals(
                    table,
                    body_start as usize,
                    body_len as usize,
                    file_id,
                    slot_of,
                    ty_of,
                    seen,
                    out,
                );
            }
            StmtView::Expr(e) | StmtView::Return(e) => {
                scan_expr_block_locals(table, e, file_id, slot_of, ty_of, seen, out);
            }
            _ => {}
        }
    }
}

fn scan_expr_block_locals<F, T>(
    table: &AstTable,
    expr_id: ExprId,
    file_id: u16,
    slot_of: &F,
    ty_of: &T,
    seen: &mut HashSet<SymbolId>,
    out: &mut Vec<DebugLocalVar>,
) where
    F: Fn(SymbolId) -> u32,
    T: Fn(SymbolId) -> Option<TypeId>,
{
    if expr_id == ExprId::NONE {
        return;
    }
    let Some((expr, _)) = table.pod.expr_node(expr_id) else {
        return;
    };
    match expr {
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => {
            scan_stmt_locals(
                table,
                stmt_start as usize,
                stmt_len as usize,
                file_id,
                slot_of,
                ty_of,
                seen,
                out,
            );
            scan_expr_block_locals(table, tail, file_id, slot_of, ty_of, seen, out);
        }
        ExprView::If {
            then_expr,
            else_expr,
            has_else,
            ..
        } => {
            scan_expr_block_locals(table, then_expr, file_id, slot_of, ty_of, seen, out);
            if has_else {
                scan_expr_block_locals(table, else_expr, file_id, slot_of, ty_of, seen, out);
            }
        }
        ExprView::UnsafeBlock(inner) => {
            scan_expr_block_locals(table, inner, file_id, slot_of, ty_of, seen, out);
        }
        _ => {}
    }
}

/// Collects parameter and local-variable debug descriptors for `func`.
pub(in crate::mir::lower) fn collect_ast_locals<F, T>(
    table: &AstTable,
    func: &FunctionDef,
    file_id: u16,
    level: DebugInfoLevel,
    slot_of: F,
    ty_of: T,
) -> Vec<DebugLocalVar>
where
    F: Fn(SymbolId) -> u32,
    T: Fn(SymbolId) -> Option<TypeId>,
{
    if !level.has_variables() {
        return Vec::new();
    }
    let mut locals = Vec::new();
    let mut seen = HashSet::new();
    for &(param_sym, param_ty) in &func.params {
        if seen.insert(param_sym) {
            locals.push(DebugLocalVar {
                name: table.symbols.resolve(param_sym).to_string(),
                slot: slot_of(param_sym),
                type_name: format_type_name(table, param_ty),
                is_param: true,
                span: DebugSpanRef::from_span(file_id, func.name_span),
            });
        }
    }
    scan_stmt_locals(
        table,
        func.stmt_start as usize,
        func.stmt_len as usize,
        file_id,
        &slot_of,
        &ty_of,
        &mut seen,
        &mut locals,
    );
    locals
}

fn inst_fingerprint(inst: &MirInst) -> u64 {
    match *inst {
        MirInst::LoadImm { imm, .. } => 0x0100_0000_0000_0000 | (imm as u32 as u64),
        MirInst::LoadParam { param_idx, .. } => 0x0200_0000_0000_0000 | param_idx as u64,
        MirInst::LoadByteSlice { str_idx, .. } => 0x0300_0000_0000_0000 | str_idx as u64,
        MirInst::SliceLen { .. } => 0x0400_0000_0000_0000,
        MirInst::SliceLoadByte { .. } => 0x0500_0000_0000_0000,
        MirInst::MoveReg { .. } => 0x0600_0000_0000_0000,
        MirInst::Select { .. } => 0x0700_0000_0000_0000,
        MirInst::BinOp { op, .. } => 0x0800_0000_0000_0000 | (op as u8 as u64),
        MirInst::StackLoad { base_slot, .. } => 0x0900_0000_0000_0000 | base_slot as u64,
        MirInst::StackStore { base_slot, .. } => 0x0A00_0000_0000_0000 | base_slot as u64,
        MirInst::Call {
            callee_idx,
            arg_count,
            ..
        } => 0x0B00_0000_0000_0000 | ((callee_idx as u64) << 16) | arg_count as u64,
        MirInst::FnAddr { fn_idx, .. } => 0x0C00_0000_0000_0000 | fn_idx as u64,
        MirInst::VTableAddr { vtable_idx, .. } => 0x0D00_0000_0000_0000 | vtable_idx as u64,
        MirInst::VTableLoadMethod { method_slot, .. } => {
            0x0E00_0000_0000_0000 | method_slot as u64
        }
        MirInst::CallIndirect { arg_count, .. } => 0x0F00_0000_0000_0000 | arg_count as u64,
        MirInst::CallExtern { ext_idx, .. } => 0x1000_0000_0000_0000 | ext_idx as u64,
        MirInst::PtrOp(_) => 0x1100_0000_0000_0000,
        MirInst::SysCall { .. } => 0x1200_0000_0000_0000,
        MirInst::VecOp(_) => 0x1300_0000_0000_0000,
        MirInst::FloatOp(_) => 0x1400_0000_0000_0000,
        MirInst::SimdOp(sop) => 0x1500_0000_0000_0000 | sop.kind as u8 as u64,
        MirInst::LoadImm64 { lo, hi, .. } => {
            0x1600_0000_0000_0000 ^ ((hi as u64) << 24) ^ lo as u64
        }
        MirInst::BinOp64 { op, .. } => 0x1700_0000_0000_0000 | (op as u8 as u64),
        MirInst::IntCvt {
            src_bits,
            dst_bits,
            signed,
            ..
        } => {
            0x1800_0000_0000_0000
                | ((src_bits as u64) << 9)
                | ((dst_bits as u64) << 1)
                | u64::from(signed)
        }
        MirInst::LoadParam64 { param_idx, .. } => 0x1900_0000_0000_0000 | param_idx as u64,
        MirInst::StackLoad64 { base_slot, .. } => 0x1A00_0000_0000_0000 | base_slot as u64,
        MirInst::StackStore64 { base_slot, .. } => 0x1B00_0000_0000_0000 | base_slot as u64,
        MirInst::PrintInt64 {
            signed, newline, ..
        } => 0x1C00_0000_0000_0000 | ((u64::from(signed)) << 1) | u64::from(newline),
        MirInst::AtomicOp(_) => 0x1D00_0000_0000_0000,
        MirInst::Intrinsic(_) => 0x1E00_0000_0000_0000,
        MirInst::StdRt { op, .. } => 0x1F00_0000_0000_0000 | op as u8 as u64,
        MirInst::InlineAsm { spec_idx } => 0x2000_0000_0000_0000 | spec_idx as u64,
        MirInst::PrintInt { newline, .. } => 0x2100_0000_0000_0000 | u64::from(newline),
        MirInst::PrintStr { str_idx, newline } => {
            0x2200_0000_0000_0000 | ((str_idx as u64) << 1) | u64::from(newline)
        }
        MirInst::Label(_) => 0x2300_0000_0000_0000,
        MirInst::Jump(_) => 0x2400_0000_0000_0000,
        MirInst::JumpIfZero { .. } => 0x2500_0000_0000_0000,
        MirInst::Ret { .. } => 0x2600_0000_0000_0000,
    }
}

/// Monotonically remaps `MirFnDebugMeta::locs` from `raw` instruction indices to `opt`.
pub(in crate::mir::lower) fn remap_locs_by_insts(
    meta: &mut MirFnDebugMeta,
    raw: &[MirInst],
    opt: &[MirInst],
) {
    if opt.is_empty() {
        meta.locs.clear();
        return;
    }
    if raw == opt || meta.locs.is_empty() {
        return;
    }

    let raw_tags: Vec<u64> = raw.iter().map(inst_fingerprint).collect();
    let opt_tags: Vec<u64> = opt.iter().map(inst_fingerprint).collect();

    let mut anchors: Vec<(usize, usize)> = Vec::new();
    let mut o_cursor = 0usize;
    for (r_idx, &r_tag) in raw_tags.iter().enumerate() {
        let search_limit = (o_cursor + 48).min(opt_tags.len());
        if let Some(rel) = opt_tags[o_cursor..search_limit]
            .iter()
            .position(|&t| t == r_tag)
        {
            let matched = o_cursor + rel;
            anchors.push((r_idx, matched));
            o_cursor = matched + 1;
        }
    }

    let raw_max = raw.len().max(1);
    let opt_len = opt.len();
    meta.remap_inst_indices(|old_idx| {
        let r = old_idx as usize;
        let pos = anchors.partition_point(|&(ar, _)| ar < r);
        if let Some(&(ar, ao)) = anchors.get(pos) {
            if ar == r {
                return Some(ao as u32);
            }
        }
        let (r0, o0) = if pos > 0 { anchors[pos - 1] } else { (0, 0) };
        let (r1, o1) = anchors.get(pos).copied().unwrap_or((raw_max, opt_len));
        let mapped = if r1 <= r0 {
            o0
        } else {
            let num = r.saturating_sub(r0) * o1.saturating_sub(o0);
            o0 + num / (r1 - r0)
        };
        Some(mapped.min(opt_len - 1) as u32)
    });
}

#[inline]
pub(in crate::mir::lower) fn clamp_locs_to_inst_len(mf: &mut MirFunction) {
    let max_idx = mf.insts.len().saturating_sub(1) as u32;
    if let Some(meta) = mf.debug_meta.as_deref_mut() {
        if mf.insts.is_empty() {
            meta.locs.clear();
        } else {
            meta.remap_inst_indices(|idx| Some(idx.min(max_idx)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::pod_ast::AstTable;
    use crate::core::{BinaryOp, OptLevel};
    use crate::mir::MirLowerer;

    fn build_sample_ast() -> (AstTable, &'static str) {
        let src = "fn add(a: i32, b: i32) -> i32 {\n    let sum: i32 = a + b;\n    sum\n}\nfn main() -> i32 {\n    let r: i32 = add(10, 32);\n    r\n}\n";
        let mut table = AstTable::default();
        let add_sym = table.symbols.intern("add");
        let a_sym = table.symbols.intern("a");
        let b_sym = table.symbols.intern("b");
        let sum_sym = table.symbols.intern("sum");
        let main_sym = table.symbols.intern("main");
        let r_sym = table.symbols.intern("r");

        let e_a = table.pod.push_expr(ExprView::Var(a_sym), Span { start: 51, end: 52 });
        let e_b = table.pod.push_expr(ExprView::Var(b_sym), Span { start: 55, end: 56 });
        let e_add_expr = table.pod.push_expr(
            ExprView::Binary { op: BinaryOp::Add, lhs: e_a, rhs: e_b },
            Span { start: 51, end: 56 },
        );
        let e_sum = table.pod.push_expr(ExprView::Var(sum_sym), Span { start: 62, end: 65 });
        let (add_s_start, add_s_len) = table.pod.push_stmts(&[
            (
                StmtView::Let { name: sum_sym, mutable: false, ty: TypeId::I32, init: e_add_expr },
                Span { start: 36, end: 57 },
            ),
            (StmtView::Expr(e_sum), Span { start: 62, end: 65 }),
        ]);
        table.functions.push(FunctionDef {
            name: add_sym,
            name_span: Span { start: 3, end: 6 },
            params: vec![(a_sym, TypeId::I32), (b_sym, TypeId::I32)],
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: add_s_start,
            stmt_len: add_s_len,
            span: Span { start: 0, end: 67 },
        });

        let e_10 = table.pod.push_expr(ExprView::IntLit(10), Span { start: 109, end: 111 });
        let e_32 = table.pod.push_expr(ExprView::IntLit(32), Span { start: 113, end: 115 });
        let (arg_start, arg_count) = table.pod.push_expr_list(&[e_10, e_32]);
        let e_call = table.pod.push_expr(
            ExprView::Call { callee: add_sym, list_start: arg_start, arg_count },
            Span { start: 105, end: 116 },
        );
        let e_r = table.pod.push_expr(ExprView::Var(r_sym), Span { start: 122, end: 123 });
        let (m_start, m_len) = table.pod.push_stmts(&[
            (
                StmtView::Let { name: r_sym, mutable: false, ty: TypeId::I32, init: e_call },
                Span { start: 92, end: 117 },
            ),
            (StmtView::Expr(e_r), Span { start: 122, end: 123 }),
        ]);
        table.functions.push(FunctionDef {
            name: main_sym,
            name_span: Span { start: 71, end: 75 },
            params: Vec::new(),
            return_ty: TypeId::I32,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start: m_start,
            stmt_len: m_len,
            span: Span { start: 68, end: 125 },
        });
        (table, src)
    }

    #[test]
    fn none_debug_level_is_zero_alloc_noop() {
        let (table, src) = build_sample_ast();
        let mut mir = MirLowerer::lower_module(&table, OptLevel::O2);
        attach_source_table(&mut mir, &[("main.rs", src)], DebugInfoLevel::None);
        assert!(mir.source_files.is_none());
        let meta = collect_fn_debug_meta(
            &table,
            &table.functions[0],
            0,
            DebugInfoLevel::None,
            &[(0, Span { start: 0, end: 10 })],
            &[],
        );
        assert!(meta.is_none());
        attach_fn_debug_meta(
            &mut mir.functions[0],
            &table,
            &table.functions[0],
            0,
            DebugInfoLevel::None,
            &[],
            &[],
        );
        assert!(mir.functions[0].debug_meta.is_none());
    }

    #[test]
    fn lowers_and_remaps_debug_locs_across_o0_and_o2() {
        let (table, src) = build_sample_ast();
        for opt_lvl in [OptLevel::O0, OptLevel::O2] {
            let mir = MirLowerer::lower_module_with_debug(
                &table,
                "src/app.rs",
                src,
                opt_lvl,
                DebugInfoLevel::Full,
            );
            let sf = mir.source_files.as_ref().expect("source_files attached");
            assert_eq!(sf.len(), 1);
            let add_fn = &mir.functions[0];
            let meta = add_fn.debug_meta.as_ref().expect("add debug_meta");
            assert!(!meta.locs.is_empty(), "expected non-empty locs at {:?}", opt_lvl);
            assert!(meta.locals.iter().any(|l| l.name == "a" && l.is_param));
            assert!(meta.locals.iter().any(|l| l.name == "sum" && !l.is_param));
            let first_lc = sf.resolve_span(meta.locs[0].span);
            assert!(first_lc.line >= 2 && first_lc.line <= 3);
        }
    }

    #[test]
    fn line_tables_only_omits_local_vars() {
        let (table, src) = build_sample_ast();
        let mir = MirLowerer::lower_module_with_debug(
            &table,
            "src/min.rs",
            src,
            OptLevel::O0,
            DebugInfoLevel::LineTablesOnly,
        );
        let meta = mir.functions[0].debug_meta.as_ref().expect("debug_meta");
        assert!(!meta.locs.is_empty());
        assert!(meta.locals.is_empty());
    }
}
