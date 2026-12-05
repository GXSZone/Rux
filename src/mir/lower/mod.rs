//! Per-function AST-to-MIR lowering pass (FnLowerer and MirLowerer).

mod agg;
mod async_sm;
pub mod aux_ext;
mod builtin;
pub(super) mod c_abi;
pub mod crate_mono;
mod drop_emit;
mod expr;
mod expr_aux;
mod lvalue;
mod match_expr;
mod sret;
pub(super) mod std_rt;
mod stmt;

use crate::core::debug_info::{DebugInfoLevel, DebugSpanRef, MirFnDebugMeta, SourceFileTable};
use crate::core::pod_ast::{AstTable, FunctionDef, StmtView};
use crate::core::{ExprId, OptLevel, Span, StmtId, SymbolId, TargetTriple, TypeId, TypeKind};
use super::agg_help::{build_import_aliases, resolve_mir_type};
use super::drop_lower::{
    collect_addr_taken_scalar_vars, collect_escaping_mut_params, collect_reassigned_vars,
    DropScopeTracker,
};
use super::fn_ctx::{fn_self_prefix, FnLowerer, SavedSymBinding};
use super::ir::{MirFunction, MirInst, MirModule};
use super::opt::{MirOptStats, MirOptimizer};
use self::agg::scan_str::{collect_promoted_dyn_str_vars, collect_pure_lit_slice_vars};
use std::collections::{HashMap, HashSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_fn<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    module_prefix: Option<&'a str>,
    func: &FunctionDef,
    concrete_ty: TypeId,
    opt: OptLevel,
    allow_byte_slice_handle: bool,
    vtable_base_offset: u32,
    c_abi_ctx: Option<&'a mut c_abi::CAbiLowerCtx>,
) -> MirFunction {
    FnLowerer::compile(
        table,
        all_modules,
        module_prefix,
        func,
        concrete_ty,
        opt,
        allow_byte_slice_handle,
        vtable_base_offset,
        c_abi_ctx,
        false,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_fn_with_unwind<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    module_prefix: Option<&'a str>,
    func: &FunctionDef,
    concrete_ty: TypeId,
    opt: OptLevel,
    allow_byte_slice_handle: bool,
    vtable_base_offset: u32,
    c_abi_ctx: Option<&'a mut c_abi::CAbiLowerCtx>,
    catch_unwind_reachable: bool,
    extra_fns: Option<&mut Vec<MirFunction>>,
) -> MirFunction {
    FnLowerer::compile(
        table,
        all_modules,
        module_prefix,
        func,
        concrete_ty,
        opt,
        allow_byte_slice_handle,
        vtable_base_offset,
        c_abi_ctx,
        catch_unwind_reachable,
        extra_fns,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_fn_with_debug<'a>(
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    module_prefix: Option<&'a str>,
    func: &FunctionDef,
    concrete_ty: TypeId,
    opt: OptLevel,
    allow_byte_slice_handle: bool,
    vtable_base_offset: u32,
    c_abi_ctx: Option<&'a mut c_abi::CAbiLowerCtx>,
    catch_unwind_reachable: bool,
    extra_fns: Option<&mut Vec<MirFunction>>,
    debug_cfg: Option<(u16, DebugInfoLevel)>,
) -> MirFunction {
    FnLowerer::compile(
        table,
        all_modules,
        module_prefix,
        func,
        concrete_ty,
        opt,
        allow_byte_slice_handle,
        vtable_base_offset,
        c_abi_ctx,
        catch_unwind_reachable,
        extra_fns,
        debug_cfg,
    )
}

impl<'a> FnLowerer<'a> {
    #[allow(clippy::too_many_arguments)]
    fn compile(
        table: &'a AstTable,
        all_modules: &'a [(String, AstTable)],
        module_prefix: Option<&'a str>,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
        allow_byte_slice_handle: bool,
        vtable_base_offset: u32,
        c_abi_ctx: Option<&'a mut c_abi::CAbiLowerCtx>,
        catch_unwind_reachable: bool,
        extra_fns_out: Option<&mut Vec<MirFunction>>,
        debug_cfg: Option<(u16, DebugInfoLevel)>,
    ) -> MirFunction {
        let base_name = table.symbols.resolve(func.name);
        let is_main_fn = module_prefix.is_none() && base_name == "main";
        let prefixed = match module_prefix {
            Some(pfx) if !pfx.is_empty() => format!("{}::{}", pfx, base_name),
            _ => base_name.to_string(),
        };
        let mono_suffix = match concrete_ty.classify() {
            TypeKind::Primitive(lbl) => lbl,
            TypeKind::Struct(_) => "struct",
            TypeKind::Enum(_) => "enum",
            TypeKind::Union(_) => "union",
            TypeKind::ArrayI32(_) | TypeKind::Array(_, _) => "array",
            TypeKind::Vec(_) => "vec",
            TypeKind::Map(_, _) => "map",
            TypeKind::RawPtr { .. } => "ptr",
        };
        let symbol_name = if func.is_generic {
            format!("{}$mono_{}", prefixed, mono_suffix)
        } else {
            prefixed
        };

        let promoted_dyn_str_vars = collect_promoted_dyn_str_vars(
            table,
            all_modules,
            &func.params,
            &HashSet::new(),
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let pure_lit_candidates = collect_pure_lit_slice_vars(
            table,
            &promoted_dyn_str_vars,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let (pure_lit_slice_vars, static_only_slice_vars) = if allow_byte_slice_handle {
            (pure_lit_candidates, HashSet::new())
        } else {
            (HashSet::new(), pure_lit_candidates)
        };
        let addr_taken_scalars = collect_addr_taken_scalar_vars(
            table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let escaping_mut_params = collect_escaping_mut_params(table, func);
        let reassigned_vars = collect_reassigned_vars(
            table,
            func.stmt_start as usize,
            func.stmt_len as usize,
        );
        let c_abi_target = c_abi_ctx
            .as_deref()
            .map(|c| c.target)
            .unwrap_or_else(crate::core::TargetTriple::host);
        let (c_abi_imports, c_abi_sigs, local_c_fns) = match c_abi_ctx {
            Some(ctx) => (
                Some(&mut ctx.extern_imports),
                Some(&mut ctx.c_abi_sigs),
                ctx.local_c_fns.as_slice(),
            ),
            None => (None, None, &[][..]),
        };
        let mut active_drop_structs = HashSet::new();
        let cur_fn_raw = table.symbols.resolve(func.name);
        if let Some(struct_pfx) = cur_fn_raw
            .strip_suffix("::__rux_drop")
            .or_else(|| cur_fn_raw.strip_suffix("::drop"))
        {
            let short_pfx = struct_pfx.rsplit("::").next().unwrap_or(struct_pfx);
            if let Some(sidx) = table.structs.iter().position(|sd| {
                let sname = table.symbols.resolve(sd.name);
                sname == struct_pfx || sname == short_pfx
            }) {
                active_drop_structs.insert(sidx);
            }
        }
        let mut low = Self {
            table,
            all_modules,
            module_prefix,
            self_prefix: fn_self_prefix(table, func),
            is_main_fn,
            import_aliases: build_import_aliases(table),
            var_regs: HashMap::new(),
            var_tys: HashMap::new(),
            agg_vars: HashMap::new(),
            agg_var_slots: HashMap::new(),
            enum_payload_tys: HashMap::new(),
            ref_agg_vars: HashSet::new(),
            borrowed_struct_fields: HashSet::new(),
            elem_borrow_depth: 0,
            elem_borrow_origins: HashMap::new(),
            mut_ptr_vars: HashMap::new(),
            addr_taken_scalars,
            scalar_addr_slots: HashMap::new(),
            escaping_mut_params,
            reassigned_vars,
            slice_vars: HashSet::new(),
            pure_lit_slice_vars,
            static_only_slice_vars,
            dyn_slice_vars: HashSet::new(),
            promoted_dyn_str_vars,
            allow_byte_slice_handle,
            own_agg_dest: false,
            sret_target: None,
            ptr_origins: HashMap::new(),
            mut_ref_param_writebacks: Vec::new(),
            shadowed_regs: Vec::new(),
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: table.cold.float_consts.clone(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            loop_stack: Vec::new(),
            drop_tracker: DropScopeTracker::default(),
            var_scope_depths: HashMap::new(),
            var_drop_flags: HashMap::new(),
            active_drop_slots: HashSet::new(),
            active_drop_structs,
            stmt_temp_drop_frames: vec![Vec::new()],
            inline_ret_stack: Vec::new(),
            root_fn_ptr: func as *const FunctionDef as usize,
            recursive_inline_count: 0,
            async_ctx: None,
            catch_unwind_reachable,
            tls_key_slots: HashMap::new(),
            extra_fns: Vec::new(),
            vtable_base_offset,
            c_abi_target,
            c_abi_imports,
            c_abi_sigs,
            local_c_fns,
            c_call_metas: Vec::new(),
            next_reg: 0,
            reg_floor: 0,
            next_agg: 0,
            peak_agg: 0,
            next_lbl: 0,
            insts: Vec::with_capacity(func.stmt_len as usize * 4 + 8),
            eval_expr_cb: Self::lower_expr,
            eval_agg_cb: Self::lower_agg_into_slots,
            eval_stmts_cb: Self::lower_stmts_inner,
            eval_stmts_tracked_cb: Self::lower_stmts_inner_tracked,
            store_mut_ptr_cb: Self::emit_store_mut_ptr,
            emit_drop_cb: Self::emit_drop_resource,
            inline_drop_cb: Self::lower_inline_with_bound_params,
        };

        let debug_enabled = debug_cfg.is_some_and(|(_, lvl)| lvl.is_enabled());
        let mut inst_spans = Vec::new();
        low.drop_tracker.push_frame();
        if low.try_compile_async_poll_fn(func).is_none() {
            low.bind_fn_params_on_entry(func);
            low.emit_sret_entry_load(func);
            let tail_expr_opt = if low.sret_target.is_some() && func.stmt_len > 0 {
                match table
                    .pod
                    .stmt_node(StmtId(func.stmt_start + func.stmt_len as u32 - 1))
                {
                    Some((StmtView::Expr(tail_e), _)) => Some(tail_e),
                    _ => None,
                }
            } else {
                None
            };
            let (ret_reg, recorded_spans) = low.lower_body_with_debug_spans(
                func,
                tail_expr_opt,
                debug_enabled,
            );
            inst_spans = recorded_spans;
            low.flush_top_stmt_temp_drops();
            low.pop_drops();
            if !matches!(low.insts.last(), Some(MirInst::Ret { .. })) {
                if tail_expr_opt.is_none() {
                    low.emit_sret_fallback_zero();
                }
                low.emit_mut_ref_param_writebacks();
                if resolve_mir_type(table, func.return_ty) == TypeId::UNIT {
                    let z = low.alloc_reg();
                    low.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                    low.insts.push(MirInst::Ret { src: z });
                } else {
                    low.insts.push(MirInst::Ret { src: ret_reg });
                }
            }
        }

        if !low.tls_key_slots.is_empty() {
            let mut init_insts = Vec::with_capacity(low.tls_key_slots.len() * 2);
            let zr = low.alloc_reg();
            init_insts.push(MirInst::LoadImm64 {
                dst: zr,
                lo: 0,
                hi: 0,
            });
            for &kslot in low.tls_key_slots.values() {
                init_insts.push(MirInst::StackStore64 {
                    base_slot: kslot,
                    index_reg: 0,
                    has_index: false,
                    src: zr,
                });
            }
            let shift = init_insts.len() as u32;
            for (idx, _) in &mut inst_spans {
                *idx = idx.saturating_add(shift);
            }
            low.insts.splice(0..0, init_insts);
        }

        let mut debug_meta = if let Some((file_id, level)) = debug_cfg.filter(|(_, l)| l.is_enabled()) {
            let locals = aux_ext::debug_map::collect_ast_locals(
                table,
                func,
                file_id,
                level,
                |sym| {
                    low.agg_vars
                        .get(&sym)
                        .map(|&(s, _)| s as u32)
                        .or_else(|| low.scalar_addr_slots.get(&sym).copied().map(u32::from))
                        .or_else(|| low.var_regs.get(&sym).copied().map(u32::from))
                        .unwrap_or(0)
                },
                |sym| low.var_tys.get(&sym).copied(),
            );
            aux_ext::debug_map::collect_fn_debug_meta(
                table,
                func,
                file_id,
                level,
                &inst_spans,
                &locals,
            )
        } else {
            None
        };

        let raw_len = low.insts.len();
        let mut agg_slots = low.peak_agg.max(low.next_agg as usize);
        let (insts, opt_stats) = match opt {
            OptLevel::O0 => (
                low.insts,
                MirOptStats {
                    raw_inst_count: raw_len,
                    opt_inst_count: raw_len,
                    ..Default::default()
                },
            ),
            OptLevel::O2 => {
                let res = MirOptimizer::optimize_with_debug(
                    &low.insts,
                    &mut low.float_consts,
                    &mut low.inline_asms,
                    &mut low.call_args_pool,
                    &low.ptr_offsets,
                    &mut agg_slots,
                    None,
                );
                if let Some(meta) = debug_meta.as_mut() {
                    aux_ext::debug_map::remap_locs_by_insts(meta, &low.insts, &res.0);
                }
                res
            }
        };

        let (fn_idx, c_abi_sig_idx, export_symbol) = c_abi::CAbiLowerCtx::fn_export_metadata(
            low.c_abi_target,
            low.c_abi_sigs,
            table,
            all_modules,
            func,
        );
        let inline_hint = fn_idx
            .map(|i| table.cold.fn_attrs(i).inline_hint)
            .unwrap_or_default();
        let is_cold = fn_idx.is_some_and(|i| table.cold.fn_attrs(i).is_cold);

        if let Some(out) = extra_fns_out {
            for mut ef in low.extra_fns {
                if opt == OptLevel::O2 {
                    let (opt_insts, opt_stats) = MirOptimizer::optimize_with_pools_and_slots(
                        &ef.insts,
                        &mut ef.float_consts,
                        &mut ef.inline_asms,
                        &mut ef.call_args_pool,
                        &ef.ptr_offsets,
                        &mut ef.agg_slots,
                    );
                    ef.insts = opt_insts;
                    ef.opt_stats = opt_stats;
                }
                if ef.symbol_name.starts_with("__rux_static_")
                    && out.iter().any(|existing| existing.symbol_name == ef.symbol_name)
                {
                    continue;
                }
                out.push(ef);
            }
        }

        MirFunction {
            name_sym: func.name,
            symbol_name,
            agg_slots,
            strings: low.strings,
            callees: low.callees,
            float_consts: low.float_consts,
            inline_asms: low.inline_asms,
            call_args_pool: low.call_args_pool,
            ptr_offsets: low.ptr_offsets,
            insts,
            opt_stats,
            inline_hint,
            is_cold,
            c_abi_sig_idx,
            export_symbol,
            c_call_metas: low.c_call_metas,
            debug_meta: debug_meta.map(Box::new),
        }
    }

    fn lower_body_with_debug_spans(
        &mut self,
        func: &FunctionDef,
        tail_expr_opt: Option<ExprId>,
        enabled: bool,
    ) -> (u16, Vec<(u32, Span)>) {
        if !enabled {
            let r = self.lower_body_plain(func, tail_expr_opt);
            return (r, Vec::new());
        }
        let saved_expr_cb = self.eval_expr_cb;
        let saved_agg_cb = self.eval_agg_cb;
        let saved_stmts_cb = self.eval_stmts_cb;
        let saved_stmts_tracked_cb = self.eval_stmts_tracked_cb;
        self.eval_expr_cb = Self::debug_eval_expr;
        self.eval_agg_cb = Self::debug_eval_agg;
        self.eval_stmts_cb = Self::debug_eval_stmts;
        self.eval_stmts_tracked_cb = Self::debug_eval_stmts_tracked;
        aux_ext::debug_map::enter_span_frame();

        let ret_reg = if let Some(tail_e) = tail_expr_opt {
            let body_len = (func.stmt_len as usize).saturating_sub(1);
            let _ = Self::debug_eval_stmts(self, func.stmt_start as usize, body_len, false);
            let mut r = 0u16;
            if !matches!(self.insts.last(), Some(MirInst::Ret { .. })) {
                if let Some((_, sp)) = self.table.pod.expr_node(tail_e) {
                    aux_ext::debug_map::record_span_event(self.insts.len() as u32, sp);
                }
                if let Some(sret_r) = self.emit_sret_return_expr(tail_e, true) {
                    r = sret_r;
                }
            }
            r
        } else {
            Self::debug_eval_stmts(self, func.stmt_start as usize, func.stmt_len as usize, false)
        };

        let spans = aux_ext::debug_map::exit_span_frame();
        self.eval_expr_cb = saved_expr_cb;
        self.eval_agg_cb = saved_agg_cb;
        self.eval_stmts_cb = saved_stmts_cb;
        self.eval_stmts_tracked_cb = saved_stmts_tracked_cb;
        (ret_reg, spans)
    }

    fn lower_body_plain(&mut self, func: &FunctionDef, tail_expr_opt: Option<ExprId>) -> u16 {
        if let Some(tail_e) = tail_expr_opt {
            let _ = self.lower_stmts_inner(
                func.stmt_start as usize,
                (func.stmt_len as usize).saturating_sub(1),
                false,
            );
            let mut r = 0u16;
            if !matches!(self.insts.last(), Some(MirInst::Ret { .. })) {
                if let Some(sret_r) = self.emit_sret_return_expr(tail_e, true) {
                    r = sret_r;
                }
            }
            r
        } else {
            self.lower_stmts_inner(func.stmt_start as usize, func.stmt_len as usize, false)
        }
    }

    fn debug_eval_expr(&mut self, eid: ExprId) -> u16 {
        if let Some((_, sp)) = self.table.pod.expr_node(eid) {
            aux_ext::debug_map::record_span_event(self.insts.len() as u32, sp);
        }
        self.lower_expr(eid)
    }

    fn debug_eval_agg(&mut self, eid: ExprId, dest_base: u16, dest_ty: TypeId) -> u16 {
        if let Some((_, sp)) = self.table.pod.expr_node(eid) {
            aux_ext::debug_map::record_span_event(self.insts.len() as u32, sp);
        }
        self.lower_agg_into_slots(eid, dest_base, dest_ty)
    }

    fn debug_eval_stmts(&mut self, start: usize, len: usize, push_frame: bool) -> u16 {
        if push_frame {
            let saved_shadowed_regs_len = self.shadowed_regs.len();
            let mut shadowed_syms: HashMap<SymbolId, SavedSymBinding> = HashMap::new();
            self.drop_tracker.push_frame();
            let last = Self::debug_eval_stmts_tracked(self, start, len, Some(&mut shadowed_syms));
            self.pop_drops();
            self.restore_shadowed_syms(shadowed_syms, saved_shadowed_regs_len);
            last
        } else {
            Self::debug_eval_stmts_tracked(self, start, len, None)
        }
    }

    fn debug_eval_stmts_tracked(
        &mut self,
        start: usize,
        len: usize,
        mut shadowed_syms: Option<&mut HashMap<SymbolId, SavedSymBinding>>,
    ) -> u16 {
        let mut last = 0u16;
        let end = start.saturating_add(len);
        let mut cur = start;
        while cur < end {
            let Some((_, seg_sp)) = self.table.pod.stmt_node(StmtId(cur as u32)) else {
                break;
            };
            let mut seg_end = cur + 1;
            while seg_end < end {
                match self.table.pod.stmt_node(StmtId(seg_end as u32)) {
                    Some((_, sp)) if sp == seg_sp => seg_end += 1,
                    _ => break,
                }
            }
            aux_ext::debug_map::record_span_event(self.insts.len() as u32, seg_sp);
            last = self.lower_stmts_inner_tracked(cur, seg_end - cur, shadowed_syms.as_deref_mut());
            cur = seg_end;
        }
        last
    }
}

impl crate::mir::MirLowerer {
    /// Attaches a `SourceFileTable` to `mir_mod` when `level.is_enabled()`.
    pub fn attach_source_table(
        mir_mod: &mut MirModule,
        files: &[(&str, &str)],
        level: DebugInfoLevel,
    ) {
        aux_ext::debug_map::attach_source_table(mir_mod, files, level);
    }

    /// Attaches `MirFnDebugMeta` directly to `mf` when `level.is_enabled()`.
    pub fn attach_fn_debug_meta(
        mf: &mut MirFunction,
        table: &AstTable,
        func: &FunctionDef,
        file_id: u16,
        level: DebugInfoLevel,
        inst_spans: &[(u32, Span)],
        locals: &[crate::core::debug_info::DebugLocalVar],
    ) {
        aux_ext::debug_map::attach_fn_debug_meta(mf, table, func, file_id, level, inst_spans, locals);
    }

    /// Collects concrete `#[test]` metadata tuples `(name, symbol, is_ignore, ignore_reason, should_panic, expected_panic)`.
    pub fn collect_test_metadata(
        tables: &[(Option<&str>, &AstTable)],
    ) -> Vec<(String, String, bool, String, bool, String)> {
        aux_ext::test_harness::collect_test_cases(tables)
            .into_iter()
            .map(|c| {
                (
                    c.name,
                    c.symbol_name,
                    c.is_ignore,
                    c.ignore_reason.unwrap_or_default(),
                    c.should_panic,
                    c.expected_panic.unwrap_or_default(),
                )
            })
            .collect()
    }

    /// Synthesizes `__rux_test_dispatch` and merges a compiled test-runner `MirModule`
    /// into `user_mir`, updating `entry_index` to `__rux_test_main`.
    pub fn synthesize_test_harness(
        user_mir: &mut MirModule,
        harness_mir: MirModule,
        test_symbols: &[String],
    ) -> Result<(), String> {
        aux_ext::test_harness::synthesize_test_harness(user_mir, harness_mir, test_symbols)
    }

    /// Lowers a single `AstTable` module with optional source-level debug metadata.
    pub fn lower_module_with_debug(
        table: &AstTable,
        file_path: &str,
        source: &str,
        opt: OptLevel,
        level: DebugInfoLevel,
    ) -> MirModule {
        let target = c_abi::CAbiLowerCtx::resolve_target_from_module(table);
        Self::lower_module_with_debug_for_target(table, file_path, source, opt, target, level)
    }

    /// Lowers a single `AstTable` module for an explicit `TargetTriple` with debug metadata.
    pub fn lower_module_with_debug_for_target(
        table: &AstTable,
        file_path: &str,
        source: &str,
        opt: OptLevel,
        target: TargetTriple,
        level: DebugInfoLevel,
    ) -> MirModule {
        if !level.is_enabled() {
            return Self::lower_module_for_target(table, opt, target);
        }

        let mut source_files = SourceFileTable::new();
        let file_id = source_files.register_file(file_path, source);

        let mut functions = Vec::with_capacity(table.functions.len());
        let mut fn_sources: Vec<&FunctionDef> = Vec::with_capacity(table.functions.len());
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;
        let mut c_abi_ctx = c_abi::CAbiLowerCtx::new(target);
        c_abi_ctx.prepopulate_module(table, &[]);
        c_abi_ctx.preregister_module_c_fns(table, &[], None);

        let unwind_fns = std_rt::compute_catch_unwind_reachable(table, &[]);
        let mut extra_fns: Vec<MirFunction> = Vec::new();
        for func in &table.functions {
            if func.is_generic {
                continue;
            }
            let idx = functions.len();
            let raw_name = table.symbols.resolve(func.name);
            if raw_name == "main" {
                entry_index = idx;
            }
            let is_unwind = unwind_fns.contains(raw_name);
            let mf = compile_fn_with_debug(
                table,
                &[],
                None,
                func,
                TypeId::I32,
                opt,
                true,
                0,
                Some(&mut c_abi_ctx),
                is_unwind,
                Some(&mut extra_fns),
                Some((file_id, level)),
            );
            sym_to_fn.insert(func.name, idx);
            name_to_fn.insert(mf.symbol_name.clone(), idx);
            functions.push(mf);
            fn_sources.push(func);
        }

        if super::estimate_rodata_bytes(&functions) > 60_000 {
            for (idx, func) in fn_sources.iter().enumerate() {
                if functions[idx]
                    .insts
                    .iter()
                    .any(|i| matches!(i, MirInst::LoadByteSlice { .. }))
                {
                    let raw_name = table.symbols.resolve(func.name);
                    let is_unwind = unwind_fns.contains(raw_name);
                    functions[idx] = compile_fn_with_debug(
                        table,
                        &[],
                        None,
                        func,
                        TypeId::I32,
                        opt,
                        false,
                        0,
                        Some(&mut c_abi_ctx),
                        is_unwind,
                        None,
                        Some((file_id, level)),
                    );
                }
            }
        }

        for mut ef in extra_fns {
            if !name_to_fn.contains_key(&ef.symbol_name) {
                if ef.debug_meta.is_none() {
                    ef.debug_meta = Some(Box::new(MirFnDebugMeta {
                        file_id,
                        decl_span: DebugSpanRef::new(file_id, 0, 0),
                        locs: Vec::new(),
                        locals: Vec::new(),
                    }));
                }
                let idx = functions.len();
                name_to_fn.insert(ef.symbol_name.clone(), idx);
                functions.push(ef);
            }
        }

        let vtables = super::build_mir_vtables(table, &[], None);
        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
            vtables,
            extern_imports: c_abi_ctx.extern_imports,
            c_abi_sigs: c_abi_ctx.c_abi_sigs,
            source_files: Some(source_files),
        };
        if opt == OptLevel::O2 {
            super::opt::optimize_mir_module(&mut module);
            for mf in &mut module.functions {
                aux_ext::debug_map::clamp_locs_to_inst_len(mf);
            }
        }
        module
    }

    /// Lowers a multi-module DAG program with per-module source files and debug metadata.
    pub fn lower_program_with_debug(
        entry_module: &str,
        modules: &[(&str, &str, &str, &AstTable)],
        opt: OptLevel,
        target: TargetTriple,
        level: DebugInfoLevel,
    ) -> MirModule {
        if !level.is_enabled() {
            let owned: Vec<(String, AstTable)> = modules
                .iter()
                .map(|&(name, _, _, tbl)| (name.to_string(), tbl.clone()))
                .collect();
            return Self::lower_program_for_target(entry_module, &owned, opt, target);
        }

        let mut source_files = SourceFileTable::new();
        let mut owned_tables: Vec<(String, AstTable)> = Vec::with_capacity(modules.len());
        let mut file_ids: Vec<u16> = Vec::with_capacity(modules.len());
        for &(mod_name, path, src, tbl) in modules {
            file_ids.push(source_files.register_file(path, src));
            owned_tables.push((mod_name.to_string(), tbl.clone()));
        }

        let mut functions = Vec::new();
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut vtables = Vec::new();
        let mut entry_index = 0usize;
        let mut c_abi_ctx = c_abi::CAbiLowerCtx::new(target);

        for (mod_name, table) in &owned_tables {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
            c_abi_ctx.prepopulate_module(table, &owned_tables);
            c_abi_ctx.preregister_module_c_fns(table, &owned_tables, prefix);
        }

        let entry_table_opt = owned_tables
            .iter()
            .find(|(m, _)| m == entry_module)
            .or_else(|| owned_tables.first())
            .map(|(_, t)| t);
        let unwind_fns = entry_table_opt
            .map(|t| std_rt::compute_catch_unwind_reachable(t, &owned_tables))
            .unwrap_or_default();
        let mut extra_fns: Vec<MirFunction> = Vec::new();

        for ((mod_name, table), &file_id) in owned_tables.iter().zip(file_ids.iter()) {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
            let vt_base = vtables.len() as u32;
            vtables.extend(super::build_mir_vtables(table, &owned_tables, prefix));
            for func in &table.functions {
                if func.is_generic {
                    continue;
                }
                let idx = functions.len();
                let raw_name = table.symbols.resolve(func.name);
                if is_entry && raw_name == "main" {
                    entry_index = idx;
                }
                let qname = match prefix {
                    Some(p) if !p.is_empty() && !raw_name.contains("::") => format!("{p}::{raw_name}"),
                    _ => raw_name.to_string(),
                };
                let is_unwind = unwind_fns.contains(&qname) || unwind_fns.contains(raw_name);
                let mf = compile_fn_with_debug(
                    table,
                    &owned_tables,
                    prefix,
                    func,
                    TypeId::I32,
                    opt,
                    true,
                    vt_base,
                    Some(&mut c_abi_ctx),
                    is_unwind,
                    Some(&mut extra_fns),
                    Some((file_id, level)),
                );
                if is_entry {
                    sym_to_fn.insert(func.name, idx);
                }
                name_to_fn.insert(mf.symbol_name.clone(), idx);
                functions.push(mf);
            }
        }

        for ef in extra_fns {
            if !name_to_fn.contains_key(&ef.symbol_name) {
                let idx = functions.len();
                name_to_fn.insert(ef.symbol_name.clone(), idx);
                functions.push(ef);
            }
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
            vtables,
            extern_imports: c_abi_ctx.extern_imports,
            c_abi_sigs: c_abi_ctx.c_abi_sigs,
            source_files: Some(source_files),
        };
        if opt == OptLevel::O2 {
            super::opt::optimize_mir_module(&mut module);
            for mf in &mut module.functions {
                aux_ext::debug_map::clamp_locs_to_inst_len(mf);
            }
        }
        module
    }
}
