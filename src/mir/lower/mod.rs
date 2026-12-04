//! Per-function AST-to-MIR lowering pass (FnLowerer and MirLowerer).

mod agg;
mod async_sm;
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

use crate::core::pod_ast::{AstTable, FunctionDef, StmtView};
use crate::core::{OptLevel, StmtId, TypeId, TypeKind};
use super::agg_help::{build_import_aliases, resolve_mir_type};
use super::drop_lower::{
    collect_addr_taken_scalar_vars, collect_escaping_mut_params, collect_reassigned_vars,
    DropScopeTracker,
};
use super::fn_ctx::{fn_self_prefix, FnLowerer};
use super::ir::{MirFunction, MirInst};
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
            stmt_temp_drop_frames: vec![Vec::new()],
            inline_ret_stack: Vec::new(),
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
            let ret_reg = if let Some(tail_e) = tail_expr_opt {
                let _ = low.lower_stmts_inner(
                    func.stmt_start as usize,
                    (func.stmt_len as usize).saturating_sub(1),
                    false,
                );
                let mut r = 0u16;
                if !matches!(low.insts.last(), Some(MirInst::Ret { .. })) {
                    if let Some(sret_r) = low.emit_sret_return_expr(tail_e, true) {
                        r = sret_r;
                    }
                }
                r
            } else {
                low.lower_stmts_inner(func.stmt_start as usize, func.stmt_len as usize, false)
            };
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
            low.insts.splice(0..0, init_insts);
        }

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
            OptLevel::O2 => MirOptimizer::optimize_with_pools_and_slots(
                &low.insts,
                &mut low.float_consts,
                &mut low.inline_asms,
                &mut low.call_args_pool,
                &low.ptr_offsets,
                &mut agg_slots,
            ),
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
            c_call_metas: low.c_call_metas, debug_meta: None,
        }
    }
}
