//! Per-function AST-to-MIR lowering pass (`FnLowerer` and `MirLowerer`).

use crate::core::pod_ast::{AstTable, ExprView, FunctionDef, StmtView};
use crate::core::{BinaryOp, ExprId, OptLevel, StmtId, SymbolId, TypeId, TypeKind};
use super::agg_help::{
    build_import_aliases, call_exprs_pass_agg, resolve_arm_discriminant as help_resolve_arm_disc,
    resolve_nested_agg_slot,
};
use super::fn_ctx::{FnLowerer, InlineRetTarget, PtrOrigin};
use super::hashmap::{HashMapBuilder, MapKeyInput, MapLayout};
use super::ir::{MirFunction, MirInst, MirVecOp, SysIntrinsic};
use super::opt::{MirOptStats, MirOptimizer};
use super::vec_str::{DropResource, DropScopeTracker, MirEmitView};
use std::collections::{HashMap, HashSet};

pub(super) fn compile_fn(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    module_prefix: Option<&str>,
    func: &FunctionDef,
    concrete_ty: TypeId,
    opt: OptLevel,
) -> MirFunction {
    FnLowerer::compile(table, all_modules, module_prefix, func, concrete_ty, opt)
}

impl<'a> FnLowerer<'a> {
    fn compile(
        table: &'a AstTable,
        all_modules: &'a [(String, AstTable)],
        module_prefix: Option<&'a str>,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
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
            TypeKind::ArrayI32(_) => "array",
            TypeKind::Vec(_) => "vec",
            TypeKind::Map(_, _) => "map",
        };
        let symbol_name = if func.is_generic {
            format!("{}$mono_{}", prefixed, mono_suffix)
        } else {
            prefixed
        };

        let mut low = Self {
            table,
            all_modules,
            module_prefix,
            is_main_fn,
            import_aliases: build_import_aliases(table),
            var_regs: HashMap::new(),
            agg_vars: HashMap::new(),
            ref_agg_vars: HashSet::new(),
            ptr_origins: HashMap::new(),
            strings: Vec::new(),
            callees: Vec::new(),
            loop_stack: Vec::new(),
            drop_tracker: DropScopeTracker::default(),
            inline_ret_stack: Vec::new(),
            next_reg: 0,
            reg_floor: 0,
            next_agg: 0,
            peak_agg: 0,
            next_lbl: 0,
            insts: Vec::with_capacity(func.stmt_len as usize * 4 + 8),
        };

        low.bind_fn_params_on_entry(func);
        low.drop_tracker.push_frame();
        let ret_reg = low.lower_stmts_inner(func.stmt_start as usize, func.stmt_len as usize, false);
        low.pop_drops();
        if !matches!(low.insts.last(), Some(MirInst::Ret { .. })) {
            if func.return_ty == TypeId::UNIT {
                let z = low.alloc_reg();
                low.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                low.insts.push(MirInst::Ret { src: z });
            } else {
                low.insts.push(MirInst::Ret { src: ret_reg });
            }
        }

        let raw_len = low.insts.len();
        let (insts, opt_stats) = match opt {
            OptLevel::O0 => (
                low.insts,
                MirOptStats {
                    raw_inst_count: raw_len,
                    opt_inst_count: raw_len,
                    ..Default::default()
                },
            ),
            OptLevel::O2 => MirOptimizer::optimize(&low.insts),
        };

        MirFunction {
            name_sym: func.name,
            symbol_name,
            agg_slots: low.peak_agg.max(low.next_agg as usize),
            strings: low.strings,
            callees: low.callees,
            insts,
            opt_stats,
        }
    }

    fn prepare_map_key(&mut self, layout: MapLayout, arg_eid: ExprId, consume_var: bool) -> MapKeyInput {
        let view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
        if layout.key_is_string {
            match view {
                Some(ExprView::Var(sym)) => {
                    if let Some(&(slot, ty)) = self.agg_vars.get(&sym) {
                        if ty == TypeId::STRING {
                            if consume_var {
                                self.drop_tracker.move_out(sym);
                            }
                            return MapKeyInput::DynString {
                                slot,
                                owned_temp: false,
                            };
                        }
                    }
                }
                Some(ExprView::Borrow { target: sym, .. }) => {
                    if let Some(&(slot, ty)) = self.agg_vars.get(&sym) {
                        if ty == TypeId::STRING {
                            return MapKeyInput::DynString {
                                slot,
                                owned_temp: false,
                            };
                        }
                    }
                }
                Some(ExprView::Call { callee, .. })
                    if matches!(
                        self.table.symbols.resolve(callee),
                        "String::new" | "String::from" | "to_string"
                    ) =>
                {
                    let tmp = self.alloc_agg(4);
                    let _ = self.lower_agg_into_slots(arg_eid, tmp, TypeId::STRING);
                    return MapKeyInput::DynString {
                        slot: tmp,
                        owned_temp: true,
                    };
                }
                _ => {}
            }
            let slice_r = self.lower_expr(arg_eid);
            return MapKeyInput::SliceLit(slice_r);
        }
        if let Some(ExprView::BorrowField { base, field, .. }) = view {
            if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                let fslot = self.resolve_field_slot(sty, field);
                let r = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: r,
                    base_slot: bslot + fslot,
                    index_reg: 0,
                    has_index: false,
                });
                return MapKeyInput::ScalarReg(r);
            }
        }
        MapKeyInput::ScalarReg(self.lower_expr(arg_eid))
    }

    fn prepare_map_val_slot(&mut self, layout: MapLayout, arg_eid: ExprId) -> u16 {
        let is_agg = layout.val_stride > 1
            || matches!(
                layout.val_ty.classify(),
                TypeKind::Struct(_) | TypeKind::Enum(_) | TypeKind::Vec(_) | TypeKind::Map(_, _)
            )
            || layout.val_ty == TypeId::STRING;
        if is_agg {
            let tmp = self.alloc_agg(layout.val_stride);
            let _ = self.lower_agg_into_slots(arg_eid, tmp, layout.val_ty);
            tmp
        } else {
            let vr = self.lower_expr(arg_eid);
            let tmp = self.alloc_agg(1);
            self.insts.push(MirInst::StackStore {
                base_slot: tmp,
                index_reg: 0,
                has_index: false,
                src: vr,
            });
            tmp
        }
    }

    fn lower_hashmap_call(
        &mut self,
        cname: &str,
        exprs: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
            for &arg in exprs {
                let _ = self.lower_expr(arg);
            }
            if let Some(db) = dest_base {
                self.map_builder().emit_init(db);
            }
            return Some(0);
        }
        let recv = *exprs.first()?;
        let layout = self.resolve_map_layout(recv)?;
        match cname {
            "HashMap::len" => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: d,
                    base_slot: layout.base_slot + 4,
                    index_reg: 0,
                    has_index: false,
                });
                Some(d)
            }
            "HashMap::clear" => {
                super::vec_str::emit_drop_resource(
                    &mut self.insts,
                    &mut self.next_reg,
                    &mut self.next_lbl,
                    &mut self.next_agg,
                    &mut self.peak_agg,
                    DropResource::HashMap {
                        base_slot: layout.base_slot,
                        key_is_string: layout.key_is_string,
                        bucket_stride: layout.bucket_stride,
                    },
                );
                Some(0)
            }
            "HashMap::contains_key" if exprs.len() >= 2 => {
                let key = self.prepare_map_key(layout, exprs[1], false);
                Some(self.map_builder().emit_contains_key(layout, key))
            }
            "HashMap::insert" if exprs.len() >= 3 => {
                let key = self.prepare_map_key(layout, exprs[1], true);
                let val_slot = self.prepare_map_val_slot(layout, exprs[2]);
                self.map_builder()
                    .emit_insert_option(layout, key, val_slot, dest_base);
                Some(0)
            }
            "HashMap::get" if exprs.len() >= 2 => {
                let key = self.prepare_map_key(layout, exprs[1], false);
                let opt_slot = dest_base.unwrap_or_else(|| self.alloc_agg(1 + layout.val_stride));
                self.map_builder().emit_get_option(layout, key, opt_slot);
                Some(0)
            }
            "HashMap::remove" if exprs.len() >= 2 => {
                let key = self.prepare_map_key(layout, exprs[1], false);
                let opt_slot = dest_base.unwrap_or_else(|| self.alloc_agg(1 + layout.val_stride));
                self.map_builder().emit_remove_option(layout, key, opt_slot);
                Some(0)
            }
            "HashMap::index" if exprs.len() >= 2 => {
                let key = self.prepare_map_key(layout, exprs[1], false);
                Some(self.map_builder().emit_index_val(layout, key, dest_base))
            }
            _ => None,
        }
    }

    fn try_lower_sys_intrinsic(&mut self, callee_name: &str, args: &[ExprId]) -> Option<u16> {
        let op = match callee_name {
            "fs_write" if args.len() >= 2 => {
                let path_str = self.extract_str_arg(args[0])?;
                let content_str = self.extract_str_arg(args[1])?;
                SysIntrinsic::FsWrite {
                    path_str,
                    content_str,
                }
            }
            "fs_size" if !args.is_empty() => {
                let path_str = self.extract_str_arg(args[0])?;
                SysIntrinsic::FsSize { path_str }
            }
            "fs_read_byte" if args.len() >= 2 => {
                let path_str = self.extract_str_arg(args[0])?;
                let index_reg = self.lower_expr(args[1]);
                SysIntrinsic::FsReadByte {
                    path_str,
                    index_reg,
                }
            }
            "os_alloc_page" if !args.is_empty() => {
                let size_reg = self.lower_expr(args[0]);
                SysIntrinsic::OsAllocPage { size_reg }
            }
            _ => return None,
        };
        let dst = self.alloc_reg();
        self.insts.push(MirInst::SysCall { dst, op });
        Some(dst)
    }

    fn lower_match(&mut self, scrutinee: ExprId, arm_start: u32, arm_count: u16) -> u16 {
        self.lower_match_impl(scrutinee, arm_start, arm_count, None)
    }

    fn lower_match_impl(
        &mut self,
        scrutinee: ExprId,
        arm_start: u32,
        arm_count: u16,
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        let arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
        let result_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: result_reg,
            imm: 0,
        });
        if arms.is_empty() {
            return result_reg;
        }

        let (tag_reg, payload_base, enum_idx) = match self
            .table
            .pod
            .expr_node(scrutinee)
            .map(|(v, _)| v)
        {
            Some(ExprView::Var(sym)) if self.agg_vars.contains_key(&sym) => {
                let (bslot, ty) = self.agg_vars[&sym];
                let eidx = match ty.classify() {
                    TypeKind::Enum(i) => Some(i),
                    _ => None,
                };
                let tr = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: tr,
                    base_slot: bslot,
                    index_reg: 0,
                    has_index: false,
                });
                (tr, Some(bslot), eidx)
            }
            _ => {
                if let Some((agg_ty, slots)) = self.infer_expr_agg_info(scrutinee) {
                    let bslot = self.alloc_agg(slots.max(2));
                    let _ = self.lower_agg_into_slots(scrutinee, bslot, agg_ty);
                    let eidx = match agg_ty.classify() {
                        TypeKind::Enum(i) => Some(i),
                        _ => None,
                    };
                    let tr = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: tr,
                        base_slot: bslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    (tr, Some(bslot), eidx)
                } else {
                    let tr = self.lower_expr(scrutinee);
                    (tr, None, None)
                }
            }
        };

        let done_lbl = self.alloc_label();
        for arm in &arms {
            if arm.is_wildcard {
                if let Some((dbase, dty)) = dest_agg {
                    let _ = self.lower_agg_into_slots(arm.body, dbase, dty);
                } else {
                    let body_r = self.lower_expr(arm.body);
                    self.insts.push(MirInst::MoveReg {
                        dst: result_reg,
                        src: body_r,
                    });
                }
                self.insts.push(MirInst::Jump(done_lbl));
                break;
            }

            let next_arm_lbl = self.alloc_label();
            let expected = help_resolve_arm_disc(self.table, enum_idx, arm);
            let exp_r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: exp_r,
                imm: expected,
            });
            let cmp_r = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: cmp_r,
                lhs: tag_reg,
                rhs: exp_r,
            });
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: cmp_r,
                target_label: next_arm_lbl,
            });

            if let (Some((dbase, dty)), Some(bslot)) = (dest_agg, payload_base) {
                if arm.bindings[0] != SymbolId::NONE {
                    if let Some((ExprView::Var(bsym), _)) = self.table.pod.expr_node(arm.body) {
                        if bsym == arm.bindings[0] {
                            let slots = self.agg_type_slots(dty);
                            self.copy_agg_slots(bslot + 1, dbase, slots);
                            self.insts.push(MirInst::Jump(done_lbl));
                            self.insts.push(MirInst::Label(next_arm_lbl));
                            continue;
                        }
                    }
                }
            }

            let payload_agg_ty = self.infer_scrutinee_payload_agg_ty(scrutinee);
            let mut shadowed: Vec<(SymbolId, Option<u16>, Option<(u16, TypeId)>)> = Vec::new();
            if let Some(bslot) = payload_base {
                for bi in 0..(arm.binding_count as usize).min(2) {
                    let bsym = arm.bindings[bi];
                    if bsym != SymbolId::NONE {
                        let prev = self.var_regs.get(&bsym).copied();
                        let prev_agg = if bi == 0 {
                            if let Some(pty) = payload_agg_ty {
                                self.agg_vars.insert(bsym, (bslot + 1, pty))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let pr = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: pr,
                            base_slot: bslot + 1 + (bi as u16),
                            index_reg: 0,
                            has_index: false,
                        });
                        self.var_regs.insert(bsym, pr);
                        shadowed.push((bsym, prev, prev_agg));
                    }
                }
            }

            if let Some((dbase, dty)) = dest_agg {
                let _ = self.lower_agg_into_slots(arm.body, dbase, dty);
            } else {
                let body_r = self.lower_expr(arm.body);
                self.insts.push(MirInst::MoveReg {
                    dst: result_reg,
                    src: body_r,
                });
            }

            for (bsym, prev, prev_agg) in shadowed {
                if let Some(old_r) = prev {
                    self.var_regs.insert(bsym, old_r);
                } else {
                    self.var_regs.remove(&bsym);
                }
                if let Some(old_agg) = prev_agg {
                    self.agg_vars.insert(bsym, old_agg);
                } else if payload_agg_ty.is_some() {
                    self.agg_vars.remove(&bsym);
                }
            }

            self.insts.push(MirInst::Jump(done_lbl));
            self.insts.push(MirInst::Label(next_arm_lbl));
        }

        self.insts.push(MirInst::Label(done_lbl));
        result_reg
    }

    fn lower_agg_into_slots(&mut self, expr_id: ExprId, dest_base: u16, dest_ty: TypeId) -> u16 {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        match view {
            ExprView::StructInit {
                struct_name,
                list_start,
                list_len,
            } => {
                let sdef_opt = self.find_struct_by_name(struct_name).map(|(_, d)| d);
                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                let mut last_r = 0u16;
                for (fi, eid) in items.into_iter().enumerate() {
                    let (off, fty) = sdef_opt
                        .as_ref()
                        .and_then(|sdef| sdef.fields.get(fi))
                        .map(|f| (f.slot_index as u16, f.ty))
                        .unwrap_or((fi as u16, TypeId::I32));
                    if self.vec_elem_stride(fty) > 1
                        || matches!(fty.classify(), TypeKind::Struct(_) | TypeKind::Vec(_))
                        || fty == TypeId::STRING
                    {
                        last_r = self.lower_agg_into_slots(eid, dest_base + off, fty);
                    } else {
                        let vr = self.lower_expr(eid);
                        self.insts.push(MirInst::StackStore {
                            base_slot: dest_base + off,
                            index_reg: 0,
                            has_index: false,
                            src: vr,
                        });
                        last_r = vr;
                    }
                }
                last_r
            }
            ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            } => {
                let discr = self.resolve_enum_discriminant(enum_name, variant);
                let tr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: tr,
                    imm: discr,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base,
                    index_reg: 0,
                    has_index: false,
                    src: tr,
                });
                let items = self
                    .table
                    .pod
                    .expr_list(list_start, payload_len as u16)
                    .to_vec();
                if items.is_empty() {
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: dest_base + 1,
                        index_reg: 0,
                        has_index: false,
                        src: zr,
                    });
                } else {
                    for (pi, eid) in items.into_iter().enumerate() {
                        let pr = self.lower_expr(eid);
                        self.insts.push(MirInst::StackStore {
                            base_slot: dest_base + 1 + (pi as u16),
                            index_reg: 0,
                            has_index: false,
                            src: pr,
                        });
                    }
                }
                tr
            }
            ExprView::Var(sym) => {
                if let Some(&(src_base, sty)) = self.agg_vars.get(&sym) {
                    let slots = self.agg_type_slots(sty);
                    self.copy_agg_slots(src_base, dest_base, slots)
                } else {
                    0
                }
            }
            ExprView::ArrayIndex { base, index } => {
                let ir = self.lower_expr(index);
                if let Some(&(bslot, ty)) = self.agg_vars.get(&base) {
                    let elem = match ty.classify() {
                        TypeKind::Vec(e) => e,
                        _ => dest_ty,
                    };
                    let stride = self.vec_elem_stride(elem);
                    self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                        dst_slot: dest_base,
                        base_slot: bslot,
                        index_reg: ir,
                        stride_slots: stride,
                    }));
                }
                0
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match_impl(scrutinee, arm_start, arm_count, Some((dest_base, dest_ty))),
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "Vec::new" | "String::new") {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    return 0;
                }
                if cname.starts_with("HashMap::") {
                    if self.lower_hashmap_call(cname, &exprs, Some(dest_base)).is_some() {
                        return 0;
                    }
                }
                if matches!(cname, "String::from" | "to_string") {
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    if let Some(&arg0) = exprs.first() {
                        self.lower_string_push_str(dest_base, arg0);
                    }
                    return 0;
                }
                if cname == "Vec::with_capacity" {
                    for &arg in &exprs {
                        let _ = self.lower_expr(arg);
                    }
                    self.insts
                        .push(MirInst::VecOp(MirVecOp::Init { base_slot: dest_base }));
                    return 0;
                }
                if cname == "Vec::pop" {
                    let (vslot, elem_ty) = exprs
                        .first()
                        .map(|&e| self.resolve_vec_slot_and_elem(e))
                        .unwrap_or((0, TypeId::I32));
                    let stride = self.vec_elem_stride(elem_ty);
                    self.lower_dyn_pop(vslot, dest_base, stride);
                    return 0;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, func)) = self.resolve_ast_callee(callee) {
                        return self.lower_inline_fn_call(
                            ctable,
                            cprefix,
                            func,
                            &exprs,
                            Some((dest_base, dest_ty)),
                        );
                    }
                }
                0
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let le = self.alloc_label();
                let ld = self.alloc_label();
                let cr = self.lower_expr(cond);
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let last_r = self.lower_agg_into_slots(then_expr, dest_base, dest_ty);
                if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    self.lower_agg_into_slots(else_expr, dest_base, dest_ty);
                }
                self.insts.push(MirInst::Label(ld));
                last_r
            }
            _ => self.lower_expr(expr_id),
        }
    }

    fn lower_inline_fn_call(
        &mut self,
        callee_table: &'a AstTable,
        callee_prefix: Option<&'a str>,
        func: &'a FunctionDef,
        call_exprs: &[ExprId],
        dest_agg: Option<(u16, TypeId)>,
    ) -> u16 {
        enum BoundParam {
            Agg(u16, TypeId, bool),
            Scalar(u16, Option<PtrOrigin>),
        }

        let mut bound_params = Vec::with_capacity(func.params.len());
        for (i, &(_, pty)) in func.params.iter().enumerate() {
            let Some(&arg_eid) = call_exprs.get(i) else {
                let zr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                bound_params.push(BoundParam::Scalar(zr, None));
                continue;
            };
            let arg_view = self.table.pod.expr_node(arg_eid).map(|(v, _)| v);
            match arg_view {
                Some(ExprView::Borrow { target, .. }) if self.agg_vars.contains_key(&target) => {
                    let (bslot, _) = self.agg_vars[&target];
                    bound_params.push(BoundParam::Agg(bslot, pty, true));
                    continue;
                }
                Some(ExprView::Var(sym)) if self.agg_vars.contains_key(&sym) => {
                    let (src_slot, src_ty) = self.agg_vars[&sym];
                    let is_ref = (i == 0 && func.receiver_struct.is_some())
                        || self.ref_agg_vars.contains(&sym);
                    if is_ref {
                        bound_params.push(BoundParam::Agg(src_slot, pty, true));
                    } else {
                        let slots = self.agg_type_slots(src_ty);
                        let copy_slot = self.alloc_agg(slots);
                        self.copy_agg_slots(src_slot, copy_slot, slots);
                        self.drop_tracker.move_out(sym);
                        bound_params.push(BoundParam::Agg(copy_slot, pty, false));
                    }
                    continue;
                }
                _ => {}
            }
            if let Some((_, slots)) = self.map_callee_agg_type(callee_table, pty) {
                let copy_slot = self.alloc_agg(slots);
                let _ = self.lower_agg_into_slots(arg_eid, copy_slot, pty);
                bound_params.push(BoundParam::Agg(copy_slot, pty, false));
                continue;
            }
            let ptr_orig = match arg_view {
                Some(ExprView::Borrow { target, .. }) => self
                    .ptr_origins
                    .get(&target)
                    .copied()
                    .or_else(|| self.var_regs.get(&target).copied().map(PtrOrigin::VReg)),
                Some(ExprView::BorrowField { base, field, .. }) => {
                    self.agg_vars.get(&base).map(|&(bslot, sty)| {
                        PtrOrigin::AggSlot(bslot + self.resolve_field_slot(sty, field))
                    })
                }
                _ => None,
            };
            let areg = self.lower_expr(arg_eid);
            bound_params.push(BoundParam::Scalar(areg, ptr_orig));
        }

        let ret_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: ret_reg,
            imm: 0,
        });
        let reg_watermark = self.next_reg;
        let agg_watermark = self.next_agg;
        let old_floor = std::mem::replace(&mut self.reg_floor, reg_watermark);

        let old_table = std::mem::replace(&mut self.table, callee_table);
        let old_prefix = std::mem::replace(&mut self.module_prefix, callee_prefix);
        let old_aliases = std::mem::replace(
            &mut self.import_aliases,
            build_import_aliases(callee_table),
        );
        let saved_vars = std::mem::take(&mut self.var_regs);
        let saved_aggs = std::mem::take(&mut self.agg_vars);
        let saved_ref_aggs = std::mem::take(&mut self.ref_agg_vars);
        let saved_ptrs = std::mem::take(&mut self.ptr_origins);
        let saved_loops = std::mem::take(&mut self.loop_stack);
        let saved_drops = std::mem::take(&mut self.drop_tracker);
        self.drop_tracker.push_frame();

        for (i, &(psym, _)) in func.params.iter().enumerate() {
            if let Some(bp) = bound_params.get(i) {
                match *bp {
                    BoundParam::Agg(bslot, bty, is_ref) => {
                        self.agg_vars.insert(psym, (bslot, bty));
                        if is_ref {
                            self.ref_agg_vars.insert(psym);
                        } else if let Some(res) = self.drop_resource_for_ty(bslot, bty) {
                            self.drop_tracker.register(psym, res);
                        }
                    }
                    BoundParam::Scalar(areg, orig) => {
                        let pr = self.alloc_reg();
                        self.insts.push(MirInst::MoveReg { dst: pr, src: areg });
                        self.var_regs.insert(psym, pr);
                        if let Some(po) = orig {
                            self.ptr_origins.insert(psym, po);
                        }
                    }
                }
            }
        }

        let exit_label = self.alloc_label();
        self.inline_ret_stack.push(InlineRetTarget {
            ret_reg,
            exit_label,
            dest_agg,
        });

        let tail_r = self.lower_stmts_inner(func.stmt_start as usize, func.stmt_len as usize, false);
        if dest_agg.is_none()
            && func.return_ty != TypeId::UNIT
            && !matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label)
        {
            self.insts.push(MirInst::MoveReg {
                dst: ret_reg,
                src: tail_r,
            });
        }
        self.inline_ret_stack.pop();
        self.insts.push(MirInst::Label(exit_label));
        self.pop_drops();

        self.peak_agg = self.peak_agg.max(self.next_agg as usize);
        self.next_agg = agg_watermark;
        self.next_reg = reg_watermark;
        self.reg_floor = old_floor;
        self.table = old_table;
        self.module_prefix = old_prefix;
        self.import_aliases = old_aliases;
        self.var_regs = saved_vars;
        self.agg_vars = saved_aggs;
        self.ref_agg_vars = saved_ref_aggs;
        self.ptr_origins = saved_ptrs;
        self.loop_stack = saved_loops;
        self.drop_tracker = saved_drops;

        ret_reg
    }

    fn lower_try_expr(&mut self, inner: ExprId) -> u16 {
        let slot = match self.table.pod.expr_node(inner).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) if self.agg_vars.contains_key(&sym) => self.agg_vars[&sym].0,
            _ => {
                let s = self.alloc_agg(2);
                let _ = self.lower_agg_into_slots(inner, s, TypeId::I32);
                s
            }
        };

        let tag_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: tag_r,
            base_slot: slot,
            index_reg: 0,
            has_index: false,
        });
        let err_lbl = self.alloc_label();
        let ok_lbl = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: tag_r,
            target_label: err_lbl,
        });

        let ok_r = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: ok_r,
            base_slot: slot + 1,
            index_reg: 0,
            has_index: false,
        });
        self.insts.push(MirInst::Jump(ok_lbl));

        self.insts.push(MirInst::Label(err_lbl));
        if let Some(&inline_target) = self.inline_ret_stack.last() {
            self.emit_drops_from(1);
            if let Some((dest_base, _)) = inline_target.dest_agg {
                self.copy_agg_slots(slot, dest_base, 2);
            } else {
                self.insts.push(MirInst::LoadImm {
                    dst: inline_target.ret_reg,
                    imm: 0,
                });
            }
            self.insts.push(MirInst::Jump(inline_target.exit_label));
        } else if self.is_main_fn {
            self.emit_drops_from(0);
            let err_v = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: err_v,
                base_slot: slot + 1,
                index_reg: 0,
                has_index: false,
            });
            let z = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
            let is_z = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: is_z,
                lhs: err_v,
                rhs: z,
            });
            let exit_r = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::BitOr,
                dst: exit_r,
                lhs: err_v,
                rhs: is_z,
            });
            self.insts.push(MirInst::Ret { src: exit_r });
        } else {
            self.emit_drops_from(0);
            self.insts.push(MirInst::Ret { src: tag_r });
        }

        self.insts.push(MirInst::Label(ok_lbl));
        ok_r
    }

    fn lower_subslice_expr(&mut self, base: ExprId, start: ExprId, end: ExprId) -> u16 {
        let br = self.lower_expr(base);
        let sr = self.lower_expr(start);
        let er = self.lower_expr(end);
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_subslice_pack(br, sr, er)
    }

    fn lower_stmts(&mut self, start: usize, len: usize) -> u16 {
        self.lower_stmts_inner(start, len, true)
    }

    fn lower_stmts_inner(&mut self, start: usize, len: usize, push_frame: bool) -> u16 {
        if push_frame {
            self.drop_tracker.push_frame();
        }
        let mut last = 0u16;
        for idx in start..(start + len) {
            let Some((stmt, _)) = self.table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let {
                    name, ty, init, ..
                } => {
                    let init_view = self
                        .table
                        .pod
                        .expr_node(init)
                        .map(|(v, _)| v)
                        .unwrap_or(ExprView::Tombstone);
                    match init_view {
                        ExprView::ArrayLit {
                            list_start,
                            list_len,
                        } => {
                            let declared_len = match ty.classify() {
                                TypeKind::ArrayI32(n) => n,
                                _ => list_len as usize,
                            };
                            let count = declared_len.max(list_len as usize);
                            let base = self.alloc_agg(count as u16);
                            self.agg_vars
                                .insert(name, (base, TypeId::array_i32(count as u32)));
                            let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                            for (i, eid) in items.into_iter().enumerate() {
                                let vr = self.lower_expr(eid);
                                self.insts.push(MirInst::StackStore {
                                    base_slot: base + i as u16,
                                    index_reg: 0,
                                    has_index: false,
                                    src: vr,
                                });
                            }
                        }
                        ExprView::Borrow { target, .. } => {
                            if let Some(&(bslot, bty)) = self.agg_vars.get(&target) {
                                self.agg_vars.insert(name, (bslot, bty));
                                self.ref_agg_vars.insert(name);
                            } else {
                                let tr = self.var_regs.get(&target).copied().unwrap_or(0);
                                self.ptr_origins.insert(name, PtrOrigin::VReg(tr));
                                self.var_regs.insert(name, tr);
                                last = tr;
                            }
                        }
                        ExprView::BorrowField { base, field, .. } => {
                            if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                                let fslot = self.resolve_field_slot(sty, field);
                                self.ptr_origins
                                    .insert(name, PtrOrigin::AggSlot(bslot + fslot));
                            }
                        }
                        _ => {
                            let explicit_agg = match ty.classify() {
                                TypeKind::Vec(_) | TypeKind::Map(_, _) | TypeKind::Struct(_) => {
                                    Some((ty, self.agg_type_slots(ty)))
                                }
                                TypeKind::Enum(eidx)
                                    if self
                                        .table
                                        .enums
                                        .get(eidx)
                                        .map(|e| e.max_payload_slots > 0)
                                        .unwrap_or(false) =>
                                {
                                    Some((ty, self.agg_type_slots(ty)))
                                }
                                TypeKind::Primitive(_) if ty == TypeId::STRING => Some((ty, 4u16)),
                                _ => None,
                            };
                            if let Some((agg_ty, slots)) =
                                explicit_agg.or_else(|| self.infer_expr_agg_info(init))
                            {
                                let base = self.alloc_agg(slots);
                                self.agg_vars.insert(name, (base, agg_ty));
                                self.ref_agg_vars.remove(&name);
                                self.var_regs.remove(&name);
                                last = self.lower_agg_into_slots(init, base, agg_ty);
                                if let ExprView::Var(src_sym) = init_view {
                                    self.drop_tracker.move_out(src_sym);
                                }
                                if let Some(res) = self.drop_resource_for_ty(base, agg_ty) {
                                    self.drop_tracker.register(name, res);
                                }
                            } else {
                                self.agg_vars.remove(&name);
                                let ir = self.lower_expr(init);
                                let vr = self.get_or_alloc_var(name);
                                if vr != ir {
                                    self.insts.push(MirInst::MoveReg { dst: vr, src: ir });
                                }
                                last = vr;
                            }
                        }
                    }
                }
                StmtView::Assign { target, value } => {
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&target) {
                        let is_owned = !self.ref_agg_vars.contains(&target)
                            && self.drop_resource_for_ty(bslot, sty).is_some();
                        if is_owned {
                            let val_view = self.table.pod.expr_node(value).map(|(v, _)| v);
                            if matches!(val_view, Some(ExprView::Var(vs)) if vs == target) {
                                continue;
                            }
                            let slots = self.agg_type_slots(sty);
                            let tmp = self.alloc_agg(slots);
                            last = self.lower_agg_into_slots(value, tmp, sty);
                            if let Some(ExprView::Var(src_sym)) = val_view {
                                self.drop_tracker.move_out(src_sym);
                            }
                            self.drop_sym_now(target);
                            let _ = self.copy_agg_slots(tmp, bslot, slots);
                            if let Some(res) = self.drop_resource_for_ty(bslot, sty) {
                                self.drop_tracker.register(target, res);
                            }
                        } else {
                            last = self.lower_agg_into_slots(value, bslot, sty);
                        }
                        continue;
                    }
                    let vr = self.lower_expr(value);
                    let dr = self.get_or_alloc_var(target);
                    if dr != vr {
                        self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                    }
                    last = dr;
                }
                StmtView::FieldAssign { base, field, value } => {
                    let vr = self.lower_expr(value);
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                        let fslot = self.resolve_field_slot(sty, field);
                        self.insts.push(MirInst::StackStore {
                            base_slot: bslot + fslot,
                            index_reg: 0,
                            has_index: false,
                            src: vr,
                        });
                    }
                    last = vr;
                }
                StmtView::IndexAssign { base, index, value } => {
                    let ir = self.lower_expr(index);
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                        if let TypeKind::Vec(elem_ty) = sty.classify() {
                            let stride = self.vec_elem_stride(elem_ty);
                            if stride > 1
                                || matches!(elem_ty.classify(), TypeKind::Struct(_) | TypeKind::Enum(_))
                            {
                                let tmp = self.alloc_agg(stride);
                                last = self.lower_agg_into_slots(value, tmp, elem_ty);
                                self.insts.push(MirInst::VecOp(MirVecOp::SetSlots {
                                    base_slot: bslot,
                                    index_reg: ir,
                                    src_slot: tmp,
                                    stride_slots: stride,
                                }));
                            } else {
                                let vr = self.lower_expr(value);
                                self.insts.push(MirInst::VecOp(MirVecOp::Set {
                                    base_slot: bslot,
                                    index_reg: ir,
                                    val_reg: vr,
                                }));
                                last = vr;
                            }
                        } else {
                            let vr = self.lower_expr(value);
                            self.insts.push(MirInst::StackStore {
                                base_slot: bslot,
                                index_reg: ir,
                                has_index: true,
                                src: vr,
                            });
                            last = vr;
                        }
                    }
                }
                StmtView::Move { source, dest } => {
                    if let Some(&(src_base, sty)) = self.agg_vars.get(&source) {
                        let slots = self.agg_type_slots(sty);
                        let dst_base = self.alloc_agg(slots);
                        last = self.copy_agg_slots(src_base, dst_base, slots);
                        self.drop_tracker.move_out(source);
                        self.agg_vars.insert(dest, (dst_base, sty));
                        if let Some(res) = self.drop_resource_for_ty(dst_base, sty) {
                            self.drop_tracker.register(dest, res);
                        }
                    } else {
                        let sr = self.var_regs.get(&source).copied().unwrap_or(0);
                        let dr = self.alloc_reg();
                        self.insts.push(MirInst::MoveReg { dst: dr, src: sr });
                        self.var_regs.insert(dest, dr);
                        last = dr;
                    }
                }
                StmtView::DerefAssign { target, value } => {
                    let vr = self.lower_expr(value);
                    match self.ptr_origins.get(&target).copied() {
                        Some(PtrOrigin::AggSlot(slot)) => {
                            self.insts.push(MirInst::StackStore {
                                base_slot: slot,
                                index_reg: 0,
                                has_index: false,
                                src: vr,
                            });
                        }
                        Some(PtrOrigin::VReg(dr)) => {
                            self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                        }
                        None => {
                            if let Some(&dr) = self.var_regs.get(&target) {
                                self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                            }
                        }
                    }
                }
                StmtView::Print { value, newline } => {
                    if let Some((ExprView::StrLit(sym), _)) = self.table.pod.expr_node(value) {
                        let sidx = self.intern_str(self.table.symbols.resolve(sym));
                        self.insts.push(MirInst::PrintStr {
                            str_idx: sidx,
                            newline,
                        });
                    } else if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(value) {
                        if let Some(&(bslot, ty)) = self.agg_vars.get(&sym) {
                            if ty == TypeId::STRING {
                                self.insts
                                    .push(MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: bslot }));
                                if newline {
                                    let nl_idx = self.intern_str("");
                                    self.insts.push(MirInst::PrintStr {
                                        str_idx: nl_idx,
                                        newline: true,
                                    });
                                }
                                continue;
                            }
                        }
                        let vr = self.lower_expr(value);
                        self.insts.push(MirInst::PrintInt { src: vr, newline });
                        last = vr;
                    } else {
                        let vr = self.lower_expr(value);
                        self.insts.push(MirInst::PrintInt { src: vr, newline });
                        last = vr;
                    }
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let lh = self.alloc_label();
                    let lx = self.alloc_label();
                    self.insts.push(MirInst::Label(lh));
                    let cr = self.lower_expr(cond);
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: lx,
                    });
                    let loop_drop_depth = self.drop_tracker.depth();
                    self.loop_stack.push((lh, lx, loop_drop_depth));
                    last = self.lower_stmts(body_start as usize, body_len as usize);
                    self.loop_stack.pop();
                    self.insts.push(MirInst::Jump(lh));
                    self.insts.push(MirInst::Label(lx));
                }
                StmtView::Break => {
                    if let Some(&(_, lx, ldepth)) = self.loop_stack.last() {
                        self.emit_drops_from(ldepth);
                        self.insts.push(MirInst::Jump(lx));
                    }
                }
                StmtView::Continue => {
                    if let Some(&(lh, _, ldepth)) = self.loop_stack.last() {
                        self.emit_drops_from(ldepth);
                        self.insts.push(MirInst::Jump(lh));
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    let le = self.alloc_label();
                    let ld = self.alloc_label();
                    let cr = self.lower_expr(cond);
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: if else_len > 0 { le } else { ld },
                    });
                    last = self.lower_stmts(then_start as usize, then_len as usize);
                    if else_len > 0 {
                        self.insts.push(MirInst::Jump(ld));
                        self.insts.push(MirInst::Label(le));
                        last = self.lower_stmts(
                            then_start as usize + then_len as usize,
                            else_len as usize,
                        );
                    }
                    self.insts.push(MirInst::Label(ld));
                }
                StmtView::Return(e) => {
                    let ret_var_sym = match self.table.pod.expr_node(e).map(|(v, _)| v) {
                        Some(ExprView::Var(s)) => Some(s),
                        _ => None,
                    };
                    if let Some(&inline_target) = self.inline_ret_stack.last() {
                        if let Some((dest_base, dest_ty)) = inline_target.dest_agg {
                            last = self.lower_agg_into_slots(e, dest_base, dest_ty);
                            if let Some(rsym) = ret_var_sym {
                                if let Some(&(rslot, rty)) = self.agg_vars.get(&rsym) {
                                    if self.drop_resource_for_ty(rslot, rty).is_some() {
                                        self.insts.push(MirInst::VecOp(MirVecOp::Init {
                                            base_slot: rslot,
                                        }));
                                    }
                                }
                            }
                        } else {
                            let r = self.lower_expr(e);
                            self.insts.push(MirInst::MoveReg {
                                dst: inline_target.ret_reg,
                                src: r,
                            });
                            last = inline_target.ret_reg;
                        }
                        self.emit_drops_from(1);
                        self.insts.push(MirInst::Jump(inline_target.exit_label));
                    } else if self.is_main_fn && self.infer_expr_agg_info(e).is_some() {
                        let tmp = self.alloc_agg(2);
                        let _ = self.lower_agg_into_slots(e, tmp, TypeId::I32);
                        let tag_r = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: tag_r,
                            base_slot: tmp,
                            index_reg: 0,
                            has_index: false,
                        });
                        let err_v = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: err_v,
                            base_slot: tmp + 1,
                            index_reg: 0,
                            has_index: false,
                        });
                        self.emit_drops_from(0);
                        last = MirEmitView {
                            insts: &mut self.insts,
                            next_reg: &mut self.next_reg,
                            next_lbl: &mut self.next_lbl,
                        }
                        .emit_main_result_branch(tag_r, err_v);
                    } else {
                        let r = self.lower_expr(e);
                        self.emit_drops_from(0);
                        self.insts.push(MirInst::Ret { src: r });
                        last = r;
                    }
                }
                StmtView::Expr(e) => {
                    last = self.lower_expr(e);
                }
            }
            self.recycle_dead_temp_regs(last);
        }
        if push_frame {
            self.pop_drops();
        }
        last
    }

    fn lower_expr(&mut self, expr_id: ExprId) -> u16 {
        let Some((expr, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        match expr {
            ExprView::IntLit(v) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: v });
                d
            }
            ExprView::BoolLit(b) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: i32::from(b),
                });
                d
            }
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadByteSlice {
                    dst: d,
                    str_idx: sidx,
                });
                d
            }
            ExprView::SliceLen(inner) => {
                let s = self.lower_expr(inner);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLen { dst: d, src: s });
                d
            }
            ExprView::SliceIndex { base, index } => {
                let sr = self.lower_expr(base);
                let ir = self.lower_expr(index);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLoadByte {
                    dst: d,
                    slice: sr,
                    index: ir,
                });
                d
            }
            ExprView::SubSlice { base, start, end } => self.lower_subslice_expr(base, start, end),
            ExprView::Try(inner) => self.lower_try_expr(inner),
            ExprView::EnumInit {
                enum_name, variant, ..
            } => {
                let discr = self.resolve_enum_discriminant(enum_name, variant);
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: discr,
                });
                d
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match(scrutinee, arm_start, arm_count),
            ExprView::Var(s) | ExprView::Borrow { target: s, .. } => {
                self.var_regs.get(&s).copied().unwrap_or(0)
            }
            ExprView::BorrowField { base, field, .. } => {
                if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                    let fslot = self.resolve_field_slot(sty, field);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + fslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    d
                } else {
                    0
                }
            }
            ExprView::Deref(t) => {
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(t) {
                    match self.ptr_origins.get(&sym).copied() {
                        Some(PtrOrigin::AggSlot(slot)) => {
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: d,
                                base_slot: slot,
                                index_reg: 0,
                                has_index: false,
                            });
                            return d;
                        }
                        Some(PtrOrigin::VReg(r)) => return r,
                        None => {}
                    }
                }
                self.lower_expr(t)
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((bslot, sty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
                {
                    let fslot = self.resolve_field_slot(sty, field);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + fslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    return d;
                }
                if let Some(ExprView::ArrayIndex { base: vsym, index }) =
                    self.table.pod.expr_node(base).map(|(v, _)| v)
                {
                    if let Some(&(vslot, vty)) = self.agg_vars.get(&vsym) {
                        if let TypeKind::Vec(elem_ty) = vty.classify() {
                            let stride = self.vec_elem_stride(elem_ty);
                            let ir = self.lower_expr(index);
                            let tmp = self.alloc_agg(stride);
                            self.insts.push(MirInst::VecOp(MirVecOp::GetSlots {
                                dst_slot: tmp,
                                base_slot: vslot,
                                index_reg: ir,
                                stride_slots: stride,
                            }));
                            let fslot = self.resolve_field_slot(elem_ty, field);
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: d,
                                base_slot: tmp + fslot,
                                index_reg: 0,
                                has_index: false,
                            });
                            return d;
                        }
                    }
                }
                if let Some(ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                }) = self.table.pod.expr_node(base).map(|(v, _)| v)
                {
                    if self.table.symbols.resolve(callee) == "HashMap::index" && arg_count >= 2 {
                        let cargs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                        if let Some(layout) = self.resolve_map_layout(cargs[0]) {
                            let key = self.prepare_map_key(layout, cargs[1], false);
                            let tmp = self.alloc_agg(layout.val_stride);
                            let _ = HashMapBuilder {
                                insts: &mut self.insts,
                                next_reg: &mut self.next_reg,
                                next_lbl: &mut self.next_lbl,
                                next_agg: &mut self.next_agg,
                                peak_agg: &mut self.peak_agg,
                            }
                            .emit_index_val(layout, key, Some(tmp));
                            let fslot = self.resolve_field_slot(layout.val_ty, field);
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: d,
                                base_slot: tmp + fslot,
                                index_reg: 0,
                                has_index: false,
                            });
                            return d;
                        }
                    }
                }
                self.lower_expr(base)
            }
            ExprView::ArrayIndex { base, index } => {
                let ir = self.lower_expr(index);
                let (bslot, is_vec) = self
                    .agg_vars
                    .get(&base)
                    .map(|&(s, ty)| (s, matches!(ty.classify(), TypeKind::Vec(_))))
                    .unwrap_or((0, false));
                let d = self.alloc_reg();
                if is_vec {
                    self.insts.push(MirInst::VecOp(MirVecOp::Get {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                    }));
                } else {
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                        has_index: true,
                    });
                }
                d
            }
            ExprView::Binary { op, lhs, rhs } => {
                let lr = self.lower_expr(lhs);
                let rr = self.lower_expr(rhs);
                let d = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op,
                    dst: d,
                    lhs: lr,
                    rhs: rr,
                });
                d
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let callee_name = self.table.symbols.resolve(callee);
                if callee_name == "__elem_borrow" && exprs.len() >= 2 {
                    return self.lower_expr(exprs[1]);
                }
                if callee_name == "Vec::push" && exprs.len() >= 2 {
                    let (bslot, elem_ty) = self.resolve_vec_slot_and_elem(exprs[0]);
                    let inferred = self.infer_expr_agg_info(exprs[1]);
                    let eff_ty = if matches!(elem_ty.classify(), TypeKind::Struct(_) | TypeKind::Enum(_)) {
                        elem_ty
                    } else if let Some((inf_ty, _)) = inferred {
                        inf_ty
                    } else {
                        elem_ty
                    };
                    let stride = self.vec_elem_stride(eff_ty);
                    if stride > 1
                        || matches!(eff_ty.classify(), TypeKind::Struct(_) | TypeKind::Enum(_))
                    {
                        let tmp = self.alloc_agg(stride);
                        let _ = self.lower_agg_into_slots(exprs[1], tmp, eff_ty);
                        self.insts.push(MirInst::VecOp(MirVecOp::PushSlots {
                            base_slot: bslot,
                            src_slot: tmp,
                            stride_slots: stride,
                        }));
                    } else {
                        let vr = self.lower_expr(exprs[1]);
                        self.insts.push(MirInst::VecOp(MirVecOp::Push {
                            base_slot: bslot,
                            val_reg: vr,
                        }));
                    }
                    return 0;
                }
                if callee_name == "String::push_str" && exprs.len() >= 2 {
                    let bslot = self.resolve_vec_slot(exprs[0]);
                    self.lower_string_push_str(bslot, exprs[1]);
                    return 0;
                }
                if callee_name == "String::push_byte" && exprs.len() >= 2 {
                    let bslot = self.resolve_vec_slot(exprs[0]);
                    let br = self.lower_expr(exprs[1]);
                    self.insts.push(MirInst::VecOp(MirVecOp::PushByte {
                        base_slot: bslot,
                        byte_reg: br,
                    }));
                    return 0;
                }
                if callee_name == "String::as_bytes" {
                    return 0;
                }
                if callee_name == "String::byte_at" && exprs.len() >= 2 {
                    let bslot = self.resolve_vec_slot(exprs[0]);
                    let ir = self.lower_expr(exprs[1]);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::VecOp(MirVecOp::GetByte {
                        dst: d,
                        base_slot: bslot,
                        index_reg: ir,
                    }));
                    return d;
                }
                if matches!(callee_name, "Vec::len" | "String::len") && !exprs.is_empty() {
                    let bslot = self.resolve_vec_slot(exprs[0]);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + 2,
                        index_reg: 0,
                        has_index: false,
                    });
                    return d;
                }
                if matches!(callee_name, "Vec::clear" | "String::clear") && !exprs.is_empty() {
                    let bslot = self.resolve_vec_slot(exprs[0]);
                    let z = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                    self.insts.push(MirInst::StackStore {
                        base_slot: bslot + 2,
                        index_reg: 0,
                        has_index: false,
                        src: z,
                    });
                    return z;
                }
                if callee_name == "Vec::pop" && !exprs.is_empty() {
                    let (bslot, elem_ty) = self.resolve_vec_slot_and_elem(exprs[0]);
                    let stride = self.vec_elem_stride(elem_ty);
                    let tmp = self.alloc_agg(1 + stride);
                    self.lower_dyn_pop(bslot, tmp, stride);
                    return 0;
                }
                if callee_name.starts_with("HashMap::") {
                    if let Some(r) = self.lower_hashmap_call(callee_name, &exprs, None) {
                        return r;
                    }
                }
                if let Some(sys_dst) = self.try_lower_sys_intrinsic(callee_name, &exprs) {
                    return sys_dst;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(callee) {
                        let needs_agg_inline = f.receiver_struct.is_some()
                            || f.params.iter().any(|&(_, pty)| {
                                matches!(
                                    pty.classify(),
                                    TypeKind::Vec(_)
                                        | TypeKind::Map(_, _)
                                        | TypeKind::Struct(_)
                                        | TypeKind::Enum(_)
                                ) || pty == TypeId::STRING
                                    || pty == TypeId::MUT_REF_I32
                            })
                            || call_exprs_pass_agg(self.table, &self.agg_vars, &exprs);
                        if needs_agg_inline {
                            return self.lower_inline_fn_call(ctable, cprefix, f, &exprs, None);
                        }
                    }
                }
                let cnt = exprs.len().min(8);
                let mut args = [0u16; 8];
                for i in 0..cnt {
                    args[i] = self.lower_expr(exprs[i]);
                }
                let callee_idx = self.intern_callee(callee_name);
                let d = self.alloc_reg();
                self.insts.push(MirInst::Call {
                    dst: d,
                    callee_idx,
                    args,
                    arg_count: cnt as u8,
                });
                d
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let d = self.alloc_reg();
                let le = self.alloc_label();
                let ld = self.alloc_label();
                let cr = self.lower_expr(cond);
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let tr = self.lower_expr(then_expr);
                self.insts.push(MirInst::MoveReg { dst: d, src: tr });
                if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    let er = self.lower_expr(else_expr);
                    self.insts.push(MirInst::MoveReg { dst: d, src: er });
                }
                self.insts.push(MirInst::Label(ld));
                d
            }
            _ => 0,
        }
    }
}
