//! Per-function AST-to-MIR lowering pass (`FnLowerer` and `MirLowerer`).

use crate::core::pod_ast::{AstTable, EnumDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef};
use crate::core::{BinaryOp, ExprId, OptLevel, StmtId, SymbolId, TypeId, TypeKind};
use super::agg_help::{
    build_import_aliases, call_exprs_pass_agg, map_callee_agg_type, resolve_ast_callee,
    resolve_nested_agg_slot, resolve_struct_field_slot,
};
use super::ctfe_inline;
use super::ir::{MirFunction, MirInst, MirModule, MirVecOp, SysIntrinsic};
use super::opt::{MirOptStats, MirOptimizer};
use super::vec_str::MirEmitView;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
enum PtrOrigin {
    VReg(u16),
    AggSlot(u16),
}

#[derive(Debug, Clone, Copy)]
struct InlineRetTarget {
    ret_reg: u16,
    exit_label: u16,
    dest_agg: Option<(u16, TypeId)>,
}

/// Cohesive per-function MIR builder (eliminating split procedural lowering state).
struct FnLowerer<'a> {
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
    module_prefix: Option<&'a str>,
    is_main_fn: bool,
    import_aliases: HashMap<String, String>,
    var_regs: HashMap<SymbolId, u16>,
    agg_vars: HashMap<SymbolId, (u16, TypeId)>,
    ref_agg_vars: HashSet<SymbolId>,
    ptr_origins: HashMap<SymbolId, PtrOrigin>,
    strings: Vec<String>,
    callees: Vec<String>,
    loop_stack: Vec<(u16, u16)>,
    inline_ret_stack: Vec<InlineRetTarget>,
    next_reg: u16,
    reg_floor: u16,
    next_agg: u16,
    peak_agg: usize,
    next_lbl: u16,
    insts: Vec<MirInst>,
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
            inline_ret_stack: Vec::new(),
            next_reg: 0,
            reg_floor: 0,
            next_agg: 0,
            peak_agg: 0,
            next_lbl: 0,
            insts: Vec::with_capacity(func.stmt_len as usize * 4 + 8),
        };

        for (i, &(psym, pty)) in func.params.iter().enumerate() {
            if i == 0 {
                if let Some(sidx) = func.receiver_struct {
                    let slots = table
                        .structs
                        .get(sidx)
                        .map(|s| s.total_slots as u16)
                        .unwrap_or(1);
                    let base = low.alloc_agg(slots);
                    low.agg_vars
                        .insert(psym, (base, TypeId::struct_type(sidx as u32)));
                    continue;
                }
            }
            if matches!(pty.classify(), TypeKind::Vec(_)) || pty == TypeId::STRING {
                let base = low.alloc_agg(4);
                low.agg_vars.insert(psym, (base, pty));
                continue;
            }
            match pty.classify() {
                TypeKind::Struct(sidx) => {
                    let slots = table
                        .structs
                        .get(sidx)
                        .map(|s| s.total_slots as u16)
                        .unwrap_or(1);
                    let base = low.alloc_agg(slots);
                    low.agg_vars.insert(psym, (base, pty));
                    continue;
                }
                TypeKind::Enum(eidx)
                    if table
                        .enums
                        .get(eidx)
                        .map(|e| e.max_payload_slots > 0)
                        .unwrap_or(false) =>
                {
                    let slots = table.enums[eidx].total_slots as u16;
                    let base = low.alloc_agg(slots);
                    low.agg_vars.insert(psym, (base, pty));
                    continue;
                }
                _ => {}
            }
            let r = low.alloc_reg();
            low.var_regs.insert(psym, r);
            low.insts.push(MirInst::LoadParam {
                dst: r,
                param_idx: i as u8,
            });
        }

        let ret_reg = low.lower_stmts(func.stmt_start as usize, func.stmt_len as usize);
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

    #[inline(always)]
    fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    #[inline(always)]
    fn alloc_agg(&mut self, slots: u16) -> u16 {
        let b = self.next_agg;
        self.next_agg = self.next_agg.saturating_add(slots.max(1));
        self.peak_agg = self.peak_agg.max(self.next_agg as usize);
        b
    }

    fn recycle_dead_temp_regs(&mut self, keep_last: u16) {
        if self.next_reg < 140 {
            return;
        }
        let mut floor = self.reg_floor.max(keep_last.saturating_add(1));
        for &r in self.var_regs.values() {
            floor = floor.max(r.saturating_add(1));
        }
        for po in self.ptr_origins.values() {
            if let PtrOrigin::VReg(r) = *po {
                floor = floor.max(r.saturating_add(1));
            }
        }
        for it in &self.inline_ret_stack {
            floor = floor.max(it.ret_reg.saturating_add(1));
        }
        if floor < self.next_reg {
            self.next_reg = floor;
        }
    }

    #[inline(always)]
    fn get_or_alloc_var(&mut self, sym: SymbolId) -> u16 {
        if let Some(&r) = self.var_regs.get(&sym) {
            r
        } else {
            let r = self.alloc_reg();
            self.var_regs.insert(sym, r);
            r
        }
    }

    #[inline(always)]
    fn alloc_label(&mut self) -> u16 {
        let l = self.next_lbl;
        self.next_lbl += 1;
        l
    }

    fn intern_str(&mut self, s: &str) -> u16 {
        if let Some(i) = self.strings.iter().position(|x| x == s) {
            return i as u16;
        }
        let id = self.strings.len() as u16;
        self.strings.push(s.to_string());
        id
    }

    fn intern_callee(&mut self, raw_callee: &str) -> u16 {
        let resolved = if raw_callee.contains("::") {
            raw_callee.to_string()
        } else if let Some(aliased) = self.import_aliases.get(raw_callee) {
            aliased.clone()
        } else if let Some(pfx) = self.module_prefix {
            if !pfx.is_empty()
                && self
                    .table
                    .functions
                    .iter()
                    .any(|f| self.table.symbols.resolve(f.name) == raw_callee)
            {
                format!("{}::{}", pfx, raw_callee)
            } else {
                raw_callee.to_string()
            }
        } else {
            raw_callee.to_string()
        };

        if let Some(i) = self.callees.iter().position(|x| x == &resolved) {
            return i as u16;
        }
        let id = self.callees.len() as u16;
        self.callees.push(resolved);
        id
    }

    fn find_struct_by_name(&self, name: SymbolId) -> Option<(usize, &'a StructDef)> {
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    fn find_enum_by_name(&self, name: SymbolId) -> Option<(usize, &'a EnumDef)> {
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    fn resolve_field_slot(&self, sty: TypeId, field: SymbolId) -> u16 {
        resolve_struct_field_slot(self.table, self.all_modules, sty, field)
    }

    fn resolve_ast_callee(
        &self,
        callee_sym: SymbolId,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        resolve_ast_callee(
            self.table,
            self.module_prefix,
            self.all_modules,
            &self.import_aliases,
            callee_sym,
        )
    }

    fn map_callee_agg_type(&self, ctable: &AstTable, cty: TypeId) -> Option<(TypeId, u16)> {
        map_callee_agg_type(self.table, ctable, cty)
    }

    fn infer_expr_agg_info(&self, expr_id: ExprId) -> Option<(TypeId, u16)> {
        let (view, _) = self.table.pod.expr_node(expr_id)?;
        match view {
            ExprView::Var(sym) => {
                let &(_, ty) = self.agg_vars.get(&sym)?;
                Some((ty, self.agg_type_slots(ty)))
            }
            ExprView::StructInit { struct_name, .. } => {
                let (sidx, sdef) = self.find_struct_by_name(struct_name)?;
                Some((TypeId::struct_type(sidx as u32), sdef.total_slots as u16))
            }
            ExprView::EnumInit { enum_name, .. } => {
                if let Some((eidx, edef)) = self.find_enum_by_name(enum_name) {
                    if edef.max_payload_slots == 0 {
                        return None;
                    }
                    return Some((TypeId::enum_type(eidx as u32), edef.total_slots as u16));
                }
                let ename = self.table.symbols.resolve(enum_name);
                if matches!(ename, "Option" | "Result") {
                    return Some((TypeId::enum_type(0), 2));
                }
                None
            }
            ExprView::ArrayIndex { base, .. } => {
                let &(_, ty) = self.agg_vars.get(&base)?;
                let TypeKind::Vec(elem) = ty.classify() else {
                    return None;
                };
                if matches!(elem.classify(), TypeKind::Struct(_) | TypeKind::Enum(_)) {
                    Some((elem, self.agg_type_slots(elem)))
                } else {
                    None
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if matches!(cname, "Vec::new" | "Vec::with_capacity") {
                    return Some((TypeId::VEC_I32, 4));
                }
                if matches!(cname, "String::new" | "String::from" | "to_string") {
                    return Some((TypeId::STRING, 4));
                }
                if cname == "Vec::pop" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    let stride = exprs
                        .first()
                        .map(|&e| self.vec_elem_stride_for_expr(e))
                        .unwrap_or(1);
                    let eidx = self
                        .table
                        .enums
                        .iter()
                        .position(|e| self.table.symbols.resolve(e.name) == "Option")
                        .unwrap_or(0);
                    return Some((TypeId::enum_type(eidx as u32), 1 + stride));
                }
                let (ctable, _, func) = self.resolve_ast_callee(callee)?;
                self.map_callee_agg_type(ctable, func.return_ty)
            }
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => self.infer_expr_agg_info(then_expr).or_else(|| {
                if has_else && else_expr != ExprId::NONE {
                    self.infer_expr_agg_info(else_expr)
                } else {
                    None
                }
            }),
            _ => None,
        }
    }

    fn resolve_vec_slot_and_elem(&self, expr_id: ExprId) -> (u16, TypeId) {
        match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => self
                .agg_vars
                .get(&sym)
                .map(|&(s, ty)| match ty.classify() {
                    TypeKind::Vec(elem) => (s, elem),
                    _ => (s, TypeId::I32),
                })
                .unwrap_or((0, TypeId::I32)),
            Some(ExprView::Deref(inner)) => self.resolve_vec_slot_and_elem(inner),
            _ => (0, TypeId::I32),
        }
    }

    fn vec_elem_stride(&self, elem_ty: TypeId) -> u16 {
        match elem_ty.classify() {
            TypeKind::Struct(_) | TypeKind::Enum(_) => self.agg_type_slots(elem_ty),
            TypeKind::ArrayI32(n) => (n as u16).max(1),
            TypeKind::Vec(_) => 4,
            TypeKind::Primitive(_) if elem_ty == TypeId::STRING => 4,
            TypeKind::Primitive(_) => 1,
        }
    }

    fn vec_elem_stride_for_expr(&self, expr_id: ExprId) -> u16 {
        let (_, elem_ty) = self.resolve_vec_slot_and_elem(expr_id);
        self.vec_elem_stride(elem_ty)
    }

    fn lower_string_push_str(&mut self, dest_slot: u16, arg_expr: ExprId) {
        let view = self.table.pod.expr_node(arg_expr).map(|(v, _)| v);
        let src_info = match view {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let sreg = self.alloc_reg();
                self.insts.push(MirInst::LoadByteSlice {
                    dst: sreg,
                    str_idx: sidx,
                });
                let lreg = self.alloc_reg();
                self.insts
                    .push(MirInst::SliceLen { dst: lreg, src: sreg });
                Some((true, sreg, lreg))
            }
            Some(ExprView::Var(sym) | ExprView::Borrow { target: sym, .. }) => {
                if let Some((src_slot, ty)) = self.agg_vars.get(&sym).copied() {
                    if ty == TypeId::STRING {
                        let lreg = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: lreg,
                            base_slot: src_slot + 2,
                            index_reg: 0,
                            has_index: false,
                        });
                        Some((false, src_slot, lreg))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((is_lit, src_id, len_reg)) = src_info {
            MirEmitView {
                insts: &mut self.insts,
                next_reg: &mut self.next_reg,
                next_lbl: &mut self.next_lbl,
            }
            .emit_string_append(dest_slot, is_lit, src_id, len_reg);
        }
    }

    fn lower_dyn_pop(&mut self, vslot: u16, dst_opt_slot: u16, stride: u16) {
        MirEmitView {
            insts: &mut self.insts,
            next_reg: &mut self.next_reg,
            next_lbl: &mut self.next_lbl,
        }
        .emit_dyn_pop(vslot, dst_opt_slot, stride);
    }

    fn resolve_vec_slot(&self, expr_id: ExprId) -> u16 {
        self.resolve_vec_slot_and_elem(expr_id).0
    }

    fn extract_str_arg(&mut self, expr_id: ExprId) -> Option<u16> {
        match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                Some(self.intern_str(self.table.symbols.resolve(sym)))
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

    fn resolve_enum_discriminant(&self, enum_name: SymbolId, variant: SymbolId) -> i32 {
        if let Some((_, edef)) = self.find_enum_by_name(enum_name) {
            if let Some(v) = edef.variants.iter().find(|v| v.name == variant) {
                return v.discriminant;
            }
        }
        match self.table.symbols.resolve(variant) {
            "None" | "Err" => 0,
            "Some" | "Ok" => 1,
            _ => 0,
        }
    }

    fn resolve_arm_discriminant(&self, enum_idx: Option<usize>, arm: &MatchArm) -> i32 {
        if arm.enum_name != SymbolId::NONE {
            if let Some((_, edef)) = self.find_enum_by_name(arm.enum_name) {
                if let Some(v) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                    return v.discriminant;
                }
            }
            match self.table.symbols.resolve(arm.variant_name) {
                "None" | "Err" => return 0,
                "Some" | "Ok" => return 1,
                _ => {}
            }
        }
        if let Some(eidx) = enum_idx {
            if let Some(edef) = self.table.enums.get(eidx) {
                if let Some(v) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                    return v.discriminant;
                }
            }
        }
        self.table
            .symbols
            .resolve(arm.variant_name)
            .parse::<i32>()
            .unwrap_or(0)
    }

    fn lower_match(&mut self, scrutinee: ExprId, arm_start: u32, arm_count: u16) -> u16 {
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
                let body_r = self.lower_expr(arm.body);
                self.insts.push(MirInst::MoveReg {
                    dst: result_reg,
                    src: body_r,
                });
                self.insts.push(MirInst::Jump(done_lbl));
                break;
            }

            let next_arm_lbl = self.alloc_label();
            let expected = self.resolve_arm_discriminant(enum_idx, arm);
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

            // Bind variant payload variables inside the arm scope (restoring shadowed locals afterward).
            let mut shadowed: Vec<(SymbolId, Option<u16>)> = Vec::new();
            if let Some(bslot) = payload_base {
                for bi in 0..(arm.binding_count as usize).min(2) {
                    let bsym = arm.bindings[bi];
                    if bsym != SymbolId::NONE {
                        let prev = self.var_regs.get(&bsym).copied();
                        let pr = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: pr,
                            base_slot: bslot + 1 + (bi as u16),
                            index_reg: 0,
                            has_index: false,
                        });
                        self.var_regs.insert(bsym, pr);
                        shadowed.push((bsym, prev));
                    }
                }
            }

            let body_r = self.lower_expr(arm.body);
            self.insts.push(MirInst::MoveReg {
                dst: result_reg,
                src: body_r,
            });

            for (bsym, prev) in shadowed {
                if let Some(old_r) = prev {
                    self.var_regs.insert(bsym, old_r);
                } else {
                    self.var_regs.remove(&bsym);
                }
            }

            self.insts.push(MirInst::Jump(done_lbl));
            self.insts.push(MirInst::Label(next_arm_lbl));
        }

        self.insts.push(MirInst::Label(done_lbl));
        result_reg
    }

    fn agg_type_slots(&self, ty: TypeId) -> u16 {
        if matches!(ty.classify(), TypeKind::Vec(_)) || ty == TypeId::STRING {
            return 4;
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| s.total_slots as u16)
                .unwrap_or(2),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| e.total_slots as u16)
                .unwrap_or(2),
            TypeKind::ArrayI32(n) => n.max(1) as u16,
            TypeKind::Vec(_) => 4,
            _ => 2,
        }
    }

    fn copy_agg_slots(&mut self, src_base: u16, dst_base: u16, count: u16) -> u16 {
        if src_base == dst_base {
            return 0;
        }
        let mut tmp = 0u16;
        for off in 0..count {
            let r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: r,
                base_slot: src_base + off,
                index_reg: 0,
                has_index: false,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: dst_base + off,
                index_reg: 0,
                has_index: false,
                src: r,
            });
            tmp = r;
        }
        tmp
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
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
                let scrut_base = match self.table.pod.expr_node(scrutinee).map(|(v, _)| v) {
                    Some(ExprView::Var(sym)) => self.agg_vars.get(&sym).map(|&(s, _)| s),
                    _ => None,
                };
                if let Some(sbase) = scrut_base {
                    let slots = self.agg_type_slots(dest_ty);
                    let tag_r = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: tag_r,
                        base_slot: sbase,
                        index_reg: 0,
                        has_index: false,
                    });
                    for arm in &arms {
                        if !arm.is_wildcard && arm.bindings[0] != SymbolId::NONE {
                            if let Some((ExprView::Var(bsym), _)) =
                                self.table.pod.expr_node(arm.body)
                            {
                                if bsym == arm.bindings[0] {
                                    let done_lbl = self.alloc_label();
                                    let exp = self.resolve_arm_discriminant(None, arm);
                                    let exp_r = self.alloc_reg();
                                    let cmp_r = self.alloc_reg();
                                    self.insts
                                        .push(MirInst::LoadImm { dst: exp_r, imm: exp });
                                    self.insts.push(MirInst::BinOp {
                                        op: BinaryOp::Eq,
                                        dst: cmp_r,
                                        lhs: tag_r,
                                        rhs: exp_r,
                                    });
                                    self.insts.push(MirInst::JumpIfZero {
                                        cond_reg: cmp_r,
                                        target_label: done_lbl,
                                    });
                                    self.copy_agg_slots(sbase + 1, dest_base, slots);
                                    self.insts.push(MirInst::Label(done_lbl));
                                    return 0;
                                }
                            }
                        }
                    }
                }
                0
            }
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

        for (i, &(psym, _)) in func.params.iter().enumerate() {
            if let Some(bp) = bound_params.get(i) {
                match *bp {
                    BoundParam::Agg(bslot, bty, is_ref) => {
                        self.agg_vars.insert(psym, (bslot, bty));
                        if is_ref {
                            self.ref_agg_vars.insert(psym);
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

        let tail_r = self.lower_stmts(func.stmt_start as usize, func.stmt_len as usize);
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
                                TypeKind::Vec(_) | TypeKind::Struct(_) => {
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
                                self.var_regs.remove(&name);
                                last = self.lower_agg_into_slots(init, base, agg_ty);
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
                        last = self.lower_agg_into_slots(value, bslot, sty);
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
                        self.agg_vars.insert(dest, (dst_base, sty));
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
                    self.loop_stack.push((lh, lx));
                    last = self.lower_stmts(body_start as usize, body_len as usize);
                    self.loop_stack.pop();
                    self.insts.push(MirInst::Jump(lh));
                    self.insts.push(MirInst::Label(lx));
                }
                StmtView::Break => {
                    if let Some(&(_, lx)) = self.loop_stack.last() {
                        self.insts.push(MirInst::Jump(lx));
                    }
                }
                StmtView::Continue => {
                    if let Some(&(lh, _)) = self.loop_stack.last() {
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
                    if let Some(&inline_target) = self.inline_ret_stack.last() {
                        if let Some((dest_base, dest_ty)) = inline_target.dest_agg {
                            last = self.lower_agg_into_slots(e, dest_base, dest_ty);
                        } else {
                            let r = self.lower_expr(e);
                            self.insts.push(MirInst::MoveReg {
                                dst: inline_target.ret_reg,
                                src: r,
                            });
                            last = inline_target.ret_reg;
                        }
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
                        let err_l = self.alloc_label();
                        self.insts.push(MirInst::JumpIfZero {
                            cond_reg: tag_r,
                            target_label: err_l,
                        });
                        let z = self.alloc_reg();
                        self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                        self.insts.push(MirInst::Ret { src: z });
                        self.insts.push(MirInst::Label(err_l));
                        let err_v = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: err_v,
                            base_slot: tmp + 1,
                            index_reg: 0,
                            has_index: false,
                        });
                        let z2 = self.alloc_reg();
                        self.insts.push(MirInst::LoadImm { dst: z2, imm: 0 });
                        let is_z = self.alloc_reg();
                        self.insts.push(MirInst::BinOp {
                            op: BinaryOp::Eq,
                            dst: is_z,
                            lhs: err_v,
                            rhs: z2,
                        });
                        let exit_r = self.alloc_reg();
                        self.insts.push(MirInst::BinOp {
                            op: BinaryOp::BitOr,
                            dst: exit_r,
                            lhs: err_v,
                            rhs: is_z,
                        });
                        self.insts.push(MirInst::Ret { src: exit_r });
                        last = exit_r;
                    } else {
                        let r = self.lower_expr(e);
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
                if let Some(sys_dst) = self.try_lower_sys_intrinsic(callee_name, &exprs) {
                    return sys_dst;
                }
                if self.inline_ret_stack.len() < 8 {
                    if let Some((ctable, cprefix, f)) = self.resolve_ast_callee(callee) {
                        let needs_agg_inline = f.receiver_struct.is_some()
                            || f.params.iter().any(|&(_, pty)| {
                                matches!(
                                    pty.classify(),
                                    TypeKind::Vec(_) | TypeKind::Struct(_) | TypeKind::Enum(_)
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

pub struct MirLowerer;

impl MirLowerer {
    /// Lowers a single `AstTable` module at the requested `OptLevel`.
    pub fn lower_module(table: &AstTable, opt: OptLevel) -> MirModule {
        Self::lower_module_with_prefix(table, None, opt)
    }

    /// Lowers a module with an optional namespace prefix (used for separate per-module compilation in DAG builds).
    pub fn lower_module_with_prefix(
        table: &AstTable,
        module_prefix: Option<&str>,
        opt: OptLevel,
    ) -> MirModule {
        let mut functions = Vec::with_capacity(table.functions.len());
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (idx, func) in table.functions.iter().enumerate() {
            let raw_name = table.symbols.resolve(func.name);
            if raw_name == "main" {
                entry_index = idx;
            }
            let mf = FnLowerer::compile(table, &[], module_prefix, func, TypeId::I32, opt);
            sym_to_fn.insert(func.name, idx);
            name_to_fn.insert(mf.symbol_name.clone(), idx);
            functions.push(mf);
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
        };
        if opt == OptLevel::O2 {
            ctfe_inline::optimize_mir_module(&mut module);
        }
        module
    }

    /// Lowers a multi-module DAG program into a unified `MirModule`.
    pub fn lower_program(
        entry_module: &str,
        modules: &[(String, AstTable)],
        opt: OptLevel,
    ) -> MirModule {
        let mut functions = Vec::new();
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (mod_name, table) in modules {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry {
                None
            } else {
                Some(mod_name.as_str())
            };
            for func in &table.functions {
                let raw_name = table.symbols.resolve(func.name);
                let idx = functions.len();
                if is_entry && raw_name == "main" {
                    entry_index = idx;
                }
                let mf = FnLowerer::compile(table, modules, prefix, func, TypeId::I32, opt);
                if is_entry {
                    sym_to_fn.insert(func.name, idx);
                }
                name_to_fn.insert(mf.symbol_name.clone(), idx);
                functions.push(mf);
            }
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
        };
        if opt == OptLevel::O2 {
            ctfe_inline::optimize_mir_module(&mut module);
        }
        module
    }

    pub fn lower_function(
        table: &AstTable,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
    ) -> MirFunction {
        FnLowerer::compile(table, &[], None, func, concrete_ty, opt)
    }
}
