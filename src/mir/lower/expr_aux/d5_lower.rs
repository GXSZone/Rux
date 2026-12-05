//! Wave D5 MIR lowering helpers:
//! - Numeric tuple-struct field fallback (`.0` -> `_0`)
//! - Unit struct / tuple struct / struct enum variant constructor calls
//! - Module-level non-extern `static` items (`__rux_local_static::`)
//! - Qualified `const fn` / module callee fallback

use crate::core::cold_meta::ColdReprTarget;
use crate::core::pod_ast::{AstTable, FunctionDef, StructDef};
use crate::core::{BinaryOp, BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use crate::mir::agg_help::{
    resolve_composite_field_layout, resolve_mir_type, ty_byte_width_and_signed,
    CompositeFieldLayout,
};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    AtomicOrdering, CallArgEntry, MirAtomicOp, MirFunction, MirInst, MirOptStats, MirPtrOp,
    StdRtOp,
};
use crate::mir::lower::sret::compute_scalar_ret_flags;
use crate::mir::sret_scan::fn_uses_agg_sret;

#[inline]
fn qualify_d5_sym(prefix: Option<&str>, name: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}::{name}"),
        _ => name.to_string(),
    }
}

#[derive(Clone)]
pub(in crate::mir::lower) struct LocalStaticInfo {
    pub qual_name: String,
    pub ty: TypeId,
    pub init_fn_name: Option<String>,
    pub init_uses_agg_sret: bool,
    pub init_uses_str_slice: bool,
}

#[inline]
fn align_up_u32(val: u32, align: u32) -> u32 {
    let a = align.max(1);
    let rem = val % a;
    if rem == 0 {
        val
    } else {
        val.saturating_add(a - rem)
    }
}

pub(in crate::mir::lower) fn resolve_composite_field_layout_d5(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sty: TypeId,
    field: SymbolId,
) -> CompositeFieldLayout {
    let fname = table.symbols.resolve(field);
    if !fname.is_empty() && fname.bytes().all(|b| b.is_ascii_digit()) {
        let bare = resolve_mir_type(table, sty).strip_ref();
        if let TypeKind::Struct(sidx) = bare.classify() {
            if let Some(sdef) = table.structs.get(sidx) {
                let has_exact = sdef
                    .fields
                    .iter()
                    .any(|f| table.symbols.resolve(f.name) == fname);
                if !has_exact {
                    if let Ok(idx) = fname.parse::<usize>() {
                        let underscore_name = format!("_{idx}");
                        if let Some(f) = sdef
                            .fields
                            .iter()
                            .find(|f| table.symbols.resolve(f.name) == underscore_name)
                            .or_else(|| sdef.fields.get(idx))
                        {
                            return resolve_composite_field_layout(table, all_modules, sty, f.name);
                        }
                    }
                }
            }
        }
    }
    resolve_composite_field_layout(table, all_modules, sty, field)
}

impl<'a> FnLowerer<'a> {
    pub(in crate::mir::lower) fn resolve_d5_ast_callee(
        &self,
        callee: SymbolId,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        if let Some(found) = self.resolve_ast_callee(callee) {
            return Some(found);
        }
        let raw = self.table.symbols.resolve(callee);
        let trimmed = raw
            .strip_prefix("crate::")
            .or_else(|| raw.strip_prefix("self::"))
            .unwrap_or(raw);
        if trimmed != raw {
            if let Some(f) = self
                .table
                .functions
                .iter()
                .find(|f| self.table.symbols.resolve(f.name) == trimmed)
            {
                return Some((self.table, self.module_prefix, f));
            }
        }
        if let Some(alias) = self.import_aliases.get(raw) {
            if let Some(f) = self
                .table
                .functions
                .iter()
                .find(|f| self.table.symbols.resolve(f.name) == alias)
            {
                return Some((self.table, self.module_prefix, f));
            }
        }
        None
    }

    pub(in crate::mir::lower) fn resolve_enum_variant_call(
        &self,
        cname: &str,
    ) -> Option<(usize, i32, Vec<TypeId>)> {
        let (enum_part, var_part) = cname.rsplit_once("::")?;
        let enum_short = enum_part.rsplit("::").next().unwrap_or(enum_part);
        for (eidx, edef) in self.table.enums.iter().enumerate() {
            let ename = self.table.symbols.resolve(edef.name);
            let eshort = ename.rsplit("::").next().unwrap_or(ename);
            if ename == enum_part || eshort == enum_short {
                if let Some(v) = edef
                    .variants
                    .iter()
                    .find(|v| self.table.symbols.resolve(v.name) == var_part)
                {
                    return Some((eidx, v.discriminant, v.payload_types.clone()));
                }
            }
        }
        None
    }

    pub(in crate::mir::lower) fn resolve_unit_enum_variant_sym(
        &self,
        sym: SymbolId,
    ) -> Option<(usize, i32)> {
        let cname = self.table.symbols.resolve(sym);
        let (eidx, discr, pts) = self.resolve_enum_variant_call(cname)?;
        if pts.is_empty() {
            Some((eidx, discr))
        } else {
            None
        }
    }

    pub(in crate::mir::lower) fn lower_struct_fields_positional(
        &mut self,
        sidx: usize,
        sdef: &StructDef,
        items: &[ExprId],
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let eff_sty = TypeId::struct_type(sidx as u32);
        let sty_packed = self
            .table
            .cold
            .repr(ColdReprTarget::Struct(sidx))
            .packed
            .is_some();
        let has_subword_or_empty = items.is_empty()
            || sty_packed
            || sdef.fields.iter().any(|f| {
                ty_byte_width_and_signed(self.resolve_mir_ty(f.ty))
                    .is_some_and(|(w, _)| w < 4)
                    || !f.offset_bytes.is_multiple_of(4)
            });
        if has_subword_or_empty {
            let total_slots = self
                .agg_type_slots(eff_sty)
                .max(self.agg_type_slots(dest_ty))
                .max(1);
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            for s in 0..total_slots {
                self.insts.push(MirInst::StackStore {
                    base_slot: dest_base + s,
                    index_reg: 0,
                    has_index: false,
                    src: zr,
                });
            }
        }
        let mut last_r = 0u16;
        for (fi, &eid) in items.iter().enumerate() {
            let Some(fdef) = sdef.fields.get(fi) else {
                break;
            };
            let layout = resolve_composite_field_layout_d5(
                self.table,
                self.all_modules,
                eff_sty,
                fdef.name,
            );
            let fty = layout.ty;
            if fty == TypeId::UNIT || fty == TypeId::NEVER {
                let _ = (self.eval_expr_cb)(self, eid);
                continue;
            }
            let is_mut_field = !fty.is_dyn_fat_ptr()
                && (fty.borrow_kind() == Some(BorrowKind::Mutable)
                    || self.table.struct_field_borrow(sidx, fi) == Some(BorrowKind::Mutable));
            if is_mut_field && layout.offset_bytes.is_multiple_of(4) {
                self.emit_store_mut_ptr(eid, dest_base + layout.slot_index);
            } else if fty.is_raw_ptr() && !fty.is_dyn_fat_ptr() {
                if layout.offset_bytes.is_multiple_of(4) {
                    let _ = self.lower_raw_ptr_into_slot(eid, dest_base + layout.slot_index);
                } else {
                    let tmp_p = self.alloc_agg(2);
                    let _ = self.lower_raw_ptr_into_slot(eid, tmp_p);
                    let addr_r = self.alloc_reg();
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                        dst: addr_r,
                        ptr_slot: tmp_p,
                    }));
                    self.emit_stack_store_bytes_exact(
                        dest_base,
                        layout.offset_bytes,
                        addr_r,
                        fty,
                        true,
                    );
                }
            } else if !layout.is_packed_or_union
                && layout.offset_bytes.is_multiple_of(4)
                && self.is_agg_ty(fty)
            {
                if fty.is_explicit_ref()
                    || (!self.is_type_copy_mir(fty) && self.infer_expr_is_borrowed_agg(eid))
                {
                    last_r = self.lower_temp_agg_with_ownership(
                        eid,
                        dest_base + layout.slot_index,
                        fty,
                        false,
                    );
                } else {
                    last_r =
                        self.lower_owned_agg_into_slots(eid, dest_base + layout.slot_index, fty);
                }
            } else if self.is_agg_ty(fty) {
                let fslots = self.agg_type_slots(fty).max(1);
                let tmp = self.alloc_agg(fslots);
                let _ = self.lower_owned_agg_into_slots(eid, tmp, fty);
                let tp = self.alloc_agg(2);
                self.emit_addr_of_slot(tp, dest_base);
                let op = self.offset_ptr_slot_by_bytes(tp, layout.offset_bytes);
                self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot: op,
                    src_slot: tmp,
                    slot_count: fslots,
                }));
            } else if !layout.is_packed_or_union && layout.offset_bytes.is_multiple_of(4) {
                let r = if fty.strip_ref().is_64bit_int() {
                    self.coerce_reg_for_64(eid, fty.strip_ref())
                } else {
                    (self.eval_expr_cb)(self, eid)
                };
                self.emit_scalar_stack_store(
                    dest_base + layout.slot_index,
                    0,
                    false,
                    r,
                    fty,
                );
                last_r = r;
            } else {
                let r = if fty.strip_ref().is_64bit_int() {
                    self.coerce_reg_for_64(eid, fty.strip_ref())
                } else {
                    (self.eval_expr_cb)(self, eid)
                };
                self.emit_stack_store_bytes_exact(
                    dest_base,
                    layout.offset_bytes,
                    r,
                    fty,
                    layout.is_packed_or_union,
                );
                last_r = r;
            }
        }
        last_r
    }

    pub(in crate::mir::lower) fn lower_enum_variant_positional(
        &mut self,
        discr: i32,
        payload_tys: &[TypeId],
        items: &[ExprId],
        dest_base: u16,
    ) -> u16 {
        let tr = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: tr, imm: discr });
        self.insts.push(MirInst::StackStore {
            base_slot: dest_base,
            index_reg: 0,
            has_index: false,
            src: tr,
        });
        if items.is_empty() {
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            self.insts.push(MirInst::StackStore {
                base_slot: dest_base + 1,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
            return 0;
        }
        let mut slot_off = 1u16;
        for (pi, &eid) in items.iter().enumerate() {
            let raw_pty = payload_tys.get(pi).copied().map(|t| self.resolve_mir_ty(t));
            if raw_pty.is_some_and(|t| {
                t.borrow_kind() == Some(BorrowKind::Mutable) && !t.is_dyn_fat_ptr()
            }) {
                self.emit_store_mut_ptr(eid, dest_base + slot_off);
                slot_off = slot_off.saturating_add(2);
                continue;
            }
            let decl_agg = raw_pty
                .filter(|&t| self.is_agg_ty(t))
                .map(|t| (t, self.agg_type_slots(t)));
            if let Some((pty, pslots)) = decl_agg.or_else(|| self.infer_d5_or_base_agg_info(eid))
            {
                let own_p = !pty.is_explicit_ref();
                let _ = self.lower_temp_agg_with_ownership(eid, dest_base + slot_off, pty, own_p);
                slot_off = slot_off.saturating_add(pslots.max(1));
            } else {
                let val_ty = raw_pty
                    .or_else(|| self.infer_expr_scalar_ty(eid, 0))
                    .unwrap_or(TypeId::I32);
                let pr = if val_ty.strip_ref().is_64bit_int() {
                    self.coerce_reg_for_64(eid, val_ty.strip_ref())
                } else {
                    (self.eval_expr_cb)(self, eid)
                };
                self.emit_scalar_stack_store(dest_base + slot_off, 0, false, pr, val_ty);
                slot_off = slot_off.saturating_add(self.scalar_slot_count(val_ty).max(1));
            }
        }
        0
    }

    pub(in crate::mir::lower) fn try_lower_d5_agg_call(
        &mut self,
        callee: SymbolId,
        cname: &str,
        exprs: &[ExprId],
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if self.resolve_ast_callee(callee).is_some() {
            return None;
        }
        if let Some((sidx, sdef)) = self.find_struct_by_name(callee) {
            return Some(self.lower_struct_fields_positional(
                sidx,
                &sdef,
                exprs,
                dest_base,
                dest_ty,
            ));
        }
        if let Some((_, discr, pts)) = self.resolve_enum_variant_call(cname) {
            return Some(self.lower_enum_variant_positional(discr, &pts, exprs, dest_base));
        }
        None
    }

    pub(in crate::mir::lower) fn try_lower_d5_scalar_call(
        &mut self,
        callee: SymbolId,
        cname: &str,
        exprs: &[ExprId],
    ) -> Option<u16> {
        if self.resolve_ast_callee(callee).is_some() {
            return None;
        }
        if let Some((sidx, sdef)) = self.find_struct_by_name(callee) {
            let sty = TypeId::struct_type(sidx as u32);
            let slots = self.agg_type_slots(sty).max(1);
            let tmp = self.alloc_agg(slots);
            let _ = self.lower_struct_fields_positional(sidx, &sdef, exprs, tmp, sty);
            return Some(0);
        }
        if let Some((eidx, discr, pts)) = self.resolve_enum_variant_call(cname) {
            if pts.is_empty() && exprs.is_empty() {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: discr });
                return Some(d);
            }
            let ety = TypeId::enum_type(eidx as u32);
            let slots = self.agg_type_slots(ety).max(2);
            let tmp = self.alloc_agg(slots);
            let _ = self.lower_enum_variant_positional(discr, &pts, exprs, tmp);
            let d = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: d, imm: discr });
            return Some(d);
        }
        None
    }

    pub(in crate::mir::lower) fn is_sym_locally_bound(&self, sym: SymbolId) -> bool {
        self.var_regs.contains_key(&sym)
            || self.agg_vars.contains_key(&sym)
            || self.scalar_addr_slots.contains_key(&sym)
            || self.mut_ptr_vars.contains_key(&sym)
            || self.slice_vars.contains(&sym)
            || self.ptr_origins.contains_key(&sym)
    }

    fn find_static_init_fn(
        &self,
        qual_name: &str,
    ) -> (Option<String>, bool, bool) {
        let target_init = format!("__rux_static_init::{qual_name}");
        if let Some(f) = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == target_init)
        {
            let q = qualify_d5_sym(self.module_prefix, self.table.symbols.resolve(f.name));
            let agg_sret = fn_uses_agg_sret(self.table, self.all_modules, f).is_some();
            let ret_ty = resolve_mir_type(self.table, f.return_ty);
            let str_slice = !agg_sret && matches!(ret_ty, TypeId::STR | TypeId::BYTES);
            return (Some(q), agg_sret, str_slice);
        }
        for (mprefix, mtable) in self.all_modules {
            if let Some(f) = mtable
                .functions
                .iter()
                .find(|f| mtable.symbols.resolve(f.name) == target_init)
            {
                let pfx = (!mprefix.is_empty()).then_some(mprefix.as_str());
                let q = qualify_d5_sym(pfx, mtable.symbols.resolve(f.name));
                let agg_sret = fn_uses_agg_sret(mtable, self.all_modules, f).is_some();
                let ret_ty = resolve_mir_type(mtable, f.return_ty);
                let str_slice = !agg_sret && matches!(ret_ty, TypeId::STR | TypeId::BYTES);
                return (Some(q), agg_sret, str_slice);
            }
        }
        (None, false, false)
    }

    pub(in crate::mir::lower) fn resolve_local_static_info(
        &self,
        sym: SymbolId,
    ) -> Option<LocalStaticInfo> {
        if sym == SymbolId::NONE || self.is_sym_locally_bound(sym) {
            return None;
        }
        let sname = self.table.symbols.resolve(sym);
        for d in &self.table.cold.ext.extern_statics {
            if let Some(qual) = d.link_name.strip_prefix("__rux_local_static::") {
                if d.local_name == sym
                    || self.table.symbols.resolve(d.local_name) == sname
                    || qual == sname
                {
                    let ty = self.resolve_mir_ty(d.ty);
                    let (init_fn_name, init_uses_agg_sret, init_uses_str_slice) =
                        self.find_static_init_fn(qual);
                    return Some(LocalStaticInfo {
                        qual_name: qual.to_string(),
                        ty,
                        init_fn_name,
                        init_uses_agg_sret,
                        init_uses_str_slice,
                    });
                }
            }
        }
        for (mprefix, mtable) in self.all_modules {
            for d in &mtable.cold.ext.extern_statics {
                if let Some(qual) = d.link_name.strip_prefix("__rux_local_static::") {
                    let decl_local = mtable.symbols.resolve(d.local_name);
                    let qualified_local = if mprefix.is_empty() {
                        decl_local.to_string()
                    } else {
                        format!("{mprefix}::{decl_local}")
                    };
                    if qual == sname || qualified_local == sname {
                        let ty = resolve_mir_type(mtable, d.ty);
                        let (init_fn_name, init_uses_agg_sret, init_uses_str_slice) =
                            self.find_static_init_fn(qual);
                        return Some(LocalStaticInfo {
                            qual_name: qual.to_string(),
                            ty,
                            init_fn_name,
                            init_uses_agg_sret,
                            init_uses_str_slice,
                        });
                    }
                }
            }
        }
        None
    }

    pub(in crate::mir::lower) fn find_local_static_ty(&self, sym: SymbolId) -> Option<TypeId> {
        self.resolve_local_static_info(sym).map(|info| info.ty)
    }

    fn emit_static_init_call_into_ptr(
        &self,
        info: &LocalStaticInfo,
        dst_ptr_slot: u16,
        scratch_slot_start: u16,
        eff_sz: u32,
        insts: &mut Vec<MirInst>,
        callees: &mut Vec<String>,
        call_args_pool: &mut Vec<CallArgEntry>,
    ) {
        let Some(ref init_fn) = info.init_fn_name else {
            return;
        };
        let callee_idx = callees.len() as u16;
        callees.push(init_fn.clone());
        if info.init_uses_agg_sret {
            let vslots = self.agg_type_slots(info.ty).max(1);
            let arg_start = call_args_pool.len() as u16;
            call_args_pool.push(CallArgEntry::new(
                scratch_slot_start,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
            insts.push(MirInst::Call {
                dst: 10,
                callee_idx,
                arg_start: arg_start as u32,
                arg_count: 1,
                ret_flags: 0,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: dst_ptr_slot,
                src_slot: scratch_slot_start,
                slot_count: vslots,
            }));
        } else if info.init_uses_str_slice {
            let rflags = compute_scalar_ret_flags(TypeId::STR);
            insts.push(MirInst::Call {
                dst: 10,
                callee_idx,
                arg_start: 0,
                arg_count: 0,
                ret_flags: rflags,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: dst_ptr_slot,
                byte_offset: 0,
                src: 10,
                width_bytes: 4,
            }));
        } else {
            let rflags = compute_scalar_ret_flags(info.ty);
            insts.push(MirInst::Call {
                dst: 10,
                callee_idx,
                arg_start: 0,
                arg_count: 0,
                ret_flags: rflags,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: dst_ptr_slot,
                byte_offset: 0,
                src: 10,
                width_bytes: eff_sz.clamp(1, 8) as u8,
            }));
        }
    }

    fn make_empty_mir_fn(
        symbol_name: String,
        agg_slots: usize,
        callees: Vec<String>,
        call_args_pool: Vec<CallArgEntry>,
        insts: Vec<MirInst>,
    ) -> MirFunction {
        MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name,
            agg_slots,
            strings: Vec::new(),
            callees,
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool,
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            debug_meta: None,
        }
    }

    pub(in crate::mir::lower) fn ensure_local_static_fns(&mut self, info: &LocalStaticInfo) -> String {
        let get_name = format!("__rux_static_get::{}", info.qual_name);
        if self
            .extra_fns
            .iter()
            .any(|f| f.symbol_name == get_name)
        {
            return get_name;
        }
        let (sz, al) = self.resolve_type_layout(info.ty);
        let eff_sz = sz.max(if self.is_agg_ty(info.ty) {
            self.agg_type_slots(info.ty) as u32 * 4
        } else {
            4
        });
        let eff_al = al.max(8);
        let val_off = align_up_u32(8, eff_al);
        let total_bytes = val_off.saturating_add(eff_sz).max(16);
        let data_name = format!(
            "__rux_static_data::{}::{}::{}",
            total_bytes, eff_al, info.qual_name
        );
        let box_name = format!("__rux_static_box_init::{}", info.qual_name);
        let vslots = self.agg_type_slots(info.ty).max(1);

        // 1. Dummy anchor symbol for Standalone `.bss` placement.
        self.extra_fns.push(Self::make_empty_mir_fn(
            data_name.clone(),
            0,
            Vec::new(),
            Vec::new(),
            vec![MirInst::LoadImm { dst: 0, imm: 0 }, MirInst::Ret { src: 0 }],
        ));

        // 2. HostJit TLS box-initializer (`fn() -> *mut u8`).
        {
            let mut insts = vec![
                MirInst::LoadImm64 {
                    dst: 0,
                    lo: eff_sz,
                    hi: 0,
                },
                MirInst::LoadImm64 {
                    dst: 1,
                    lo: eff_al,
                    hi: 0,
                },
                MirInst::StdRt {
                    op: StdRtOp::AllocZeroed,
                    dst: 2,
                    a: 0,
                    b: 1,
                    c: u16::MAX,
                },
                MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: 0,
                    addr_reg: 2,
                }),
            ];
            let mut callees = Vec::new();
            let mut pool = Vec::new();
            self.emit_static_init_call_into_ptr(
                info,
                0,
                2,
                eff_sz,
                &mut insts,
                &mut callees,
                &mut pool,
            );
            insts.push(MirInst::Ret { src: 2 });
            let agg_slots = 2 + if info.init_uses_agg_sret {
                vslots as usize
            } else {
                0
            };
            self.extra_fns.push(Self::make_empty_mir_fn(
                box_name,
                agg_slots,
                callees,
                pool,
                insts,
            ));
        }

        // 3. Standalone getter (`fn() -> *mut u8`) with lazy atomic init in `.bss`.
        {
            let mut callees = vec![data_name];
            let mut pool = Vec::new();
            let mut insts = vec![
                MirInst::FnAddr {
                    dst_slot: 0,
                    fn_idx: 0,
                },
                MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst: 0,
                    ptr_slot: 0,
                }),
                MirInst::LoadImm64 {
                    dst: 1,
                    lo: val_off,
                    hi: 0,
                },
                MirInst::BinOp64 {
                    op: BinaryOp::Add,
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: 2,
                    addr_reg: 2,
                }),
            ];
            if info.init_fn_name.is_some() {
                // Lazy once-init state in base[0..8]: 0 = uninit, 1 = init, 2 = ready.
                insts.extend([
                    MirInst::LoadImm64 {
                        dst: 3,
                        lo: 0,
                        hi: 0,
                    },
                    MirInst::LoadImm64 {
                        dst: 4,
                        lo: 1,
                        hi: 0,
                    },
                    MirInst::LoadImm64 {
                        dst: 5,
                        lo: 2,
                        hi: 0,
                    },
                    MirInst::AtomicOp(MirAtomicOp::Cas {
                        dst_old: 6,
                        dst_ok: 7,
                        ptr_slot: 0,
                        expected_reg: 3,
                        new_reg: 4,
                        width_bytes: 8,
                        ord_pair: MirAtomicOp::pack_cas_ord(
                            AtomicOrdering::AcqRel,
                            AtomicOrdering::Acquire,
                        ),
                    }),
                    MirInst::JumpIfZero {
                        cond_reg: 7,
                        target_label: 0,
                    },
                ]);
                self.emit_static_init_call_into_ptr(
                    info,
                    2,
                    4,
                    eff_sz,
                    &mut insts,
                    &mut callees,
                    &mut pool,
                );
                insts.extend([
                    MirInst::AtomicOp(MirAtomicOp::Store {
                        ptr_slot: 0,
                        val_reg: 5,
                        width_bytes: 8,
                        ordering: AtomicOrdering::Release,
                    }),
                    MirInst::Jump(2),
                    MirInst::Label(0),
                    MirInst::Label(1),
                    MirInst::AtomicOp(MirAtomicOp::Load {
                        dst: 8,
                        ptr_slot: 0,
                        width_bytes: 8,
                        ordering: AtomicOrdering::Acquire,
                    }),
                    MirInst::BinOp64 {
                        op: BinaryOp::Eq,
                        dst: 9,
                        lhs: 8,
                        rhs: 5,
                    },
                    MirInst::JumpIfZero {
                        cond_reg: 9,
                        target_label: 1,
                    },
                    MirInst::Label(2),
                ]);
            }
            insts.push(MirInst::Ret { src: 2 });
            let agg_slots = 4 + if info.init_uses_agg_sret {
                vslots as usize
            } else {
                0
            };
            self.extra_fns.push(Self::make_empty_mir_fn(
                get_name.clone(),
                agg_slots,
                callees,
                pool,
                insts,
            ));
        }

        get_name
    }

    pub(in crate::mir::lower) fn emit_local_static_ptr_slot(
        &mut self,
        info: &LocalStaticInfo,
    ) -> u16 {
        let get_fn = self.ensure_local_static_fns(info);
        let callee_idx = self.intern_callee(&get_fn);
        let addr_reg = self.alloc_reg();
        self.insts.push(MirInst::Call {
            dst: addr_reg,
            callee_idx,
            arg_start: 0,
            arg_count: 0,
            ret_flags: compute_scalar_ret_flags(TypeId::U64),
        });
        let ptr_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: ptr_slot,
            addr_reg,
        }));
        ptr_slot
    }

    pub(in crate::mir::lower) fn resolve_local_static_ptr_slot_and_ty(
        &mut self,
        sym: SymbolId,
    ) -> Option<(u16, TypeId)> {
        let info = self.resolve_local_static_info(sym)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        Some((ptr_slot, info.ty))
    }

    pub(in crate::mir::lower) fn try_lower_local_static_scalar_read(
        &mut self,
        sym: SymbolId,
    ) -> Option<u16> {
        let info = self.resolve_local_static_info(sym)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        Some(self.emit_ptr_load_bytes_exact(ptr_slot, 0, info.ty))
    }

    pub(in crate::mir::lower) fn try_lower_local_static_agg_read(
        &mut self,
        sym: SymbolId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        let info = self.resolve_local_static_info(sym)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        let slots = self
            .agg_type_slots(info.ty)
            .max(self.agg_type_slots(dest_ty))
            .max(1);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot: dest_base,
            ptr_slot,
            slot_count: slots,
        }));
        Some(0)
    }

    pub(in crate::mir::lower) fn try_lower_local_static_assign(
        &mut self,
        target: SymbolId,
        value: ExprId,
    ) -> Option<u16> {
        let info = self.resolve_local_static_info(target)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        Some(self.assign_indirect_slot_at_offset(ptr_slot, 0, info.ty, value))
    }

    pub(in crate::mir::lower) fn try_lower_d5_scalar_var(&mut self, sym: SymbolId) -> Option<u16> {
        let sname = self.table.symbols.resolve(sym);
        if crate::mir::lower::builtin::d5_builtins::is_char_replacement_name(sname) {
            let d = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: d,
                imm: 0xFFFD,
            });
            return Some(d);
        }
        if let Some(r) = self.try_lower_local_static_scalar_read(sym) {
            return Some(r);
        }
        if !self.is_sym_locally_bound(sym) {
            if let Some((_, discr)) = self.resolve_unit_enum_variant_sym(sym) {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: discr });
                return Some(d);
            }
            if let Some((_, sdef)) = self.find_struct_by_name(sym) {
                if sdef.fields.is_empty() {
                    return Some(0);
                }
            }
        }
        None
    }

    pub(in crate::mir::lower) fn try_lower_d5_agg_var(
        &mut self,
        sym: SymbolId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        if let Some(r) = self.try_lower_local_static_agg_read(sym, dest_base, dest_ty) {
            return Some(r);
        }
        if !self.is_sym_locally_bound(sym) {
            if let Some((sidx, sdef)) = self.find_struct_by_name(sym) {
                if sdef.fields.is_empty() {
                    let sty = TypeId::struct_type(sidx as u32);
                    let slots = self
                        .agg_type_slots(sty)
                        .max(self.agg_type_slots(dest_ty))
                        .max(1);
                    let zr = self.alloc_reg();
                    self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
                    for s in 0..slots {
                        self.insts.push(MirInst::StackStore {
                            base_slot: dest_base + s,
                            index_reg: 0,
                            has_index: false,
                            src: zr,
                        });
                    }
                    return Some(0);
                }
            }
        }
        None
    }
}
