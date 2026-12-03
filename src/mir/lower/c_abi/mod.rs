//! MIR C-ABI classification, metadata construction, and marshaling helpers.

pub(in crate::mir) mod marshaler;

use crate::core::c_abi::{classify_c_abi, CAbiArgClass, CAbiSignature, CFieldDesc, CFieldKind, CTypeLayout};
use crate::core::cold_meta::ColdReprTarget;
use crate::core::ext_meta::{ExternAbi, ExternFnDecl, FnExportMeta};
use crate::core::layout::{FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind};
use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{TargetTriple, TypeId, TypeKind};
use crate::mir::agg_help::{resolve_mir_type, resolve_tuple_layout, ty_byte_width_and_signed};
use crate::mir::b2_meta::{ext_cfg_target, ext_extern_fns, ext_fn_exports, fn_ptr_sig_for_ty};
use crate::mir::ir::{CallArgEntry, MirExternImport};
use crate::mir::sret_scan::fn_effective_return_ty;

/// Module-scoped C-ABI import/signature lowering context.
///
/// Initializes with empty vectors so pure-Rux `#![no_std]` programs incur
/// zero heap allocations.
pub(in crate::mir) struct CAbiLowerCtx {
    pub(in crate::mir) target: TargetTriple,
    pub(in crate::mir) extern_imports: Vec<MirExternImport>,
    pub(in crate::mir) c_abi_sigs: Vec<CAbiSignature>,
    pub(in crate::mir) local_c_fns: Vec<(String, u32)>,
}

impl CAbiLowerCtx {
    #[inline]
    pub(in crate::mir) fn new(target: TargetTriple) -> Self {
        Self {
            target,
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(),
            local_c_fns: Vec::new(),
        }
    }

    pub(in crate::mir) fn resolve_target_from_module(table: &AstTable) -> TargetTriple {
        ext_cfg_target(table).unwrap_or_else(TargetTriple::host)
    }

    pub(in crate::mir) fn resolve_target_from_program(modules: &[(String, AstTable)]) -> TargetTriple {
        modules
            .iter()
            .find_map(|(_, t)| ext_cfg_target(t))
            .unwrap_or_else(TargetTriple::host)
    }

    pub(in crate::mir) fn prepopulate_module(
        &mut self,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
    ) {
        let extern_fns = ext_extern_fns(table);
        if extern_fns.is_empty() {
            return;
        }
        for decl in extern_fns {
            let _ = ensure_extern_import_in(
                self.target,
                &mut self.extern_imports,
                &mut self.c_abi_sigs,
                table,
                all_modules,
                decl,
            );
        }
    }

    pub(in crate::mir) fn preregister_module_c_fns(
        &mut self,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
        prefix: Option<&str>,
    ) {
        if ext_fn_exports(table).is_empty() {
            return;
        }
        for (raw_idx, func) in table.functions.iter().enumerate() {
            if func.is_generic {
                continue;
            }
            if let Some(meta) = find_fn_export_meta(table, raw_idx) {
                if meta.abi.is_c_abi() {
                    let (sig_idx_opt, _) = export_metadata_in(
                        self.target,
                        &mut self.c_abi_sigs,
                        table,
                        all_modules,
                        func,
                        Some(raw_idx),
                    );
                    if let Some(sig_idx) = sig_idx_opt {
                        let raw = table.symbols.resolve(func.name);
                        let sym = match prefix {
                            Some(pfx) if !raw.contains("::") => format!("{pfx}::{raw}"),
                            _ => raw.to_string(),
                        };
                        self.local_c_fns.push((sym, sig_idx));
                    }
                }
            }
        }
    }

    pub(in crate::mir) fn fn_export_metadata(
        target: TargetTriple,
        sigs: Option<&mut Vec<CAbiSignature>>,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
        func: &FunctionDef,
    ) -> (Option<usize>, Option<u32>, Option<String>) {
        let fn_idx = table
            .functions
            .iter()
            .position(|f| std::ptr::eq(f, func))
            .or_else(|| {
                table
                    .functions
                    .iter()
                    .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
            });
        let (c_abi_sig_idx, export_symbol) = if let Some(sigs) = sigs {
            export_metadata_in(target, sigs, table, all_modules, func, fn_idx)
        } else {
            (None, None)
        };
        (fn_idx, c_abi_sig_idx, export_symbol)
    }

    fn classify_variadic_arg(
        target: TargetTriple,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
        abi: ExternAbi,
        var_ty: TypeId,
    ) -> CAbiArgClass {
        let layout = CLayoutResolver::new(table, all_modules).type_layout(var_ty, 0);
        let v_sig = classify_c_abi(abi, target, &[layout], CTypeLayout::void(), false);
        v_sig
            .params
            .first()
            .copied()
            .unwrap_or(CAbiArgClass::DirectGp { bytes: 8 })
    }

    fn ret_flags(table: &AstTable, ret_ty: TypeId, ret_class: CAbiArgClass) -> u8 {
        let rty = resolve_mir_type(table, ret_ty).strip_ref();
        if matches!(rty, TypeId::UNIT | TypeId::NEVER | TypeId::UNKNOWN)
            || matches!(ret_class, CAbiArgClass::Ignore)
        {
            return 0;
        }
        if rty.is_raw_ptr() || rty.is_fn_ptr() {
            return CallArgEntry::IS_WIDE64;
        }
        match ret_class {
            CAbiArgClass::DirectFp { is_f64: true } => {
                CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64
            }
            CAbiArgClass::DirectFp { is_f64: false } => CallArgEntry::IS_FP,
            CAbiArgClass::DirectGp { bytes } => {
                if bytes > 4
                    || rty.is_64bit_int()
                    || ty_byte_width_and_signed(rty).is_some_and(|(w, _)| w > 4)
                {
                    CallArgEntry::IS_WIDE64
                } else {
                    0
                }
            }
            _ => 0,
        }
    }
}

fn find_fn_export_meta(table: &AstTable, fn_idx: usize) -> Option<&FnExportMeta> {
    ext_fn_exports(table)
        .iter()
        .find(|m| m.fn_idx as usize == fn_idx)
}

fn intern_sig_in(sigs: &mut Vec<CAbiSignature>, sig: CAbiSignature) -> u32 {
    if let Some(pos) = sigs.iter().position(|existing| *existing == sig) {
        return pos as u32;
    }
    let idx = sigs.len() as u32;
    sigs.push(sig);
    idx
}

fn ensure_extern_import_in(
    target: TargetTriple,
    imports: &mut Vec<MirExternImport>,
    sigs: &mut Vec<CAbiSignature>,
    decl_table: &AstTable,
    all_modules: &[(String, AstTable)],
    decl: &ExternFnDecl,
) -> (u16, u32) {
    let sig = classify_fn_signature(
        target,
        decl_table,
        all_modules,
        decl.abi,
        &decl.params,
        decl.return_ty,
        decl.is_variadic,
    );
    let c_abi_sig_idx = intern_sig_in(sigs, sig);
    if let Some(pos) = imports.iter().position(|existing| {
        existing.link_name == decl.link_name
            && existing.abi == decl.abi
            && existing.c_abi_sig_idx == c_abi_sig_idx
            && existing.is_variadic == decl.is_variadic
            && existing.lib_name == decl.lib_name
    }) {
        return (pos as u16, imports[pos].c_abi_sig_idx);
    }
    let ext_idx = imports.len() as u16;
    imports.push(MirExternImport {
        link_name: decl.link_name.clone(),
        lib_name: decl.lib_name.clone(),
        abi: decl.abi,
        c_abi_sig_idx,
        is_variadic: decl.is_variadic,
    });
    (ext_idx, c_abi_sig_idx)
}

fn classify_fn_ptr_call_in(
    target: TargetTriple,
    sigs: &mut Vec<CAbiSignature>,
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    fn_ptr_ty: TypeId,
) -> Option<(ExternAbi, Vec<TypeId>, TypeId, CAbiSignature, u32)> {
    let sig_idx = fn_ptr_ty.fn_ptr_idx()?;
    let (sig_table, sig_def) = fn_ptr_sig_for_ty(table, all_modules, fn_ptr_ty)?;
    let (abi, is_variadic) = sig_table.cold.fn_ptr_abi(sig_idx);
    if !abi.is_c_abi() {
        return None;
    }
    let params = sig_def.param_types.clone();
    let ret = sig_def.return_ty;
    let c_sig = classify_fn_signature(
        target,
        sig_table,
        all_modules,
        abi,
        &params,
        ret,
        is_variadic,
    );
    let c_sig_idx = intern_sig_in(sigs, c_sig.clone());
    Some((abi, params, ret, c_sig, c_sig_idx))
}

fn export_metadata_in(
    target: TargetTriple,
    sigs: &mut Vec<CAbiSignature>,
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
    fn_idx: Option<usize>,
) -> (Option<u32>, Option<String>) {
    if ext_fn_exports(table).is_empty() {
        return (None, None);
    }
    let Some(idx) = fn_idx else {
        return (None, None);
    };
    let Some(meta) = find_fn_export_meta(table, idx) else {
        return (None, None);
    };
    let export_symbol = meta
        .export_name
        .clone()
        .or_else(|| meta.no_mangle.then(|| table.symbols.resolve(func.name).to_string()));
    let c_abi_sig_idx = if meta.abi.is_c_abi() {
        let param_tys: Vec<TypeId> = func.params.iter().map(|&(_, ty)| ty).collect();
        let ret_ty = fn_effective_return_ty(table, func);
        let sig = classify_fn_signature(
            target,
            table,
            all_modules,
            meta.abi,
            &param_tys,
            ret_ty,
            false,
        );
        Some(intern_sig_in(sigs, sig))
    } else {
        None
    };
    (c_abi_sig_idx, export_symbol)
}

fn classify_fn_signature(
    target: TargetTriple,
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    abi: ExternAbi,
    param_tys: &[TypeId],
    ret_ty: TypeId,
    is_variadic: bool,
) -> CAbiSignature {
    let resolver = CLayoutResolver::new(table, all_modules);
    let param_layouts: Vec<CTypeLayout> = param_tys
        .iter()
        .map(|&ty| resolver.type_layout(ty, 0))
        .collect();
    let ret_layout = resolver.type_layout(ret_ty, 0);
    classify_c_abi(abi, target, &param_layouts, ret_layout, is_variadic)
}

enum StructCPlan {
    Empty,
    Transparent(TypeId),
    Aggregate {
        size_bytes: u32,
        align_bytes: u32,
        fields: Vec<(TypeId, u32)>,
    },
}

struct CLayoutResolver<'a> {
    table: &'a AstTable,
    all_modules: &'a [(String, AstTable)],
}

impl<'a> CLayoutResolver<'a> {
    #[inline]
    const fn new(table: &'a AstTable, all_modules: &'a [(String, AstTable)]) -> Self {
        Self { table, all_modules }
    }

    fn type_layout(&self, ty: TypeId, depth: usize) -> CTypeLayout {
        if depth > 16 {
            return CTypeLayout::void();
        }
        let ty = resolve_mir_type(self.table, ty);
        if ty.is_dyn_fat_ptr() || matches!(ty, TypeId::STR | TypeId::BYTES) {
            return CTypeLayout::aggregate(
                16,
                8,
                &[
                    CFieldDesc {
                        offset: 0,
                        size: 8,
                        kind: CFieldKind::Int,
                    },
                    CFieldDesc {
                        offset: 8,
                        size: 8,
                        kind: CFieldKind::Int,
                    },
                ],
            );
        }
        if ty.is_explicit_ref() || ty.is_raw_ptr() || ty.is_fn_ptr() {
            return CTypeLayout::scalar_int(8, 8);
        }
        if matches!(ty, TypeId::UNIT | TypeId::NEVER | TypeId::UNKNOWN) {
            return CTypeLayout::void();
        }
        if ty == TypeId::F32 {
            return CTypeLayout::scalar_fp(false);
        }
        if ty == TypeId::F64 {
            return CTypeLayout::scalar_fp(true);
        }
        if matches!(ty, TypeId::BOOL | TypeId::I8 | TypeId::U8) {
            return CTypeLayout::scalar_int(1, 1);
        }
        if matches!(ty, TypeId::I16 | TypeId::U16) {
            return CTypeLayout::scalar_int(2, 2);
        }
        if matches!(ty, TypeId::I32 | TypeId::U32 | TypeId::CHAR | TypeId::ORDERING) {
            return CTypeLayout::scalar_int(4, 4);
        }
        if matches!(ty, TypeId::I64 | TypeId::U64 | TypeId::ISIZE | TypeId::USIZE) {
            return CTypeLayout::scalar_int(8, 8);
        }
        if let Some((_, w)) = ty.atomic_info() {
            return CTypeLayout::scalar_int(w as u32, w as u32);
        }
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(tlayout) = resolve_tuple_layout(self.table, self.all_modules, tidx, depth) {
                if tlayout.size_bytes == 0 {
                    return CTypeLayout::void();
                }
                let mut fields = Vec::new();
                if tlayout.size_bytes <= 32 {
                    for elem in &tlayout.elems {
                        self.append_fields(elem.ty, elem.offset_bytes, depth + 1, &mut fields);
                    }
                }
                return CTypeLayout::aggregate(tlayout.size_bytes, tlayout.align_bytes, &fields);
            }
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => self.struct_layout(sidx, depth),
            TypeKind::Union(uidx) => self.union_layout(uidx, depth),
            TypeKind::Enum(eidx) => self.enum_layout(eidx, depth),
            TypeKind::Array(elem, len) => self.array_layout(elem, len as u32, depth),
            TypeKind::ArrayI32(len) => self.array_layout(TypeId::I32, len as u32, depth),
            _ => CTypeLayout::scalar_int(4, 4),
        }
    }

    fn size_align(&self, ty: TypeId, depth: usize) -> (u32, u32) {
        let l = self.type_layout(ty, depth + 1);
        (l.size, l.align.max(1))
    }

    fn plan_struct(&self, sidx: usize, depth: usize) -> Option<StructCPlan> {
        let sdef = self.table.structs.get(sidx)?;
        let repr = self.table.cold.repr(ColdReprTarget::Struct(sidx));
        let mut inputs = Vec::with_capacity(sdef.fields.len());
        for f in &sdef.fields {
            let (sz, al) = self.size_align(f.ty, depth + 1);
            inputs.push(FieldLayoutInput::new(f.ty, sz, al));
        }
        if repr.kind == ReprKind::Transparent {
            return Some(match inputs.iter().position(|inp| inp.size > 0) {
                Some(pos) => StructCPlan::Transparent(sdef.fields[pos].ty),
                None => StructCPlan::Empty,
            });
        }
        let opts = LayoutOptions {
            preserve_decl_order: repr.kind == ReprKind::C,
        };
        let Ok(computed) = LayoutEngine::compute_struct_layout(repr, &inputs, opts) else {
            return Some(StructCPlan::Empty);
        };
        if computed.size_bytes == 0 {
            return Some(StructCPlan::Empty);
        }
        let fields = if computed.size_bytes <= 32 {
            sdef.fields
                .iter()
                .enumerate()
                .map(|(i, f)| (f.ty, computed.field_offsets.get(i).copied().unwrap_or(0)))
                .collect()
        } else {
            Vec::new()
        };
        Some(StructCPlan::Aggregate {
            size_bytes: computed.size_bytes,
            align_bytes: computed.align_bytes.max(1),
            fields,
        })
    }

    fn struct_layout(&self, sidx: usize, depth: usize) -> CTypeLayout {
        match self.plan_struct(sidx, depth) {
            None => CTypeLayout::scalar_int(4, 4),
            Some(StructCPlan::Empty) => CTypeLayout::void(),
            Some(StructCPlan::Transparent(inner)) => self.type_layout(inner, depth + 1),
            Some(StructCPlan::Aggregate {
                size_bytes,
                align_bytes,
                fields: raw_fields,
            }) => {
                let mut fields = Vec::new();
                for (fty, off) in raw_fields {
                    self.append_fields(fty, off, depth + 1, &mut fields);
                }
                CTypeLayout::aggregate(size_bytes, align_bytes, &fields)
            }
        }
    }

    fn union_layout(&self, uidx: usize, depth: usize) -> CTypeLayout {
        let Some(udef) = self.table.cold.union_def(uidx) else {
            return CTypeLayout::scalar_int(8, 8);
        };
        let mut inputs = Vec::with_capacity(udef.fields.len());
        for f in &udef.fields {
            let (sz, al) = self.size_align(f.ty, depth + 1);
            inputs.push(FieldLayoutInput::new(f.ty, sz, al));
        }
        let Ok(computed) = LayoutEngine::compute_union_layout(udef.repr, &inputs) else {
            return CTypeLayout::void();
        };
        if computed.size_bytes == 0 {
            return CTypeLayout::void();
        }
        let mut fields = Vec::new();
        if computed.size_bytes <= 32 {
            for f in &udef.fields {
                self.append_fields(f.ty, 0, depth + 1, &mut fields);
            }
        }
        CTypeLayout::aggregate(computed.size_bytes, computed.align_bytes.max(1), &fields)
    }

    fn enum_layout(&self, eidx: usize, depth: usize) -> CTypeLayout {
        let Some(edef) = self.table.enums.get(eidx) else {
            return CTypeLayout::scalar_int(4, 4);
        };
        let repr = self.table.cold.repr(ColdReprTarget::Enum(eidx));
        let mut var_inputs = Vec::with_capacity(edef.variants.len());
        for v in &edef.variants {
            let mut fields = Vec::with_capacity(v.payload_types.len());
            for &pty in &v.payload_types {
                let (sz, al) = self.size_align(pty, depth + 1);
                fields.push(FieldLayoutInput::new(pty, sz, al));
            }
            var_inputs.push(fields);
        }
        let slices: Vec<&[FieldLayoutInput]> = var_inputs.iter().map(|v| v.as_slice()).collect();
        let Ok(computed) = LayoutEngine::compute_enum_layout(repr, &slices) else {
            return CTypeLayout::scalar_int(4, 4);
        };
        if computed.size_bytes == 0 {
            return CTypeLayout::void();
        }
        if edef.max_payload_slots == 0 {
            return CTypeLayout::scalar_int(computed.size_bytes, computed.align_bytes.max(1));
        }
        let mut fields = Vec::new();
        if computed.size_bytes <= 32 {
            Self::push_int_chunks(0, computed.size_bytes, &mut fields);
        }
        CTypeLayout::aggregate(computed.size_bytes, computed.align_bytes.max(1), &fields)
    }

    fn array_layout(&self, elem: TypeId, len: u32, depth: usize) -> CTypeLayout {
        if len == 0 {
            return CTypeLayout::void();
        }
        let elem_layout = self.type_layout(elem, depth + 1);
        if elem_layout.size == 0 {
            return CTypeLayout::void();
        }
        let total_size = elem_layout.size.saturating_mul(len);
        let align = elem_layout.align.max(1);
        let mut fields = Vec::new();
        if total_size <= 32 {
            for idx in 0..len {
                let off = idx.saturating_mul(elem_layout.size);
                self.append_fields(elem, off, depth + 1, &mut fields);
            }
        }
        CTypeLayout::aggregate(total_size, align, &fields)
    }

    fn push_int_chunks(base_offset: u32, size_bytes: u32, out: &mut Vec<CFieldDesc>) {
        let mut off = 0u32;
        while off < size_bytes {
            let abs = base_offset.saturating_add(off);
            if abs >= 32 {
                break;
            }
            let chunk = (size_bytes - off).min(8) as u8;
            out.push(CFieldDesc {
                offset: abs as u8,
                size: chunk,
                kind: CFieldKind::Int,
            });
            off += chunk as u32;
        }
    }

    fn push_scalar(base_offset: u32, size: u8, kind: CFieldKind, out: &mut Vec<CFieldDesc>) {
        if let Ok(off) = u8::try_from(base_offset) {
            if off < 32 {
                out.push(CFieldDesc {
                    offset: off,
                    size,
                    kind,
                });
            }
        }
    }

    fn append_fields(&self, ty: TypeId, base_offset: u32, depth: usize, out: &mut Vec<CFieldDesc>) {
        if depth > 16 || base_offset >= 32 {
            return;
        }
        let ty = resolve_mir_type(self.table, ty);
        if ty.is_dyn_fat_ptr() || matches!(ty, TypeId::STR | TypeId::BYTES) {
            Self::push_scalar(base_offset, 8, CFieldKind::Int, out);
            Self::push_scalar(base_offset.saturating_add(8), 8, CFieldKind::Int, out);
            return;
        }
        if ty.is_explicit_ref() || ty.is_raw_ptr() || ty.is_fn_ptr() {
            Self::push_scalar(base_offset, 8, CFieldKind::Int, out);
            return;
        }
        if matches!(ty, TypeId::UNIT | TypeId::NEVER | TypeId::UNKNOWN) {
            return;
        }
        if ty == TypeId::F32 {
            Self::push_scalar(base_offset, 4, CFieldKind::F32, out);
            return;
        }
        if ty == TypeId::F64 {
            Self::push_scalar(base_offset, 8, CFieldKind::F64, out);
            return;
        }
        if matches!(ty, TypeId::BOOL | TypeId::I8 | TypeId::U8) {
            Self::push_scalar(base_offset, 1, CFieldKind::Int, out);
            return;
        }
        if matches!(ty, TypeId::I16 | TypeId::U16) {
            Self::push_scalar(base_offset, 2, CFieldKind::Int, out);
            return;
        }
        if matches!(ty, TypeId::I32 | TypeId::U32 | TypeId::CHAR | TypeId::ORDERING) {
            Self::push_scalar(base_offset, 4, CFieldKind::Int, out);
            return;
        }
        if matches!(ty, TypeId::I64 | TypeId::U64 | TypeId::ISIZE | TypeId::USIZE) {
            Self::push_scalar(base_offset, 8, CFieldKind::Int, out);
            return;
        }
        if let Some((_, w)) = ty.atomic_info() {
            Self::push_scalar(base_offset, w.min(8), CFieldKind::Int, out);
            return;
        }
        if let Some(tidx) = ty.tuple_idx() {
            if let Some(tlayout) = resolve_tuple_layout(self.table, self.all_modules, tidx, depth) {
                for elem in &tlayout.elems {
                    self.append_fields(
                        elem.ty,
                        base_offset.saturating_add(elem.offset_bytes),
                        depth + 1,
                        out,
                    );
                }
            }
            return;
        }
        match ty.classify() {
            TypeKind::Struct(sidx) => match self.plan_struct(sidx, depth) {
                None => Self::push_scalar(base_offset, 4, CFieldKind::Int, out),
                Some(StructCPlan::Empty) => {}
                Some(StructCPlan::Transparent(inner)) => {
                    self.append_fields(inner, base_offset, depth + 1, out);
                }
                Some(StructCPlan::Aggregate { fields, .. }) => {
                    for (fty, off) in fields {
                        self.append_fields(
                            fty,
                            base_offset.saturating_add(off),
                            depth + 1,
                            out,
                        );
                    }
                }
            },
            TypeKind::Union(uidx) => {
                if let Some(udef) = self.table.cold.union_def(uidx) {
                    for f in &udef.fields {
                        self.append_fields(f.ty, base_offset, depth + 1, out);
                    }
                }
            }
            TypeKind::Enum(eidx) => {
                let layout = self.enum_layout(eidx, depth);
                if layout.size > 0 {
                    Self::push_int_chunks(base_offset, layout.size, out);
                }
            }
            TypeKind::Array(elem, len) => {
                let elem_sz = self.type_layout(elem, depth + 1).size;
                if elem_sz > 0 {
                    for idx in 0..len as u32 {
                        self.append_fields(
                            elem,
                            base_offset.saturating_add(idx.saturating_mul(elem_sz)),
                            depth + 1,
                            out,
                        );
                    }
                }
            }
            TypeKind::ArrayI32(len) => {
                for idx in 0..len as u32 {
                    Self::push_scalar(
                        base_offset.saturating_add(idx.saturating_mul(4)),
                        4,
                        CFieldKind::Int,
                        out,
                    );
                }
            }
            _ => Self::push_scalar(base_offset, 4, CFieldKind::Int, out),
        }
    }
}
