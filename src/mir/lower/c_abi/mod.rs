//! MIR C-ABI classification, metadata construction, and marshaling helpers.

pub(in crate::mir) mod marshaler;

use crate::core::c_abi::{classify_c_abi, CAbiSignature, CFieldDesc, CFieldKind, CTypeLayout};
use crate::core::cold_meta::ColdReprTarget;
use crate::core::ext_meta::{ExternAbi, ExternFnDecl, FnExportMeta};
use crate::core::layout::{FieldLayoutInput, LayoutEngine, LayoutOptions, ReprKind};
use crate::core::pod_ast::{AstTable, FunctionDef};
use crate::core::{TargetTriple, TypeId, TypeKind};
use crate::mir::agg_help::{resolve_mir_type, resolve_tuple_layout, ty_byte_width_and_signed};
use crate::mir::b2_meta::{find_extern_fn_decl, fn_ptr_sig_for_ty};
use crate::mir::ir::MirExternImport;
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
        table
            .cold
            .ext
            .cfg_env
            .as_ref()
            .map(|c| c.target)
            .unwrap_or_else(TargetTriple::host)
    }

    pub(in crate::mir) fn resolve_target_from_program(modules: &[(String, AstTable)]) -> TargetTriple {
        modules
            .iter()
            .find_map(|(_, t)| t.cold.ext.cfg_env.as_ref().map(|c| c.target))
            .unwrap_or_else(TargetTriple::host)
    }

    pub(in crate::mir) fn intern_sig(&mut self, sig: CAbiSignature) -> u32 {
        intern_sig_in(&mut self.c_abi_sigs, sig)
    }

    pub(in crate::mir) fn ensure_extern_import(
        &mut self,
        decl_table: &AstTable,
        all_modules: &[(String, AstTable)],
        decl: &ExternFnDecl,
    ) -> (u16, u32) {
        ensure_extern_import_in(
            self.target,
            &mut self.extern_imports,
            &mut self.c_abi_sigs,
            decl_table,
            all_modules,
            decl,
        )
    }

    pub(in crate::mir) fn prepopulate_module(
        &mut self,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
    ) {
        if table.cold.ext.extern_fns.is_empty() {
            return;
        }
        for decl in &table.cold.ext.extern_fns {
            let _ = self.ensure_extern_import(table, all_modules, decl);
        }
    }

    pub(in crate::mir) fn preregister_module_c_fns(
        &mut self,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
        prefix: Option<&str>,
    ) {
        if table.cold.ext.fn_exports.is_empty() {
            return;
        }
        for (raw_idx, func) in table.functions.iter().enumerate() {
            if func.is_generic {
                continue;
            }
            if let Some(meta) = find_fn_export_meta(table, raw_idx) {
                if meta.abi.is_c_abi() {
                    let (sig_idx_opt, _) =
                        self.export_metadata_for_fn(table, all_modules, func, Some(raw_idx));
                    if let Some(sig_idx) = sig_idx_opt {
                        let sym = mir_fn_symbol_name(table, prefix, func);
                        self.local_c_fns.push((sym, sig_idx));
                    }
                }
            }
        }
    }

    pub(in crate::mir) fn export_metadata_for_fn(
        &mut self,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
        func: &FunctionDef,
        fn_idx: Option<usize>,
    ) -> (Option<u32>, Option<String>) {
        export_metadata_in(self.target, &mut self.c_abi_sigs, table, all_modules, func, fn_idx)
    }

    pub(in crate::mir) fn classify_fn_ptr_call(
        &mut self,
        table: &AstTable,
        all_modules: &[(String, AstTable)],
        fn_ptr_ty: TypeId,
    ) -> Option<(ExternAbi, Vec<TypeId>, TypeId, CAbiSignature, u32)> {
        classify_fn_ptr_call_in(self.target, &mut self.c_abi_sigs, table, all_modules, fn_ptr_ty)
    }
}

pub(in crate::mir) fn find_fn_export_meta(table: &AstTable, fn_idx: usize) -> Option<&FnExportMeta> {
    table
        .cold
        .ext
        .fn_exports
        .iter()
        .find(|m| m.fn_idx as usize == fn_idx)
}

pub(in crate::mir) fn find_ast_fn_index(table: &AstTable, func: &FunctionDef) -> Option<usize> {
    table
        .functions
        .iter()
        .position(|f| std::ptr::eq(f, func))
        .or_else(|| {
            table
                .functions
                .iter()
                .position(|f| f.name == func.name && f.stmt_start == func.stmt_start)
        })
}

pub(in crate::mir) fn mir_fn_symbol_name(
    table: &AstTable,
    prefix: Option<&str>,
    func: &FunctionDef,
) -> String {
    let raw = table.symbols.resolve(func.name);
    match prefix {
        Some(pfx) if !raw.contains("::") => format!("{pfx}::{raw}"),
        _ => raw.to_string(),
    }
}

    pub(in crate::mir) fn intern_sig_in(sigs: &mut Vec<CAbiSignature>, sig: CAbiSignature) -> u32 {
    if let Some(pos) = sigs.iter().position(|existing| *existing == sig) {
        return pos as u32;
    }
    let idx = sigs.len() as u32;
    sigs.push(sig);
    idx
}

pub(in crate::mir) fn ensure_extern_import_in(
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

pub(in crate::mir) fn classify_fn_ptr_call_in(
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
    let params = sig_def.params.clone();
    let ret = sig_def.ret;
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

pub(in crate::mir) fn export_metadata_in(
    target: TargetTriple,
    sigs: &mut Vec<CAbiSignature>,
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    func: &FunctionDef,
    fn_idx: Option<usize>,
) -> (Option<u32>, Option<String>) {
    if table.cold.ext.fn_exports.is_empty() {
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

pub(in crate::mir) fn classify_fn_signature(
    target: TargetTriple,
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    abi: ExternAbi,
    param_tys: &[TypeId],
    ret_ty: TypeId,
    is_variadic: bool,
) -> CAbiSignature {
    let param_layouts: Vec<CTypeLayout> = param_tys
        .iter()
        .map(|&ty| type_to_c_layout(table, all_modules, ty, 0))
        .collect();
    let ret_layout = type_to_c_layout(table, all_modules, ret_ty, 0);
    classify_c_abi(abi, target, &param_layouts, ret_layout, is_variadic)
}

pub(in crate::mir) fn type_to_c_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
    depth: usize,
) -> CTypeLayout {
    if depth > 16 {
        return CTypeLayout::void();
    }
    let ty = resolve_mir_type(table, ty);
    if ty.is_dyn_fat_ptr() {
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
    if matches!(ty, TypeId::STR | TypeId::BYTES) {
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
    if let Some((_, w)) = ty.atomic_info() {
        return CTypeLayout::scalar_int(w as u32, w as u32);
    }
    if let Some(tidx) = ty.tuple_idx() {
        if let Some(tlayout) = resolve_tuple_layout(table, all_modules, tidx, depth) {
            if tlayout.size_bytes == 0 {
                return CTypeLayout::void();
            }
            let mut fields = Vec::new();
            if tlayout.size_bytes <= 32 {
                for elem in &tlayout.elems {
                    append_c_fields(
                        table,
                        all_modules,
                        elem.ty,
                        elem.offset_bytes,
                        depth + 1,
                        &mut fields,
                    );
                }
            }
            return CTypeLayout::aggregate(tlayout.size_bytes, tlayout.align_bytes, &fields);
        }
    }
    match ty.classify() {
        TypeKind::Struct(sidx) => struct_c_layout(table, all_modules, sidx, depth),
        TypeKind::Union(uidx) => union_c_layout(table, all_modules, uidx, depth),
        TypeKind::Enum(eidx) => enum_c_layout(table, all_modules, eidx, depth),
        TypeKind::Array(elem, len) => array_c_layout(table, all_modules, elem, len as u32, depth),
        TypeKind::ArrayI32(len) => array_c_layout(table, all_modules, TypeId::I32, len as u32, depth),
        _ => CTypeLayout::scalar_int(4, 4),
    }
}

fn c_size_align(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
    depth: usize,
) -> (u32, u32) {
    let l = type_to_c_layout(table, all_modules, ty, depth + 1);
    (l.size, l.align.max(1))
}

fn struct_c_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    sidx: usize,
    depth: usize,
) -> CTypeLayout {
    let Some(sdef) = table.structs.get(sidx) else {
        return CTypeLayout::scalar_int(4, 4);
    };
    let repr = table.cold.repr(ColdReprTarget::Struct(sidx));
    let mut inputs = Vec::with_capacity(sdef.fields.len());
    for f in &sdef.fields {
        let (sz, al) = c_size_align(table, all_modules, f.ty, depth + 1);
        inputs.push(FieldLayoutInput::new(f.ty, sz, al));
    }
    if repr.kind == ReprKind::Transparent {
        if let Some(pos) = inputs.iter().position(|inp| inp.size_bytes > 0) {
            return type_to_c_layout(table, all_modules, sdef.fields[pos].ty, depth + 1);
        }
        return CTypeLayout::void();
    }
    let opts = LayoutOptions {
        preserve_decl_order: repr.kind == ReprKind::C,
    };
    let Ok(computed) = LayoutEngine::compute_struct_layout(repr, &inputs, opts) else {
        return CTypeLayout::void();
    };
    if computed.size_bytes == 0 {
        return CTypeLayout::void();
    }
    let mut fields = Vec::new();
    if computed.size_bytes <= 32 {
        for (i, f) in sdef.fields.iter().enumerate() {
            let off = computed.field_offsets.get(i).copied().unwrap_or(0);
            append_c_fields(table, all_modules, f.ty, off, depth + 1, &mut fields);
        }
    }
    CTypeLayout::aggregate(computed.size_bytes, computed.align_bytes.max(1), &fields)
}

fn union_c_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    uidx: usize,
    depth: usize,
) -> CTypeLayout {
    let Some(udef) = table.cold.union_def(uidx) else {
        return CTypeLayout::scalar_int(8, 8);
    };
    let mut inputs = Vec::with_capacity(udef.fields.len());
    for f in &udef.fields {
        let (sz, al) = c_size_align(table, all_modules, f.ty, depth + 1);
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
            append_c_fields(table, all_modules, f.ty, 0, depth + 1, &mut fields);
        }
    }
    CTypeLayout::aggregate(computed.size_bytes, computed.align_bytes.max(1), &fields)
}

fn enum_c_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    eidx: usize,
    depth: usize,
) -> CTypeLayout {
    let Some(edef) = table.enums.get(eidx) else {
        return CTypeLayout::scalar_int(4, 4);
    };
    let repr = table.cold.repr(ColdReprTarget::Enum(eidx));
    let mut var_inputs = Vec::with_capacity(edef.variants.len());
    for v in &edef.variants {
        let mut fields = Vec::with_capacity(v.payload_types.len());
        for &pty in &v.payload_types {
            let (sz, al) = c_size_align(table, all_modules, pty, depth + 1);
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
        let mut off = 0u32;
        while off < computed.size_bytes {
            let chunk = (computed.size_bytes - off).min(8) as u8;
            fields.push(CFieldDesc {
                offset: off as u8,
                size: chunk,
                kind: CFieldKind::Int,
            });
            off += chunk as u32;
        }
    }
    CTypeLayout::aggregate(computed.size_bytes, computed.align_bytes.max(1), &fields)
}

fn array_c_layout(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    elem: TypeId,
    len: u32,
    depth: usize,
) -> CTypeLayout {
    if len == 0 {
        return CTypeLayout::void();
    }
    let elem_layout = type_to_c_layout(table, all_modules, elem, depth + 1);
    if elem_layout.size == 0 {
        return CTypeLayout::void();
    }
    let total_size = elem_layout.size.saturating_mul(len);
    let align = elem_layout.align.max(1);
    let mut fields = Vec::new();
    if total_size <= 32 {
        for idx in 0..len {
            let off = idx.saturating_mul(elem_layout.size);
            append_c_fields(table, all_modules, elem, off, depth + 1, &mut fields);
        }
    }
    CTypeLayout::aggregate(total_size, align, &fields)
}

fn append_c_fields(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ty: TypeId,
    base_offset: u32,
    depth: usize,
    out: &mut Vec<CFieldDesc>,
) {
    if depth > 16 || base_offset >= 32 {
        return;
    }
    let ty = resolve_mir_type(table, ty);
    let layout = type_to_c_layout(table, all_modules, ty, depth);
    if layout.size == 0 {
        return;
    }
    if !layout.is_aggregate {
        if let Ok(off) = u8::try_from(base_offset) {
            let kind = if layout.is_fp {
                if layout.size == 8 {
                    CFieldKind::F64
                } else {
                    CFieldKind::F32
                }
            } else {
                CFieldKind::Int
            };
            out.push(CFieldDesc {
                offset: off,
                size: layout.size.min(8) as u8,
                kind,
            });
        }
        return;
    }
    for &f in &layout.fields {
        let abs = base_offset.saturating_add(f.offset as u32);
        if abs < 32 {
            out.push(CFieldDesc {
                offset: abs as u8,
                size: f.size,
                kind: f.kind,
            });
        }
    }
}

pub(in crate::mir) fn c_ret_flags_for_ty(
    table: &AstTable,
    all_modules: &[(String, AstTable)],
    ret_ty: TypeId,
    ret_class: crate::core::c_abi::CAbiArgClass,
) -> u8 {
    use crate::core::c_abi::CAbiArgClass;
    use crate::mir::ir::CallArgEntry;
    let rty = resolve_mir_type(table, ret_ty).strip_ref();
    if matches!(
        rty,
        TypeId::UNIT | TypeId::NEVER | TypeId::UNKNOWN
    ) || matches!(ret_class, CAbiArgClass::Ignore)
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
            if bytes > 4 || rty.is_64bit_int() || ty_byte_width_and_signed(rty).is_some_and(|(w, _)| w > 4) {
                CallArgEntry::IS_WIDE64
            } else {
                0
            }
        }
        _ => 0,
    }
}
