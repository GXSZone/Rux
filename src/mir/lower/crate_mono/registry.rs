//! Upstream crate registry, signature hashing, and lightweight AST type inference helpers.

use crate::core::cold_meta::AstColdMeta;
use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{AstTable, ExprView};
use crate::core::pod_pool::PodPool;
use crate::core::rmeta::CrateMetadataBlob;
use crate::core::{BorrowKind, ExprId, SymbolId, TypeId, TypeKind};
use std::collections::{HashMap, HashSet};

/// Decoded upstream crate metadata together with its lossless `PodPool` and `AstColdMeta`.
#[derive(Debug, Clone)]
pub struct UpstreamCrateUnit {
    pub blob: CrateMetadataBlob,
    pub pod: PodPool,
    pub cold: AstColdMeta,
}

impl UpstreamCrateUnit {
    /// Decodes `ruxast_bytes` and `cold_bytes` from a [`CrateMetadataBlob`].
    pub fn from_blob(blob: CrateMetadataBlob) -> Result<Self, String> {
        let pod = if blob.ruxast_bytes.is_empty() {
            PodPool::default()
        } else {
            PodPool::decode_ruxast_full_snapshot(&blob.ruxast_bytes)?
        };
        let cold = if blob.cold_bytes.is_empty() {
            AstColdMeta::new()
        } else {
            AstColdMeta::decode_snapshot(&blob.cold_bytes)?
        };
        Ok(Self { blob, pod, cold })
    }

    /// Constructs a unit from pre-decoded parts.
    pub fn from_parts(blob: CrateMetadataBlob, pod: PodPool, cold: AstColdMeta) -> Self {
        Self { blob, pod, cold }
    }
}

/// Registry of decoded upstream crates used during cross-crate monomorphization.
#[derive(Debug, Default, Clone)]
pub struct ExternCrateRegistry {
    units: Vec<UpstreamCrateUnit>,
    by_name: HashMap<String, usize>,
}

impl ExternCrateRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a registry by decoding all `blobs`.
    pub fn from_blobs(blobs: &[CrateMetadataBlob]) -> Result<Self, String> {
        let mut reg = Self::new();
        for blob in blobs {
            reg.register_blob(blob.clone())?;
        }
        Ok(reg)
    }

    pub fn register_blob(&mut self, blob: CrateMetadataBlob) -> Result<(), String> {
        self.register_unit(UpstreamCrateUnit::from_blob(blob)?);
        Ok(())
    }

    pub fn register_unit(&mut self, unit: UpstreamCrateUnit) {
        let name = unit.blob.crate_name.clone();
        if let Some(&idx) = self.by_name.get(&name) {
            self.units[idx] = unit;
        } else {
            let idx = self.units.len();
            self.by_name.insert(name, idx);
            self.units.push(unit);
        }
    }

    #[inline]
    pub fn get(&self, crate_name: &str) -> Option<&UpstreamCrateUnit> {
        self.by_name.get(crate_name).and_then(|&i| self.units.get(i))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.units.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// Collects all qualified upstream function names across registered crates.
    pub(super) fn collect_upstream_fn_names(&self) -> HashSet<String> {
        self.units
            .iter()
            .flat_map(|u| {
                u.blob
                    .functions
                    .iter()
                    .map(|f| qual_name(&u.blob.crate_name, up_sym(&u.blob, f.name)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}

/// Explicit request to monomorphize a specific upstream generic or `#[inline]` item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonoInstantiationRequest {
    pub crate_name: String,
    pub item_name: String,
    pub concrete_type_args: Vec<TypeId>,
}

pub(super) fn up_sym(blob: &CrateMetadataBlob, sym: SymbolId) -> &str {
    if sym == SymbolId::NONE {
        return "";
    }
    blob.symbols
        .get(sym.0 as usize)
        .map(String::as_str)
        .unwrap_or("")
}

pub(super) fn qual_name(crate_name: &str, raw: &str) -> String {
    let pfx = format!("{}::", crate_name);
    if raw.starts_with(&pfx) {
        raw.to_string()
    } else {
        format!("{}{}", pfx, raw)
    }
}

pub(super) fn format_canonical_type(table: &AstTable, ty: TypeId, depth: usize) -> String {
    if depth >= 16 {
        return "?".to_string();
    }
    if let Some(bk) = ty.borrow_kind() {
        let inner = ty.strip_one_ref();
        if inner != ty {
            let pfx = if bk == BorrowKind::Mutable {
                "&mut "
            } else {
                "&"
            };
            return format!("{}{}", pfx, format_canonical_type(table, inner, depth + 1));
        }
    }
    if let Some((inner, mutable)) = ty.strip_one_raw_ptr() {
        let pfx = if mutable { "*mut " } else { "*const " };
        return format!("{}{}", pfx, format_canonical_type(table, inner, depth + 1));
    }
    if let Some(tidx) = ty.tuple_idx() {
        if let Some(meta) = table.cold.tuple_meta(tidx) {
            let parts: Vec<String> = meta
                .elem_types
                .iter()
                .map(|&e| format_canonical_type(table, e, depth + 1))
                .collect();
            return format!("({})", parts.join(","));
        }
    }
    match ty.classify() {
        TypeKind::Struct(idx) => table
            .structs
            .get(idx)
            .map(|s| table.symbols.resolve(s.name).to_string())
            .unwrap_or_else(|| format!("struct#{}", idx)),
        TypeKind::Enum(idx) => table
            .enums
            .get(idx)
            .map(|e| table.symbols.resolve(e.name).to_string())
            .unwrap_or_else(|| format!("enum#{}", idx)),
        TypeKind::Union(idx) => table
            .cold
            .union_def(idx)
            .map(|u| table.symbols.resolve(u.name).to_string())
            .unwrap_or_else(|| format!("union#{}", idx)),
        TypeKind::Vec(e) => format!("Vec<{}>", format_canonical_type(table, e, depth + 1)),
        TypeKind::Map(k, v) => format!(
            "Map<{},{}>",
            format_canonical_type(table, k, depth + 1),
            format_canonical_type(table, v, depth + 1)
        ),
        TypeKind::ArrayI32(n) => format!("[i32;{}]", n),
        TypeKind::Array(e, n) => format!("[{};{}]", format_canonical_type(table, e, depth + 1), n),
        TypeKind::RawPtr { inner, mutable } => format!(
            "{}{}",
            if mutable { "*mut " } else { "*const " },
            format_canonical_type(table, inner, depth + 1)
        ),
        TypeKind::Primitive(lbl) => lbl.to_string(),
    }
}

/// Computes a deterministic 64-bit signature hash across crate, item, concrete type args, and signature.
pub fn compute_mono_sig_hash(
    crate_name: &str,
    item_name: &str,
    param_tys: &[TypeId],
    ret_ty: TypeId,
    type_args: &[TypeId],
    table: &AstTable,
) -> u64 {
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(b"MONO1\0");
    buf.extend_from_slice(crate_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(item_name.as_bytes());
    buf.push(1);
    for &t in type_args {
        buf.extend_from_slice(format_canonical_type(table, t, 0).as_bytes());
        buf.push(b',');
    }
    buf.push(2);
    for &p in param_tys {
        buf.extend_from_slice(format_canonical_type(table, p, 0).as_bytes());
        buf.push(b',');
    }
    buf.push(3);
    buf.extend_from_slice(format_canonical_type(table, ret_ty, 0).as_bytes());
    fnv1a_64(&buf)
}

fn apply_borrow_for_mono_arg(inner: TypeId, kind: BorrowKind) -> TypeId {
    if inner == TypeId::UNKNOWN {
        return TypeId::UNKNOWN;
    }
    if kind == BorrowKind::Mutable
        || (!matches!(
            inner.classify(),
            TypeKind::Vec(_)
                | TypeKind::Map(_, _)
                | TypeKind::Struct(_)
                | TypeKind::Enum(_)
                | TypeKind::ArrayI32(_)
                | TypeKind::Array(_, _)
        ) && inner != TypeId::STRING)
    {
        TypeId::ref_of_elem(inner, kind)
    } else {
        inner
    }
}

pub(super) fn infer_expr_ty_in(
    table: &AstTable,
    vars: &HashMap<SymbolId, TypeId>,
    eid: ExprId,
    depth: usize,
) -> TypeId {
    if eid == ExprId::NONE || depth >= 16 {
        return TypeId::UNKNOWN;
    }
    let Some((view, _)) = table.pod.expr_node(eid) else {
        return TypeId::UNKNOWN;
    };
    match view {
        ExprView::IntLit(_) => TypeId::I32,
        ExprView::BoolLit(_) => TypeId::BOOL,
        ExprView::StrLit(_) => TypeId::STR,
        ExprView::ByteStrLit(_) => TypeId::BYTES,
        ExprView::Int64Lit { is_unsigned, .. } => {
            if is_unsigned {
                TypeId::U64
            } else {
                TypeId::I64
            }
        }
        ExprView::FloatLit { is_f64, .. } => {
            if is_f64 {
                TypeId::F64
            } else {
                TypeId::F32
            }
        }
        ExprView::Var(s) => vars.get(&s).copied().unwrap_or(TypeId::UNKNOWN),
        ExprView::Borrow { kind, target } => {
            let inner = vars.get(&target).copied().unwrap_or(TypeId::UNKNOWN);
            apply_borrow_for_mono_arg(inner, kind)
        }
        ExprView::BorrowField { kind, base, field } => {
            let bty = vars
                .get(&base)
                .copied()
                .unwrap_or(TypeId::UNKNOWN)
                .strip_ref();
            let fty = match bty.classify() {
                TypeKind::Struct(sidx) => table
                    .structs
                    .get(sidx)
                    .and_then(|s| s.fields.iter().find(|f| f.name == field))
                    .map(|f| f.ty)
                    .unwrap_or(TypeId::UNKNOWN),
                _ => TypeId::UNKNOWN,
            };
            apply_borrow_for_mono_arg(fty, kind)
        }
        ExprView::FieldAccess { base, field } => {
            let bty = infer_expr_ty_in(table, vars, base, depth + 1).strip_ref();
            match bty.classify() {
                TypeKind::Struct(sidx) => table
                    .structs
                    .get(sidx)
                    .and_then(|s| s.fields.iter().find(|f| f.name == field))
                    .map(|f| f.ty)
                    .unwrap_or(TypeId::UNKNOWN),
                _ => TypeId::UNKNOWN,
            }
        }
        ExprView::Deref(inner) => {
            let it = infer_expr_ty_in(table, vars, inner, depth + 1);
            if let Some((pt, _)) = it.strip_one_raw_ptr() {
                pt
            } else {
                it.strip_one_ref()
            }
        }
        ExprView::UnsafeBlock(inner) => infer_expr_ty_in(table, vars, inner, depth + 1),
        ExprView::Call { callee, .. } => table
            .functions
            .iter()
            .find(|f| f.name == callee)
            .map(|f| f.return_ty)
            .or_else(|| {
                table
                    .cold
                    .pools()
                    .ext
                    .view()
                    .extern_fns
                    .iter()
                    .find(|ef| ef.local_name == callee)
                    .map(|ef| ef.return_ty)
            })
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::Cast { ty, .. } | ExprView::Transmute { target_ty: ty, .. } => ty,
        ExprView::StructInit { struct_name, .. } => table
            .structs
            .iter()
            .position(|s| s.name == struct_name)
            .map(|i| TypeId::struct_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::EnumInit { enum_name, .. } => table
            .enums
            .iter()
            .position(|e| e.name == enum_name)
            .map(|i| TypeId::enum_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN),
        ExprView::Binary { lhs, .. } => infer_expr_ty_in(table, vars, lhs, depth + 1),
        ExprView::Block { tail, .. } => infer_expr_ty_in(table, vars, tail, depth + 1),
        _ => TypeId::UNKNOWN,
    }
}

pub(super) fn infer_call_arg_types_in(table: &AstTable, args: &[ExprId]) -> Vec<TypeId> {
    let empty = HashMap::new();
    args.iter()
        .map(|&e| {
            let t = infer_expr_ty_in(table, &empty, e, 0);
            if t == TypeId::UNKNOWN {
                TypeId::I32
            } else {
                t
            }
        })
        .collect()
}

pub(super) fn build_alias_map(table: &AstTable) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for imp in &table.imports {
        if let Some(item) = imp.item_name {
            let mod_s = table.symbols.resolve(imp.module_name);
            let it_s = table.symbols.resolve(item);
            if !it_s.contains("::") {
                map.insert(it_s.to_string(), format!("{}::{}", mod_s, it_s));
            }
        }
    }
    map
}
