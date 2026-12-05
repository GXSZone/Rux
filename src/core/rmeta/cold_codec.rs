//! Lossless `.rmeta` snapshot codec owned directly inside `AstColdMeta`.
//!
//! Isolated from `cold_meta.rs` as a private child module so all cold pools remain
//! encapsulated with zero field-leak lint warnings and compact source length (`< 1,100` lines).

use crate::core::cold_meta::{
    AssocBindingSpec, AssocProjMeta, AssocTypeSpec, AsyncMachineMeta, AsyncSuspendVarSpec,
    AstColdMeta, CaptureMode, ClosureCaptureSpec, ClosureFnKind, ClosureMeta, DynCallMeta,
    DynTraitSpec, ExportedGenericImpl, ExportedGenericTemplate, FnPtrSig, FnTraitBoundsMeta,
    GenericParamKind, GenericParamSpec, ImplTraitBoundsMeta, InlineHint, LangItem, ProcMacroKind,
    ProcMacroMeta, TraitBoundSpec, TraitDefExt, TraitImplExt, TraitMethodSig, TupleMeta, UnionDef,
    VTableMeta, WherePredicateSpec,
};
use crate::core::ext_meta::{
    AstExtMeta, CrateType, ExternAbi, ExternFnDecl, ExternLinkLib, ExternStaticDecl, FnExportMeta,
    LinkLibKind, StdModuleMask, StdTierMode,
};
use crate::core::layout::{ReprInt, ReprKind, ReprSpec};
use crate::core::{BorrowKind, Span, StructFieldDef, SymbolId, TypeId};
use std::collections::HashMap;

pub(in crate::core) struct BinW {
    pub(in crate::core) buf: Vec<u8>,
}

impl BinW {
    pub(in crate::core) fn new() -> Self {
        Self { buf: Vec::with_capacity(512) }
    }
    pub(in crate::core) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub(in crate::core) fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }
    pub(in crate::core) fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub(in crate::core) fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub(in crate::core) fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub(in crate::core) fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub(in crate::core) fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
    pub(in crate::core) fn span(&mut self, sp: Span) {
        self.u32(sp.start);
        self.u32(sp.end);
    }
    pub(in crate::core) fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u32(x);
            }
            None => self.u8(0),
        }
    }
    pub(in crate::core) fn slice<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.u32(items.len() as u32);
        for item in items {
            f(self, item);
        }
    }
}

pub(in crate::core) struct BinR<'a> {
    raw: &'a [u8],
    pos: usize,
}

impl<'a> BinR<'a> {
    pub(in crate::core) fn new(raw: &'a [u8]) -> Self {
        Self { raw, pos: 0 }
    }

    #[inline]
    pub(in crate::core) fn remaining(&self) -> usize {
        self.raw.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "Binary cursor overflow in .rmeta".to_string())?;
        if end > self.raw.len() {
            return Err("Unexpected EOF decoding .rmeta payload".into());
        }
        let s = &self.raw[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    pub(in crate::core) fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    pub(in crate::core) fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }
    pub(in crate::core) fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    pub(in crate::core) fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub(in crate::core) fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub(in crate::core) fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    pub(in crate::core) fn str(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).map_err(|_| "Invalid UTF-8 string in .rmeta".to_string())
    }
    pub(in crate::core) fn span(&mut self) -> Result<Span, String> {
        Ok(Span { start: self.u32()?, end: self.u32()? })
    }
    pub(in crate::core) fn opt_u32(&mut self) -> Result<Option<u32>, String> {
        if self.u8()? != 0 {
            Ok(Some(self.u32()?))
        } else {
            Ok(None)
        }
    }
    pub(in crate::core) fn vec<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let len = self.u32()? as usize;
        let mut out = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            out.push(f(self)?);
        }
        Ok(out)
    }
}

pub(in crate::core) fn write_borrow_opt(w: &mut BinW, b: Option<BorrowKind>) {
    w.u8(match b {
        None => 0,
        Some(BorrowKind::Shared) => 1,
        Some(BorrowKind::Mutable) => 2,
    });
}

pub(in crate::core) fn read_borrow_opt(r: &mut BinR<'_>) -> Result<Option<BorrowKind>, String> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(BorrowKind::Shared)),
        2 => Ok(Some(BorrowKind::Mutable)),
        v => Err(format!("Invalid BorrowKind tag {}", v)),
    }
}

fn write_repr(w: &mut BinW, repr: ReprSpec) {
    w.u8(match repr.kind {
        ReprKind::Rust => 0,
        ReprKind::C => 1,
        ReprKind::Transparent => 2,
    });
    w.opt_u32(repr.packed);
    w.opt_u32(repr.align);
    w.u8(match repr.int_repr {
        None => 0,
        Some(ReprInt::U8) => 1,
        Some(ReprInt::I8) => 2,
        Some(ReprInt::U16) => 3,
        Some(ReprInt::I16) => 4,
        Some(ReprInt::U32) => 5,
        Some(ReprInt::I32) => 6,
        Some(ReprInt::U64) => 7,
        Some(ReprInt::I64) => 8,
        Some(ReprInt::Usize) => 9,
        Some(ReprInt::Isize) => 10,
    });
}

fn read_repr(r: &mut BinR<'_>) -> Result<ReprSpec, String> {
    let kind = match r.u8()? {
        0 => ReprKind::Rust,
        1 => ReprKind::C,
        _ => ReprKind::Transparent,
    };
    let packed = r.opt_u32()?;
    let align = r.opt_u32()?;
    let int_repr = match r.u8()? {
        0 => None,
        1 => Some(ReprInt::U8),
        2 => Some(ReprInt::I8),
        3 => Some(ReprInt::U16),
        4 => Some(ReprInt::I16),
        5 => Some(ReprInt::U32),
        6 => Some(ReprInt::I32),
        7 => Some(ReprInt::U64),
        8 => Some(ReprInt::I64),
        9 => Some(ReprInt::Usize),
        10 => Some(ReprInt::Isize),
        v => return Err(format!("Invalid ReprInt tag {}", v)),
    };
    Ok(ReprSpec { kind, packed, align, int_repr })
}

pub(in crate::core) fn abi_from_u8(v: u8) -> ExternAbi {
    match v {
        1 => ExternAbi::C,
        2 => ExternAbi::System,
        3 => ExternAbi::CUnwind,
        4 => ExternAbi::Stdcall,
        _ => ExternAbi::Rust,
    }
}

fn write_trait_bound(w: &mut BinW, b: &TraitBoundSpec) {
    w.u32(b.trait_name.0);
    w.slice(&b.type_args, |w, t| w.u32(t.0));
    w.slice(&b.assoc_bindings, |w, ab| {
        w.u32(ab.name.0);
        w.u32(ab.ty.0);
        w.span(ab.span);
    });
    w.slice(&b.higher_ranked_lifetimes, |w, s| w.u32(s.0));
    w.bool(b.is_negative);
    w.bool(b.is_maybe);
    w.span(b.span);
}

fn read_trait_bound(r: &mut BinR<'_>) -> Result<TraitBoundSpec, String> {
    Ok(TraitBoundSpec {
        trait_name: SymbolId(r.u32()?),
        type_args: r.vec(|r| Ok(TypeId(r.u32()?)))?,
        assoc_bindings: r.vec(|r| {
            Ok(AssocBindingSpec {
                name: SymbolId(r.u32()?),
                ty: TypeId(r.u32()?),
                span: r.span()?,
            })
        })?,
        higher_ranked_lifetimes: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
        is_negative: r.bool()?,
        is_maybe: r.bool()?,
        span: r.span()?,
    })
}

fn write_gen_param(w: &mut BinW, g: &GenericParamSpec) {
    w.u32(g.name.0);
    w.u8(match g.kind {
        GenericParamKind::Type => 0,
        GenericParamKind::Lifetime => 1,
    });
    w.bool(g.is_maybe_unsized);
    w.slice(&g.bounds, write_trait_bound);
    w.opt_u32(g.default_ty.map(|t| t.0));
    w.span(g.span);
}

fn read_gen_param(r: &mut BinR<'_>) -> Result<GenericParamSpec, String> {
    Ok(GenericParamSpec {
        name: SymbolId(r.u32()?),
        kind: if r.u8()? == 0 {
            GenericParamKind::Type
        } else {
            GenericParamKind::Lifetime
        },
        is_maybe_unsized: r.bool()?,
        bounds: r.vec(read_trait_bound)?,
        default_ty: r.opt_u32()?.map(TypeId),
        span: r.span()?,
    })
}

fn write_where_pred(w: &mut BinW, p: &WherePredicateSpec) {
    w.u32(p.target_ty.0);
    w.u32(p.target_name.0);
    w.slice(&p.bounds, write_trait_bound);
    w.slice(&p.lifetime_bounds, |w, s| w.u32(s.0));
    w.slice(&p.hrtb_lifetimes, |w, s| w.u32(s.0));
    w.span(p.span);
}

fn read_where_pred(r: &mut BinR<'_>) -> Result<WherePredicateSpec, String> {
    Ok(WherePredicateSpec {
        target_ty: TypeId(r.u32()?),
        target_name: SymbolId(r.u32()?),
        bounds: r.vec(read_trait_bound)?,
        lifetime_bounds: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
        hrtb_lifetimes: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
        span: r.span()?,
    })
}

fn write_assoc_types(w: &mut BinW, list: &[AssocTypeSpec]) {
    w.slice(list, |w, a| {
        w.u32(a.name.0);
        w.slice(&a.generic_params, write_gen_param);
        w.slice(&a.bounds, write_trait_bound);
        w.slice(&a.where_clauses, write_where_pred);
        w.opt_u32(a.default_ty.map(|t| t.0));
        w.opt_u32(a.assigned_ty.map(|t| t.0));
        w.span(a.span);
    });
}

fn read_assoc_types(r: &mut BinR<'_>) -> Result<Vec<AssocTypeSpec>, String> {
    r.vec(|r| {
        Ok(AssocTypeSpec {
            name: SymbolId(r.u32()?),
            generic_params: r.vec(read_gen_param)?,
            bounds: r.vec(read_trait_bound)?,
            where_clauses: r.vec(read_where_pred)?,
            default_ty: r.opt_u32()?.map(TypeId),
            assigned_ty: r.opt_u32()?.map(TypeId),
            span: r.span()?,
        })
    })
}

fn lang_item_from_u8(v: u8) -> Result<LangItem, String> {
    match v {
        0 => Ok(LangItem::Sized),
        1 => Ok(LangItem::Copy),
        2 => Ok(LangItem::Clone),
        3 => Ok(LangItem::DropInPlace),
        4 => Ok(LangItem::Add),
        5 => Ok(LangItem::Sub),
        6 => Ok(LangItem::Mul),
        7 => Ok(LangItem::Div),
        8 => Ok(LangItem::Rem),
        9 => Ok(LangItem::Eq),
        10 => Ok(LangItem::PartialOrd),
        11 => Ok(LangItem::Index),
        12 => Ok(LangItem::IndexMut),
        13 => Ok(LangItem::Deref),
        14 => Ok(LangItem::DerefMut),
        15 => Ok(LangItem::Panic),
        16 => Ok(LangItem::PanicFmt),
        17 => Ok(LangItem::EhPersonality),
        18 => Ok(LangItem::Start),
        19 => Ok(LangItem::PhantomData),
        20 => Ok(LangItem::ManuallyDrop),
        _ => Err(format!("Invalid LangItem tag {}", v)),
    }
}

fn encode_ext_meta(ext: &AstExtMeta, w: &mut BinW) {
    w.u8(ext.crate_type.map_or(u8::MAX, |c| c as u8));
    w.u8(ext.std_mode.map_or(u8::MAX, |m| m as u8));
    w.u8(ext.std_mask.0);
    w.slice(&ext.link_libs, |w, lib| {
        w.str(&lib.name);
        w.u8(lib.kind as u8);
        w.slice(&lib.modifiers, |w, m| w.str(m));
    });
    w.slice(&ext.extern_fns, |w, f| {
        w.u32(f.local_name.0);
        w.str(&f.link_name);
        w.bool(f.lib_name.is_some());
        if let Some(ln) = &f.lib_name {
            w.str(ln);
        }
        w.u8(f.abi as u8);
        w.slice(&f.params, |w, t| w.u32(t.0));
        w.u32(f.return_ty.0);
        w.bool(f.is_variadic);
        w.bool(f.is_unsafe);
        w.span(f.span);
    });
    w.slice(&ext.extern_statics, |w, s| {
        w.u32(s.local_name.0);
        w.str(&s.link_name);
        w.u32(s.ty.0);
        w.bool(s.is_mut);
        w.span(s.span);
    });
    w.slice(&ext.fn_exports, |w, e| {
        w.u32(e.fn_idx);
        w.u8(e.abi as u8);
        w.bool(e.export_name.is_some());
        if let Some(n) = &e.export_name {
            w.str(n);
        }
        w.bool(e.no_mangle);
        w.bool(e.link_section.is_some());
        if let Some(ls) = &e.link_section {
            w.str(ls);
        }
    });
    w.slice(&ext.fn_ptr_abis, |w, &(i, abi, var)| {
        w.u32(i);
        w.u8(abi as u8);
        w.bool(var);
    });
}

fn decode_ext_meta(r: &mut BinR<'_>) -> Result<AstExtMeta, String> {
    let ct = match r.u8()? {
        0 => Some(CrateType::Bin),
        1 => Some(CrateType::Lib),
        2 => Some(CrateType::Rlib),
        3 => Some(CrateType::Dylib),
        4 => Some(CrateType::Cdylib),
        5 => Some(CrateType::Staticlib),
        6 => Some(CrateType::ProcMacro),
        _ => None,
    };
    let sm = match r.u8()? {
        0 => Some(StdTierMode::NoStd),
        1 => Some(StdTierMode::StdTiered),
        _ => None,
    };
    let mask = StdModuleMask(r.u8()?);
    let link_libs = r.vec(|r| {
        Ok(ExternLinkLib {
            name: r.str()?,
            kind: match r.u8()? {
                1 => LinkLibKind::Static,
                2 => LinkLibKind::Framework,
                _ => LinkLibKind::Dylib,
            },
            modifiers: r.vec(|r| r.str())?,
        })
    })?;
    let extern_fns = r.vec(|r| {
        Ok(ExternFnDecl {
            local_name: SymbolId(r.u32()?),
            link_name: r.str()?,
            lib_name: if r.bool()? { Some(r.str()?) } else { None },
            abi: abi_from_u8(r.u8()?),
            params: r.vec(|r| Ok(TypeId(r.u32()?)))?,
            return_ty: TypeId(r.u32()?),
            is_variadic: r.bool()?,
            is_unsafe: r.bool()?,
            span: r.span()?,
        })
    })?;
    let extern_statics = r.vec(|r| {
        Ok(ExternStaticDecl {
            local_name: SymbolId(r.u32()?),
            link_name: r.str()?,
            ty: TypeId(r.u32()?),
            is_mut: r.bool()?,
            span: r.span()?,
        })
    })?;
    let fn_exports = r.vec(|r| {
        Ok(FnExportMeta {
            fn_idx: r.u32()?,
            abi: abi_from_u8(r.u8()?),
            export_name: if r.bool()? { Some(r.str()?) } else { None },
            no_mangle: r.bool()?,
            link_section: if r.bool()? { Some(r.str()?) } else { None },
        })
    })?;
    let fn_ptr_abis = r.vec(|r| Ok((r.u32()?, abi_from_u8(r.u8()?), r.bool()?)))?;
    Ok(AstExtMeta {
        link_libs,
        extern_fns,
        extern_statics,
        fn_exports,
        fn_ptr_abis,
        cfg_env: None,
        crate_type: ct,
        std_mode: sm,
        std_mask: mask,
    })
}

impl AstColdMeta {
fn write_unions(w: &mut BinW, unions: &[UnionDef]) {
    w.slice(unions, |w, u| {
        w.u32(u.name.0);
        w.span(u.name_span);
        w.slice(&u.fields, |w, f| {
            w.u32(f.name.0);
            w.u32(f.ty.0);
            w.u32(f.offset_bytes);
            w.u32(f.slot_index);
            w.span(f.span);
        });
        w.u32(u.size_bytes);
        w.u32(u.align_bytes);
        w.u32(u.total_slots);
        write_repr(w, u.repr);
        w.span(u.span);
    });
}

fn write_lang_items(w: &mut BinW, lang_items: &HashMap<LangItem, SymbolId>) {
    let mut langs: Vec<_> = lang_items.iter().collect();
    langs.sort_by_key(|(k, _)| k.as_u8());
    w.u32(langs.len() as u32);
    for (k, &s) in langs {
        w.u8(k.as_u8());
        w.u32(s.0);
    }
}

fn write_trait_exts(w: &mut BinW, trait_exts: &[TraitDefExt]) {
    w.slice(trait_exts, |w, t| {
        w.u32(t.trait_idx);
        w.u32(t.name.0);
        w.slice(&t.generic_params, write_gen_param);
        w.slice(&t.super_traits, write_trait_bound);
        w.slice(&t.where_clauses, write_where_pred);
        write_assoc_types(w, &t.assoc_types);
        w.slice(&t.methods, |w, m| {
            w.u32(m.name.0);
            w.slice(&m.generic_params, write_gen_param);
            write_borrow_opt(w, m.receiver_borrow);
            w.bool(m.takes_self_value);
            w.slice(&m.param_names, |w, s| w.u32(s.0));
            w.slice(&m.param_types, |w, t| w.u32(t.0));
            w.u32(m.return_ty.0);
            w.slice(&m.where_clauses, write_where_pred);
            w.bool(m.default_body_tokens.is_some());
            if let Some(toks) = &m.default_body_tokens {
                w.str(toks);
            }
            w.bool(m.is_unsafe);
            w.span(m.span);
        });
        w.bool(t.is_unsafe);
        w.bool(t.is_auto);
        w.span(t.span);
    });
}

fn write_trait_impl_exts(w: &mut BinW, trait_impl_exts: &[TraitImplExt]) {
    w.slice(trait_impl_exts, |w, ti| {
        w.u32(ti.impl_idx);
        w.u32(ti.trait_name.0);
        w.slice(&ti.trait_args, |w, t| w.u32(t.0));
        w.u32(ti.target_ty.0);
        w.u32(ti.target_name.0);
        w.slice(&ti.generic_params, write_gen_param);
        w.slice(&ti.where_clauses, write_where_pred);
        write_assoc_types(w, &ti.assoc_types);
        w.bool(ti.is_negative);
        w.bool(ti.is_unsafe);
        w.span(ti.span);
    });
}

fn read_unions(r: &mut BinR<'_>) -> Result<Vec<UnionDef>, String> {
    r.vec(|r| {
        Ok(UnionDef {
            name: SymbolId(r.u32()?),
            name_span: r.span()?,
            fields: r.vec(|r| {
                Ok(StructFieldDef {
                    name: SymbolId(r.u32()?),
                    ty: TypeId(r.u32()?),
                    offset_bytes: r.u32()?,
                    slot_index: r.u32()?,
                    span: r.span()?,
                })
            })?,
            size_bytes: r.u32()?,
            align_bytes: r.u32()?,
            total_slots: r.u32()?,
            repr: read_repr(r)?,
            span: r.span()?,
        })
    })
}

fn read_lang_items(r: &mut BinR<'_>) -> Result<HashMap<LangItem, SymbolId>, String> {
    let lang_len = r.u32()? as usize;
    let mut map = HashMap::with_capacity(lang_len);
    for _ in 0..lang_len {
        let item = lang_item_from_u8(r.u8()?)?;
        map.insert(item, SymbolId(r.u32()?));
    }
    Ok(map)
}

fn read_trait_exts(r: &mut BinR<'_>) -> Result<Vec<TraitDefExt>, String> {
    r.vec(|r| {
        Ok(TraitDefExt {
            trait_idx: r.u32()?,
            name: SymbolId(r.u32()?),
            generic_params: r.vec(read_gen_param)?,
            super_traits: r.vec(read_trait_bound)?,
            where_clauses: r.vec(read_where_pred)?,
            assoc_types: read_assoc_types(r)?,
            methods: r.vec(|r| {
                Ok(TraitMethodSig {
                    name: SymbolId(r.u32()?),
                    generic_params: r.vec(read_gen_param)?,
                    receiver_borrow: read_borrow_opt(r)?,
                    takes_self_value: r.bool()?,
                    param_names: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                    param_types: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                    return_ty: TypeId(r.u32()?),
                    where_clauses: r.vec(read_where_pred)?,
                    default_body_tokens: if r.bool()? { Some(r.str()?) } else { None },
                    is_unsafe: r.bool()?,
                    span: r.span()?,
                })
            })?,
            is_unsafe: r.bool()?,
            is_auto: r.bool()?,
            span: r.span()?,
        })
    })
}

fn read_trait_impl_exts(r: &mut BinR<'_>) -> Result<Vec<TraitImplExt>, String> {
    r.vec(|r| {
        Ok(TraitImplExt {
            impl_idx: r.u32()?,
            trait_name: SymbolId(r.u32()?),
            trait_args: r.vec(|r| Ok(TypeId(r.u32()?)))?,
            target_ty: TypeId(r.u32()?),
            target_name: SymbolId(r.u32()?),
            generic_params: r.vec(read_gen_param)?,
            where_clauses: r.vec(read_where_pred)?,
            assoc_types: read_assoc_types(r)?,
            is_negative: r.bool()?,
            is_unsafe: r.bool()?,
            span: r.span()?,
        })
    })
}

fn read_assoc_projs(r: &mut BinR<'_>) -> Result<Vec<AssocProjMeta>, String> {
    r.vec(|r| {
        Ok(AssocProjMeta {
            self_ty: TypeId(r.u32()?),
            trait_name: r.opt_u32()?.map(SymbolId),
            trait_args: r.vec(|r| Ok(TypeId(r.u32()?)))?,
            assoc_name: SymbolId(r.u32()?),
            gat_args: r.vec(|r| Ok(TypeId(r.u32()?)))?,
            resolved_ty: r.opt_u32()?.map(TypeId),
            span: r.span()?,
        })
    })
}

    /// Losslessly encodes this [`AstColdMeta`] snapshot into `.rmeta` binary bytes.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        let mut w = BinW::new();
        w.slice(&self.float_consts, |w, &v| w.u64(v));
        w.slice(&self.attr_blobs, |w, &v| w.u64(v));
        w.slice(&self.struct_reprs, |w, &r| write_repr(w, r));
        w.slice(&self.enum_reprs, |w, &r| write_repr(w, r));
        Self::write_unions(&mut w, &self.unions);
        w.slice(&self.fn_is_unsafe, |w, &b| w.bool(b));
        w.u8(self.crate_flags);
        w.slice(&self.features, |w, f| w.str(f));
        Self::write_lang_items(&mut w, &self.lang_items);
        w.slice(&self.fn_inline_hints, |w, &h| w.u8(h.as_u8()));
        w.slice(&self.fn_is_cold, |w, &b| w.bool(b));
        w.slice(&self.fn_is_intrinsic, |w, &b| w.bool(b));
        Self::write_trait_exts(&mut w, &self.trait_exts);
        Self::write_trait_impl_exts(&mut w, &self.trait_impl_exts);
        w.slice(&self.assoc_projs, |w, ap| {
            w.u32(ap.self_ty.0);
            w.opt_u32(ap.trait_name.map(|s| s.0));
            w.slice(&ap.trait_args, |w, t| w.u32(t.0));
            w.u32(ap.assoc_name.0);
            w.slice(&ap.gat_args, |w, t| w.u32(t.0));
            w.opt_u32(ap.resolved_ty.map(|t| t.0));
            w.span(ap.span);
        });
        w.slice(&self.fn_trait_bounds, |w, fb| {
            w.u32(fb.fn_idx);
            w.slice(&fb.generic_params, write_gen_param);
            w.slice(&fb.where_clauses, write_where_pred);
            w.span(fb.span);
        });
        w.slice(&self.impl_trait_bounds, |w, ib| {
            w.slice(&ib.bounds, write_trait_bound);
            w.slice(&ib.lifetime_bounds, |w, s| w.u32(s.0));
            w.opt_u32(ib.resolved_ty.map(|t| t.0));
            w.bool(ib.is_return_position);
            w.span(ib.span);
        });
        w.slice(&self.tuples, |w, tp| {
            w.slice(&tp.elem_types, |w, t| w.u32(t.0));
            w.slice(&tp.elem_offsets, |w, &o| w.u32(o));
            w.u32(tp.size_bytes);
            w.u32(tp.align_bytes);
            w.bool(tp.is_copy);
            w.span(tp.span);
        });
        w.slice(&self.fn_ptrs, |w, fp| {
            w.slice(&fp.param_types, |w, t| w.u32(t.0));
            w.u32(fp.return_ty.0);
            w.bool(fp.is_unsafe);
            w.slice(&fp.hrtb_lifetimes, |w, s| w.u32(s.0));
            w.span(fp.span);
        });
        w.slice(&self.closures, |w, c| {
            w.u32(c.closure_idx);
            w.opt_u32(c.env_struct_idx.and_then(|v| u32::try_from(v).ok()));
            w.u32(c.env_struct_name.0);
            w.u8(c.fn_kind as u8);
            w.bool(c.is_move);
            w.bool(c.is_copy);
            w.slice(&c.param_names, |w, s| w.u32(s.0));
            w.slice(&c.param_types, |w, t| w.u32(t.0));
            w.u32(c.return_ty.0);
            w.slice(&c.captures, |w, cap| {
                w.u32(cap.name.0);
                w.u32(cap.ty.0);
                w.u8(cap.mode as u8);
                w.u32(cap.field_idx);
                w.span(cap.span);
            });
            w.u32(c.call_fn_name.0);
            w.u32(c.call_mut_fn_name.0);
            w.u32(c.call_once_fn_name.0);
            w.u32(c.fn_ptr_adapter_name.0);
            w.span(c.span);
        });
        w.slice(&self.dyn_traits, |w, dt| {
            w.u32(dt.trait_name.0);
            w.slice(&dt.trait_args, |w, t| w.u32(t.0));
            w.slice(&dt.assoc_bindings, |w, ab| {
                w.u32(ab.name.0);
                w.u32(ab.ty.0);
                w.span(ab.span);
            });
            w.slice(&dt.auto_bounds, |w, s| w.u32(s.0));
            w.opt_u32(dt.lifetime_bound.map(|s| s.0));
            w.span(dt.span);
        });
        w.slice(&self.vtable_specs, |w, vt| {
            w.str(&vt.symbol_name);
            w.u32(vt.concrete_ty.0);
            w.u32(vt.dyn_ty.0);
            w.u32(vt.trait_name.0);
            w.opt_u32(vt.drop_fn_name.map(|s| s.0));
            w.slice(&vt.method_fn_names, |w, s| w.u32(s.0));
            w.u32(vt.concrete_size);
            w.u32(vt.concrete_align);
            w.span(vt.span);
        });
        w.slice(&self.dyn_calls, |w, dc| {
            w.u32(dc.dyn_ty.0);
            w.u32(dc.trait_name.0);
            w.u32(dc.method_name.0);
            w.u16(dc.method_slot);
            w.u8(dc.receiver_borrow as u8);
            w.slice(&dc.param_types, |w, t| w.u32(t.0));
            w.u32(dc.return_ty.0);
            w.span(dc.span);
        });
        w.slice(&self.async_machines, |w, am| {
            w.u32(am.machine_idx);
            w.opt_u32(am.fn_idx);
            w.opt_u32(am.state_struct_idx.and_then(|v| u32::try_from(v).ok()));
            w.u32(am.state_struct_name.0);
            w.u32(am.poll_fn_name.0);
            w.opt_u32(am.poll_fn_idx);
            w.u32(am.output_ty.0);
            w.u16(am.suspend_count);
            w.bool(am.is_move);
            w.bool(am.is_send);
            w.slice(&am.suspend_vars, |w, sv| {
                w.u32(sv.name.0);
                w.u32(sv.ty.0);
                w.u16(sv.def_stage);
                w.u16(sv.last_use_stage);
                w.u32(sv.slot_offset);
                w.u32(sv.field_idx);
                w.span(sv.span);
            });
            w.span(am.span);
        });
        w.slice(&self.proc_macro_defs, |w, pm| {
            w.u8(pm.kind as u8);
            w.u32(pm.macro_name.0);
            w.u32(pm.fn_name.0);
            w.opt_u32(pm.fn_idx);
            w.slice(&pm.helper_attrs, |w, s| w.u32(s.0));
            w.span(pm.span);
        });
        encode_ext_meta(&self.ext, &mut w);
        w.slice(&self.generic_templates, |w, gt| {
            w.str(&gt.name);
            w.bool(gt.is_copy);
            w.bool(gt.is_enum);
            w.slice(&gt.type_params, |w, tp| w.str(tp));
            w.slice(&gt.body_tokens, |w, (is_id, lex)| {
                w.bool(*is_id);
                w.str(lex);
            });
            w.slice(&gt.impl_blocks, |w, imp| {
                w.bool(imp.trait_prefix.is_some());
                if let Some(tp) = &imp.trait_prefix {
                    w.str(tp);
                }
                w.slice(&imp.impl_type_params, |w, tp| w.str(tp));
                w.slice(&imp.body_tokens, |w, (is_id, lex)| {
                    w.bool(*is_id);
                    w.str(lex);
                });
            });
        });
        w.slice(&self.str_const_pool, |w, (s, v)| {
            w.u32(s.0);
            w.str(v);
        });
        w.buf
    }

    /// Decodes a binary snapshot created by [`AstColdMeta::encode_snapshot`].
    pub fn decode_snapshot(raw: &[u8]) -> Result<Self, String> {
        let mut r = BinR::new(raw);
        let mut cold = AstColdMeta::new();
        cold.float_consts = r.vec(|r| r.u64())?;
        cold.attr_blobs = r.vec(|r| r.u64())?;
        cold.struct_reprs = r.vec(read_repr)?;
        cold.enum_reprs = r.vec(read_repr)?;
        cold.unions = Self::read_unions(&mut r)?;
        cold.fn_is_unsafe = r.vec(|r| r.bool())?;
        cold.crate_flags = r.u8()?;
        cold.features = r.vec(|r| r.str())?;
        cold.lang_items = Self::read_lang_items(&mut r)?;
        cold.fn_inline_hints = r.vec(|r| match r.u8()? {
            0 => Ok(InlineHint::None),
            1 => Ok(InlineHint::Always),
            2 => Ok(InlineHint::Never),
            v => Err(format!("Invalid InlineHint tag {}", v)),
        })?;
        cold.fn_is_cold = r.vec(|r| r.bool())?;
        cold.fn_is_intrinsic = r.vec(|r| r.bool())?;
        cold.trait_exts = Self::read_trait_exts(&mut r)?;
        cold.trait_impl_exts = Self::read_trait_impl_exts(&mut r)?;
        cold.assoc_projs = Self::read_assoc_projs(&mut r)?;
        cold.fn_trait_bounds = r.vec(|r| {
            Ok(FnTraitBoundsMeta {
                fn_idx: r.u32()?,
                generic_params: r.vec(read_gen_param)?,
                where_clauses: r.vec(read_where_pred)?,
                span: r.span()?,
            })
        })?;
        cold.impl_trait_bounds = r.vec(|r| {
            Ok(ImplTraitBoundsMeta {
                bounds: r.vec(read_trait_bound)?,
                lifetime_bounds: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                resolved_ty: r.opt_u32()?.map(TypeId),
                is_return_position: r.bool()?,
                span: r.span()?,
            })
        })?;
        cold.tuples = r.vec(|r| {
            Ok(TupleMeta {
                elem_types: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                elem_offsets: r.vec(|r| r.u32())?,
                size_bytes: r.u32()?,
                align_bytes: r.u32()?,
                is_copy: r.bool()?,
                span: r.span()?,
            })
        })?;
        cold.fn_ptrs = r.vec(|r| {
            Ok(FnPtrSig {
                param_types: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                return_ty: TypeId(r.u32()?),
                is_unsafe: r.bool()?,
                hrtb_lifetimes: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                span: r.span()?,
            })
        })?;
        cold.closures = r.vec(|r| {
            Ok(ClosureMeta {
                closure_idx: r.u32()?,
                env_struct_idx: r.opt_u32()?.map(|v| v as usize),
                env_struct_name: SymbolId(r.u32()?),
                fn_kind: match r.u8()? {
                    0 => ClosureFnKind::Fn,
                    1 => ClosureFnKind::FnMut,
                    _ => ClosureFnKind::FnOnce,
                },
                is_move: r.bool()?,
                is_copy: r.bool()?,
                param_names: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                param_types: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                return_ty: TypeId(r.u32()?),
                captures: r.vec(|r| {
                    Ok(ClosureCaptureSpec {
                        name: SymbolId(r.u32()?),
                        ty: TypeId(r.u32()?),
                        mode: match r.u8()? {
                            0 => CaptureMode::ByRef,
                            1 => CaptureMode::ByMutRef,
                            _ => CaptureMode::ByMove,
                        },
                        field_idx: r.u32()?,
                        span: r.span()?,
                    })
                })?,
                call_fn_name: SymbolId(r.u32()?),
                call_mut_fn_name: SymbolId(r.u32()?),
                call_once_fn_name: SymbolId(r.u32()?),
                fn_ptr_adapter_name: SymbolId(r.u32()?),
                span: r.span()?,
            })
        })?;
        cold.dyn_traits = r.vec(|r| {
            Ok(DynTraitSpec {
                trait_name: SymbolId(r.u32()?),
                trait_args: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                assoc_bindings: r.vec(|r| {
                    Ok(AssocBindingSpec {
                        name: SymbolId(r.u32()?),
                        ty: TypeId(r.u32()?),
                        span: r.span()?,
                    })
                })?,
                auto_bounds: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                lifetime_bound: r.opt_u32()?.map(SymbolId),
                span: r.span()?,
            })
        })?;
        cold.vtable_specs = r.vec(|r| {
            Ok(VTableMeta {
                symbol_name: r.str()?,
                concrete_ty: TypeId(r.u32()?),
                dyn_ty: TypeId(r.u32()?),
                trait_name: SymbolId(r.u32()?),
                drop_fn_name: r.opt_u32()?.map(SymbolId),
                method_fn_names: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                concrete_size: r.u32()?,
                concrete_align: r.u32()?,
                span: r.span()?,
            })
        })?;
        cold.dyn_calls = r.vec(|r| {
            Ok(DynCallMeta {
                dyn_ty: TypeId(r.u32()?),
                trait_name: SymbolId(r.u32()?),
                method_name: SymbolId(r.u32()?),
                method_slot: r.u16()?,
                receiver_borrow: if r.u8()? == 0 {
                    BorrowKind::Shared
                } else {
                    BorrowKind::Mutable
                },
                param_types: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                return_ty: TypeId(r.u32()?),
                span: r.span()?,
            })
        })?;
        cold.async_machines = r.vec(|r| {
            Ok(AsyncMachineMeta {
                machine_idx: r.u32()?,
                fn_idx: r.opt_u32()?,
                state_struct_idx: r.opt_u32()?.map(|v| v as usize),
                state_struct_name: SymbolId(r.u32()?),
                poll_fn_name: SymbolId(r.u32()?),
                poll_fn_idx: r.opt_u32()?,
                output_ty: TypeId(r.u32()?),
                suspend_count: r.u16()?,
                is_move: r.bool()?,
                is_send: r.bool()?,
                suspend_vars: r.vec(|r| {
                    Ok(AsyncSuspendVarSpec {
                        name: SymbolId(r.u32()?),
                        ty: TypeId(r.u32()?),
                        def_stage: r.u16()?,
                        last_use_stage: r.u16()?,
                        slot_offset: r.u32()?,
                        field_idx: r.u32()?,
                        span: r.span()?,
                    })
                })?,
                span: r.span()?,
            })
        })?;
        cold.proc_macro_defs = r.vec(|r| {
            Ok(ProcMacroMeta {
                kind: match r.u8()? {
                    0 => ProcMacroKind::Function,
                    1 => ProcMacroKind::Derive,
                    _ => ProcMacroKind::Attribute,
                },
                macro_name: SymbolId(r.u32()?),
                fn_name: SymbolId(r.u32()?),
                fn_idx: r.opt_u32()?,
                helper_attrs: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
                span: r.span()?,
            })
        })?;
        cold.ext = decode_ext_meta(&mut r)?;
        if r.remaining() > 0 {
            cold.generic_templates = r.vec(|r| {
                Ok(ExportedGenericTemplate {
                    name: r.str()?,
                    is_copy: r.bool()?,
                    is_enum: r.bool()?,
                    type_params: r.vec(|r| r.str())?,
                    body_tokens: r.vec(|r| Ok((r.bool()?, r.str()?)))?,
                    impl_blocks: r.vec(|r| {
                        Ok(ExportedGenericImpl {
                            trait_prefix: if r.bool()? { Some(r.str()?) } else { None },
                            impl_type_params: r.vec(|r| r.str())?,
                            body_tokens: r.vec(|r| Ok((r.bool()?, r.str()?)))?,
                        })
                    })?,
                })
            })?;
        }
        if r.remaining() > 0 {
            cold.str_const_pool = r.vec(|r| Ok((SymbolId(r.u32()?), r.str()?)))?;
        }
        Ok(cold)
    }
}
