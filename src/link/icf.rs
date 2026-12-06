//! Exact Identical Code Folding (ICF), reachability dead-code elimination, and aligned object layout.
//!
//! Exports a single deep interface [`fold_and_layout_objects`] that canonicalizes relocations
//! across functions, iteratively clusters isomorphic functions via 64-bit FNV-1a bucketing,
//! and emits aligned machine code alongside symbol and span tables.

use crate::core::hash::fnv1a_64;
use crate::isa::{ObjectCode, RelocTarget};
use crate::link::{IcfReport, LinkVTable};
use std::collections::HashMap;

/// Consolidated output of dead-code reachability filtering, ICF folding, and aligned emission.
pub(super) struct IcfLayoutResult {
    pub(super) code: Vec<u8>,
    pub(super) emitted_offsets: Vec<Option<usize>>,
    pub(super) symbol_offsets: HashMap<String, usize>,
    pub(super) report: IcfReport,
    pub(super) function_spans: Vec<(String, usize, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CanonicalTarget {
    UserFnSelf,
    UserFnIndex(usize),
    UserFnSymbol(String),
    UserFnAddrSelf,
    UserFnAddrIndex(usize),
    UserFnAddrSymbol(String),
    RuntimePrintInt,
    RuntimePrintIntLn,
    RuntimePrintStr {
        str_bytes: Vec<u8>,
        newline: bool,
    },
    RuntimePrintDynStr,
    ByteSliceHandle {
        str_bytes: Vec<u8>,
    },
    RodataAddr {
        str_bytes: Vec<u8>,
    },
    VTableAddr {
        vtable_idx: u32,
    },
    ImageBaseAddr,
    RuntimeFsWrite {
        path_bytes: Vec<u8>,
        content_bytes: Vec<u8>,
    },
    RuntimeFsSize {
        path_bytes: Vec<u8>,
    },
    RuntimeFsReadByte {
        path_bytes: Vec<u8>,
    },
    RuntimeOsAllocPage,
    RuntimeVecGrow,
    RuntimeVecFree,
    RuntimeFsReadAll,
    RuntimeCliArgs,
    RuntimeAssertFail,
    FloatConst {
        bits: u64,
        is_f64: bool,
    },
    RuntimePrintFloat {
        is_f64: bool,
        newline: bool,
    },
    RuntimePrintInt64 {
        signed: bool,
        newline: bool,
    },
    DynImport {
        group_idx: u16,
        sym_idx: u16,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CanonicalReloc {
    call_offset: usize,
    addr_load_offset: Option<usize>,
    aux_addr_load_offset: Option<usize>,
    target: CanonicalTarget,
}

/// Performs optional entry-reachability GC, fixed-point exact ICF, and aligned object layout.
pub(super) fn fold_and_layout_objects(
    objects: &[ObjectCode],
    align: usize,
    enable_icf: bool,
    gc_entry_index: Option<usize>,
) -> IcfLayoutResult {
    fold_and_layout_objects_with_vtables(objects, &[], align, enable_icf, gc_entry_index)
}

/// Performs optional entry/vtable-reachability GC, fixed-point exact ICF, and aligned object layout.
pub(super) fn fold_and_layout_objects_with_vtables(
    objects: &[ObjectCode],
    vtables: &[LinkVTable],
    align: usize,
    enable_icf: bool,
    gc_entry_index: Option<usize>,
) -> IcfLayoutResult {
    let reachable = gc_entry_index
        .map(|entry_idx| compute_reachable_objects(objects, vtables, entry_idx));
    let step = align.max(1);
    let mut rep_of: Vec<Option<usize>> = Vec::with_capacity(objects.len());
    let mut raw_code_bytes = 0usize;

    for (idx, obj) in objects.iter().enumerate() {
        raw_code_bytes += obj.code.len();
        let is_live = reachable
            .as_deref()
            .and_then(|mask| mask.get(idx).copied())
            .unwrap_or(true);
        rep_of.push(if is_live { Some(idx) } else { None });
    }

    if enable_icf {
        // Fixed-point equivalence clustering so transitive call-chain isomorphism folds too.
        for _pass in 0..4 {
            let mut changed = false;
            let mut icf_buckets: HashMap<u64, Vec<(usize, Vec<CanonicalReloc>)>> = HashMap::new();
            for idx in 0..objects.len() {
                if rep_of[idx] != Some(idx)
                    || is_non_foldable_identity_symbol(&objects[idx].symbol_name)
                {
                    continue;
                }
                let Some(canon_relocs) = canonicalize_relocs(idx, objects, &rep_of) else {
                    continue;
                };
                let hash = hash_canonical_fn(&objects[idx].code, &canon_relocs);
                if let Some(candidates) = icf_buckets.get(&hash) {
                    if let Some((prev_idx, _)) = candidates.iter().find(|(prev_idx, prev_relocs)| {
                        objects[*prev_idx].code == objects[idx].code
                            && *prev_relocs == canon_relocs
                    }) {
                        let target_rep = *prev_idx;
                        for slot in &mut rep_of {
                            if *slot == Some(idx) {
                                *slot = Some(target_rep);
                            }
                        }
                        changed = true;
                        continue;
                    }
                }
                icf_buckets
                    .entry(hash)
                    .or_default()
                    .push((idx, canon_relocs));
            }
            if !changed {
                break;
            }
        }
    }

    let mut code = Vec::new();
    let mut emitted_offsets = vec![None; objects.len()];
    let mut symbol_offsets = HashMap::with_capacity(objects.len());
    let mut function_spans = Vec::new();
    let mut report = IcfReport {
        total_functions: objects.len(),
        raw_code_bytes,
        ..IcfReport::default()
    };

    for (idx, obj) in objects.iter().enumerate() {
        match rep_of[idx] {
            None => {
                report.folded_functions += 1;
            }
            Some(rep_idx) if rep_idx == idx => {
                align_code_buffer(&mut code, step);
                let offset = code.len();
                code.extend_from_slice(&obj.code);
                symbol_offsets.insert(obj.symbol_name.clone(), offset);
                emitted_offsets[idx] = Some(offset);
                function_spans.push((obj.symbol_name.clone(), offset, obj.code.len()));
                report.unique_functions += 1;
                report.folded_code_bytes += obj.code.len();
            }
            Some(rep_idx) => {
                let existing_offset = emitted_offsets[rep_idx]
                    .expect("ICF canonical representative must precede folded aliases");
                symbol_offsets.insert(obj.symbol_name.clone(), existing_offset);
                report.folded_functions += 1;
            }
        }
    }

    IcfLayoutResult {
        code,
        emitted_offsets,
        symbol_offsets,
        report,
        function_spans,
    }
}

fn compute_reachable_objects(
    objects: &[ObjectCode],
    vtables: &[LinkVTable],
    entry_index: usize,
) -> Vec<bool> {
    let mut reachable = vec![false; objects.len()];
    if entry_index >= objects.len() {
        return reachable;
    }
    let mut worklist = vec![entry_index];
    reachable[entry_index] = true;

    while let Some(cur) = worklist.pop() {
        for reloc in &objects[cur].relocs {
            match &reloc.target {
                RelocTarget::UserFn(name) | RelocTarget::UserFnAddr { fn_name: name } => {
                    mark_callee_reachable(objects, name, &mut reachable, &mut worklist);
                }
                RelocTarget::VTableAddr { vtable_idx } => {
                    if let Some(vt) = vtables.get(*vtable_idx as usize) {
                        if let Some(drop_fn) = &vt.drop_fn {
                            mark_callee_reachable(objects, drop_fn, &mut reachable, &mut worklist);
                        }
                        for method in &vt.methods {
                            mark_callee_reachable(objects, method, &mut reachable, &mut worklist);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    reachable
}

fn mark_callee_reachable(
    objects: &[ObjectCode],
    callee_name: &str,
    reachable: &mut [bool],
    worklist: &mut Vec<usize>,
) {
    let mono_prefix = format!("{}$mono_", callee_name);
    let mut matched = false;
    for (idx, cand) in objects.iter().enumerate() {
        if cand.symbol_name == callee_name || cand.symbol_name.starts_with(&mono_prefix) {
            matched = true;
            if !reachable[idx] {
                reachable[idx] = true;
                worklist.push(idx);
            }
        }
    }
    if matched {
        return;
    }

    let short_name = callee_name.rsplit("::").next().unwrap_or(callee_name);
    let short_mono = format!("{}$mono_", short_name);
    for (idx, cand) in objects.iter().enumerate() {
        let obj_short = cand
            .symbol_name
            .rsplit("::")
            .next()
            .unwrap_or(cand.symbol_name.as_str());
        if cand.symbol_name == short_name
            || cand.symbol_name.starts_with(&short_mono)
            || obj_short == short_name
            || obj_short.starts_with(&short_mono)
        {
            if !reachable[idx] {
                reachable[idx] = true;
                worklist.push(idx);
            }
        }
    }
}

fn canonicalize_relocs(
    fn_idx: usize,
    objects: &[ObjectCode],
    rep_of: &[Option<usize>],
) -> Option<Vec<CanonicalReloc>> {
    let obj = &objects[fn_idx];
    let mut out = Vec::with_capacity(obj.relocs.len());
    for reloc in &obj.relocs {
        let target = match &reloc.target {
            RelocTarget::UserFn(callee_name) => {
                if let Some(target_idx) = resolve_user_fn_index(callee_name, objects, rep_of) {
                    if target_idx == fn_idx {
                        CanonicalTarget::UserFnSelf
                    } else {
                        let canon_idx = rep_of[target_idx].unwrap_or(target_idx);
                        if canon_idx == fn_idx {
                            CanonicalTarget::UserFnSelf
                        } else {
                            CanonicalTarget::UserFnIndex(canon_idx)
                        }
                    }
                } else {
                    CanonicalTarget::UserFnSymbol(callee_name.clone())
                }
            }
            RelocTarget::UserFnAddr { fn_name } => {
                if let Some(target_idx) = resolve_user_fn_index(fn_name, objects, rep_of) {
                    if target_idx == fn_idx {
                        CanonicalTarget::UserFnAddrSelf
                    } else {
                        let canon_idx = rep_of[target_idx].unwrap_or(target_idx);
                        if canon_idx == fn_idx {
                            CanonicalTarget::UserFnAddrSelf
                        } else {
                            CanonicalTarget::UserFnAddrIndex(canon_idx)
                        }
                    }
                } else {
                    CanonicalTarget::UserFnAddrSymbol(fn_name.clone())
                }
            }
            RelocTarget::RuntimePrintInt => CanonicalTarget::RuntimePrintInt,
            RelocTarget::RuntimePrintIntLn => CanonicalTarget::RuntimePrintIntLn,
            RelocTarget::RuntimePrintStr { str_idx, newline } => {
                let s = obj.strings.get(*str_idx as usize)?;
                CanonicalTarget::RuntimePrintStr {
                    str_bytes: s.as_bytes().to_vec(),
                    newline: *newline,
                }
            }
            RelocTarget::RuntimePrintDynStr => CanonicalTarget::RuntimePrintDynStr,
            RelocTarget::ByteSliceHandle { str_idx } => {
                let s = obj.strings.get(*str_idx as usize)?;
                CanonicalTarget::ByteSliceHandle {
                    str_bytes: s.as_bytes().to_vec(),
                }
            }
            RelocTarget::RodataAddr { str_idx } => {
                let s = obj.strings.get(*str_idx as usize)?;
                CanonicalTarget::RodataAddr {
                    str_bytes: s.as_bytes().to_vec(),
                }
            }
            RelocTarget::VTableAddr { vtable_idx } => CanonicalTarget::VTableAddr {
                vtable_idx: *vtable_idx,
            },
            RelocTarget::ImageBaseAddr => CanonicalTarget::ImageBaseAddr,
            RelocTarget::RuntimeFsWrite {
                path_str,
                content_str,
            } => {
                let p = obj.strings.get(*path_str as usize)?;
                let c = obj.strings.get(*content_str as usize)?;
                CanonicalTarget::RuntimeFsWrite {
                    path_bytes: p.as_bytes().to_vec(),
                    content_bytes: c.as_bytes().to_vec(),
                }
            }
            RelocTarget::RuntimeFsSize { path_str } => {
                let p = obj.strings.get(*path_str as usize)?;
                CanonicalTarget::RuntimeFsSize {
                    path_bytes: p.as_bytes().to_vec(),
                }
            }
            RelocTarget::RuntimeFsReadByte { path_str } => {
                let p = obj.strings.get(*path_str as usize)?;
                CanonicalTarget::RuntimeFsReadByte {
                    path_bytes: p.as_bytes().to_vec(),
                }
            }
            RelocTarget::RuntimeOsAllocPage => CanonicalTarget::RuntimeOsAllocPage,
            RelocTarget::RuntimeVecGrow => CanonicalTarget::RuntimeVecGrow,
            RelocTarget::RuntimeVecFree => CanonicalTarget::RuntimeVecFree,
            RelocTarget::RuntimeFsReadAll => CanonicalTarget::RuntimeFsReadAll,
            RelocTarget::RuntimeCliArgs => CanonicalTarget::RuntimeCliArgs,
            RelocTarget::RuntimeAssertFail => CanonicalTarget::RuntimeAssertFail,
            RelocTarget::FloatConst { bits, is_f64 } => CanonicalTarget::FloatConst {
                bits: if *is_f64 { *bits } else { *bits & 0xFFFF_FFFF },
                is_f64: *is_f64,
            },
            RelocTarget::RuntimePrintFloat { is_f64, newline } => {
                CanonicalTarget::RuntimePrintFloat {
                    is_f64: *is_f64,
                    newline: *newline,
                }
            }
            RelocTarget::RuntimePrintInt64 { signed, newline } => {
                CanonicalTarget::RuntimePrintInt64 {
                    signed: *signed,
                    newline: *newline,
                }
            }
            RelocTarget::DynImport { group_idx, sym_idx } => CanonicalTarget::DynImport {
                group_idx: *group_idx,
                sym_idx: *sym_idx,
            },
        };
        out.push(CanonicalReloc {
            call_offset: reloc.call_offset,
            addr_load_offset: reloc.addr_load_offset,
            aux_addr_load_offset: reloc.aux_addr_load_offset,
            target,
        });
    }
    Some(out)
}

fn hash_canonical_fn(code: &[u8], relocs: &[CanonicalReloc]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h = fnv1a_64(code);
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    };
    mix(&relocs.len().to_le_bytes());
    for r in relocs {
        mix(&r.call_offset.to_le_bytes());
        match r.addr_load_offset {
            Some(v) => {
                mix(&[1]);
                mix(&v.to_le_bytes());
            }
            None => mix(&[0]),
        }
        match r.aux_addr_load_offset {
            Some(v) => {
                mix(&[1]);
                mix(&v.to_le_bytes());
            }
            None => mix(&[0]),
        }
        match &r.target {
            CanonicalTarget::UserFnSelf => mix(&[1]),
            CanonicalTarget::UserFnIndex(idx) => {
                mix(&[2]);
                mix(&idx.to_le_bytes());
            }
            CanonicalTarget::UserFnSymbol(sym) => {
                mix(&[3]);
                mix(&sym.len().to_le_bytes());
                mix(sym.as_bytes());
            }
            CanonicalTarget::UserFnAddrSelf => mix(&[22]),
            CanonicalTarget::UserFnAddrIndex(idx) => {
                mix(&[23]);
                mix(&idx.to_le_bytes());
            }
            CanonicalTarget::UserFnAddrSymbol(sym) => {
                mix(&[24]);
                mix(&sym.len().to_le_bytes());
                mix(sym.as_bytes());
            }
            CanonicalTarget::RuntimePrintInt => mix(&[4]),
            CanonicalTarget::RuntimePrintIntLn => mix(&[5]),
            CanonicalTarget::RuntimePrintStr { str_bytes, newline } => {
                mix(&[6, u8::from(*newline)]);
                mix(&str_bytes.len().to_le_bytes());
                mix(str_bytes);
            }
            CanonicalTarget::RuntimePrintDynStr => mix(&[7]),
            CanonicalTarget::ByteSliceHandle { str_bytes } => {
                mix(&[8]);
                mix(&str_bytes.len().to_le_bytes());
                mix(str_bytes);
            }
            CanonicalTarget::RodataAddr { str_bytes } => {
                mix(&[16]);
                mix(&str_bytes.len().to_le_bytes());
                mix(str_bytes);
            }
            CanonicalTarget::VTableAddr { vtable_idx } => {
                mix(&[25]);
                mix(&vtable_idx.to_le_bytes());
            }
            CanonicalTarget::ImageBaseAddr => mix(&[9]),
            CanonicalTarget::RuntimeFsWrite {
                path_bytes,
                content_bytes,
            } => {
                mix(&[10]);
                mix(&path_bytes.len().to_le_bytes());
                mix(path_bytes);
                mix(&content_bytes.len().to_le_bytes());
                mix(content_bytes);
            }
            CanonicalTarget::RuntimeFsSize { path_bytes } => {
                mix(&[11]);
                mix(&path_bytes.len().to_le_bytes());
                mix(path_bytes);
            }
            CanonicalTarget::RuntimeFsReadByte { path_bytes } => {
                mix(&[12]);
                mix(&path_bytes.len().to_le_bytes());
                mix(path_bytes);
            }
            CanonicalTarget::RuntimeOsAllocPage => mix(&[13]),
            CanonicalTarget::RuntimeVecGrow => mix(&[14]),
            CanonicalTarget::RuntimeVecFree => mix(&[15]),
            CanonicalTarget::RuntimeFsReadAll => mix(&[16]),
            CanonicalTarget::RuntimeCliArgs => mix(&[17]),
            CanonicalTarget::RuntimeAssertFail => mix(&[18]),
            CanonicalTarget::FloatConst { bits, is_f64 } => {
                mix(&[19, u8::from(*is_f64)]);
                mix(&bits.to_le_bytes());
            }
            CanonicalTarget::RuntimePrintFloat { is_f64, newline } => {
                mix(&[20, u8::from(*is_f64), u8::from(*newline)]);
            }
            CanonicalTarget::RuntimePrintInt64 { signed, newline } => {
                mix(&[21, u8::from(*signed), u8::from(*newline)]);
            }
            CanonicalTarget::DynImport { group_idx, sym_idx } => {
                mix(&[26]);
                mix(&group_idx.to_le_bytes());
                mix(&sym_idx.to_le_bytes());
            }
        }
    }
    h
}

fn resolve_user_fn_index(
    callee_name: &str,
    objects: &[ObjectCode],
    rep_of: &[Option<usize>],
) -> Option<usize> {
    let is_alive = |idx: usize| rep_of.get(idx).and_then(|&x| x).is_some();

    for (idx, obj) in objects.iter().enumerate() {
        if is_alive(idx) && obj.symbol_name == callee_name {
            return Some(idx);
        }
    }

    let mono_prefix = format!("{}$mono_", callee_name);
    for (idx, obj) in objects.iter().enumerate() {
        if is_alive(idx) && obj.symbol_name.starts_with(&mono_prefix) {
            return Some(idx);
        }
    }

    let short_name = callee_name.rsplit("::").next().unwrap_or(callee_name);
    for (idx, obj) in objects.iter().enumerate() {
        if is_alive(idx) && obj.symbol_name == short_name {
            return Some(idx);
        }
    }
    let short_mono = format!("{}$mono_", short_name);
    for (idx, obj) in objects.iter().enumerate() {
        if is_alive(idx) && obj.symbol_name.starts_with(&short_mono) {
            return Some(idx);
        }
    }
    for (idx, obj) in objects.iter().enumerate() {
        if is_alive(idx) {
            let obj_short = obj
                .symbol_name
                .rsplit("::")
                .next()
                .unwrap_or(obj.symbol_name.as_str());
            if obj_short == short_name || obj_short.starts_with(&short_mono) {
                return Some(idx);
            }
        }
    }

    None
}

/// Returns `true` for per-static/TLS storage or key anchor symbols whose distinct
/// addresses carry semantic identity and must never be folded by ICF.
#[inline]
fn is_non_foldable_identity_symbol(name: &str) -> bool {
    name.starts_with("__rux_static_data::")
        || name.starts_with("__rux_static_box_init::")
        || name.starts_with("__rux_static_get::")
        || name.starts_with("__rux_tls_init_box_")
        || name.ends_with("::__rux_tls_init")
}

#[inline]
fn align_code_buffer(code: &mut Vec<u8>, align: usize) {
    let step = align.max(1);
    if !code.is_empty() {
        let rem = code.len() % step;
        if rem != 0 {
            code.resize(code.len() + (step - rem), 0);
        }
    }
}
