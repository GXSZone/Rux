//! Relocatable object emitter for COFF x86_64 (`.obj`), ELF64 x86_64/AArch64 (`.o`),
//! and Mach-O AArch64 (`MH_OBJECT` `.o`).

use crate::core::{IsaKind, TargetTriple};
use crate::isa::{ObjectCode, RelocTarget};
use crate::link::ext::dedup::is_weak_odr_symbol;
use crate::link::ext::reloc::patch_byte_slice_handle;
use crate::link::ext::{align_up, PoolStrEntry};
use crate::link::runtime::align_buf;
use crate::link::LinkVTable;
use crate::mir::MirExternImport;
use std::collections::{BTreeSet, HashMap};

const IMAGE_SCN_CNT_CODE: u32 = 0x20;
const IMAGE_SCN_CNT_INIT_DATA: u32 = 0x40;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
const IMAGE_SCN_ALIGN_8B: u32 = 0x0040_0000;
const IMAGE_SYM_CLASS_EXTERNAL: u8 = 2;
const IMAGE_SYM_CLASS_STATIC: u8 = 3;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_GROUP: u32 = 17;
const SHF_ALLOC: u64 = 0x2;
const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const MH_OBJECT: u32 = 1;
const LC_SYMTAB: u32 = 2;
const LC_SEGMENT_64: u32 = 0x19;
const N_SECT: u8 = 0x0E;
const N_EXT: u8 = 0x01;
const N_WEAK_DEF: u16 = 0x0080;

const fn rt_simple_map() -> &'static [(&'static str, RelocTarget)] {
    use RelocTarget::*;
    &[
        ("__zg_rt_print_i32", RuntimePrintInt), ("__zg_rt_print_i32_ln", RuntimePrintIntLn),
        ("__zg_rt_os_alloc_page", RuntimeOsAllocPage), ("__rux_rt_vec_grow", RuntimeVecGrow),
        ("__rux_rt_vec_free", RuntimeVecFree), ("__rux_rt_fs_read_all", RuntimeFsReadAll),
        ("__rux_rt_cli_args", RuntimeCliArgs), ("__rux_rt_assert_fail", RuntimeAssertFail),
        ("__rux_rt_print_f32", RuntimePrintFloat { is_f64: false, newline: false }),
        ("__rux_rt_print_f32_ln", RuntimePrintFloat { is_f64: false, newline: true }),
        ("__rux_rt_print_f64", RuntimePrintFloat { is_f64: true, newline: false }),
        ("__rux_rt_print_f64_ln", RuntimePrintFloat { is_f64: true, newline: true }),
        ("__rux_rt_print_i64", RuntimePrintInt64 { signed: true, newline: false }),
        ("__rux_rt_print_i64_ln", RuntimePrintInt64 { signed: true, newline: true }),
        ("__rux_rt_print_u64", RuntimePrintInt64 { signed: false, newline: false }),
        ("__rux_rt_print_u64_ln", RuntimePrintInt64 { signed: false, newline: true }),
    ]
}

/// Maps built-in ISA runtime relocation targets to synthesized runtime stub symbol names.
pub(super) fn runtime_target_symbol(target: &RelocTarget) -> Option<&'static str> {
    if let Some((sym, _)) = rt_simple_map().iter().find(|(_, t)| t == target) { return Some(sym); }
    Some(match target {
        RelocTarget::RuntimePrintStr { .. } | RelocTarget::RuntimePrintDynStr => "__zg_rt_print_str",
        RelocTarget::RuntimeFsWrite { .. } => "__zg_rt_fs_write",
        RelocTarget::RuntimeFsSize { .. } => "__zg_rt_fs_size",
        RelocTarget::RuntimeFsReadByte { .. } => "__zg_rt_fs_read_byte",
        _ => return None,
    })
}

/// Inverse of [`runtime_target_symbol`] for scanning external object runtime dependencies.
pub(super) fn symbol_to_runtime_target(name: &str) -> Option<RelocTarget> {
    if let Some((_, tgt)) = rt_simple_map().iter().find(|(s, _)| *s == name) { return Some(tgt.clone()); }
    Some(match name {
        "__zg_rt_print_str" => RelocTarget::RuntimePrintDynStr,
        "__zg_rt_fs_write" => RelocTarget::RuntimeFsWrite { path_str: 0, content_str: 0 },
        "__zg_rt_fs_size" => RelocTarget::RuntimeFsSize { path_str: 0 },
        "__zg_rt_fs_read_byte" => RelocTarget::RuntimeFsReadByte { path_str: 0 },
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SymVis { Local, Global, WeakComdat }

#[derive(Clone, Copy, PartialEq, Eq)]
enum SecBucket { MainText, ComdatText(usize), Rodata, Data, Bss }

#[derive(Clone)]
enum IrTarget { DefinedSym(usize), RodataOff(usize), ExternalSym(String) }

#[derive(Clone, Copy, PartialEq, Eq)]
enum IrRelocKind { X64CallRel32, X64RipDisp32, A64Call26, A64AdrpAddPair, A64AdrLo21, DataAbs64, DataPc64, DataRel32 }

#[derive(Clone)]
struct IrReloc { bucket: SecBucket, offset: usize, kind: IrRelocKind, target: IrTarget, addend: i64 }

struct DefinedFn { sym_name: String, vis: SymVis, len: usize, bucket: SecBucket, offset_in_bucket: usize }

struct ExtraDataSym { sym_name: String, vis: SymVis, bucket: SecBucket, offset: usize, size: usize }

struct PreparedRelocUnit {
    crate_name: String,
    svh: u64,
    fns: Vec<DefinedFn>,
    main_text: Vec<u8>,
    comdat_texts: Vec<(usize, Vec<u8>)>,
    rodata: Vec<u8>,
    rw_data: Vec<u8>,
    bss_size: usize,
    extra_syms: Vec<ExtraDataSym>,
    relocs: Vec<IrReloc>,
    external_syms: Vec<String>,
}

/// Emits a target-native relocatable object file (COFF `.obj`, ELF64 `.o`, or Mach-O `.o`)
/// for a compiled crate's `ObjectCode` units, `LinkVTable`s, and `public_mangled` visibility map.
pub fn emit_relocatable_object(
    target: TargetTriple,
    crate_name: &str,
    svh: u64,
    objects: &[ObjectCode],
    vtables: &[LinkVTable],
    public_mangled: &[(String, String)],
) -> Result<Vec<u8>, String> {
    emit_relocatable_object_with_externs(target, crate_name, svh, objects, vtables, public_mangled, &[])
}

/// Emits a target-native relocatable object file with explicit `extern_imports` metadata so
/// `RelocTarget::DynImport` call sites resolve to real external import symbols instead of placeholders.
pub fn emit_relocatable_object_with_externs(
    target: TargetTriple,
    crate_name: &str,
    svh: u64,
    objects: &[ObjectCode],
    vtables: &[LinkVTable],
    public_mangled: &[(String, String)],
    extern_imports: &[MirExternImport],
) -> Result<Vec<u8>, String> {
    let unit = prepare_unit(target, crate_name, svh, objects, vtables, public_mangled, extern_imports)?;
    match target {
        TargetTriple::X86_64Windows => emit_coff_x86_64(&unit),
        TargetTriple::X86_64Linux => emit_elf64(&unit, EM_X86_64),
        TargetTriple::AArch64Linux => emit_elf64(&unit, EM_AARCH64),
        TargetTriple::AArch64MacOS => emit_macho_arm64(&unit),
    }
}

fn resolve_local_fn_index(
    name: &str,
    objects: &[ObjectCode],
    exact_internal: &HashMap<&str, usize>,
    exact_export: &HashMap<&str, usize>,
) -> Option<usize> {
    if let Some(&idx) = exact_internal.get(name).or_else(|| exact_export.get(name)) {
        return Some(idx);
    }
    let mono_prefix = format!("{}$mono_", name);
    if let Some(idx) = objects.iter().position(|o| o.symbol_name.starts_with(&mono_prefix)) {
        return Some(idx);
    }
    let short = name.rsplit("::").next().unwrap_or(name);
    if let Some(&idx) = exact_internal.get(short) {
        return Some(idx);
    }
    let short_mono = format!("{}$mono_", short);
    objects.iter().position(|o| {
        let s = o.symbol_name.rsplit("::").next().unwrap_or(o.symbol_name.as_str());
        s == short || s.starts_with(&short_mono)
    })
}

fn build_rodata_pools(
    rodata: &mut Vec<u8>,
    objects: &[ObjectCode],
) -> (Vec<Vec<PoolStrEntry>>, HashMap<(u64, bool), usize>) {
    let mut unique: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut per_fn_flags: Vec<Vec<(bool, bool)>> = Vec::with_capacity(objects.len());
    for obj in objects {
        let mut flags = Vec::with_capacity(obj.strings.len());
        for (sidx, s) in obj.strings.iter().enumerate() {
            let needs_nl = obj.relocs.iter().any(|r| matches!(r.target, RelocTarget::RuntimePrintStr { str_idx, newline: true } if str_idx as usize == sidx));
            let needs_raw = !needs_nl || obj.relocs.iter().any(|r| match r.target {
                RelocTarget::RuntimePrintStr { str_idx, newline: false }
                | RelocTarget::ByteSliceHandle { str_idx }
                | RelocTarget::RodataAddr { str_idx }
                | RelocTarget::RuntimeFsSize { path_str: str_idx }
                | RelocTarget::RuntimeFsReadByte { path_str: str_idx } => str_idx as usize == sidx,
                RelocTarget::RuntimeFsWrite { path_str, content_str } => path_str as usize == sidx || content_str as usize == sidx,
                _ => false,
            });
            let raw = s.as_bytes();
            if needs_raw { unique.insert(raw.to_vec()); }
            if needs_nl { let mut nl = raw.to_vec(); nl.push(b'\n'); unique.insert(nl); }
            flags.push((needs_raw, needs_nl));
        }
        per_fn_flags.push(flags);
    }
    let mut sorted: Vec<Vec<u8>> = unique.into_iter().collect();
    sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    let mut placed: Vec<(Vec<u8>, usize)> = Vec::new();
    let mut offsets: HashMap<Vec<u8>, usize> = HashMap::with_capacity(sorted.len());
    for cur in sorted {
        let cur_len = cur.len();
        if let Some((lb, lo)) = placed.iter().find(|(lb, _)| lb.ends_with(&cur)) {
            offsets.insert(cur, lo + (lb.len() - cur_len));
        } else {
            let off = rodata.len();
            rodata.extend_from_slice(&cur);
            rodata.push(0);
            placed.push((cur.clone(), off));
            offsets.insert(cur, off);
        }
    }
    let fn_strings = objects.iter().enumerate().map(|(idx, obj)| {
        obj.strings.iter().enumerate().map(|(sidx, s)| {
            let (nr, nn) = per_fn_flags[idx][sidx];
            let raw = s.as_bytes();
            let raw_off = if nr { *offsets.get(raw).unwrap_or(&0) } else { 0 };
            let nl_off = if nn { let mut nl = raw.to_vec(); nl.push(b'\n'); offsets.get(&nl).copied() } else { None };
            PoolStrEntry { raw_off, raw_len: raw.len(), nl_off }
        }).collect()
    }).collect();

    let mut floats = HashMap::new();
    for obj in objects {
        for r in &obj.relocs {
            if let RelocTarget::FloatConst { bits, is_f64 } = r.target {
                let key = (if is_f64 { bits } else { bits & 0xFFFF_FFFF }, is_f64);
                if floats.contains_key(&key) { continue; }
                align_buf(rodata, 8);
                floats.insert(key, rodata.len());
                if is_f64 { rodata.extend_from_slice(&key.0.to_le_bytes()); }
                else { rodata.extend_from_slice(&(key.0 as u32).to_le_bytes()); rodata.extend_from_slice(&[0u8; 4]); }
            }
        }
    }
    (fn_strings, floats)
}

fn prepare_unit(
    target: TargetTriple,
    crate_name: &str,
    svh: u64,
    objects: &[ObjectCode],
    vtables: &[LinkVTable],
    public_mangled: &[(String, String)],
    extern_imports: &[MirExternImport],
) -> Result<PreparedRelocUnit, String> {
    let isa = target.isa();
    let fn_align = if isa == IsaKind::X86_64 { 16 } else { 4 };
    let internal_to_export: HashMap<&str, &str> = public_mangled.iter().map(|(i, m)| (i.as_str(), m.as_str())).collect();
    let (mut exact_internal, mut exact_export) = (HashMap::with_capacity(objects.len()), HashMap::with_capacity(objects.len()));
    let (mut fns, mut main_text, mut comdat_texts) = (Vec::with_capacity(objects.len()), Vec::new(), Vec::new());

    for (idx, obj) in objects.iter().enumerate() {
        let export_name = internal_to_export.get(obj.symbol_name.as_str()).copied().unwrap_or(obj.symbol_name.as_str());
        let is_weak = is_weak_odr_symbol(export_name);
        let is_pub = internal_to_export.contains_key(obj.symbol_name.as_str()) || export_name.starts_with("_R");
        let vis = if is_weak { SymVis::WeakComdat } else if is_pub || public_mangled.is_empty() { SymVis::Global } else { SymVis::Local };
        exact_internal.insert(obj.symbol_name.as_str(), idx);
        exact_export.insert(export_name, idx);
        let (bucket, offset_in_bucket) = if vis == SymVis::WeakComdat {
            comdat_texts.push((idx, obj.code.clone()));
            (SecBucket::ComdatText(idx), 0)
        } else {
            align_buf(&mut main_text, fn_align);
            let off = main_text.len();
            main_text.extend_from_slice(&obj.code);
            (SecBucket::MainText, off)
        };
        fns.push(DefinedFn { sym_name: export_name.to_string(), vis, len: obj.code.len(), bucket, offset_in_bucket });
    }

    let mut rodata = Vec::new();
    let (fn_strings, float_pool) = build_rodata_pools(&mut rodata, objects);
    let (mut relocs, mut extra_syms) = (Vec::new(), Vec::new());
    let lookup_fn = |name: &str| -> IrTarget {
        resolve_local_fn_index(name, objects, &exact_internal, &exact_export)
            .map(IrTarget::DefinedSym)
            .unwrap_or_else(|| IrTarget::ExternalSym(name.to_string()))
    };

    let mut vtable_offsets = Vec::with_capacity(vtables.len());
    for vt in vtables {
        align_buf(&mut rodata, 8);
        let vt_off = rodata.len();
        rodata.extend_from_slice(&vt.concrete_size.to_le_bytes());
        rodata.extend_from_slice(&vt.concrete_align.to_le_bytes());
        for slot_fn in std::iter::once(vt.drop_fn.as_deref()).chain(vt.methods.iter().map(|s| Some(s.as_str()))) {
            let slot_off = rodata.len();
            rodata.extend_from_slice(&0i64.to_le_bytes());
            if let Some(fn_name) = slot_fn {
                match target {
                    TargetTriple::X86_64Linux | TargetTriple::X86_64Windows => {
                        relocs.push(IrReloc { bucket: SecBucket::Rodata, offset: slot_off, kind: IrRelocKind::DataPc64, target: lookup_fn(fn_name), addend: (slot_off - vt_off) as i64 });
                    }
                    _ => {
                        return Err(format!("Relocatable vtable `{}` unsupported on `{}`", vt.symbol_name, target.as_str()));
                    }
                }
            }
        }
        if !vt.symbol_name.is_empty() {
            let vis = if public_mangled.is_empty() || vt.symbol_name.starts_with("_R") { SymVis::Global } else { SymVis::Local };
            extra_syms.push(ExtraDataSym { sym_name: vt.symbol_name.clone(), vis, bucket: SecBucket::Rodata, offset: vt_off, size: rodata.len() - vt_off });
        }
        vtable_offsets.push(vt_off);
    }

    let (mut rw_data, mut bss_size) = (Vec::new(), 0usize);
    let mut data_placed = Vec::with_capacity(objects.len());
    for obj in objects {
        let mut placements = Vec::with_capacity(obj.data_sections.len());
        for sec in &obj.data_sections {
            let align = (sec.align as usize).max(1);
            let (bucket, off, sz) = if sec.is_bss {
                bss_size = align_up(bss_size, align);
                let o = bss_size;
                bss_size += sec.bss_size;
                (SecBucket::Bss, o, sec.bss_size)
            } else if sec.is_writable {
                align_buf(&mut rw_data, align);
                let o = rw_data.len();
                rw_data.extend_from_slice(&sec.data);
                (SecBucket::Data, o, sec.data.len())
            } else {
                align_buf(&mut rodata, align);
                let o = rodata.len();
                rodata.extend_from_slice(&sec.data);
                (SecBucket::Rodata, o, sec.data.len())
            };
            if !sec.name.is_empty() {
                let vis = if public_mangled.is_empty() || sec.name.starts_with("_R") { SymVis::Global } else { SymVis::Local };
                extra_syms.push(ExtraDataSym { sym_name: sec.name.clone(), vis, bucket, offset: off, size: sz });
            }
            placements.push((bucket, off));
        }
        data_placed.push(placements);
    }

    for (fn_idx, obj) in objects.iter().enumerate() {
        let (fn_bucket, fn_base) = (fns[fn_idx].bucket, fns[fn_idx].offset_in_bucket);
        let push_pc_addr = |rs: &mut Vec<IrReloc>, load_rel: usize, tgt: IrTarget| {
            let (offset, kind) = if isa == IsaKind::X86_64 { (fn_base + load_rel + 3, IrRelocKind::X64RipDisp32) } else { (fn_base + load_rel, IrRelocKind::A64AdrLo21) };
            rs.push(IrReloc { bucket: fn_bucket, offset, kind, target: tgt, addend: 0 });
        };
        let push_call = |rs: &mut Vec<IrReloc>, call_rel: usize, tgt: IrTarget| {
            let (offset, kind) = if isa == IsaKind::X86_64 { (fn_base + call_rel + 1, IrRelocKind::X64CallRel32) } else { (fn_base + call_rel, IrRelocKind::A64Call26) };
            rs.push(IrReloc { bucket: fn_bucket, offset, kind, target: tgt, addend: 0 });
        };

        for rel in &obj.relocs {
            if let Some(rt_sym) = runtime_target_symbol(&rel.target) {
                match &rel.target {
                    RelocTarget::RuntimePrintStr { str_idx, newline } => {
                        let e = fn_strings[fn_idx].get(*str_idx as usize).copied().ok_or("String index out of bounds")?;
                        let off = if *newline { e.nl_off.ok_or("Missing nl string")? } else { e.raw_off };
                        push_pc_addr(&mut relocs, rel.addr_load_offset.ok_or("Missing addr_load_offset")?, IrTarget::RodataOff(off));
                    }
                    RelocTarget::RuntimeFsWrite { path_str, content_str } => {
                        push_pc_addr(&mut relocs, rel.addr_load_offset.ok_or("Missing addr_load_offset")?, IrTarget::RodataOff(fn_strings[fn_idx][*path_str as usize].raw_off));
                        push_pc_addr(&mut relocs, rel.aux_addr_load_offset.ok_or("Missing aux_addr_load_offset")?, IrTarget::RodataOff(fn_strings[fn_idx][*content_str as usize].raw_off));
                    }
                    RelocTarget::RuntimeFsSize { path_str } | RelocTarget::RuntimeFsReadByte { path_str } => {
                        push_pc_addr(&mut relocs, rel.addr_load_offset.ok_or("Missing addr_load_offset")?, IrTarget::RodataOff(fn_strings[fn_idx][*path_str as usize].raw_off));
                    }
                    _ => {}
                }
                push_call(&mut relocs, rel.call_offset, IrTarget::ExternalSym(rt_sym.to_string()));
                continue;
            }
            match &rel.target {
                RelocTarget::UserFn(callee) => push_call(&mut relocs, rel.call_offset, lookup_fn(callee)),
                RelocTarget::UserFnAddr { fn_name } => {
                    let lr = rel.addr_load_offset.unwrap_or(rel.call_offset);
                    let (off, kind) = if isa == IsaKind::X86_64 { (fn_base + lr + 3, IrRelocKind::X64RipDisp32) } else { (fn_base + lr, IrRelocKind::A64AdrpAddPair) };
                    relocs.push(IrReloc { bucket: fn_bucket, offset: off, kind, target: lookup_fn(fn_name), addend: 0 });
                }
                RelocTarget::ByteSliceHandle { str_idx } => {
                    let e = fn_strings[fn_idx].get(*str_idx as usize).copied().ok_or("ByteSliceHandle index out of bounds")?;
                    match fn_bucket {
                        SecBucket::MainText => patch_byte_slice_handle(&mut main_text, isa, fn_base + rel.call_offset, e.raw_off, e.raw_len)?,
                        SecBucket::ComdatText(cid) => {
                            let buf = &mut comdat_texts.iter_mut().find(|(id, _)| *id == cid).ok_or("Missing COMDAT")?.1;
                            patch_byte_slice_handle(buf, isa, rel.call_offset, e.raw_off, e.raw_len)?;
                        }
                        _ => {}
                    }
                }
                RelocTarget::RodataAddr { str_idx } => {
                    let e = fn_strings[fn_idx].get(*str_idx as usize).copied().ok_or("RodataAddr index out of bounds")?;
                    push_pc_addr(&mut relocs, rel.addr_load_offset.unwrap_or(rel.call_offset), IrTarget::RodataOff(e.raw_off));
                }
                RelocTarget::VTableAddr { vtable_idx } => {
                    let vt_off = *vtable_offsets.get(*vtable_idx as usize).ok_or("VTableAddr index out of bounds")?;
                    let lr = rel.addr_load_offset.unwrap_or(rel.call_offset);
                    let (off, kind) = if isa == IsaKind::X86_64 { (fn_base + lr + 3, IrRelocKind::X64RipDisp32) } else { (fn_base + lr, IrRelocKind::A64AdrpAddPair) };
                    relocs.push(IrReloc { bucket: fn_bucket, offset: off, kind, target: IrTarget::RodataOff(vt_off), addend: 0 });
                }
                RelocTarget::ImageBaseAddr => push_pc_addr(&mut relocs, rel.addr_load_offset.unwrap_or(rel.call_offset), IrTarget::RodataOff(0)),
                RelocTarget::FloatConst { bits, is_f64 } => {
                    let key = (if *is_f64 { *bits } else { *bits & 0xFFFF_FFFF }, *is_f64);
                    let f_off = *float_pool.get(&key).ok_or("Missing float constant")?;
                    let pos = rel.addr_load_offset.unwrap_or(rel.call_offset);
                    let kind = if isa == IsaKind::X86_64 { IrRelocKind::X64RipDisp32 } else { IrRelocKind::A64AdrLo21 };
                    relocs.push(IrReloc { bucket: fn_bucket, offset: fn_base + pos, kind, target: IrTarget::RodataOff(f_off), addend: 0 });
                }
                RelocTarget::DynImport { group_idx: _, sym_idx } => {
                    let sym_name = extern_imports
                        .get(*sym_idx as usize)
                        .map(|imp| imp.link_name.as_str())
                        .ok_or_else(|| {
                            format!(
                                "DynImport sym_idx {} out of bounds in `{}`",
                                sym_idx, obj.symbol_name
                            )
                        })?;
                    let is_win64_iat_call = target == TargetTriple::X86_64Windows
                        && obj.code.get(rel.call_offset..rel.call_offset + 2) == Some(&[0xFF, 0x15]);
                    if is_win64_iat_call {
                        relocs.push(IrReloc {
                            bucket: fn_bucket,
                            offset: fn_base + rel.call_offset + 2,
                            kind: IrRelocKind::X64RipDisp32,
                            target: IrTarget::ExternalSym(format!("__imp_{}", sym_name)),
                            addend: 0,
                        });
                    } else {
                        push_call(&mut relocs, rel.call_offset, IrTarget::ExternalSym(sym_name.to_string()));
                    }
                }
                _ => {}
            }
        }
        for drel in &obj.ext_relocs {
            let (bucket, base_off) = data_placed[fn_idx].get(drel.section_idx as usize).copied().ok_or("ExtDataReloc out of bounds")?;
            if bucket == SecBucket::Bss { continue; }
            let tgt = match &drel.target {
                RelocTarget::UserFn(n) | RelocTarget::UserFnAddr { fn_name: n } => lookup_fn(n),
                RelocTarget::RodataAddr { str_idx } => IrTarget::RodataOff(fn_strings[fn_idx][*str_idx as usize].raw_off),
                RelocTarget::DynImport { group_idx: _, sym_idx } => {
                    let sym_name = extern_imports
                        .get(*sym_idx as usize)
                        .map(|imp| imp.link_name.clone())
                        .ok_or_else(|| format!("ExtDataReloc DynImport sym_idx {} out of bounds", sym_idx))?;
                    IrTarget::ExternalSym(sym_name)
                }
                _ => continue,
            };
            relocs.push(IrReloc { bucket, offset: base_off + drel.offset, kind: if drel.kind == 0 { IrRelocKind::DataAbs64 } else { IrRelocKind::DataRel32 }, target: tgt, addend: drel.addend });
        }
    }

    if isa == IsaKind::AArch64 {
        for rel in &relocs {
            if rel.kind != IrRelocKind::A64AdrpAddPair { continue; }
            let buf: &mut Vec<u8> = match rel.bucket {
                SecBucket::MainText => &mut main_text,
                SecBucket::ComdatText(cid) => &mut comdat_texts.iter_mut().find(|(id, _)| *id == cid).ok_or("Missing COMDAT")?.1,
                _ => continue,
            };
            if rel.offset + 8 > buf.len() { return Err("AArch64 ADRP+ADD slot out of bounds".into()); }
            let rd = u32::from_le_bytes(buf[rel.offset..rel.offset + 4].try_into().unwrap()) & 0x1F;
            buf[rel.offset..rel.offset + 4].copy_from_slice(&(0x9000_0000u32 | rd).to_le_bytes());
            buf[rel.offset + 4..rel.offset + 8].copy_from_slice(&(0x9100_0000u32 | (rd << 5) | rd).to_le_bytes());
        }
    }

    let mut external_syms = Vec::new();
    let mut ext_seen = HashMap::new();
    for rel in &relocs {
        if let IrTarget::ExternalSym(ref name) = rel.target {
            if !ext_seen.contains_key(name.as_str()) {
                ext_seen.insert(name.as_str(), external_syms.len());
                external_syms.push(name.clone());
            }
        }
    }
    Ok(PreparedRelocUnit { crate_name: crate_name.to_string(), svh, fns, main_text, comdat_texts, rodata, rw_data, bss_size, extra_syms, relocs, external_syms })
}

struct CoffSec { name: String, chars: u32, data: Vec<u8>, bss_size: u32, relocs: Vec<(u32, u32, u16)> }
struct CoffSym { name: String, value: u32, sec_num: i16, sym_type: u16, class: u8, aux: Vec<[u8; 18]> }

fn coff_encode_name8(strtab: &mut Vec<u8>, name: &str, is_sec: bool) -> [u8; 8] {
    let mut out = [0u8; 8];
    if name.len() <= 8 {
        out[..name.len()].copy_from_slice(name.as_bytes());
    } else {
        let off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        if is_sec { let s = format!("/{}", off); let n = s.len().min(8); out[..n].copy_from_slice(&s.as_bytes()[..n]); }
        else { out[4..8].copy_from_slice(&off.to_le_bytes()); }
    }
    out
}

fn emit_coff_x86_64(unit: &PreparedRelocUnit) -> Result<Vec<u8>, String> {
    let (mut sections, mut symbols, mut raw_syms) = (Vec::<CoffSec>::new(), Vec::<CoffSym>::new(), 0u32);
    let mut push_sym = |s: CoffSym| -> (u32, usize) { let (ri, vi) = (raw_syms, symbols.len()); raw_syms += 1 + s.aux.len() as u32; symbols.push(s); (ri, vi) };

    let main_sec = (!unit.main_text.is_empty()).then(|| { sections.push(CoffSec { name: ".text".into(), chars: IMAGE_SCN_CNT_CODE | 0x2000_0000 | IMAGE_SCN_MEM_READ | 0x0050_0000, data: unit.main_text.clone(), bss_size: 0, relocs: vec![] }); sections.len() - 1 });
    let mut comdat_sec_map = HashMap::new();
    for (fn_idx, buf) in &unit.comdat_texts {
        let si = sections.len();
        sections.push(CoffSec { name: format!(".text${}", unit.fns[*fn_idx].sym_name), chars: IMAGE_SCN_CNT_CODE | 0x2000_0000 | IMAGE_SCN_MEM_READ | 0x1000 | 0x0050_0000, data: buf.clone(), bss_size: 0, relocs: vec![] });
        comdat_sec_map.insert(*fn_idx, si);
    }
    let rdata_sec = (!unit.rodata.is_empty()).then(|| { sections.push(CoffSec { name: ".rdata".into(), chars: IMAGE_SCN_CNT_INIT_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_ALIGN_8B, data: unit.rodata.clone(), bss_size: 0, relocs: vec![] }); sections.len() - 1 });
    let data_sec = (!unit.rw_data.is_empty()).then(|| { sections.push(CoffSec { name: ".data".into(), chars: IMAGE_SCN_CNT_INIT_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE | IMAGE_SCN_ALIGN_8B, data: unit.rw_data.clone(), bss_size: 0, relocs: vec![] }); sections.len() - 1 });
    let bss_sec = (unit.bss_size > 0).then(|| { sections.push(CoffSec { name: ".bss".into(), chars: 0x80 | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE | IMAGE_SCN_ALIGN_8B, data: vec![], bss_size: unit.bss_size as u32, relocs: vec![] }); sections.len() - 1 });
    let sec_of = |b: SecBucket| match b { SecBucket::MainText => main_sec, SecBucket::ComdatText(c) => comdat_sec_map.get(&c).copied(), SecBucket::Rodata => rdata_sec, SecBucket::Data => data_sec, SecBucket::Bss => bss_sec };

    let mut comdat_sec_syms = HashMap::new();
    for (fn_idx, _) in &unit.comdat_texts {
        let si = comdat_sec_map[fn_idx];
        let mut aux = [0u8; 18];
        aux[0..4].copy_from_slice(&(sections[si].data.len() as u32).to_le_bytes());
        aux[14] = 2; // IMAGE_COMDAT_SELECT_ANY
        let (_, vi) = push_sym(CoffSym { name: sections[si].name.clone(), value: 0, sec_num: (si + 1) as i16, sym_type: 0, class: IMAGE_SYM_CLASS_STATIC, aux: vec![aux] });
        comdat_sec_syms.insert(si, vi);
    }
    let rdata_sym = rdata_sec.map(|si| push_sym(CoffSym { name: ".rdata".into(), value: 0, sec_num: (si + 1) as i16, sym_type: 0, class: IMAGE_SYM_CLASS_STATIC, aux: vec![] }).0);
    let mut fn_raw_sym = Vec::with_capacity(unit.fns.len());
    for f in &unit.fns {
        let si = sec_of(f.bucket).ok_or("Missing COFF section")?;
        let class = if f.vis == SymVis::Local { IMAGE_SYM_CLASS_STATIC } else { IMAGE_SYM_CLASS_EXTERNAL };
        fn_raw_sym.push(push_sym(CoffSym { name: f.sym_name.clone(), value: f.offset_in_bucket as u32, sec_num: (si + 1) as i16, sym_type: 0x20, class, aux: vec![] }).0);
    }
    for es in &unit.extra_syms {
        if let Some(si) = sec_of(es.bucket) {
            let class = if es.vis == SymVis::Local { IMAGE_SYM_CLASS_STATIC } else { IMAGE_SYM_CLASS_EXTERNAL };
            push_sym(CoffSym { name: es.sym_name.clone(), value: es.offset as u32, sec_num: (si + 1) as i16, sym_type: 0, class, aux: vec![] });
        }
    }
    let mut ext_raw = HashMap::new();
    for ext in &unit.external_syms {
        ext_raw.insert(ext.clone(), push_sym(CoffSym { name: ext.clone(), value: 0, sec_num: 0, sym_type: 0x20, class: IMAGE_SYM_CLASS_EXTERNAL, aux: vec![] }).0);
    }

    for rel in &unit.relocs {
        let si = sec_of(rel.bucket).ok_or("Missing COFF reloc section")?;
        let (sym_idx, imp_off) = match &rel.target {
            IrTarget::DefinedSym(fi) => (fn_raw_sym[*fi], 0i64),
            IrTarget::RodataOff(o) => (rdata_sym.ok_or("Missing .rdata sym")?, *o as i64),
            IrTarget::ExternalSym(n) => (ext_raw[n.as_str()], 0i64),
        };
        let add = imp_off + rel.addend;
        match rel.kind {
            IrRelocKind::X64CallRel32 | IrRelocKind::X64RipDisp32 | IrRelocKind::DataRel32 => {
                if add != 0 { sections[si].data[rel.offset..rel.offset + 4].copy_from_slice(&(i32::try_from(add).map_err(|_| "COFF REL32 addend overflow".to_string())?).to_le_bytes()); }
                sections[si].relocs.push((rel.offset as u32, sym_idx, 0x0004)); // IMAGE_REL_AMD64_REL32
            }
            IrRelocKind::DataAbs64 => {
                if add != 0 { sections[si].data[rel.offset..rel.offset + 8].copy_from_slice(&(add as u64).to_le_bytes()); }
                sections[si].relocs.push((rel.offset as u32, sym_idx, 0x0001)); // IMAGE_REL_AMD64_ADDR64
            }
            IrRelocKind::DataPc64 => {
                if add != 0 { sections[si].data[rel.offset..rel.offset + 8].copy_from_slice(&(add as u64).to_le_bytes()); }
                sections[si].relocs.push((rel.offset as u32, sym_idx, 0x0018)); // IMAGE_REL_AMD64_PC64
            }
            _ => return Err(format!("Unsupported COFF reloc for `{}` (svh=0x{:016x})", unit.crate_name, unit.svh)),
        }
    }
    for (&si, &vi) in &comdat_sec_syms {
        symbols[vi].aux[0][4..6].copy_from_slice(&(sections[si].relocs.len() as u16).to_le_bytes());
    }

    let (mut strtab, nsecs) = (vec![0u8; 4], sections.len());
    let (mut out, mut meta) = (vec![0u8; 20 + nsecs * 40], Vec::with_capacity(nsecs));
    for sec in &sections {
        let raw_ptr = if sec.data.is_empty() { 0 } else { align_buf(&mut out, 4); let p = out.len() as u32; out.extend_from_slice(&sec.data); p };
        let (rel_ptr, nrel, ovfl) = if sec.relocs.is_empty() { (0, 0, 0) } else {
            align_buf(&mut out, 4);
            let p = out.len() as u32;
            let ov = sec.relocs.len() > 0xFFFE;
            if ov { out.extend_from_slice(&((sec.relocs.len() + 1) as u32).to_le_bytes()); out.extend_from_slice(&[0u8; 6]); }
            for &(va, s, rt) in &sec.relocs { out.extend_from_slice(&va.to_le_bytes()); out.extend_from_slice(&s.to_le_bytes()); out.extend_from_slice(&rt.to_le_bytes()); }
            if ov { (p, 0xFFFF, 0x0100_0000) } else { (p, sec.relocs.len() as u16, 0) }
        };
        meta.push((raw_ptr, rel_ptr, nrel, ovfl));
    }
    align_buf(&mut out, 4);
    let symtab_ptr = out.len() as u32;
    for sym in &symbols {
        out.extend_from_slice(&coff_encode_name8(&mut strtab, &sym.name, false));
        out.extend_from_slice(&sym.value.to_le_bytes());
        out.extend_from_slice(&sym.sec_num.to_le_bytes());
        out.extend_from_slice(&sym.sym_type.to_le_bytes());
        out.push(sym.class); out.push(sym.aux.len() as u8);
        for a in &sym.aux { out.extend_from_slice(a); }
    }
    for (i, sec) in sections.iter().enumerate() {
        let sh = 20 + i * 40;
        out[sh..sh + 8].copy_from_slice(&coff_encode_name8(&mut strtab, &sec.name, true));
        let rsz = if !sec.data.is_empty() { sec.data.len() as u32 } else { sec.bss_size };
        let (rp, relp, nr, ov) = meta[i];
        out[sh + 16..sh + 20].copy_from_slice(&rsz.to_le_bytes());
        out[sh + 20..sh + 24].copy_from_slice(&rp.to_le_bytes());
        out[sh + 24..sh + 28].copy_from_slice(&relp.to_le_bytes());
        out[sh + 32..sh + 34].copy_from_slice(&nr.to_le_bytes());
        out[sh + 36..sh + 40].copy_from_slice(&(sec.chars | ov).to_le_bytes());
    }
    let st_len = strtab.len() as u32;
    strtab[0..4].copy_from_slice(&st_len.to_le_bytes());
    out.extend_from_slice(&strtab);
    out[0..2].copy_from_slice(&0x8664u16.to_le_bytes()); // IMAGE_FILE_MACHINE_AMD64
    out[2..4].copy_from_slice(&(nsecs as u16).to_le_bytes());
    out[8..12].copy_from_slice(&symtab_ptr.to_le_bytes());
    out[12..16].copy_from_slice(&raw_syms.to_le_bytes());
    Ok(out)
}

struct ElfSec { name: String, sh_type: u32, sh_flags: u64, data: Vec<u8>, bss_size: u64, sh_link: u32, sh_info: u32, align: u64, entsize: u64 }
struct ElfSym { name: String, st_info: u8, st_shndx: u16, st_value: u64, st_size: u64 }

fn emit_elf64(unit: &PreparedRelocUnit, e_machine: u16) -> Result<Vec<u8>, String> {
    let mut sections = vec![ElfSec { name: String::new(), sh_type: 0, sh_flags: 0, data: vec![], bss_size: 0, sh_link: 0, sh_info: 0, align: 0, entsize: 0 }];
    let push_sec = |secs: &mut Vec<ElfSec>, name: String, sh_type: u32, sh_flags: u64, data: Vec<u8>, bss_size: u64, align: u64, entsize: u64| {
        secs.push(ElfSec { name, sh_type, sh_flags, data, bss_size, sh_link: 0, sh_info: 0, align, entsize });
        secs.len() - 1
    };
    let main_sec = (!unit.main_text.is_empty()).then(|| push_sec(&mut sections, ".text".into(), SHT_PROGBITS, SHF_ALLOC | 0x4, unit.main_text.clone(), 0, 16, 0));
    let (mut comdat_sec_map, mut group_secs) = (HashMap::new(), Vec::new());
    for (fn_idx, buf) in &unit.comdat_texts {
        let fname = &unit.fns[*fn_idx].sym_name;
        let si = push_sec(&mut sections, format!(".text.{}", fname), SHT_PROGBITS, SHF_ALLOC | 0x4 | 0x200, buf.clone(), 0, 16, 0);
        comdat_sec_map.insert(*fn_idx, si);
        let mut gd = 1u32.to_le_bytes().to_vec(); // GRP_COMDAT
        gd.extend_from_slice(&(si as u32).to_le_bytes());
        group_secs.push((push_sec(&mut sections, format!(".group.{}", fname), SHT_GROUP, 0, gd, 0, 4, 4), *fn_idx));
    }
    let rdata_sec = (!unit.rodata.is_empty()).then(|| push_sec(&mut sections, ".rodata".into(), SHT_PROGBITS, SHF_ALLOC, unit.rodata.clone(), 0, 8, 0));
    let data_sec = (!unit.rw_data.is_empty()).then(|| push_sec(&mut sections, ".data".into(), SHT_PROGBITS, SHF_ALLOC | 0x1, unit.rw_data.clone(), 0, 8, 0));
    let bss_sec = (unit.bss_size > 0).then(|| push_sec(&mut sections, ".bss".into(), SHT_NOBITS, SHF_ALLOC | 0x1, vec![], unit.bss_size as u64, 8, 0));
    let sec_of = |b: SecBucket| match b { SecBucket::MainText => main_sec, SecBucket::ComdatText(c) => comdat_sec_map.get(&c).copied(), SecBucket::Rodata => rdata_sec, SecBucket::Data => data_sec, SecBucket::Bss => bss_sec };

    let mut syms = vec![ElfSym { name: String::new(), st_info: 0, st_shndx: 0, st_value: 0, st_size: 0 }];
    let rdata_sym = rdata_sec.map(|si| { syms.push(ElfSym { name: String::new(), st_info: (STB_LOCAL << 4) | 3, st_shndx: si as u16, st_value: 0, st_size: 0 }); (syms.len() - 1) as u32 });
    let mut fn_elf_sym = vec![0u32; unit.fns.len()];
    for (idx, f) in unit.fns.iter().enumerate().filter(|(_, f)| f.vis == SymVis::Local) {
        let si = sec_of(f.bucket).ok_or("Missing ELF section")?;
        fn_elf_sym[idx] = syms.len() as u32;
        syms.push(ElfSym { name: f.sym_name.clone(), st_info: (STB_LOCAL << 4) | 2, st_shndx: si as u16, st_value: f.offset_in_bucket as u64, st_size: f.len as u64 });
    }
    for es in unit.extra_syms.iter().filter(|e| e.vis == SymVis::Local) {
        if let Some(si) = sec_of(es.bucket) {
            syms.push(ElfSym { name: es.sym_name.clone(), st_info: (STB_LOCAL << 4) | 1, st_shndx: si as u16, st_value: es.offset as u64, st_size: es.size as u64 });
        }
    }
    let first_non_local = syms.len() as u32;
    for (idx, f) in unit.fns.iter().enumerate().filter(|(_, f)| f.vis != SymVis::Local) {
        let si = sec_of(f.bucket).ok_or("Missing ELF section")?;
        let bind = if f.vis == SymVis::WeakComdat { STB_WEAK } else { STB_GLOBAL };
        fn_elf_sym[idx] = syms.len() as u32;
        syms.push(ElfSym { name: f.sym_name.clone(), st_info: (bind << 4) | 2, st_shndx: si as u16, st_value: f.offset_in_bucket as u64, st_size: f.len as u64 });
    }
    for es in unit.extra_syms.iter().filter(|e| e.vis != SymVis::Local) {
        if let Some(si) = sec_of(es.bucket) {
            syms.push(ElfSym { name: es.sym_name.clone(), st_info: (STB_GLOBAL << 4) | 1, st_shndx: si as u16, st_value: es.offset as u64, st_size: es.size as u64 });
        }
    }
    let mut ext_sym_map = HashMap::new();
    for ext in &unit.external_syms {
        ext_sym_map.insert(ext.clone(), syms.len() as u32);
        syms.push(ElfSym { name: ext.clone(), st_info: (STB_GLOBAL << 4) | 2, st_shndx: 0, st_value: 0, st_size: 0 });
    }
    for (gi, fi) in group_secs { sections[gi].sh_info = fn_elf_sym[fi]; }

    let mut per_sec_relas: HashMap<usize, Vec<(u64, u32, u32, i64)>> = HashMap::new();
    for rel in &unit.relocs {
        let si = sec_of(rel.bucket).ok_or("Missing ELF reloc section")?;
        let (sidx, base_off) = match &rel.target {
            IrTarget::DefinedSym(fi) => (fn_elf_sym[*fi], 0i64),
            IrTarget::RodataOff(o) => (rdata_sym.ok_or("Missing .rodata sym")?, *o as i64),
            IrTarget::ExternalSym(n) => (ext_sym_map[n.as_str()], 0i64),
        };
        let add = base_off + rel.addend;
        let list = per_sec_relas.entry(si).or_default();
        match (e_machine, rel.kind) {
            (EM_X86_64, IrRelocKind::X64CallRel32) => list.push((rel.offset as u64, sidx, 4, add - 4)),
            (EM_X86_64, IrRelocKind::X64RipDisp32 | IrRelocKind::DataRel32) => list.push((rel.offset as u64, sidx, 2, add - 4)),
            (EM_X86_64, IrRelocKind::DataAbs64) => list.push((rel.offset as u64, sidx, 1, add)),
            (EM_X86_64, IrRelocKind::DataPc64) => list.push((rel.offset as u64, sidx, 24, add)),
            (EM_AARCH64, IrRelocKind::A64Call26) => list.push((rel.offset as u64, sidx, 283, add)),
            (EM_AARCH64, IrRelocKind::A64AdrLo21) => list.push((rel.offset as u64, sidx, 274, add)),
            (EM_AARCH64, IrRelocKind::A64AdrpAddPair) => {
                list.push((rel.offset as u64, sidx, 275, add));
                list.push(((rel.offset + 4) as u64, sidx, 277, add));
            }
            (EM_AARCH64, IrRelocKind::DataAbs64) => list.push((rel.offset as u64, sidx, 257, add)),
            _ => return Err(format!("Unsupported ELF64 reloc for e_machine={}", e_machine)),
        }
    }
    let mut ordered_relas: Vec<_> = per_sec_relas.into_iter().collect();
    ordered_relas.sort_by_key(|(si, _)| *si);
    for (tsi, relas) in ordered_relas {
        let mut rdata = Vec::with_capacity(relas.len() * 24);
        for (off, s, rt, add) in relas {
            rdata.extend_from_slice(&off.to_le_bytes());
            rdata.extend_from_slice(&(((s as u64) << 32) | (rt as u64)).to_le_bytes());
            rdata.extend_from_slice(&add.to_le_bytes());
        }
        let rname = format!(".rela{}", sections[tsi].name);
        let ri = push_sec(&mut sections, rname, SHT_RELA, 0, rdata, 0, 8, 24);
        sections[ri].sh_info = tsi as u32;
    }

    let (mut strtab, mut sym_data) = (vec![0u8], Vec::with_capacity(syms.len() * 24));
    for sym in &syms {
        let noff = if sym.name.is_empty() { 0 } else { let o = strtab.len() as u32; strtab.extend_from_slice(sym.name.as_bytes()); strtab.push(0); o };
        sym_data.extend_from_slice(&noff.to_le_bytes());
        sym_data.push(sym.st_info); sym_data.push(0);
        sym_data.extend_from_slice(&sym.st_shndx.to_le_bytes());
        sym_data.extend_from_slice(&sym.st_value.to_le_bytes());
        sym_data.extend_from_slice(&sym.st_size.to_le_bytes());
    }
    let strtab_idx = push_sec(&mut sections, ".strtab".into(), SHT_STRTAB, 0, strtab, 0, 1, 0);
    let symtab_idx = push_sec(&mut sections, ".symtab".into(), 2, 0, sym_data, 0, 8, 24);
    sections[symtab_idx].sh_link = strtab_idx as u32;
    sections[symtab_idx].sh_info = first_non_local;
    for s in &mut sections { if s.sh_type == SHT_RELA || s.sh_type == SHT_GROUP { s.sh_link = symtab_idx as u32; } }

    let mut shstrtab = vec![0u8];
    let mut sh_name_offs: Vec<u32> = sections.iter().map(|s| if s.name.is_empty() { 0 } else { let o = shstrtab.len() as u32; shstrtab.extend_from_slice(s.name.as_bytes()); shstrtab.push(0); o }).collect();
    sh_name_offs.push(shstrtab.len() as u32);
    shstrtab.extend_from_slice(b".shstrtab\0");
    let shstrtab_idx = push_sec(&mut sections, ".shstrtab".into(), SHT_STRTAB, 0, shstrtab, 0, 1, 0);

    let (mut out, mut sec_offs) = (vec![0u8; 64], Vec::with_capacity(sections.len()));
    for s in &sections {
        if s.sh_type == 0 || s.sh_type == SHT_NOBITS { sec_offs.push(0u64); }
        else { align_buf(&mut out, (s.align as usize).max(1)); sec_offs.push(out.len() as u64); out.extend_from_slice(&s.data); }
    }
    align_buf(&mut out, 8);
    let e_shoff = out.len() as u64;
    for (i, s) in sections.iter().enumerate() {
        let sz = if s.sh_type == SHT_NOBITS { s.bss_size } else { s.data.len() as u64 };
        out.extend_from_slice(&sh_name_offs[i].to_le_bytes());
        out.extend_from_slice(&s.sh_type.to_le_bytes());
        out.extend_from_slice(&s.sh_flags.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&sec_offs[i].to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&s.sh_link.to_le_bytes());
        out.extend_from_slice(&s.sh_info.to_le_bytes());
        out.extend_from_slice(&s.align.to_le_bytes());
        out.extend_from_slice(&s.entsize.to_le_bytes());
    }
    out[0..4].copy_from_slice(b"\x7FELF");
    out[4] = 2; out[5] = 1; out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    out[18..20].copy_from_slice(&e_machine.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&e_shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&(sections.len() as u16).to_le_bytes());
    out[62..64].copy_from_slice(&(shstrtab_idx as u16).to_le_bytes());
    Ok(out)
}

struct MachoSec { sectname: [u8; 16], segname: [u8; 16], addr: u64, size: u64, align_log2: u32, flags: u32, data: Vec<u8>, relocs: Vec<(i32, u32)> }
struct MachoSym { name: String, n_type: u8, n_sect: u8, n_desc: u16, n_value: u64 }

fn pad16(name: &[u8]) -> [u8; 16] { let mut o = [0u8; 16]; let n = name.len().min(16); o[..n].copy_from_slice(&name[..n]); o }

#[inline]
fn pack_macho_reloc(symnum: u32, pcrel: bool, len: u32, ext: bool, rtype: u32) -> u32 {
    (symnum & 0x00FF_FFFF) | (u32::from(pcrel) << 24) | ((len & 0x3) << 25) | (u32::from(ext) << 27) | ((rtype & 0xF) << 28)
}

fn emit_macho_arm64(unit: &PreparedRelocUnit) -> Result<Vec<u8>, String> {
    let (mut text_data, mut comdat_offs) = (unit.main_text.clone(), HashMap::new());
    for (fi, buf) in &unit.comdat_texts { align_buf(&mut text_data, 4); comdat_offs.insert(*fi, text_data.len()); text_data.extend_from_slice(buf); }
    let (mut sections, mut vm_cursor) = (Vec::<MachoSec>::new(), 0u64);
    let mut add_sec = |sect: &[u8], seg: &[u8], align_log2: u32, flags: u32, data: Vec<u8>, sz: u64| {
        let a = 1u64 << align_log2;
        vm_cursor = (vm_cursor + a - 1) & !(a - 1);
        let addr = vm_cursor;
        vm_cursor += sz;
        sections.push(MachoSec { sectname: pad16(sect), segname: pad16(seg), addr, size: sz, align_log2, flags, data, relocs: vec![] });
        sections.len() - 1
    };
    let text_sec = (!text_data.is_empty()).then(|| { let l = text_data.len() as u64; add_sec(b"__text", b"__TEXT", 2, 0x8000_0400, text_data, l) });
    let const_sec = (!unit.rodata.is_empty()).then(|| { let l = unit.rodata.len() as u64; add_sec(b"__const", b"__TEXT", 3, 0, unit.rodata.clone(), l) });
    let data_sec = (!unit.rw_data.is_empty()).then(|| { let l = unit.rw_data.len() as u64; add_sec(b"__data", b"__DATA", 3, 0, unit.rw_data.clone(), l) });
    let bss_sec = (unit.bss_size > 0).then(|| add_sec(b"__bss", b"__DATA", 3, 0x1, vec![], unit.bss_size as u64));

    let (mut syms, mut fn_sym_idx) = (Vec::<MachoSym>::new(), Vec::with_capacity(unit.fns.len()));
    for f in &unit.fns {
        let si = text_sec.ok_or("Missing Mach-O __text")?;
        let off = match f.bucket { SecBucket::MainText => f.offset_in_bucket, SecBucket::ComdatText(c) => comdat_offs[&c], _ => 0 } as u64;
        let (nt, nd) = match f.vis { SymVis::Local => (N_SECT, 0), SymVis::Global => (N_SECT | N_EXT, 0), SymVis::WeakComdat => (N_SECT | N_EXT, N_WEAK_DEF) };
        fn_sym_idx.push(syms.len() as u32);
        syms.push(MachoSym { name: format!("_{}", f.sym_name), n_type: nt, n_sect: (si + 1) as u8, n_desc: nd, n_value: sections[si].addr + off });
    }
    let const_sym = const_sec.map(|si| { syms.push(MachoSym { name: format!("___rux_const_{}", unit.crate_name), n_type: N_SECT, n_sect: (si + 1) as u8, n_desc: 0, n_value: sections[si].addr }); (syms.len() - 1) as u32 });
    for es in &unit.extra_syms {
        if let Some(si) = match es.bucket { SecBucket::Rodata => const_sec, SecBucket::Data => data_sec, SecBucket::Bss => bss_sec, _ => None } {
            syms.push(MachoSym { name: format!("_{}", es.sym_name), n_type: if es.vis == SymVis::Local { N_SECT } else { N_SECT | N_EXT }, n_sect: (si + 1) as u8, n_desc: 0, n_value: sections[si].addr + es.offset as u64 });
        }
    }
    let mut ext_sym_idx = HashMap::new();
    for ext in &unit.external_syms {
        ext_sym_idx.insert(ext.clone(), syms.len() as u32);
        syms.push(MachoSym { name: format!("_{}", ext), n_type: N_EXT, n_sect: 0, n_desc: 0, n_value: 0 });
    }

    for rel in &unit.relocs {
        let si = match rel.bucket {
            SecBucket::MainText | SecBucket::ComdatText(_) => text_sec.ok_or("Missing Mach-O __text")?,
            SecBucket::Rodata => const_sec.ok_or("Missing Mach-O __const")?,
            SecBucket::Data => data_sec.ok_or("Missing Mach-O __data")?,
            SecBucket::Bss => continue,
        };
        let patch_off = match rel.bucket { SecBucket::ComdatText(c) => comdat_offs[&c] + rel.offset, _ => rel.offset };
        if rel.kind == IrRelocKind::A64AdrLo21 {
            if let IrTarget::RodataOff(ro_off) = rel.target {
                let cs = const_sec.ok_or("Missing Mach-O __const")?;
                let delta = (sections[cs].addr as i64) + (ro_off as i64) + rel.addend - ((sections[si].addr as i64) + (patch_off as i64));
                if !(-(1 << 20)..(1 << 20)).contains(&delta) { return Err("Mach-O ADR imm21 overflow".into()); }
                let orig = u32::from_le_bytes(sections[si].data[patch_off..patch_off + 4].try_into().unwrap());
                let u = (delta as i32) as u32;
                let patched = (orig & 0x9F00_001F) | ((u & 3) << 29) | (((u >> 2) & 0x7FFFF) << 5);
                sections[si].data[patch_off..patch_off + 4].copy_from_slice(&patched.to_le_bytes());
                continue;
            }
        }
        let (sidx, add) = match &rel.target {
            IrTarget::DefinedSym(fi) => (fn_sym_idx[*fi], rel.addend),
            IrTarget::RodataOff(o) => (const_sym.ok_or("Missing __const sym")?, (*o as i64) + rel.addend),
            IrTarget::ExternalSym(n) => (ext_sym_idx[n.as_str()], rel.addend),
        };
        if rel.kind == IrRelocKind::DataAbs64 && add != 0 {
            sections[si].data[patch_off..patch_off + 8].copy_from_slice(&(add as u64).to_le_bytes());
        }
        let rs = &mut sections[si].relocs;
        let push_add = |rs: &mut Vec<(i32, u32)>, roff: i32, a: i64| {
            if a != 0 { rs.push((roff, pack_macho_reloc((a as i32 as u32) & 0x00FF_FFFF, false, 2, false, 10))); }
        };
        match rel.kind {
            IrRelocKind::A64Call26 => { push_add(rs, patch_off as i32, add); rs.push((patch_off as i32, pack_macho_reloc(sidx, true, 2, true, 2))); }
            IrRelocKind::A64AdrpAddPair => {
                push_add(rs, patch_off as i32, add); rs.push((patch_off as i32, pack_macho_reloc(sidx, true, 2, true, 3)));
                push_add(rs, (patch_off + 4) as i32, add); rs.push(((patch_off + 4) as i32, pack_macho_reloc(sidx, false, 2, true, 4)));
            }
            IrRelocKind::DataAbs64 => rs.push((patch_off as i32, pack_macho_reloc(sidx, false, 3, true, 0))),
            _ => return Err("Unsupported Mach-O relocation kind".into()),
        }
    }

    let mut strtab = vec![0u8];
    let n_strx: Vec<u32> = syms.iter().map(|s| { let o = strtab.len() as u32; strtab.extend_from_slice(s.name.as_bytes()); strtab.push(0); o }).collect();
    let seg_cmdsz = 72 + sections.len() * 80;
    let sizeofcmds = seg_cmdsz + 24;
    let mut cursor = align_up(32 + sizeofcmds, 8);
    let (fileoff, mut filesize) = (cursor as u64, 0u64);
    let sec_file_offs: Vec<u32> = sections.iter().map(|s| {
        if (s.flags & 0x1) != 0 || s.data.is_empty() { 0 } else { cursor = align_up(cursor, 1usize << s.align_log2); let p = cursor as u32; cursor += s.data.len(); filesize = (cursor as u64) - fileoff; p }
    }).collect();
    let sec_rel_offs: Vec<u32> = sections.iter().map(|s| {
        if s.relocs.is_empty() { 0 } else { cursor = align_up(cursor, 4); let p = cursor as u32; cursor += s.relocs.len() * 8; p }
    }).collect();
    cursor = align_up(cursor, 8);
    let symoff = cursor as u32;
    cursor += syms.len() * 16;
    let stroff = cursor as u32;
    cursor += strtab.len();

    let mut out = Vec::with_capacity(cursor);
    for v in [MH_MAGIC_64, CPU_TYPE_ARM64, 0, MH_OBJECT, 2, sizeofcmds as u32, 0, 0] { out.extend_from_slice(&v.to_le_bytes()); }
    for v in [LC_SEGMENT_64, seg_cmdsz as u32] { out.extend_from_slice(&v.to_le_bytes()); }
    out.extend_from_slice(&[0u8; 16]);
    for v in [0u64, vm_cursor, fileoff, filesize] { out.extend_from_slice(&v.to_le_bytes()); }
    for v in [7u32, 7, sections.len() as u32, 0] { out.extend_from_slice(&v.to_le_bytes()); }
    for (i, s) in sections.iter().enumerate() {
        out.extend_from_slice(&s.sectname); out.extend_from_slice(&s.segname);
        out.extend_from_slice(&s.addr.to_le_bytes()); out.extend_from_slice(&s.size.to_le_bytes());
        out.extend_from_slice(&sec_file_offs[i].to_le_bytes()); out.extend_from_slice(&s.align_log2.to_le_bytes());
        out.extend_from_slice(&sec_rel_offs[i].to_le_bytes()); out.extend_from_slice(&(s.relocs.len() as u32).to_le_bytes());
        out.extend_from_slice(&s.flags.to_le_bytes()); out.extend_from_slice(&[0u8; 12]);
    }
    for v in [LC_SYMTAB, 24, symoff, syms.len() as u32, stroff, strtab.len() as u32] { out.extend_from_slice(&v.to_le_bytes()); }
    for (i, s) in sections.iter().enumerate() { if !s.data.is_empty() { out.resize(sec_file_offs[i] as usize, 0); out.extend_from_slice(&s.data); } }
    for (i, s) in sections.iter().enumerate() { if !s.relocs.is_empty() { out.resize(sec_rel_offs[i] as usize, 0); for &(a, v) in &s.relocs { out.extend_from_slice(&a.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); } } }
    out.resize(symoff as usize, 0);
    for (i, s) in syms.iter().enumerate() {
        out.extend_from_slice(&n_strx[i].to_le_bytes()); out.push(s.n_type); out.push(s.n_sect);
        out.extend_from_slice(&s.n_desc.to_le_bytes()); out.extend_from_slice(&s.n_value.to_le_bytes());
    }
    out.resize(stroff as usize, 0);
    out.extend_from_slice(&strtab);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rmeta::{mangle_crate_pub_symbol, mangle_mono_symbol};
    use crate::core::OptLevel;
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::isa::{CodeReloc, ExtDataReloc, ExtObjData};
    use crate::link::ext::coff::parse_coff_obj;
    use crate::link::ext::elf_obj::parse_elf_obj;
    use crate::link::ext::{ExtInput, ExtLinkOptions, ExtSymBinding};
    use crate::link::StaticLinker;
    use crate::mir::regalloc::RegAllocPlan;

    fn mk_obj(name: &str, code: Vec<u8>, relocs: Vec<CodeReloc>, strings: Vec<String>) -> ObjectCode {
        ObjectCode { symbol_name: name.into(), code, relocs, strings, regalloc: RegAllocPlan::default(), data_sections: vec![], ext_relocs: vec![], debug_lines: Vec::new(), frame_unwind: None }
    }
    fn mk_rel(call_offset: usize, target: RelocTarget, addr_load_offset: Option<usize>) -> CodeReloc {
        CodeReloc { call_offset, target, addr_load_offset, aux_addr_load_offset: None }
    }

    #[test]
    fn win64_coff_obj_roundtrip_remapping_comdat_and_linking() {
        let pub_sym = mangle_crate_pub_symbol(0x1234_5678, "math", "ops", "calc");
        let mono_sym = mangle_mono_symbol(0xAABB_CCDD_EEFF_0011, "Vec_push");
        let caller_code = vec![0xE8, 0, 0, 0, 0, 0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xF2, 0x0F, 0x10, 0x05, 0, 0, 0, 0, 0xC3];
        let mut o_calc = mk_obj("calc", caller_code, vec![
            mk_rel(0, RelocTarget::UserFn("priv_helper".into()), None),
            mk_rel(5, RelocTarget::RodataAddr { str_idx: 0 }, Some(5)),
            mk_rel(16, RelocTarget::FloatConst { bits: 3.5f64.to_bits(), is_f64: true }, Some(16)),
        ], vec!["hello_coff".into()]);
        o_calc.data_sections.push(ExtObjData { name: "_R12345678_ptr".into(), data: vec![0; 8], align: 8, is_writable: false, is_bss: false, bss_size: 0 });
        o_calc.ext_relocs.push(ExtDataReloc { section_idx: 0, offset: 0, kind: 0, addend: 0, target: RelocTarget::UserFn("calc".into()) });
        let o_priv = mk_obj("priv_helper", vec![0xB8, 42, 0, 0, 0, 0xC3], vec![], vec![]);
        let o_mono = mk_obj(&mono_sym, vec![0xB8, 7, 0, 0, 0, 0xC3], vec![], vec![]);
        let bytes = emit_relocatable_object(TargetTriple::X86_64Windows, "math", 0x1234_5678, &[o_calc, o_priv, o_mono], &[], &[("calc".into(), pub_sym.clone())]).unwrap();
        let parsed = parse_coff_obj("math.obj", &bytes).unwrap();
        assert!(parsed.symbols.iter().any(|s| s.name == pub_sym && s.binding == ExtSymBinding::Global));
        assert!(parsed.symbols.iter().any(|s| s.name == "priv_helper" && s.binding == ExtSymBinding::Local));
        assert!(!parsed.symbols.iter().any(|s| s.name == "calc"));
        assert!(parsed.sections.iter().any(|s| s.comdat_key.as_deref() == Some(mono_sym.as_str()) && s.comdat_selection == 2));
        let main_obj = mk_obj("main", vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3], vec![mk_rel(0, RelocTarget::UserFn(pub_sym.clone()), None), mk_rel(5, RelocTarget::UserFn(mono_sym.clone()), None)], vec![]);
        let img = StaticLinker::link_standalone_objects_with_ext(&[main_obj], &[], 0, TargetTriple::X86_64Windows, OptLevel::O0, &ExtLinkOptions { inputs: vec![ExtInput::ObjectBytes { name: "math.obj".into(), bytes }], ..Default::default() }).unwrap();
        assert_eq!(u64::from_le_bytes(img.code[img.symbol_offsets["_R12345678_ptr"]..img.symbol_offsets["_R12345678_ptr"] + 8].try_into().unwrap()), img.symbol_offsets[&pub_sym] as u64);
    }

    #[test]
    fn linux_x86_64_and_aarch64_elf64_roundtrip_and_vm_exec() {
        let (pub_x64, mono_x64) = (mangle_crate_pub_symbol(0xCAFE_0001, "libx", "", "api"), mangle_mono_symbol(0x9988_7766_5544_3322, "id"));
        let o1 = mk_obj("api", vec![0xE8, 0, 0, 0, 0, 0xC3], vec![mk_rel(0, RelocTarget::UserFn("api_inner".into()), None)], vec![]);
        let o2 = mk_obj("api_inner", vec![0xB8, 11, 0, 0, 0, 0xC3], vec![], vec![]);
        let o3 = mk_obj(&mono_x64, vec![0xB8, 31, 0, 0, 0, 0xC3], vec![], vec![]);
        let vt = LinkVTable { symbol_name: "_R00000001_vt".into(), concrete_size: 16, concrete_align: 8, drop_fn: None, methods: vec!["api".into()] };
        let elf_x64 = emit_relocatable_object(TargetTriple::X86_64Linux, "libx", 0xCAFE_0001, &[o1, o2, o3], &[vt], &[("api".into(), pub_x64.clone())]).unwrap();
        let p_x64 = parse_elf_obj("libx.o", &elf_x64).unwrap();
        assert!(p_x64.symbols.iter().any(|s| s.name == mono_x64 && s.binding == ExtSymBinding::Weak));
        assert!(p_x64.symbols.iter().any(|s| s.name == pub_x64 && s.binding == ExtSymBinding::Global));
        assert!(p_x64.sections.iter().any(|s| s.comdat_key.as_deref() == Some(mono_x64.as_str())));

        let pub_a64 = mangle_crate_pub_symbol(0xDEAD_0002, "liba", "", "entry");
        let entry_code: Vec<u8> = [0xA9BF_7BFDu32, 0x1000_0008, 0xD503_201F, 0xD63F_0100, 0xA8C1_7BFD, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let target_code: Vec<u8> = [0x5280_0540u32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let oa1 = mk_obj("entry", entry_code, vec![mk_rel(4, RelocTarget::UserFnAddr { fn_name: "inner_target".into() }, Some(4))], vec![]);
        let oa2 = mk_obj("inner_target", target_code, vec![], vec![]);
        let elf_a64 = emit_relocatable_object(TargetTriple::AArch64Linux, "liba", 0xDEAD_0002, &[oa1, oa2], &[], &[("entry".into(), pub_a64.clone())]).unwrap();
        assert_eq!(parse_elf_obj("liba.o", &elf_a64).unwrap().arch, crate::link::ext::ExtObjectArch::AArch64);
        let main_a64 = mk_obj("main", [0xA9BF_7BFDu32, 0x9400_0000, 0xA8C1_7BFDu32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect(), vec![mk_rel(4, RelocTarget::UserFn(pub_a64), None)], vec![]);
        let img = StaticLinker::link_standalone_objects_with_ext(&[main_a64], &[], 0, TargetTriple::AArch64Linux, OptLevel::O0, &ExtLinkOptions { inputs: vec![ExtInput::ObjectBytes { name: "liba.o".into(), bytes: elf_a64 }], ..Default::default() }).unwrap();
        assert_eq!(Arm64VerifierVm::execute_at(&img.code, img.entry_offset, 0, 0).unwrap(), 42);
    }

    #[test]
    fn macos_aarch64_macho_object_header_symbols_and_relocs() {
        let (mono_sym, pub_sym) = (mangle_mono_symbol(0x1111_2222_3333_4444, "mac_mono"), mangle_crate_pub_symbol(0x5555_6666, "mac", "", "run"));
        let mut o_run = mk_obj("run", vec![0x00, 0x00, 0x00, 0x94, 0xC0, 0x03, 0x5F, 0xD6], vec![mk_rel(0, RelocTarget::UserFn("ext_fn".into()), None)], vec!["mac_str".into()]);
        o_run.data_sections.push(ExtObjData { name: "_R55556666_mac_ref".into(), data: vec![0; 8], align: 8, is_writable: false, is_bss: false, bss_size: 0 });
        o_run.ext_relocs.push(ExtDataReloc { section_idx: 0, offset: 0, kind: 0, addend: 0, target: RelocTarget::UserFn("run".into()) });
        let o_mono = mk_obj(&mono_sym, vec![0xC0, 0x03, 0x5F, 0xD6], vec![], vec![]);
        let macho = emit_relocatable_object(TargetTriple::AArch64MacOS, "mac", 0x5555_6666, &[o_run, o_mono], &[], &[("run".into(), pub_sym.clone())]).unwrap();
        assert_eq!(u32::from_le_bytes(macho[0..4].try_into().unwrap()), MH_MAGIC_64);
        assert_eq!(u32::from_le_bytes(macho[4..8].try_into().unwrap()), CPU_TYPE_ARM64);
        assert_eq!(u32::from_le_bytes(macho[12..16].try_into().unwrap()), MH_OBJECT);
        assert_eq!(u32::from_le_bytes(macho[32..36].try_into().unwrap()), LC_SEGMENT_64);
        let seg_cmdsz = u32::from_le_bytes(macho[36..40].try_into().unwrap()) as usize;
        let lc_sym_off = 32 + seg_cmdsz;
        assert_eq!(u32::from_le_bytes(macho[lc_sym_off..lc_sym_off + 4].try_into().unwrap()), LC_SYMTAB);
        let (symoff, nsyms, stroff) = (
            u32::from_le_bytes(macho[lc_sym_off + 8..lc_sym_off + 12].try_into().unwrap()) as usize,
            u32::from_le_bytes(macho[lc_sym_off + 12..lc_sym_off + 16].try_into().unwrap()) as usize,
            u32::from_le_bytes(macho[lc_sym_off + 16..lc_sym_off + 20].try_into().unwrap()) as usize,
        );
        let (mut found_pub, mut found_weak_mono) = (false, false);
        for i in 0..nsyms {
            let off = symoff + i * 16;
            let n_strx = u32::from_le_bytes(macho[off..off + 4].try_into().unwrap()) as usize;
            let (n_type, n_desc) = (macho[off + 4], u16::from_le_bytes(macho[off + 6..off + 8].try_into().unwrap()));
            let tail = &macho[stroff + n_strx..];
            let sname = std::str::from_utf8(&tail[..tail.iter().position(|&b| b == 0).unwrap()]).unwrap();
            assert!(sname.starts_with('_'));
            if sname == format!("_{}", pub_sym) { assert_eq!(n_type, N_SECT | N_EXT); found_pub = true; }
            if sname == format!("_{}", mono_sym) { assert_eq!(n_type, N_SECT | N_EXT); assert_eq!(n_desc, N_WEAK_DEF); found_weak_mono = true; }
        }
        assert!(found_pub && found_weak_mono);
    }
}
