//! External COFF `.obj`/`.lib` and ELF64 `.o`/`.a` static & dynamic linker orchestration.
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, `crate::isa`,
//! and `crate::link` (never referencing `syntax`, `sema`, `emit`, or `service`).

pub mod ar;
pub mod coff;
pub mod elf_obj;
pub(in crate::link) mod patch;
pub(in crate::link) mod reloc;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ar;

use self::ar::{register_object_symbols, ArArchive};
use self::coff::parse_coff_obj;
use self::elf_obj::parse_elf_obj;
use self::patch::patch_all_ext_relocs;
use crate::core::ext_meta::LinkLibKind;
use crate::core::{IsaKind, OptLevel, TargetTriple};
use crate::isa::{ObjectCode, RelocTarget};
use crate::link::icf::fold_and_layout_objects_with_vtables;
use crate::link::runtime::{align_buf, RuntimeKind, RuntimeNeeds, SynthesizedRuntime};
use crate::link::vtable::append_vtable_pool;
use crate::link::{ExportSymbol, ImageLayoutStats, LinkVTable, LinkedImage};
use crate::mir::MirExternImport;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtObjectArch {
    X86_64,
    AArch64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtSectionKind {
    Code,
    Rodata,
    Data,
    Bss,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtSymBinding {
    Local,
    Global,
    Weak,
    WeakExternal,
    Undefined,
    Absolute,
    Common,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtRelocKind {
    Abs64,
    Abs32,
    Abs32Signed,
    Addr32Nb,
    Prel32,
    Pc64,
    X64Pc32,
    X64Plt32,
    X64GotPcRel { relaxable: bool },
    X64CoffRel32 { adjust: u8 },
    CoffSecRel32,
    CoffSectionIdx,
    AArch64Call26,
    AArch64Jump26,
    AArch64AdrLo21,
    AArch64AdrpPgHi21,
    AArch64AddLo12,
    AArch64LdstLo12 { shift: u8 },
    AArch64AdrpGotPage,
    AArch64Ld64GotLo12,
}

#[derive(Debug, Clone)]
pub struct ExtSection {
    pub name: String,
    pub kind: ExtSectionKind,
    pub data: Vec<u8>,
    pub bss_size: usize,
    pub align: u32,
    pub comdat_key: Option<String>,
    pub comdat_selection: u8,
    pub comdat_assoc_section: Option<usize>,
    pub coff_section_number: u16,
}

#[derive(Debug, Clone)]
pub struct ExtSymbol {
    pub name: String,
    pub section_idx: Option<usize>,
    pub offset: u64,
    pub size: usize,
    pub binding: ExtSymBinding,
    pub is_func: bool,
    pub weak_default_sym_idx: Option<usize>,
    pub is_section_sym: bool,
}

#[derive(Debug, Clone)]
pub struct ExtReloc {
    pub section_idx: usize,
    pub offset: usize,
    pub kind: ExtRelocKind,
    pub sym_idx: usize,
    pub addend: i64,
}

#[derive(Debug, Clone)]
pub struct ExtObject {
    pub name: String,
    pub arch: ExtObjectArch,
    pub sections: Vec<ExtSection>,
    pub symbols: Vec<ExtSymbol>,
    pub relocs: Vec<ExtReloc>,
}

#[derive(Debug, Clone)]
pub struct ExtImportEntry {
    pub symbol: String,
    pub raw_import_name: String,
    pub dll_name: String,
    pub is_data: bool,
    pub ordinal: Option<u16>,
}

#[derive(Debug, Clone)]
pub enum ArExtractedMember {
    Object(ExtObject),
    Import(ExtImportEntry),
}

/// External object or static/import library input passed to [`StaticLinker`].
#[derive(Debug, Clone)]
pub enum ExtInput {
    ObjectBytes { name: String, bytes: Vec<u8> },
    ArchiveBytes { name: String, bytes: Vec<u8> },
    FilePath(PathBuf),
}

/// Symbol export request for `cdylib` / `dylib` / `proc-macro` images.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtExportSpec {
    pub export_name: String,
    pub internal_symbol: String,
    pub is_data: bool,
}

/// External linking configuration (`.obj`/`.o`/`.lib`/`.a`, `-L`, `-l`, `MirExternImport`, exports).
#[derive(Debug, Clone, Default)]
pub struct ExtLinkOptions {
    pub inputs: Vec<ExtInput>,
    pub search_paths: Vec<PathBuf>,
    pub link_libs: Vec<(String, LinkLibKind)>,
    pub extern_imports: Vec<MirExternImport>,
    pub exports: Vec<ExtExportSpec>,
}

impl ExtLinkOptions {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
            && self.search_paths.is_empty()
            && self.link_libs.is_empty()
            && self.extern_imports.is_empty()
            && self.exports.is_empty()
    }
}

/// Auto-detects ELF64 `.o` vs COFF `.obj` and parses into [`ExtObject`].
pub fn parse_ext_object(name: &str, bytes: &[u8]) -> Result<ExtObject, String> {
    if bytes.starts_with(b"\x7FELF") {
        parse_elf_obj(name, bytes)
    } else {
        parse_coff_obj(name, bytes)
    }
}

/// Returns `true` if linking requires external FFI, `.data`/`.bss`, dynamic imports, or exports.
/// When `false`, `StaticLinker` executes its zero-bloat fast path with zero extra bytes.
pub(in crate::link) fn has_ext_features(objects: &[ObjectCode], opts: &ExtLinkOptions) -> bool {
    if !opts.is_empty() {
        return true;
    }
    objects.iter().any(|obj| {
        !obj.data_sections.is_empty()
            || !obj.ext_relocs.is_empty()
            || obj
                .relocs
                .iter()
                .any(|r| matches!(r.target, RelocTarget::DynImport { .. }))
    })
}

#[derive(Clone, Copy)]
pub(super) struct ResolvedExtSym {
    pub(super) vaddr: usize,
    pub(super) sec_vbase: usize,
    pub(super) coff_sec_num: u16,
    pub(super) is_weak: bool,
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let a = if align == 0 { 1 } else { align };
    let rem = value % a;
    if rem == 0 {
        value
    } else {
        value + (a - rem)
    }
}

fn find_static_archive_in_paths(search_paths: &[PathBuf], lib_name: &str) -> Option<PathBuf> {
    let candidates = [
        format!("lib{}.a", lib_name),
        format!("{}.lib", lib_name),
        format!("{}.a", lib_name),
    ];
    for dir in search_paths {
        for cand in &candidates {
            let p = dir.join(cand);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn load_inputs(
    opts: &ExtLinkOptions,
) -> Result<(Vec<ExtObject>, Vec<(String, Vec<u8>)>, Vec<String>), String> {
    let mut explicit_objects = Vec::new();
    let mut archive_bufs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut dylib_hints: Vec<String> = Vec::new();

    for input in &opts.inputs {
        match input {
            ExtInput::ObjectBytes { name, bytes } => {
                explicit_objects.push(parse_ext_object(name, bytes)?);
            }
            ExtInput::ArchiveBytes { name, bytes } => {
                archive_bufs.push((name.clone(), bytes.clone()));
            }
            ExtInput::FilePath(path) => {
                let bytes = std::fs::read(path).map_err(|e| {
                    format!("Failed to read external input `{}`: {}", path.display(), e)
                })?;
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("external")
                    .to_string();
                if bytes.starts_with(b"!<arch>\n") {
                    archive_bufs.push((name, bytes));
                } else {
                    explicit_objects.push(parse_ext_object(&name, &bytes)?);
                }
            }
        }
    }

    for (lib_name, kind) in &opts.link_libs {
        let found = if *kind == LinkLibKind::Static || !opts.search_paths.is_empty() {
            find_static_archive_in_paths(&opts.search_paths, lib_name)
        } else {
            None
        };
        if let Some(path) = found {
            let bytes = std::fs::read(&path).map_err(|e| {
                format!("Failed to read static library `{}`: {}", path.display(), e)
            })?;
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(lib_name.as_str())
                .to_string();
            archive_bufs.push((name, bytes));
        } else if *kind == LinkLibKind::Static {
            return Err(format!(
                "Static library `{}` not found in search paths",
                lib_name
            ));
        } else {
            dylib_hints.push(lib_name.clone());
        }
    }

    Ok((explicit_objects, archive_bufs, dylib_hints))
}

fn check_arch_compat(obj: &ExtObject, target: TargetTriple) -> Result<(), String> {
    let expected = match target.isa() {
        IsaKind::X86_64 => ExtObjectArch::X86_64,
        IsaKind::AArch64 => ExtObjectArch::AArch64,
    };
    if obj.arch != expected {
        return Err(format!(
            "External object `{}` architecture {:?} does not match target `{}`",
            obj.name,
            obj.arch,
            target.as_str()
        ));
    }
    Ok(())
}

fn compute_kept_sections(objects: &[ExtObject]) -> Result<Vec<Vec<bool>>, String> {
    let mut seen_comdats: HashSet<String> = HashSet::new();
    let mut kept = Vec::with_capacity(objects.len());

    for obj in objects {
        let mut obj_kept = vec![true; obj.sections.len()];
        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if sec.comdat_assoc_section.is_some() {
                continue;
            }
            if let Some(ref key) = sec.comdat_key {
                if seen_comdats.contains(key) {
                    if sec.comdat_selection == 1 {
                        return Err(format!(
                            "Duplicate NODUPLICATES COMDAT section `{}` in `{}`",
                            key, obj.name
                        ));
                    }
                    obj_kept[s_idx] = false;
                } else {
                    seen_comdats.insert(key.clone());
                }
            }
        }
        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if let Some(parent) = sec.comdat_assoc_section {
                obj_kept[s_idx] = obj_kept.get(parent).copied().unwrap_or(false);
            }
        }
        kept.push(obj_kept);
    }

    Ok(kept)
}

#[derive(Clone, Copy)]
pub(super) struct PlacedSection {
    pub(super) in_rw_data: bool,
    pub(super) in_bss: bool,
    pub(super) local_offset: usize,
    pub(super) vaddr: usize,
}

#[derive(Clone, Copy)]
pub(in crate::link) struct PoolStrEntry {
    pub(in crate::link) raw_off: usize,
    pub(in crate::link) raw_len: usize,
    pub(in crate::link) nl_off: Option<usize>,
}

/// Links Rux `ObjectCode` units together with external `.obj`/`.o`/`.lib`/`.a` inputs,
/// `MirExternImport` dynamic imports, `.data`/`.bss` sections, and symbol exports.
#[allow(clippy::too_many_arguments)]
pub(in crate::link) fn link_objects_with_ext(
    objects: &[ObjectCode],
    vtables: &[LinkVTable],
    entry_index: usize,
    target: TargetTriple,
    opt: OptLevel,
    rt_kind: RuntimeKind,
    entry_uses_params: bool,
    opts: &ExtLinkOptions,
    scan_needs: fn(&[ObjectCode], &[Option<usize>]) -> RuntimeNeeds,
    append_strings: fn(&mut Vec<u8>, &[ObjectCode], &[Option<usize>]) -> Result<Vec<Vec<PoolStrEntry>>, String>,
    append_floats: fn(&mut Vec<u8>, &[ObjectCode], &[Option<usize>]) -> HashMap<(u64, bool), usize>,
) -> Result<LinkedImage, String> {
    if objects.is_empty() {
        return Err("Cannot link empty ObjectCode slice".to_string());
    }
    if entry_index >= objects.len() {
        return Err(format!(
            "Invalid entry_index {} (total objects: {})",
            entry_index,
            objects.len()
        ));
    }

    let isa = target.isa();
    let fn_align = match isa {
        IsaKind::X86_64 => 1,
        IsaKind::AArch64 => 4,
    };

    let (explicit_ext_objs, archive_bufs, dylib_hints) = load_inputs(opts)?;
    for obj in &explicit_ext_objs {
        check_arch_compat(obj, target)?;
    }

    let keep_all_for_ext = !opts.exports.is_empty()
        || !explicit_ext_objs.is_empty()
        || !archive_bufs.is_empty();
    let gc_entry = (opt == OptLevel::O2 && !keep_all_for_ext).then_some(entry_index);
    let layout = fold_and_layout_objects_with_vtables(
        objects,
        vtables,
        fn_align,
        opt == OptLevel::O2,
        gc_entry,
    );
    let mut code = layout.code;
    let emitted_offsets = layout.emitted_offsets;
    let mut symbol_offsets = layout.symbol_offsets;
    let icf = layout.report;
    let function_spans = layout.function_spans;

    let entry_offset = *symbol_offsets
        .get(&objects[entry_index].symbol_name)
        .ok_or_else(|| "Entry function offset missing in symbol table".to_string())?;

    // Seed defined and undefined symbols from live Rux objects + explicit external objects.
    let mut defined: HashSet<String> = symbol_offsets.keys().cloned().collect();
    let mut undefined: BTreeSet<String> = BTreeSet::new();

    for (idx, maybe_base) in emitted_offsets.iter().enumerate() {
        if maybe_base.is_none() {
            continue;
        }
        for reloc in &objects[idx].relocs {
            match &reloc.target {
                RelocTarget::UserFn(name) => {
                    if !crate::link::rt_std::is_std_rt_symbol(name) && !defined.contains(name) {
                        undefined.insert(name.clone());
                    }
                }
                RelocTarget::UserFnAddr { fn_name: name } => {
                    if !defined.contains(name) {
                        undefined.insert(name.clone());
                    }
                }
                RelocTarget::DynImport { group_idx, sym_idx } if *group_idx == u16::MAX => {
                    if let Some(imp) = opts.extern_imports.get(*sym_idx as usize) {
                        if !defined.contains(&imp.link_name) {
                            undefined.insert(imp.link_name.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut ext_objects = explicit_ext_objs;
    for obj in &ext_objects {
        register_object_symbols(obj, &mut defined, &mut undefined);
    }

    // Lazily extract only needed members across all archives until fixed point.
    let mut parsed_archives = Vec::with_capacity(archive_bufs.len());
    for (name, bytes) in &archive_bufs {
        parsed_archives.push(ArArchive::parse(name, bytes)?);
    }
    let mut import_entries: HashMap<String, ExtImportEntry> = HashMap::new();
    loop {
        let before_objs = ext_objects.len();
        let before_imps = import_entries.len();
        for archive in &parsed_archives {
            let extracted = archive.extract_needed_members(&mut defined, &mut undefined)?;
            for member in extracted {
                match member {
                    ArExtractedMember::Object(obj) => {
                        check_arch_compat(&obj, target)?;
                        ext_objects.push(obj);
                    }
                    ArExtractedMember::Import(imp) => {
                        import_entries.insert(imp.symbol.clone(), imp);
                    }
                }
            }
        }
        if ext_objects.len() == before_objs && import_entries.len() == before_imps {
            break;
        }
    }

    let sec_kept = compute_kept_sections(&ext_objects)?;

    // Place external executable `.text` sections into `code`.
    let mut ext_sec_placed: Vec<Vec<Option<PlacedSection>>> = ext_objects
        .iter()
        .map(|o| vec![None; o.sections.len()])
        .collect();
    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if !sec_kept[o_idx][s_idx] || sec.kind != ExtSectionKind::Code {
                continue;
            }
            let min_align = if isa == IsaKind::AArch64 { 4 } else { 1 };
            align_buf(&mut code, (sec.align as usize).max(min_align));
            let off = code.len();
            code.extend_from_slice(&sec.data);
            ext_sec_placed[o_idx][s_idx] = Some(PlacedSection {
                in_rw_data: false,
                in_bss: false,
                local_offset: off,
                vaddr: off,
            });
        }
    }
    let user_code_bytes = code.len();

    // Synthesize native runtime stubs if needed.
    let needs = scan_needs(objects, &emitted_offsets);
    let std_needs = crate::link::rt_std::scan_std_rt_needs(objects, &emitted_offsets);
    let mut win64_iat_patches = Vec::new();
    let rt_start = code.len();
    let rt = SynthesizedRuntime::synthesize(
        &mut code,
        target,
        rt_kind,
        needs,
        &mut win64_iat_patches,
        &mut symbol_offsets,
    )?;
    let std_dyn_imports = crate::link::rt_std::synthesize_std_rt(
        &mut code,
        target,
        rt_kind,
        std_needs,
        &mut symbol_offsets,
    )?;
    let runtime_stub_bytes = code.len().saturating_sub(rt_start);

    // Emit `.rodata`: Rux strings, floats, vtables, Rux read-only ExtObjData, and external `.rdata`/`.rodata`.
    let rodata_start = code.len();
    let fn_strings = append_strings(&mut code, objects, &emitted_offsets)?;
    let float_pool = append_floats(&mut code, objects, &emitted_offsets);
    let vtable_offsets = append_vtable_pool(
        &mut code,
        vtables,
        objects,
        &emitted_offsets,
        opt == OptLevel::O2,
        gc_entry.is_some(),
        &mut symbol_offsets,
    )?;

    let mut rux_data_placed: Vec<Vec<PlacedSection>> = vec![Vec::new(); objects.len()];
    for (o_idx, obj) in objects.iter().enumerate() {
        if emitted_offsets[o_idx].is_none() {
            continue;
        }
        for sec in &obj.data_sections {
            if !sec.is_writable && !sec.is_bss {
                align_buf(&mut code, (sec.align as usize).max(1));
                let off = code.len();
                code.extend_from_slice(&sec.data);
                symbol_offsets.entry(sec.name.clone()).or_insert(off);
                rux_data_placed[o_idx].push(PlacedSection {
                    in_rw_data: false,
                    in_bss: false,
                    local_offset: off,
                    vaddr: off,
                });
            } else {
                rux_data_placed[o_idx].push(PlacedSection {
                    in_rw_data: !sec.is_bss,
                    in_bss: sec.is_bss,
                    local_offset: 0,
                    vaddr: 0,
                });
            }
        }
    }

    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if !sec_kept[o_idx][s_idx] || sec.kind != ExtSectionKind::Rodata {
                continue;
            }
            align_buf(&mut code, (sec.align as usize).max(1));
            let off = code.len();
            code.extend_from_slice(&sec.data);
            ext_sec_placed[o_idx][s_idx] = Some(PlacedSection {
                in_rw_data: false,
                in_bss: false,
                local_offset: off,
                vaddr: off,
            });
        }
    }
    let rodata_bytes = code.len().saturating_sub(rodata_start);

    // Emit `.data` (`rw_data`) and `.bss` (`bss_size`) with page-aligned virtual bases.
    let mut rw_data = Vec::new();
    let mut bss_size = 0usize;
    let mut max_bss_align = 1usize;

    for (o_idx, obj) in objects.iter().enumerate() {
        if emitted_offsets[o_idx].is_none() {
            continue;
        }
        for (d_idx, sec) in obj.data_sections.iter().enumerate() {
            if sec.is_writable && !sec.is_bss {
                align_buf(&mut rw_data, (sec.align as usize).max(1));
                let off = rw_data.len();
                rw_data.extend_from_slice(&sec.data);
                rux_data_placed[o_idx][d_idx].local_offset = off;
            } else if sec.is_bss {
                let a = (sec.align as usize).max(1);
                max_bss_align = max_bss_align.max(a);
                bss_size = align_up(bss_size, a);
                rux_data_placed[o_idx][d_idx].local_offset = bss_size;
                bss_size += sec.bss_size;
            }
        }
    }

    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if !sec_kept[o_idx][s_idx] {
                continue;
            }
            match sec.kind {
                ExtSectionKind::Data => {
                    align_buf(&mut rw_data, (sec.align as usize).max(1));
                    let off = rw_data.len();
                    rw_data.extend_from_slice(&sec.data);
                    ext_sec_placed[o_idx][s_idx] = Some(PlacedSection {
                        in_rw_data: true,
                        in_bss: false,
                        local_offset: off,
                        vaddr: 0,
                    });
                }
                ExtSectionKind::Bss => {
                    let a = (sec.align as usize).max(1);
                    max_bss_align = max_bss_align.max(a);
                    bss_size = align_up(bss_size, a);
                    ext_sec_placed[o_idx][s_idx] = Some(PlacedSection {
                        in_rw_data: false,
                        in_bss: true,
                        local_offset: bss_size,
                        vaddr: 0,
                    });
                    bss_size += sec.bss_size;
                }
                _ => {}
            }
        }
    }

    // Assign virtual bases relative to `code[0]` when `.data` or `.bss` exist.
    let mut has_common_syms = false;
    for obj in &ext_objects {
        if obj
            .symbols
            .iter()
            .any(|s| s.binding == ExtSymBinding::Common)
        {
            has_common_syms = true;
            break;
        }
    }
    let rw_vbase = if !rw_data.is_empty() || bss_size > 0 || has_common_syms {
        align_up(code.len(), 4096)
    } else {
        code.len()
    };

    for (o_idx, obj) in objects.iter().enumerate() {
        if emitted_offsets[o_idx].is_none() {
            continue;
        }
        for (d_idx, sec) in obj.data_sections.iter().enumerate() {
            if sec.is_writable && !sec.is_bss {
                let v = rw_vbase + rux_data_placed[o_idx][d_idx].local_offset;
                rux_data_placed[o_idx][d_idx].vaddr = v;
                symbol_offsets.entry(sec.name.clone()).or_insert(v);
            }
        }
    }
    for o_secs in &mut ext_sec_placed {
        for maybe_p in o_secs.iter_mut() {
            if let Some(p) = maybe_p {
                if p.in_rw_data {
                    p.vaddr = rw_vbase + p.local_offset;
                }
            }
        }
    }

    let bss_vbase = align_up(rw_vbase + rw_data.len(), max_bss_align);
    for (o_idx, obj) in objects.iter().enumerate() {
        if emitted_offsets[o_idx].is_none() {
            continue;
        }
        for (d_idx, sec) in obj.data_sections.iter().enumerate() {
            if sec.is_bss {
                let v = bss_vbase + rux_data_placed[o_idx][d_idx].local_offset;
                rux_data_placed[o_idx][d_idx].vaddr = v;
                symbol_offsets.entry(sec.name.clone()).or_insert(v);
            }
        }
    }
    for o_secs in &mut ext_sec_placed {
        for maybe_p in o_secs.iter_mut() {
            if let Some(p) = maybe_p {
                if p.in_bss {
                    p.vaddr = bss_vbase + p.local_offset;
                }
            }
        }
    }

    // Build global external symbol resolution table (Rux symbols + Global/Weak/Absolute/Common).
    let mut ext_sym_table: HashMap<String, ResolvedExtSym> = HashMap::new();
    for (name, &off) in &symbol_offsets {
        ext_sym_table.insert(
            name.clone(),
            ResolvedExtSym {
                vaddr: off,
                sec_vbase: 0,
                coff_sec_num: 1,
                is_weak: false,
            },
        );
    }

    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for sym in &obj.symbols {
            if sym.name.is_empty() {
                continue;
            }
            match sym.binding {
                ExtSymBinding::Global | ExtSymBinding::Weak => {
                    let Some(s_idx) = sym.section_idx else {
                        continue;
                    };
                    let Some(placed) = ext_sec_placed[o_idx][s_idx] else {
                        continue;
                    };
                    let sec = &obj.sections[s_idx];
                    let vaddr = placed.vaddr + (sym.offset as usize);
                    let is_weak = sym.binding == ExtSymBinding::Weak;
                    let entry = ResolvedExtSym {
                        vaddr,
                        sec_vbase: placed.vaddr,
                        coff_sec_num: sec.coff_section_number,
                        is_weak,
                    };
                    let should_insert = match ext_sym_table.get(&sym.name) {
                        None => true,
                        Some(existing) => existing.is_weak && !is_weak,
                    };
                    if should_insert {
                        ext_sym_table.insert(sym.name.clone(), entry);
                        symbol_offsets.insert(sym.name.clone(), vaddr);
                    }
                }
                ExtSymBinding::Absolute => {
                    ext_sym_table.entry(sym.name.clone()).or_insert(ResolvedExtSym {
                        vaddr: sym.offset as usize,
                        sec_vbase: 0,
                        coff_sec_num: 0,
                        is_weak: false,
                    });
                }
                ExtSymBinding::Common => {
                    if !ext_sym_table.contains_key(&sym.name) {
                        let c_align = sym.size.clamp(1, 16).next_power_of_two();
                        bss_size = align_up(bss_size, c_align);
                        let vaddr = bss_vbase + bss_size;
                        bss_size += sym.size.max(1);
                        ext_sym_table.insert(
                            sym.name.clone(),
                            ResolvedExtSym {
                                vaddr,
                                sec_vbase: bss_vbase,
                                coff_sec_num: 0,
                                is_weak: true,
                            },
                        );
                        symbol_offsets.insert(sym.name.clone(), vaddr);
                    }
                }
                _ => {}
            }
        }
    }

    // Resolve WeakExternal symbols whose own name lacks a strong definition via TagIndex fallback.
    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for sym in &obj.symbols {
            if sym.binding != ExtSymBinding::WeakExternal || ext_sym_table.contains_key(&sym.name) {
                continue;
            }
            if let Some(def_idx) = sym.weak_default_sym_idx {
                if let Some(def_sym) = obj.symbols.get(def_idx) {
                    if let Some(&resolved) = ext_sym_table.get(&def_sym.name) {
                        ext_sym_table.insert(sym.name.clone(), resolved);
                        symbol_offsets.insert(sym.name.clone(), resolved.vaddr);
                    } else if let Some(s_idx) = def_sym.section_idx {
                        if let Some(placed) = ext_sec_placed[o_idx][s_idx] {
                            let vaddr = placed.vaddr + (def_sym.offset as usize);
                            let sec = &obj.sections[s_idx];
                            ext_sym_table.insert(
                                sym.name.clone(),
                                ResolvedExtSym {
                                    vaddr,
                                    sec_vbase: placed.vaddr,
                                    coff_sec_num: sec.coff_section_number,
                                    is_weak: true,
                                },
                            );
                            symbol_offsets.insert(sym.name.clone(), vaddr);
                        }
                    }
                }
            }
        }
    }

    let mut dyn_groups = patch_all_ext_relocs(
        target,
        objects,
        &emitted_offsets,
        &mut code,
        &mut rw_data,
        &symbol_offsets,
        &ext_sym_table,
        &import_entries,
        &opts.extern_imports,
        &dylib_hints,
        &rt,
        &fn_strings,
        rodata_start,
        &float_pool,
        &vtable_offsets,
        &rux_data_placed,
        &ext_objects,
        &ext_sec_placed,
    )?;
    let std_rt_mask = std_needs.std_rt_mask();
    crate::link::rt_std::merge_dyn_import_groups(&mut dyn_groups, std_dyn_imports);

    // Build ExportSymbol list for cdylib / dylib / proc-macro emission.
    let mut exports = Vec::with_capacity(opts.exports.len());
    let mut seen_exports = HashSet::new();
    for exp in &opts.exports {
        if !seen_exports.insert(exp.export_name.clone()) {
            continue;
        }
        let offset_in_code = symbol_offsets
            .get(&exp.internal_symbol)
            .copied()
            .or_else(|| ext_sym_table.get(&exp.internal_symbol).map(|r| r.vaddr))
            .ok_or_else(|| {
                format!(
                    "Exported symbol `{}` (internal `{}`) not found in linked objects",
                    exp.export_name, exp.internal_symbol
                )
            })?;
        exports.push(ExportSymbol {
            name: exp.export_name.clone(),
            offset_in_code,
            is_data: exp.is_data,
        });
    }

    Ok(LinkedImage {
        target,
        opt_level: opt,
        code,
        entry_offset,
        has_console_io: needs.has_console_io(),
        has_sys_io: needs.has_sys_io(),
        uses_cli_args: entry_uses_params,
        win64_iat_patches,
        symbol_offsets,
        icf,
        sections: ImageLayoutStats {
            user_code_bytes,
            runtime_stub_bytes,
            rodata_bytes,
            function_spans,
        },
        ext_dyn_imports: dyn_groups,
        rw_data,
        bss_size,
        exports,
        std_rt_mask,
    })
}
