//! External COFF `.obj`/`.lib` and ELF64 `.o`/`.a` static & dynamic linker orchestration.
//!
//! Boundary invariant: depends strictly on `crate::core`, `crate::mir`, `crate::isa`,
//! and `crate::link` (never referencing `syntax`, `sema`, `emit`, or `service`).

pub mod ar;
pub mod coff;
pub mod dedup;
pub mod elf_obj;
pub(in crate::link) mod patch;
pub(in crate::link) mod reloc;
pub mod reloc_emit;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ar;

pub use reloc_emit::{emit_relocatable_object, emit_relocatable_object_with_externs};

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
            || obj.relocs.iter().any(|r| match &r.target {
                RelocTarget::DynImport { .. } => true,
                RelocTarget::UserFnAddr { fn_name } => fn_name.starts_with("__rux_static_data::"),
                _ => false,
            })
    })
}

fn parse_local_static_bss_spec(sym: &str) -> Option<(usize, usize)> {
    let rest = sym.strip_prefix("__rux_static_data::")?;
    let mut parts = rest.splitn(3, "::");
    let sz: usize = parts.next()?.parse().ok()?;
    let al: usize = parts.next()?.parse().ok()?;
    let _qual = parts.next()?;
    Some((sz.max(8), al.max(1)))
}

pub(in crate::link) fn rewrite_mir_local_statics_for_host_jit(
    mir_mod: &crate::mir::MirModule,
) -> Option<crate::mir::MirModule> {
    if !mir_mod
        .functions
        .iter()
        .any(|f| f.symbol_name.starts_with("__rux_static_get::"))
    {
        return None;
    }
    let mut out = mir_mod.clone();
    for f in &mut out.functions {
        let Some(qual) = f.symbol_name.strip_prefix("__rux_static_get::") else {
            continue;
        };
        let box_name = format!("__rux_static_box_init::{qual}");
        f.agg_slots = 6;
        f.callees = vec![box_name];
        f.call_args_pool.clear();
        f.ptr_offsets.clear();
        f.strings.clear();
        f.float_consts.clear();
        f.inline_asms.clear();
        f.insts = vec![
            crate::mir::MirInst::LoadImm64 {
                dst: 0,
                lo: 0,
                hi: 0,
            },
            crate::mir::MirInst::StackStore64 {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            crate::mir::MirInst::PtrOp(crate::mir::MirPtrOp::AddrOfSlot {
                ptr_slot: 2,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            }),
            crate::mir::MirInst::PtrOp(crate::mir::MirPtrOp::PtrToInt {
                dst: 1,
                ptr_slot: 2,
            }),
            crate::mir::MirInst::FnAddr {
                dst_slot: 4,
                fn_idx: 0,
            },
            crate::mir::MirInst::PtrOp(crate::mir::MirPtrOp::PtrToInt {
                dst: 2,
                ptr_slot: 4,
            }),
            crate::mir::MirInst::StdRt {
                op: crate::mir::StdRtOp::TlsGet,
                dst: 3,
                a: 1,
                b: 2,
                c: u16::MAX,
            },
            crate::mir::MirInst::Ret { src: 3 },
        ];
    }
    Some(out)
}

#[derive(Clone, Copy)]
pub(super) struct ResolvedExtSym {
    pub(super) vaddr: usize,
    pub(super) sec_vbase: usize,
    pub(super) coff_sec_num: u16,
    pub(super) is_weak: bool,
}

#[inline]
pub(super) const fn align_up(value: usize, align: usize) -> usize {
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

fn collect_ext_runtime_relocs(
    ext_objects: &[ExtObject],
    sec_kept: &[Vec<bool>],
    defined: &HashSet<String>,
) -> Vec<crate::isa::CodeReloc> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut relocs = Vec::new();
    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for rel in &obj.relocs {
            if !sec_kept[o_idx].get(rel.section_idx).copied().unwrap_or(false) {
                continue;
            }
            let Some(sym) = obj.symbols.get(rel.sym_idx) else {
                continue;
            };
            if sym.name.is_empty() || defined.contains(&sym.name) {
                continue;
            }
            if !seen.insert(sym.name.as_str()) {
                continue;
            }
            if crate::link::rt_std::is_std_rt_symbol(&sym.name) {
                relocs.push(crate::isa::CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::UserFn(sym.name.clone()),
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
            } else if let Some(rt_target) = reloc_emit::symbol_to_runtime_target(&sym.name) {
                relocs.push(crate::isa::CodeReloc {
                    call_offset: 0,
                    target: rt_target,
                    addr_load_offset: None,
                    aux_addr_load_offset: None,
                });
            }
        }
    }
    relocs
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
    for vt in vtables {
        if let Some(df) = &vt.drop_fn {
            if !defined.contains(df) {
                undefined.insert(df.clone());
            }
        }
        for m in &vt.methods {
            if !defined.contains(m) {
                undefined.insert(m.clone());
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

    let pre_defined_weak_odr: HashSet<String> = symbol_offsets
        .keys()
        .filter(|name| dedup::is_weak_odr_symbol(name))
        .cloned()
        .collect();
    let sec_kept = dedup::plan_comdat_and_weak_dedup(&ext_objects, &pre_defined_weak_odr)?;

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

    // Synthesize native runtime stubs if needed (scanning both Rux objects and external objects).
    let ext_rt_relocs = collect_ext_runtime_relocs(&ext_objects, &sec_kept, &defined);
    let (needs, std_needs) = if ext_rt_relocs.is_empty() {
        (
            scan_needs(objects, &emitted_offsets),
            crate::link::rt_std::scan_std_rt_needs(objects, &emitted_offsets),
        )
    } else {
        let mut proxy_objs = objects.to_vec();
        proxy_objs.push(ObjectCode {
            symbol_name: "__ext_rt_proxy".to_string(),
            code: Vec::new(),
            relocs: ext_rt_relocs,
            strings: Vec::new(),
            regalloc: crate::mir::regalloc::RegAllocPlan::default(),
            data_sections: Vec::new(),
            ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
        });
        let mut proxy_offs = emitted_offsets.to_vec();
        proxy_offs.push(Some(0));
        (
            scan_needs(&proxy_objs, &proxy_offs),
            crate::link::rt_std::scan_std_rt_needs(&proxy_objs, &proxy_offs),
        )
    };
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
    let vtable_offsets = if vtables.is_empty() || ext_objects.is_empty() {
        append_vtable_pool(
            &mut code,
            vtables,
            objects,
            &emitted_offsets,
            opt == OptLevel::O2,
            gc_entry.is_some(),
            &mut symbol_offsets,
        )?
    } else {
        let mut vt_syms = symbol_offsets.clone();
        for (o_idx, obj) in ext_objects.iter().enumerate() {
            for sym in &obj.symbols {
                if sym.name.is_empty() || sym.binding == ExtSymBinding::Undefined {
                    continue;
                }
                if let Some(placed) = sym.section_idx.and_then(|si| ext_sec_placed[o_idx][si]) {
                    vt_syms.entry(sym.name.clone()).or_insert(placed.local_offset + sym.offset as usize);
                }
            }
        }
        let res = append_vtable_pool(
            &mut code,
            vtables,
            objects,
            &emitted_offsets,
            opt == OptLevel::O2,
            gc_entry.is_some(),
            &mut vt_syms,
        )?;
        for (vt, off_opt) in vtables.iter().zip(res.iter()) {
            if let (Some(off), false) = (off_opt, vt.symbol_name.is_empty()) {
                symbol_offsets.entry(vt.symbol_name.clone()).or_insert(*off);
            }
        }
        res
    };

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

    let mut local_static_bss_placed: Vec<(String, usize)> = Vec::new();
    let mut seen_local_static_bss: HashSet<String> = HashSet::new();
    for (o_idx, obj) in objects.iter().enumerate() {
        if emitted_offsets[o_idx].is_none() {
            continue;
        }
        for reloc in &obj.relocs {
            if let RelocTarget::UserFnAddr { fn_name } = &reloc.target {
                if let Some((sz, a)) = parse_local_static_bss_spec(fn_name) {
                    if seen_local_static_bss.insert(fn_name.clone()) {
                        max_bss_align = max_bss_align.max(a);
                        bss_size = align_up(bss_size, a);
                        local_static_bss_placed.push((fn_name.clone(), bss_size));
                        bss_size += sz;
                    }
                }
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
    for vt in vtables {
        if let Some(df) = &vt.drop_fn {
            if !defined.contains(df) {
                undefined.insert(df.clone());
            }
        }
        for m in &vt.methods {
            if !defined.contains(m) {
                undefined.insert(m.clone());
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

    if target == TargetTriple::X86_64Windows && !rw_data.is_empty() && bss_size > 0 {
        let aligned_rw = align_up(rw_data.len(), max_bss_align);
        if aligned_rw > rw_data.len() {
            rw_data.resize(aligned_rw, 0);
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
    for (sym_name, local_offset) in local_static_bss_placed {
        symbol_offsets.insert(sym_name, bss_vbase + local_offset);
    }

    let ext_sym_table = dedup::resolve_ext_symbols(
        &mut symbol_offsets,
        &ext_objects,
        &ext_sec_placed,
        bss_vbase,
        &mut bss_size,
    )?;

    let (mut dyn_groups, rw_relocs) = patch_all_ext_relocs(
        target,
        objects,
        &emitted_offsets,
        &mut code,
        &mut rw_data,
        rw_vbase,
        bss_size,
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
        rw_relocs,
        exports,
        std_rt_mask, debug_info: None,
    })
}
