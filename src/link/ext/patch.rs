//! High-level Rux `ObjectCode`, `ExtDataReloc`, and external COFF/ELF relocation patching.

use super::reloc::{
    apply_ext_static_reloc, patch_byte_slice_handle, patch_call_reloc, patch_float_const_reloc,
    patch_pc_rel_addr,
};
use super::{
    ExtImportEntry, ExtObject, ExtRelocKind, ExtSymBinding, PlacedSection, PoolStrEntry,
    ResolvedExtSym,
};
use crate::core::{IsaKind, TargetTriple};
use crate::isa::{ObjectCode, RelocTarget};
use crate::link::runtime::{align_buf, SynthesizedRuntime};
use crate::link::vtable::resolve_user_fn;
use crate::link::{DynImportGroup, DynImportPatch, DynImportPatchKind, RwDataReloc};
use crate::mir::MirExternImport;
use std::collections::HashMap;

fn default_crt_lib(target: TargetTriple) -> &'static str {
    match target {
        TargetTriple::X86_64Windows => "ucrtbase.dll",
        TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => "libc.so.6",
        TargetTriple::AArch64MacOS => "libSystem.B.dylib",
    }
}

fn format_dylib_name(target: TargetTriple, raw_lib: &str) -> String {
    let trimmed = raw_lib.trim();
    match target {
        TargetTriple::X86_64Windows => {
            if trimmed.eq_ignore_ascii_case("legacy_stdio_definitions")
                || trimmed.eq_ignore_ascii_case("msvcrt")
            {
                "msvcrt.dll".to_string()
            } else if trimmed.eq_ignore_ascii_case("ucrt") {
                "ucrtbase.dll".to_string()
            } else if trimmed.contains('.') {
                trimmed.to_string()
            } else {
                format!("{}.dll", trimmed)
            }
        }
        TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => {
            if trimmed == "c" {
                "libc.so.6".to_string()
            } else if trimmed.starts_with("lib") || trimmed.contains(".so") {
                trimmed.to_string()
            } else {
                format!("lib{}.so", trimmed)
            }
        }
        TargetTriple::AArch64MacOS => {
            if trimmed == "System" || trimmed == "c" {
                "libSystem.B.dylib".to_string()
            } else if trimmed.starts_with("lib") || trimmed.contains(".dylib") {
                trimmed.to_string()
            } else {
                format!("lib{}.dylib", trimmed)
            }
        }
    }
}

fn intern_dyn_import(
    groups: &mut Vec<DynImportGroup>,
    lib_name: &str,
    sym_name: &str,
) -> Result<(u16, u16), String> {
    let grp_idx = if let Some(pos) = groups.iter().position(|g| g.lib_name == lib_name) {
        pos
    } else {
        let idx = groups.len();
        groups.push(DynImportGroup {
            lib_name: lib_name.to_string(),
            symbols: Vec::new(),
            patches: Vec::new(),
        });
        idx
    };
    let sym_idx = if let Some(pos) = groups[grp_idx]
        .symbols
        .iter()
        .position(|s| s == sym_name)
    {
        pos
    } else {
        let idx = groups[grp_idx].symbols.len();
        groups[grp_idx].symbols.push(sym_name.to_string());
        idx
    };
    let g_u16 = u16::try_from(grp_idx).map_err(|_| "DynImportGroup index exceeded u16".to_string())?;
    let s_u16 = u16::try_from(sym_idx).map_err(|_| "DynImport symbol index exceeded u16".to_string())?;
    Ok((g_u16, s_u16))
}

#[inline]
fn is_valid_patch_slice(code: &[u8], off: usize, len: usize) -> bool {
    off.checked_add(len).is_some_and(|end| end <= code.len())
}

struct ExtLinkContext<'a> {
    target: TargetTriple,
    code: &'a mut Vec<u8>,
    import_entries: &'a HashMap<String, ExtImportEntry>,
    dylib_hints: &'a [String],
    dyn_groups: &'a mut Vec<DynImportGroup>,
    dyn_thunks: &'a mut HashMap<(String, String), usize>,
}

impl<'a> ExtLinkContext<'a> {
    fn resolve_dynamic_lib(&self, explicit_lib: Option<&str>, sym_name: &str) -> String {
        if let Some(entry) = self
            .import_entries
            .get(sym_name)
            .or_else(|| sym_name.strip_prefix("__imp_").and_then(|s| self.import_entries.get(s)))
        {
            return entry.dll_name.clone();
        }
        if let Some(lib) = explicit_lib {
            return format_dylib_name(self.target, lib);
        }
        if let Some(first_hint) = self.dylib_hints.first() {
            return format_dylib_name(self.target, first_hint);
        }
        default_crt_lib(self.target).to_string()
    }

    fn record_dyn_patch(
        &mut self,
        lib_name: &str,
        sym_name: &str,
        patch_offset_in_code: usize,
        kind: DynImportPatchKind,
    ) -> Result<(), String> {
        let (grp_idx, sym_idx) = intern_dyn_import(self.dyn_groups, lib_name, sym_name)?;
        self.dyn_groups[grp_idx as usize].patches.push(DynImportPatch {
            patch_offset_in_code,
            import_group_idx: grp_idx,
            sym_idx,
            kind,
        });
        Ok(())
    }

    fn get_or_emit_x64_jmp_thunk(&mut self, lib_name: &str, sym_name: &str) -> Result<usize, String> {
        let key = (lib_name.to_string(), sym_name.to_string());
        if let Some(&off) = self.dyn_thunks.get(&key) {
            return Ok(off);
        }
        let thunk_off = self.code.len();
        self.code.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        self.record_dyn_patch(lib_name, sym_name, thunk_off, DynImportPatchKind::X64RipDisp32)?;
        self.dyn_thunks.insert(key, thunk_off);
        Ok(thunk_off)
    }

    fn get_or_emit_a64_br_thunk(&mut self, lib_name: &str, sym_name: &str) -> Result<usize, String> {
        let key = (lib_name.to_string(), sym_name.to_string());
        if let Some(&off) = self.dyn_thunks.get(&key) {
            return Ok(off);
        }
        align_buf(self.code, 4);
        let thunk_off = self.code.len();
        self.code.extend_from_slice(&0x9000_0010u32.to_le_bytes());
        self.code.extend_from_slice(&0xF940_0210u32.to_le_bytes());
        self.code.extend_from_slice(&0xD61F_0200u32.to_le_bytes());
        self.record_dyn_patch(lib_name, sym_name, thunk_off, DynImportPatchKind::AArch64AdrpLdr)?;
        self.dyn_thunks.insert(key, thunk_off);
        Ok(thunk_off)
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::link) fn patch_all_ext_relocs(
    target: TargetTriple,
    objects: &[ObjectCode],
    emitted_offsets: &[Option<usize>],
    code: &mut Vec<u8>,
    rw_data: &mut Vec<u8>,
    rw_vbase: usize,
    bss_size: usize,
    symbol_offsets: &HashMap<String, usize>,
    ext_sym_table: &HashMap<String, ResolvedExtSym>,
    import_entries: &HashMap<String, ExtImportEntry>,
    extern_imports: &[MirExternImport],
    dylib_hints: &[String],
    rt: &SynthesizedRuntime,
    fn_strings: &[Vec<PoolStrEntry>],
    rodata_start: usize,
    float_pool: &HashMap<(u64, bool), usize>,
    vtable_offsets: &[Option<usize>],
    rux_data_placed: &[Vec<PlacedSection>],
    ext_objects: &[ExtObject],
    ext_sec_placed: &[Vec<Option<PlacedSection>>],
) -> Result<(Vec<DynImportGroup>, Vec<RwDataReloc>), String> {
    let isa = target.isa();
    let mut dyn_groups: Vec<DynImportGroup> = Vec::new();
    let mut dyn_thunks: HashMap<(String, String), usize> = HashMap::new();
    let mut rw_relocs: Vec<RwDataReloc> = Vec::new();
    let has_rw_or_bss = !rw_data.is_empty() || bss_size > 0;

    for (fn_idx, maybe_base) in emitted_offsets.iter().copied().enumerate() {
        let Some(fn_base) = maybe_base else {
            continue;
        };
        let obj = &objects[fn_idx];
        for reloc in &obj.relocs {
            match &reloc.target {
                RelocTarget::UserFn(callee_name) => {
                    if let Some(target_off) = resolve_user_fn(callee_name, objects, symbol_offsets) {
                        patch_call_reloc(code, isa, fn_base + reloc.call_offset, target_off)?;
                    } else if let Some(resolved) = ext_sym_table.get(callee_name) {
                        patch_call_reloc(code, isa, fn_base + reloc.call_offset, resolved.vaddr)?;
                    } else {
                        return Err(format!(
                            "Undefined function symbol `{}` referenced in `{}`",
                            callee_name, obj.symbol_name
                        ));
                    }
                }
                RelocTarget::UserFnAddr { fn_name } => {
                    let target_off = resolve_user_fn(fn_name, objects, symbol_offsets)
                        .or_else(|| ext_sym_table.get(fn_name).map(|r| r.vaddr))
                        .ok_or_else(|| {
                            format!(
                                "Undefined function address symbol `{}` referenced in `{}`",
                                fn_name, obj.symbol_name
                            )
                        })?;
                    let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    patch_pc_rel_addr(code, isa, fn_base + load_rel, target_off)?;
                    if has_rw_or_bss && target_off >= rw_vbase {
                        let kind = match isa {
                            IsaKind::X86_64 => DynImportPatchKind::X64RipDisp32,
                            IsaKind::AArch64 => DynImportPatchKind::AArch64AdrpLdr,
                        };
                        rw_relocs.push(RwDataReloc {
                            patch_offset_in_code: fn_base + load_rel,
                            rw_offset: target_off - rw_vbase,
                            kind,
                        });
                    }
                }
                RelocTarget::DynImport { group_idx, sym_idx } => {
                    let Some(imp_meta) = extern_imports.get(*sym_idx as usize) else {
                        return Err(format!(
                            "DynImport ({}, {}) out of bounds for MirModule::extern_imports in `{}`",
                            group_idx, sym_idx, obj.symbol_name
                        ));
                    };
                    let link_name = imp_meta.link_name.as_str();
                    let explicit_lib = imp_meta.lib_name.as_deref();
                    let call_pos = fn_base + reloc.call_offset;
                    if let Some(resolved) = ext_sym_table.get(link_name) {
                        if isa == IsaKind::X86_64
                            && is_valid_patch_slice(code, call_pos, 6)
                            && code[call_pos] == 0xFF
                            && code[call_pos + 1] == 0x15
                        {
                            patch_call_reloc(code, isa, call_pos, resolved.vaddr)?;
                            code[call_pos + 5] = 0x90;
                        } else {
                            patch_call_reloc(code, isa, call_pos, resolved.vaddr)?;
                        }
                    } else {
                        let mut ctx = ExtLinkContext {
                            target,
                            code,
                            import_entries,
                            dylib_hints,
                            dyn_groups: &mut dyn_groups,
                            dyn_thunks: &mut dyn_thunks,
                        };
                        let lib_name = ctx.resolve_dynamic_lib(explicit_lib, link_name);
                        let (patch_pos, kind) = match isa {
                            IsaKind::X86_64 => {
                                if is_valid_patch_slice(ctx.code, call_pos, 6)
                                    && ctx.code[call_pos] == 0xFF
                                    && (ctx.code[call_pos + 1] == 0x15
                                        || ctx.code[call_pos + 1] == 0x25)
                                {
                                    (call_pos, DynImportPatchKind::X64RipDisp32)
                                } else if is_valid_patch_slice(ctx.code, call_pos, 5)
                                    && ctx.code[call_pos] == 0xE8
                                {
                                    (call_pos, DynImportPatchKind::X64Rel32Plt)
                                } else {
                                    (call_pos, DynImportPatchKind::X64RipDisp32)
                                }
                            }
                            IsaKind::AArch64 => {
                                if let Some(load_off) = reloc.addr_load_offset {
                                    (fn_base + load_off, DynImportPatchKind::AArch64AdrpLdr)
                                } else {
                                    (call_pos, DynImportPatchKind::AArch64Bl26)
                                }
                            }
                        };
                        ctx.record_dyn_patch(&lib_name, link_name, patch_pos, kind)?;
                    }
                }
                RelocTarget::RuntimePrintInt => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.print_i32()?)?;
                }
                RelocTarget::RuntimePrintIntLn => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.print_i32_ln()?)?;
                }
                RelocTarget::RuntimePrintStr { str_idx, newline } => {
                    let entry = fn_strings[fn_idx].get(*str_idx as usize).copied().ok_or_else(|| {
                        format!("String pool index {} out of bounds in `{}`", str_idx, obj.symbol_name)
                    })?;
                    let str_off = if *newline {
                        entry.nl_off.ok_or_else(|| format!("Missing newline string {}", str_idx))?
                    } else {
                        entry.raw_off
                    };
                    let load_rel = reloc.addr_load_offset.ok_or("Missing addr_load_offset")?;
                    patch_pc_rel_addr(code, isa, fn_base + load_rel, str_off)?;
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.print_str()?)?;
                }
                RelocTarget::ByteSliceHandle { str_idx } => {
                    let entry = fn_strings[fn_idx].get(*str_idx as usize).copied().ok_or_else(|| {
                        format!("String pool index {} out of bounds in `{}`", str_idx, obj.symbol_name)
                    })?;
                    let rel_off = entry.raw_off.saturating_sub(rodata_start);
                    patch_byte_slice_handle(
                        code,
                        isa,
                        fn_base + reloc.call_offset,
                        rel_off,
                        entry.raw_len,
                    )?;
                }
                RelocTarget::RodataAddr { str_idx } => {
                    let entry = fn_strings[fn_idx][*str_idx as usize];
                    let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    patch_pc_rel_addr(code, isa, fn_base + load_rel, entry.raw_off)?;
                }
                RelocTarget::VTableAddr { vtable_idx } => {
                    let target_off = vtable_offsets
                        .get(*vtable_idx as usize)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            format!("Undefined vtable index {} in `{}`", vtable_idx, obj.symbol_name)
                        })?;
                    let load_rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    patch_pc_rel_addr(code, isa, fn_base + load_rel, target_off)?;
                    if has_rw_or_bss && target_off >= rw_vbase {
                        let kind = match isa {
                            IsaKind::X86_64 => DynImportPatchKind::X64RipDisp32,
                            IsaKind::AArch64 => DynImportPatchKind::AArch64AdrpLdr,
                        };
                        rw_relocs.push(RwDataReloc {
                            patch_offset_in_code: fn_base + load_rel,
                            rw_offset: target_off - rw_vbase,
                            kind,
                        });
                    }
                }
                RelocTarget::ImageBaseAddr => {
                    let rel = reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    patch_pc_rel_addr(code, isa, fn_base + rel, rodata_start)?;
                }
                RelocTarget::RuntimeFsWrite { path_str, content_str } => {
                    let p = fn_strings[fn_idx][*path_str as usize];
                    let c = fn_strings[fn_idx][*content_str as usize];
                    let pr = reloc.addr_load_offset.ok_or("Missing addr_load_offset for FsWrite")?;
                    let cr = reloc.aux_addr_load_offset.ok_or("Missing aux_addr_load_offset for FsWrite")?;
                    patch_pc_rel_addr(code, isa, fn_base + pr, p.raw_off)?;
                    patch_pc_rel_addr(code, isa, fn_base + cr, c.raw_off)?;
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.fs_write()?)?;
                }
                RelocTarget::RuntimeFsSize { path_str } => {
                    let p = fn_strings[fn_idx][*path_str as usize];
                    let pr = reloc.addr_load_offset.ok_or("Missing addr_load_offset for FsSize")?;
                    patch_pc_rel_addr(code, isa, fn_base + pr, p.raw_off)?;
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.fs_size()?)?;
                }
                RelocTarget::RuntimeFsReadByte { path_str } => {
                    let p = fn_strings[fn_idx][*path_str as usize];
                    let pr = reloc.addr_load_offset.ok_or("Missing addr_load_offset for FsReadByte")?;
                    patch_pc_rel_addr(code, isa, fn_base + pr, p.raw_off)?;
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.fs_read_byte()?)?;
                }
                RelocTarget::RuntimeOsAllocPage => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.os_alloc_page()?)?;
                }
                RelocTarget::RuntimeVecGrow => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.vec_grow()?)?;
                }
                RelocTarget::RuntimeVecFree => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.vec_free()?)?;
                }
                RelocTarget::RuntimePrintDynStr => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.print_str()?)?;
                }
                RelocTarget::RuntimeFsReadAll => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.fs_read_all()?)?;
                }
                RelocTarget::RuntimeCliArgs => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.cli_args()?)?;
                }
                RelocTarget::RuntimeAssertFail => {
                    patch_call_reloc(code, isa, fn_base + reloc.call_offset, rt.assert_fail()?)?;
                }
                RelocTarget::FloatConst { bits, is_f64 } => {
                    let key = (if *is_f64 { *bits } else { *bits & 0xFFFF_FFFF }, *is_f64);
                    let const_off = *float_pool.get(&key).ok_or("Missing float constant slot")?;
                    patch_float_const_reloc(
                        code,
                        isa,
                        fn_base + reloc.call_offset,
                        reloc.addr_load_offset.map(|o| fn_base + o),
                        const_off,
                    )?;
                }
                RelocTarget::RuntimePrintFloat { is_f64, newline } => {
                    patch_call_reloc(
                        code,
                        isa,
                        fn_base + reloc.call_offset,
                        rt.print_float(*is_f64, *newline)?,
                    )?;
                }
                RelocTarget::RuntimePrintInt64 { signed, newline } => {
                    patch_call_reloc(
                        code,
                        isa,
                        fn_base + reloc.call_offset,
                        rt.print_int64(*signed, *newline)?,
                    )?;
                }
            }
        }

        for drel in &obj.ext_relocs {
            let placed = rux_data_placed[fn_idx]
                .get(drel.section_idx as usize)
                .ok_or_else(|| {
                    format!(
                        "ExtDataReloc section_idx {} out of bounds in `{}`",
                        drel.section_idx, obj.symbol_name
                    )
                })?;
            if placed.in_bss {
                continue;
            }
            let (buf, patch_off, patch_vaddr) = if placed.in_rw_data {
                let po = placed.local_offset + drel.offset;
                let pv = placed.vaddr + drel.offset;
                (&mut rw_data[..], po, pv)
            } else {
                let po = placed.local_offset + drel.offset;
                (&mut code[..], po, po)
            };
            match &drel.target {
                RelocTarget::UserFn(name) | RelocTarget::UserFnAddr { fn_name: name } => {
                    let target_vaddr = resolve_user_fn(name, objects, symbol_offsets)
                        .or_else(|| ext_sym_table.get(name).map(|r| r.vaddr))
                        .ok_or_else(|| format!("Undefined symbol `{}` in ExtDataReloc", name))?;
                    if drel.kind == 0 {
                        let val = (target_vaddr as i64).wrapping_add(drel.addend) as u64;
                        buf[patch_off..patch_off + 8].copy_from_slice(&val.to_le_bytes());
                    } else {
                        let rel = ((target_vaddr as i64) + drel.addend - (patch_vaddr as i64)) as i32;
                        buf[patch_off..patch_off + 4].copy_from_slice(&rel.to_le_bytes());
                    }
                }
                RelocTarget::DynImport { group_idx: _, sym_idx } => {
                    if !placed.in_rw_data {
                        if let Some(imp) = extern_imports.get(*sym_idx as usize) {
                            let lib = if let Some(entry) = import_entries.get(&imp.link_name) {
                                entry.dll_name.clone()
                            } else {
                                imp.lib_name
                                    .as_deref()
                                    .map(|l| format_dylib_name(target, l))
                                    .unwrap_or_else(|| default_crt_lib(target).to_string())
                            };
                            let (gi, si) = intern_dyn_import(&mut dyn_groups, &lib, &imp.link_name)?;
                            dyn_groups[gi as usize].patches.push(DynImportPatch {
                                patch_offset_in_code: patch_off,
                                import_group_idx: gi,
                                sym_idx: si,
                                kind: DynImportPatchKind::Abs64,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for (o_idx, obj) in ext_objects.iter().enumerate() {
        let is_coff = obj.sections.iter().any(|s| s.coff_section_number != 0);
        for rel in &obj.relocs {
            let Some(sec_placed) = ext_sec_placed[o_idx][rel.section_idx] else {
                continue;
            };
            if sec_placed.in_bss {
                continue;
            }
            let sym = &obj.symbols[rel.sym_idx];

            let local_resolved = if sym.binding == ExtSymBinding::Local || sym.is_section_sym {
                sym.section_idx
                    .and_then(|si| ext_sec_placed[o_idx][si])
                    .map(|p| ResolvedExtSym {
                        vaddr: p.vaddr + (sym.offset as usize),
                        sec_vbase: p.vaddr,
                        coff_sec_num: obj.sections[sym.section_idx.unwrap()].coff_section_number,
                        is_weak: false,
                    })
            } else {
                None
            };

            let stripped_imp = sym.name.strip_prefix("__imp_").unwrap_or(&sym.name);
            if sym.name.starts_with("__imp_")
                && local_resolved.is_none()
                && !ext_sym_table.contains_key(&sym.name)
                && !sec_placed.in_rw_data
            {
                if let Some(static_sym) = ext_sym_table.get(stripped_imp).copied() {
                    let patch_off = sec_placed.local_offset + rel.offset;
                    if isa == IsaKind::X86_64
                        && patch_off >= 2
                        && is_valid_patch_slice(code, patch_off - 2, 6)
                        && code[patch_off - 2] == 0xFF
                        && code[patch_off - 1] == 0x15
                    {
                        patch_call_reloc(code, isa, patch_off - 2, static_sym.vaddr)?;
                        code[patch_off + 3] = 0x90;
                        continue;
                    }
                }
            }

            let resolved_sym = local_resolved.or_else(|| ext_sym_table.get(&sym.name).copied());

            if let Some(target_sym) = resolved_sym {
                let (buf, patch_off, patch_vaddr) = if sec_placed.in_rw_data {
                    let po = sec_placed.local_offset + rel.offset;
                    let pv = sec_placed.vaddr + rel.offset;
                    (&mut rw_data[..], po, pv)
                } else {
                    let po = sec_placed.local_offset + rel.offset;
                    (&mut code[..], po, po)
                };
                apply_ext_static_reloc(
                    buf,
                    patch_off,
                    patch_vaddr,
                    rel.kind,
                    target_sym.vaddr,
                    target_sym.sec_vbase,
                    target_sym.coff_sec_num,
                    rel.addend,
                    is_coff,
                )?;
            } else {
                let matched_import = import_entries
                    .get(stripped_imp)
                    .map(|e| (e.dll_name.clone(), e.raw_import_name.clone()))
                    .or_else(|| {
                        extern_imports
                            .iter()
                            .find(|m| m.link_name == sym.name || m.link_name == stripped_imp)
                            .map(|m| {
                                let lib = m
                                    .lib_name
                                    .as_deref()
                                    .map(|l| format_dylib_name(target, l))
                                    .unwrap_or_else(|| default_crt_lib(target).to_string());
                                (lib, m.link_name.clone())
                            })
                    })
                    .or_else(|| {
                        sym.name.starts_with("__imp_").then(|| {
                            let lib = dylib_hints
                                .first()
                                .map(|h| format_dylib_name(target, h))
                                .unwrap_or_else(|| default_crt_lib(target).to_string());
                            (lib, stripped_imp.to_string())
                        })
                    });

                if sym.binding == ExtSymBinding::Weak && matched_import.is_none() {
                    let (buf, patch_off, patch_vaddr) = if sec_placed.in_rw_data {
                        let po = sec_placed.local_offset + rel.offset;
                        let pv = sec_placed.vaddr + rel.offset;
                        (&mut rw_data[..], po, pv)
                    } else {
                        let po = sec_placed.local_offset + rel.offset;
                        (&mut code[..], po, po)
                    };
                    apply_ext_static_reloc(
                        buf,
                        patch_off,
                        patch_vaddr,
                        rel.kind,
                        0,
                        0,
                        0,
                        rel.addend,
                        is_coff,
                    )?;
                    continue;
                }

                let Some((dll_name, import_sym)) = matched_import else {
                    return Err(format!(
                        "Undefined external symbol `{}` referenced in `{}`",
                        sym.name, obj.name
                    ));
                };
                if sec_placed.in_rw_data {
                    return Err(format!(
                        "Dynamic import `{}` referenced in writable data section `{}` unsupported",
                        sym.name, obj.name
                    ));
                }

                let patch_off = sec_placed.local_offset + rel.offset;
                let mut ctx = ExtLinkContext {
                    target,
                    code,
                    import_entries,
                    dylib_hints,
                    dyn_groups: &mut dyn_groups,
                    dyn_thunks: &mut dyn_thunks,
                };
                match rel.kind {
                    ExtRelocKind::X64CoffRel32 { .. } => {
                        if sym.name.starts_with("__imp_")
                            && patch_off >= 2
                            && is_valid_patch_slice(ctx.code, patch_off - 2, 6)
                            && ctx.code[patch_off - 2] == 0xFF
                            && (ctx.code[patch_off - 1] == 0x15
                                || ctx.code[patch_off - 1] == 0x25)
                        {
                            ctx.record_dyn_patch(
                                &dll_name,
                                &import_sym,
                                patch_off - 2,
                                DynImportPatchKind::X64RipDisp32,
                            )?;
                        } else if patch_off >= 1 && ctx.code[patch_off - 1] == 0xE8 {
                            let thunk_off = ctx.get_or_emit_x64_jmp_thunk(&dll_name, &import_sym)?;
                            patch_call_reloc(ctx.code, isa, patch_off - 1, thunk_off)?;
                        } else {
                            ctx.record_dyn_patch(
                                &dll_name,
                                &import_sym,
                                patch_off,
                                DynImportPatchKind::X64RipDisp32,
                            )?;
                        }
                    }
                    ExtRelocKind::X64Plt32 | ExtRelocKind::X64Pc32 => {
                        let start = if patch_off >= 1 && ctx.code[patch_off - 1] == 0xE8 {
                            patch_off - 1
                        } else {
                            patch_off
                        };
                        ctx.record_dyn_patch(
                            &dll_name,
                            &import_sym,
                            start,
                            DynImportPatchKind::X64Rel32Plt,
                        )?;
                    }
                    ExtRelocKind::X64GotPcRel { .. } => {
                        let start = if patch_off >= 2
                            && ctx.code[patch_off - 2] == 0xFF
                            && (ctx.code[patch_off - 1] == 0x15
                                || ctx.code[patch_off - 1] == 0x25)
                        {
                            patch_off - 2
                        } else {
                            patch_off
                        };
                        ctx.record_dyn_patch(
                            &dll_name,
                            &import_sym,
                            start,
                            DynImportPatchKind::X64RipDisp32,
                        )?;
                    }
                    ExtRelocKind::AArch64Call26 | ExtRelocKind::AArch64Jump26 => {
                        ctx.record_dyn_patch(
                            &dll_name,
                            &import_sym,
                            patch_off,
                            DynImportPatchKind::AArch64Bl26,
                        )?;
                    }
                    ExtRelocKind::Abs64 => {
                        ctx.record_dyn_patch(
                            &dll_name,
                            &import_sym,
                            patch_off,
                            DynImportPatchKind::Abs64,
                        )?;
                    }
                    _ => {
                        let thunk_off = match isa {
                            IsaKind::X86_64 => ctx.get_or_emit_x64_jmp_thunk(&dll_name, &import_sym)?,
                            IsaKind::AArch64 => ctx.get_or_emit_a64_br_thunk(&dll_name, &import_sym)?,
                        };
                        apply_ext_static_reloc(
                            ctx.code,
                            patch_off,
                            patch_off,
                            rel.kind,
                            thunk_off,
                            0,
                            0,
                            rel.addend,
                            is_coff,
                        )?;
                    }
                }
            }
        }
    }

    Ok((dyn_groups, rw_relocs))
}
