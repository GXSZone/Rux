//! Extended PE32+ container emission: multi-DLL `.idata`, `.data`/`.bss`, `.edata`,
//! and `DynImportPatch` IAT/PLT relocation patching.

use super::{
    align_up, put_u16, put_u32, put_u64, stub, FILE_ALIGNMENT, HEADERS_RAW_SIZE, IMAGE_BASE,
    SECTION_ALIGNMENT, TEXT_RAW_PTR, TEXT_RVA,
};
use crate::core::TargetTriple;
use crate::emit::{ContainerBreakdown, EmittedBinary};
use crate::link::{DynImportPatchKind, ExportSymbol, LinkedImage, Win64Import};

struct DllImportGroup {
    name: String,
    symbols: Vec<String>,
}

struct PltThunkEntry {
    dll_idx: usize,
    sym_slot: usize,
    offset_in_text: usize,
}

struct IdataLayout {
    bytes: Vec<u8>,
    iat_rva: u32,
    iat_size: u32,
    import_dd_size: u32,
    slot_rvas: Vec<Vec<u32>>,
}

struct SectionSpec {
    name: [u8; 8],
    vsize: u32,
    rva: u32,
    raw_size: u32,
    raw_ptr: u32,
    characteristics: u32,
}

struct ExtendedPeLayout {
    active_win64: Vec<Win64Import>,
    win64_slot_map: [Option<usize>; Win64Import::COUNT],
    ext_slot_map: Vec<Vec<(usize, usize)>>,
    plt_thunks: Vec<PltThunkEntry>,
    text_vsize: u32,
    text_raw_size: u32,
    idata: IdataLayout,
    idata_rva: u32,
    idata_raw_ptr: u32,
    idata_raw_size: u32,
    data_spec: Option<SectionSpec>,
    edata_bytes: Option<Vec<u8>>,
    edata_spec: Option<SectionSpec>,
    size_of_image: u32,
    total_bytes: usize,
}

pub(super) fn breakdown_extended(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
    let stub_len = if image.uses_cli_args {
        stub::build_win64_cli_start_stub(0, 0).0.len()
    } else {
        stub::build_win64_minimal_start_stub(0, 0).0.len()
    };
    let layout = compute_extended_layout(image, stub_len)?;
    Ok(ContainerBreakdown {
        target: TargetTriple::X86_64Windows,
        header_bytes: HEADERS_RAW_SIZE,
        startup_stub_bytes: stub_len,
        text_section_raw: layout.text_raw_size as usize,
        idata_section_raw: layout.idata_raw_size as usize,
        idata_payload_bytes: layout.idata.bytes.len(),
        rodata_bytes: image.sections.rodata_bytes,
        linkedit_bytes: 0,
        total_bytes: layout.total_bytes,
        active_imports: layout.active_win64,
    })
}

pub(super) fn emit_extended(
    image: &LinkedImage,
    arg0: i32,
    arg1: i32,
) -> Result<EmittedBinary, String> {
    let (mut stub, gcl_disp_pos, entry_rel_pos, exit_disp_pos) = if image.uses_cli_args {
        let (s, gcl, entry, exit) = stub::build_win64_cli_start_stub(arg0, arg1);
        (s, Some(gcl), entry, exit)
    } else {
        let (s, entry, exit) = stub::build_win64_minimal_start_stub(arg0, arg1);
        (s, None, entry, exit)
    };
    let stub_len = stub.len();
    let layout = compute_extended_layout(image, stub_len)?;

    patch_stub_relocations(
        &mut stub,
        stub_len,
        image.entry_offset,
        gcl_disp_pos,
        entry_rel_pos,
        exit_disp_pos,
        &layout,
    )?;

    let mut text_section = vec![0u8; layout.text_raw_size as usize];
    text_section[..stub_len].copy_from_slice(&stub);
    text_section[stub_len..stub_len + image.code.len()].copy_from_slice(&image.code);

    emit_plt_thunks(&mut text_section, &layout)?;
    patch_win64_iat(&mut text_section, stub_len, image, &layout)?;
    patch_ext_dyn_imports(&mut text_section, stub_len, image, &layout)?;
    patch_rw_data_relocs(&mut text_section, stub_len, image, &layout)?;

    let headers = build_extended_headers(&layout);
    let mut out = Vec::with_capacity(layout.total_bytes);
    out.extend_from_slice(&headers);
    out.extend_from_slice(&text_section);

    let mut idata_section = vec![0u8; layout.idata_raw_size as usize];
    idata_section[..layout.idata.bytes.len()].copy_from_slice(&layout.idata.bytes);
    out.extend_from_slice(&idata_section);

    if let Some(spec) = &layout.data_spec {
        if spec.raw_size > 0 {
            let mut data_section = vec![0u8; spec.raw_size as usize];
            data_section[..image.rw_data.len()].copy_from_slice(&image.rw_data);
            out.extend_from_slice(&data_section);
        }
    }

    if let (Some(edata_bytes), Some(spec)) = (&layout.edata_bytes, &layout.edata_spec) {
        let mut edata_section = vec![0u8; spec.raw_size as usize];
        edata_section[..edata_bytes.len()].copy_from_slice(edata_bytes);
        out.extend_from_slice(&edata_section);
    }

    debug_assert_eq!(out.len(), layout.total_bytes);

    Ok(EmittedBinary {
        target: TargetTriple::X86_64Windows,
        bytes: out,
        entry_vaddr: IMAGE_BASE + (TEXT_RVA as u64),
    })
}

fn compute_extended_layout(
    image: &LinkedImage,
    stub_len: usize,
) -> Result<ExtendedPeLayout, String> {
    let active_win64 = image.active_win64_imports();
    let mut win64_slot_map = [None; Win64Import::COUNT];
    let mut dll_groups = vec![DllImportGroup {
        name: "KERNEL32.dll".to_string(),
        symbols: Vec::with_capacity(active_win64.len()),
    }];
    for (slot_idx, &imp) in active_win64.iter().enumerate() {
        dll_groups[0].symbols.push(imp.name().to_string());
        win64_slot_map[imp.slot_index()] = Some(slot_idx);
    }

    let mut ext_slot_map = Vec::with_capacity(image.ext_dyn_imports.len());
    for group in &image.ext_dyn_imports {
        if group.symbols.is_empty() {
            ext_slot_map.push(Vec::new());
            continue;
        }
        let dll_idx = match dll_groups
            .iter()
            .position(|d| d.name.eq_ignore_ascii_case(&group.lib_name))
        {
            Some(idx) => idx,
            None => {
                let idx = dll_groups.len();
                dll_groups.push(DllImportGroup {
                    name: group.lib_name.clone(),
                    symbols: Vec::with_capacity(group.symbols.len()),
                });
                idx
            }
        };
        let mut sym_slots = Vec::with_capacity(group.symbols.len());
        for sym in &group.symbols {
            let slot_idx = match dll_groups[dll_idx].symbols.iter().position(|s| s == sym) {
                Some(idx) => idx,
                None => {
                    let idx = dll_groups[dll_idx].symbols.len();
                    dll_groups[dll_idx].symbols.push(sym.clone());
                    idx
                }
            };
            sym_slots.push((dll_idx, slot_idx));
        }
        ext_slot_map.push(sym_slots);
    }

    let mut plt_thunks: Vec<PltThunkEntry> = Vec::new();
    let mut thunk_cursor = stub_len + image.code.len();
    for group in &image.ext_dyn_imports {
        for patch in &group.patches {
            let (dll_idx, sym_slot) = resolve_ext_slot(&ext_slot_map, patch)?;
            let byte_width = match patch.kind {
                DynImportPatchKind::X64RipDisp32 => 6,
                DynImportPatchKind::X64Rel32Plt => {
                    if !plt_thunks
                        .iter()
                        .any(|t| t.dll_idx == dll_idx && t.sym_slot == sym_slot)
                    {
                        plt_thunks.push(PltThunkEntry {
                            dll_idx,
                            sym_slot,
                            offset_in_text: thunk_cursor,
                        });
                        thunk_cursor += 6;
                    }
                    5
                }
                DynImportPatchKind::Abs64 => 8,
                DynImportPatchKind::AArch64Bl26 | DynImportPatchKind::AArch64AdrpLdr => {
                    return Err(
                        "AArch64 DynImportPatchKind is unsupported in x86_64 PE32+ emitter"
                            .to_string(),
                    );
                }
            };
            let end = patch
                .patch_offset_in_code
                .checked_add(byte_width)
                .ok_or_else(|| "PE DynImportPatch offset overflow".to_string())?;
            if end > image.code.len() {
                return Err(format!(
                    "PE DynImportPatch offset {}..{} exceeds code size {}",
                    patch.patch_offset_in_code,
                    end,
                    image.code.len()
                ));
            }
        }
    }

    let text_vsize_usize = thunk_cursor;
    let text_raw_size = align_up(text_vsize_usize.max(1), FILE_ALIGNMENT);
    let text_aligned_vsize = align_up(text_vsize_usize.max(1), SECTION_ALIGNMENT);

    let idata_rva = TEXT_RVA
        .checked_add(text_aligned_vsize as u32)
        .ok_or_else(|| "PE .idata RVA overflow".to_string())?;
    let idata_raw_ptr = TEXT_RAW_PTR
        .checked_add(text_raw_size as u32)
        .ok_or_else(|| "PE .idata PointerToRawData overflow".to_string())?;
    let idata = build_multi_idata(idata_rva, &dll_groups);
    let idata_raw_size = align_up(idata.bytes.len().max(1), FILE_ALIGNMENT);
    let idata_aligned_vsize = align_up(idata.bytes.len().max(1), SECTION_ALIGNMENT);

    let mut next_rva = idata_rva
        .checked_add(idata_aligned_vsize as u32)
        .ok_or_else(|| "PE section RVA overflow after .idata".to_string())?;
    let mut next_raw_ptr = idata_raw_ptr
        .checked_add(idata_raw_size as u32)
        .ok_or_else(|| "PE PointerToRawData overflow after .idata".to_string())?;
    let mut total_bytes = HEADERS_RAW_SIZE + text_raw_size + idata_raw_size;

    let data_rva = next_rva;
    let data_spec = if !image.rw_data.is_empty() || image.bss_size > 0 {
        let vsize_usize = image
            .rw_data
            .len()
            .checked_add(image.bss_size)
            .ok_or_else(|| "PE .data virtual size overflow".to_string())?;
        let raw_size = if image.rw_data.is_empty() {
            0
        } else {
            align_up(image.rw_data.len(), FILE_ALIGNMENT)
        };
        let raw_ptr = if raw_size == 0 { 0 } else { next_raw_ptr };
        let characteristics = if image.rw_data.is_empty() {
            0xC000_0080 // CNT_UNINITIALIZED_DATA | MEM_READ | MEM_WRITE
        } else {
            0xC000_0040 // CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE
        };
        let aligned_vsize = align_up(vsize_usize.max(1), SECTION_ALIGNMENT);
        next_rva = next_rva
            .checked_add(aligned_vsize as u32)
            .ok_or_else(|| "PE section RVA overflow after .data".to_string())?;
        next_raw_ptr = next_raw_ptr
            .checked_add(raw_size as u32)
            .ok_or_else(|| "PE PointerToRawData overflow after .data".to_string())?;
        total_bytes += raw_size;
        Some(SectionSpec {
            name: *b".data\0\0\0",
            vsize: vsize_usize as u32,
            rva: data_rva,
            raw_size: raw_size as u32,
            raw_ptr,
            characteristics,
        })
    } else {
        None
    };

    let (edata_bytes, edata_spec) = if !image.exports.is_empty() {
        let edata_rva = next_rva;
        let bytes = build_edata(
            edata_rva,
            stub_len,
            image.code.len(),
            data_spec.as_ref().map(|s| (s.rva, s.vsize)),
            &image.exports,
        )?;
        let raw_size = align_up(bytes.len().max(1), FILE_ALIGNMENT);
        let aligned_vsize = align_up(bytes.len().max(1), SECTION_ALIGNMENT);
        let spec = SectionSpec {
            name: *b".edata\0\0",
            vsize: bytes.len() as u32,
            rva: edata_rva,
            raw_size: raw_size as u32,
            raw_ptr: next_raw_ptr,
            characteristics: 0x4000_0040, // CNT_INITIALIZED_DATA | MEM_READ
        };
        next_rva = next_rva
            .checked_add(aligned_vsize as u32)
            .ok_or_else(|| "PE SizeOfImage overflow after .edata".to_string())?;
        total_bytes += raw_size;
        (Some(bytes), Some(spec))
    } else {
        (None, None)
    };

    Ok(ExtendedPeLayout {
        active_win64,
        win64_slot_map,
        ext_slot_map,
        plt_thunks,
        text_vsize: text_vsize_usize as u32,
        text_raw_size: text_raw_size as u32,
        idata,
        idata_rva,
        idata_raw_ptr,
        idata_raw_size: idata_raw_size as u32,
        data_spec,
        edata_bytes,
        edata_spec,
        size_of_image: next_rva,
        total_bytes,
    })
}

fn resolve_ext_slot(
    ext_slot_map: &[Vec<(usize, usize)>],
    patch: &crate::link::DynImportPatch,
) -> Result<(usize, usize), String> {
    ext_slot_map
        .get(patch.import_group_idx as usize)
        .and_then(|syms| syms.get(patch.sym_idx as usize))
        .copied()
        .ok_or_else(|| {
            format!(
                "DynImportPatch target ({}, {}) out of bounds",
                patch.import_group_idx, patch.sym_idx
            )
        })
}

fn build_multi_idata(idata_rva: u32, dll_groups: &[DllImportGroup]) -> IdataLayout {
    let idt_size = (dll_groups.len() + 1) * 20;
    let ilt_start = align_up(idt_size, 8);
    let total_table_entries: usize = dll_groups.iter().map(|g| g.symbols.len() + 1).sum();
    let total_table_bytes = total_table_entries * 8;
    let iat_start = ilt_start + total_table_bytes;
    let names_start = iat_start + total_table_bytes;

    let mut dll_name_rvas = Vec::with_capacity(dll_groups.len());
    let mut name_blob = Vec::new();
    for group in dll_groups {
        dll_name_rvas.push(idata_rva + (names_start + name_blob.len()) as u32);
        name_blob.extend_from_slice(group.name.as_bytes());
        name_blob.push(0);
        if name_blob.len() % 2 != 0 {
            name_blob.push(0);
        }
    }

    let mut hint_name_rvas: Vec<Vec<u32>> = Vec::with_capacity(dll_groups.len());
    let mut hint_name_blob = Vec::new();
    for group in dll_groups {
        let mut group_rvas = Vec::with_capacity(group.symbols.len());
        for sym in &group.symbols {
            let rva = idata_rva + (names_start + name_blob.len() + hint_name_blob.len()) as u32;
            group_rvas.push(rva);
            hint_name_blob.extend_from_slice(&0u16.to_le_bytes());
            hint_name_blob.extend_from_slice(sym.as_bytes());
            hint_name_blob.push(0);
            if hint_name_blob.len() % 2 != 0 {
                hint_name_blob.push(0);
            }
        }
        hint_name_rvas.push(group_rvas);
    }

    let total_len = names_start + name_blob.len() + hint_name_blob.len();
    let mut buf = vec![0u8; total_len];

    let mut ilt_cursor = ilt_start;
    let mut iat_cursor = iat_start;
    let mut slot_rvas = Vec::with_capacity(dll_groups.len());

    for (dll_idx, group) in dll_groups.iter().enumerate() {
        let idt_off = dll_idx * 20;
        let group_ilt_rva = idata_rva + ilt_cursor as u32;
        let group_iat_rva = idata_rva + iat_cursor as u32;

        buf[idt_off..idt_off + 4].copy_from_slice(&group_ilt_rva.to_le_bytes());
        buf[idt_off + 12..idt_off + 16].copy_from_slice(&dll_name_rvas[dll_idx].to_le_bytes());
        buf[idt_off + 16..idt_off + 20].copy_from_slice(&group_iat_rva.to_le_bytes());

        let mut group_slot_rvas = Vec::with_capacity(group.symbols.len());
        for &hn_rva in &hint_name_rvas[dll_idx] {
            let val = (hn_rva as u64).to_le_bytes();
            buf[ilt_cursor..ilt_cursor + 8].copy_from_slice(&val);
            buf[iat_cursor..iat_cursor + 8].copy_from_slice(&val);
            group_slot_rvas.push(idata_rva + iat_cursor as u32);
            ilt_cursor += 8;
            iat_cursor += 8;
        }
        // Null-terminate this DLL's ILT and IAT.
        ilt_cursor += 8;
        iat_cursor += 8;
        slot_rvas.push(group_slot_rvas);
    }

    let blob_off = names_start;
    buf[blob_off..blob_off + name_blob.len()].copy_from_slice(&name_blob);
    buf[blob_off + name_blob.len()..].copy_from_slice(&hint_name_blob);

    IdataLayout {
        bytes: buf,
        iat_rva: idata_rva + iat_start as u32,
        iat_size: total_table_bytes as u32,
        import_dd_size: idt_size as u32,
        slot_rvas,
    }
}

fn build_edata(
    edata_rva: u32,
    stub_len: usize,
    code_len: usize,
    data_range: Option<(u32, u32)>,
    exports: &[ExportSymbol],
) -> Result<Vec<u8>, String> {
    let mut sorted: Vec<&ExportSymbol> = exports.iter().collect();
    sorted.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));

    let count = sorted.len();
    let dir_size = 40usize;
    let eat_off = dir_size;
    let npt_off = eat_off + count * 4;
    let ord_off = npt_off + count * 4;
    let str_off = ord_off + count * 2;

    let mut str_blob = b"rux_module.exe\0".to_vec();
    let mod_name_rva = edata_rva + str_off as u32;
    let mut name_rvas = Vec::with_capacity(count);
    let mut eat_rvas = Vec::with_capacity(count);

    for exp in &sorted {
        if exp.is_data {
            let (data_rva, data_vsize) = data_range.ok_or_else(|| {
                format!("Data export `{}` has no .data section", exp.name)
            })?;
            if exp.offset_in_code >= data_vsize as usize {
                return Err(format!(
                    "Data export `{}` offset {} exceeds .data virtual size {}",
                    exp.name, exp.offset_in_code, data_vsize
                ));
            }
            eat_rvas.push(data_rva + exp.offset_in_code as u32);
        } else {
            if exp.offset_in_code >= code_len {
                return Err(format!(
                    "Code export `{}` offset {} exceeds code length {}",
                    exp.name, exp.offset_in_code, code_len
                ));
            }
            eat_rvas.push(TEXT_RVA + (stub_len + exp.offset_in_code) as u32);
        }
        name_rvas.push(edata_rva + (str_off + str_blob.len()) as u32);
        str_blob.extend_from_slice(exp.name.as_bytes());
        str_blob.push(0);
    }

    let mut buf = vec![0u8; str_off + str_blob.len()];
    let mut p = 0usize;
    put_u32(&mut buf, &mut p, 0); // Characteristics
    put_u32(&mut buf, &mut p, 0); // TimeDateStamp
    put_u16(&mut buf, &mut p, 0); // MajorVersion
    put_u16(&mut buf, &mut p, 0); // MinorVersion
    put_u32(&mut buf, &mut p, mod_name_rva); // Name RVA
    put_u32(&mut buf, &mut p, 1); // Ordinal Base
    put_u32(&mut buf, &mut p, count as u32); // NumberOfFunctions
    put_u32(&mut buf, &mut p, count as u32); // NumberOfNames
    put_u32(&mut buf, &mut p, edata_rva + eat_off as u32); // AddressOfFunctions
    put_u32(&mut buf, &mut p, edata_rva + npt_off as u32); // AddressOfNames
    put_u32(&mut buf, &mut p, edata_rva + ord_off as u32); // AddressOfNameOrdinals

    for (i, &fn_rva) in eat_rvas.iter().enumerate() {
        let eo = eat_off + i * 4;
        let no = npt_off + i * 4;
        let oo = ord_off + i * 2;
        buf[eo..eo + 4].copy_from_slice(&fn_rva.to_le_bytes());
        buf[no..no + 4].copy_from_slice(&name_rvas[i].to_le_bytes());
        buf[oo..oo + 2].copy_from_slice(&(i as u16).to_le_bytes());
    }
    buf[str_off..].copy_from_slice(&str_blob);
    Ok(buf)
}

fn patch_stub_relocations(
    stub: &mut [u8],
    stub_len: usize,
    entry_offset: usize,
    gcl_disp_pos: Option<usize>,
    entry_rel_pos: usize,
    exit_disp_pos: usize,
    layout: &ExtendedPeLayout,
) -> Result<(), String> {
    if let Some(gcl_pos) = gcl_disp_pos {
        let gcl_slot = layout.win64_slot_map[Win64Import::GetCommandLineA.slot_index()]
            .ok_or_else(|| "Missing active Win64Import::GetCommandLineA slot".to_string())?;
        let gcl_slot_rva = layout.idata.slot_rvas[0][gcl_slot] as i64;
        let gcl_next_rva = (TEXT_RVA as i64) + (gcl_pos as i64) + 4;
        let gcl_disp32 = i32::try_from(gcl_slot_rva - gcl_next_rva)
            .map_err(|_| "PE GetCommandLineA IAT RIP displacement overflow".to_string())?;
        stub[gcl_pos..gcl_pos + 4].copy_from_slice(&gcl_disp32.to_le_bytes());
    }

    let entry_target_in_text = (stub_len + entry_offset) as i64;
    let entry_next_in_text = (entry_rel_pos + 4) as i64;
    let entry_rel32 = i32::try_from(entry_target_in_text - entry_next_in_text)
        .map_err(|_| "PE entry call rel32 displacement overflow".to_string())?;
    stub[entry_rel_pos..entry_rel_pos + 4].copy_from_slice(&entry_rel32.to_le_bytes());

    let exit_slot = layout.win64_slot_map[Win64Import::ExitProcess.slot_index()]
        .ok_or_else(|| "Missing active Win64Import::ExitProcess slot".to_string())?;
    let exit_slot_rva = layout.idata.slot_rvas[0][exit_slot] as i64;
    let exit_next_rva = (TEXT_RVA as i64) + (exit_disp_pos as i64) + 4;
    let exit_disp32 = i32::try_from(exit_slot_rva - exit_next_rva)
        .map_err(|_| "PE ExitProcess IAT RIP displacement overflow".to_string())?;
    stub[exit_disp_pos..exit_disp_pos + 4].copy_from_slice(&exit_disp32.to_le_bytes());
    Ok(())
}

fn emit_plt_thunks(text_section: &mut [u8], layout: &ExtendedPeLayout) -> Result<(), String> {
    for thunk in &layout.plt_thunks {
        let off = thunk.offset_in_text;
        text_section[off] = 0xFF;
        text_section[off + 1] = 0x25;
        let slot_rva = layout.idata.slot_rvas[thunk.dll_idx][thunk.sym_slot] as i64;
        let next_rip_rva = (TEXT_RVA as i64) + (off as i64) + 6;
        let disp32 = i32::try_from(slot_rva - next_rip_rva)
            .map_err(|_| "PE PLT thunk IAT RIP displacement overflow".to_string())?;
        text_section[off + 2..off + 6].copy_from_slice(&disp32.to_le_bytes());
    }
    Ok(())
}

fn patch_win64_iat(
    text_section: &mut [u8],
    stub_len: usize,
    image: &LinkedImage,
    layout: &ExtendedPeLayout,
) -> Result<(), String> {
    for patch in &image.win64_iat_patches {
        let compact_slot = layout.win64_slot_map[patch.import.slot_index()].ok_or_else(|| {
            format!(
                "Win64 IAT patch import `{}` missing from active imports",
                patch.import.name()
            )
        })?;
        let patch_end = patch
            .disp32_offset_in_code
            .checked_add(4)
            .ok_or_else(|| "Win64 IAT patch offset overflow".to_string())?;
        if patch_end > image.code.len() {
            return Err(format!(
                "Win64 IAT patch offset {}..{} exceeds code size {}",
                patch.disp32_offset_in_code,
                patch_end,
                image.code.len()
            ));
        }
        let disp_pos = stub_len + patch.disp32_offset_in_code;
        let next_rip_rva = (TEXT_RVA as i64) + (disp_pos as i64) + 4;
        let target_slot_rva = layout.idata.slot_rvas[0][compact_slot] as i64;
        let disp32 = i32::try_from(target_slot_rva - next_rip_rva)
            .map_err(|_| "Win64 IAT patch RIP displacement overflow".to_string())?;
        text_section[disp_pos..disp_pos + 4].copy_from_slice(&disp32.to_le_bytes());
    }
    Ok(())
}

fn patch_ext_dyn_imports(
    text_section: &mut [u8],
    stub_len: usize,
    image: &LinkedImage,
    layout: &ExtendedPeLayout,
) -> Result<(), String> {
    for group in &image.ext_dyn_imports {
        for patch in &group.patches {
            let (dll_idx, sym_slot) = resolve_ext_slot(&layout.ext_slot_map, patch)?;
            let target_slot_rva = layout.idata.slot_rvas[dll_idx][sym_slot];
            let pos = stub_len + patch.patch_offset_in_code;
            match patch.kind {
                DynImportPatchKind::X64RipDisp32 => {
                    // `patch_offset_in_code` points to the start of 6B `FF 15 <disp32>`.
                    let disp_pos = pos + 2;
                    let next_rip_rva = (TEXT_RVA as i64) + (pos as i64) + 6;
                    let disp32 = i32::try_from((target_slot_rva as i64) - next_rip_rva)
                        .map_err(|_| "PE DynImportPatch X64RipDisp32 overflow".to_string())?;
                    text_section[disp_pos..disp_pos + 4].copy_from_slice(&disp32.to_le_bytes());
                }
                DynImportPatchKind::X64Rel32Plt => {
                    // `patch_offset_in_code` points to the start of 5B `E8 <rel32>`.
                    let thunk = layout
                        .plt_thunks
                        .iter()
                        .find(|t| t.dll_idx == dll_idx && t.sym_slot == sym_slot)
                        .ok_or_else(|| "Missing PE PLT thunk for DynImportPatch".to_string())?;
                    let disp_pos = pos + 1;
                    let thunk_rva = (TEXT_RVA as i64) + (thunk.offset_in_text as i64);
                    let next_rip_rva = (TEXT_RVA as i64) + (pos as i64) + 5;
                    let rel32 = i32::try_from(thunk_rva - next_rip_rva)
                        .map_err(|_| "PE DynImportPatch X64Rel32Plt overflow".to_string())?;
                    text_section[disp_pos..disp_pos + 4].copy_from_slice(&rel32.to_le_bytes());
                }
                DynImportPatchKind::Abs64 => {
                    let va = IMAGE_BASE + (target_slot_rva as u64);
                    text_section[pos..pos + 8].copy_from_slice(&va.to_le_bytes());
                }
                DynImportPatchKind::AArch64Bl26 | DynImportPatchKind::AArch64AdrpLdr => {
                    return Err(
                        "AArch64 DynImportPatchKind is unsupported in x86_64 PE32+ emitter"
                            .to_string(),
                    );
                }
            }
        }
    }
    Ok(())
}

/// Re-patches PC-relative `.data`/`.bss` references after `.idata` and startup stub placement.
fn patch_rw_data_relocs(
    text_section: &mut [u8],
    stub_len: usize,
    image: &LinkedImage,
    layout: &ExtendedPeLayout,
) -> Result<(), String> {
    if image.rw_relocs.is_empty() {
        return Ok(());
    }
    let data_spec = layout
        .data_spec
        .as_ref()
        .ok_or_else(|| "PE rw_relocs present without .data/.bss section".to_string())?;
    for rel in &image.rw_relocs {
        let pos = stub_len + rel.patch_offset_in_code;
        if pos + 7 > text_section.len() {
            return Err("PE RwDataReloc offset out of bounds in .text".to_string());
        }
        let target_rva = (data_spec.rva as i64) + (rel.rw_offset as i64);
        let next_rip_rva = (TEXT_RVA as i64) + (pos as i64) + 7;
        let disp32 = i32::try_from(target_rva - next_rip_rva)
            .map_err(|_| "PE RwDataReloc X64RipDisp32 displacement overflow".to_string())?;
        text_section[pos + 3..pos + 7].copy_from_slice(&disp32.to_le_bytes());
    }
    Ok(())
}

fn build_extended_headers(layout: &ExtendedPeLayout) -> [u8; HEADERS_RAW_SIZE] {
    let mut h = [0u8; HEADERS_RAW_SIZE];
    let mut sections = Vec::with_capacity(4);
    sections.push(SectionSpec {
        name: *b".text\0\0\0",
        vsize: layout.text_vsize,
        rva: TEXT_RVA,
        raw_size: layout.text_raw_size,
        raw_ptr: TEXT_RAW_PTR,
        characteristics: 0x6000_0020,
    });
    sections.push(SectionSpec {
        name: *b".idata\0\0",
        vsize: layout.idata.bytes.len() as u32,
        rva: layout.idata_rva,
        raw_size: layout.idata_raw_size,
        raw_ptr: layout.idata_raw_ptr,
        characteristics: 0xC000_0040,
    });
    let mut init_data_raw = layout.idata_raw_size;
    let mut uninit_data_size = 0u32;
    if let Some(ds) = &layout.data_spec {
        if ds.raw_size == 0 {
            uninit_data_size = ds.vsize;
        } else {
            init_data_raw += ds.raw_size;
        }
        sections.push(SectionSpec {
            name: ds.name,
            vsize: ds.vsize,
            rva: ds.rva,
            raw_size: ds.raw_size,
            raw_ptr: ds.raw_ptr,
            characteristics: ds.characteristics,
        });
    }
    if let Some(es) = &layout.edata_spec {
        init_data_raw += es.raw_size;
        sections.push(SectionSpec {
            name: es.name,
            vsize: es.vsize,
            rva: es.rva,
            raw_size: es.raw_size,
            raw_ptr: es.raw_ptr,
            characteristics: es.characteristics,
        });
    }

    h[0..2].copy_from_slice(b"MZ");
    h[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    h[0x40..0x44].copy_from_slice(b"PE\0\0");

    let mut p = 0x44usize;
    put_u16(&mut h, &mut p, 0x8664); // IMAGE_FILE_MACHINE_AMD64
    put_u16(&mut h, &mut p, sections.len() as u16);
    put_u32(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 240); // SizeOfOptionalHeader
    put_u16(&mut h, &mut p, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    put_u16(&mut h, &mut p, 0x020B); // PE32+
    h[p] = 14;
    h[p + 1] = 0;
    p += 2;
    put_u32(&mut h, &mut p, layout.text_raw_size);
    put_u32(&mut h, &mut p, init_data_raw);
    put_u32(&mut h, &mut p, uninit_data_size);
    put_u32(&mut h, &mut p, TEXT_RVA);
    put_u32(&mut h, &mut p, TEXT_RVA);
    put_u64(&mut h, &mut p, IMAGE_BASE);
    put_u32(&mut h, &mut p, SECTION_ALIGNMENT as u32);
    put_u32(&mut h, &mut p, FILE_ALIGNMENT as u32);
    put_u16(&mut h, &mut p, 6);
    put_u16(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 6);
    put_u16(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, layout.size_of_image);
    put_u32(&mut h, &mut p, HEADERS_RAW_SIZE as u32);
    put_u32(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 3); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    put_u16(&mut h, &mut p, 0x8100); // NX_COMPAT | TERMINAL_SERVER_AWARE
    put_u64(&mut h, &mut p, 0x0010_0000);
    put_u64(&mut h, &mut p, 0x0000_4000);
    put_u64(&mut h, &mut p, 0x0010_0000);
    put_u64(&mut h, &mut p, 0x0000_1000);
    put_u32(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, 16);
    debug_assert_eq!(p, 0xC8);

    if let Some(es) = &layout.edata_spec {
        h[0xC8..0xCC].copy_from_slice(&es.rva.to_le_bytes());
        h[0xCC..0xD0].copy_from_slice(&es.vsize.to_le_bytes());
    }
    let import_dd = 0xC8 + 8;
    h[import_dd..import_dd + 4].copy_from_slice(&layout.idata_rva.to_le_bytes());
    h[import_dd + 4..import_dd + 8].copy_from_slice(&layout.idata.import_dd_size.to_le_bytes());

    let iat_dd = 0xC8 + 12 * 8;
    h[iat_dd..iat_dd + 4].copy_from_slice(&layout.idata.iat_rva.to_le_bytes());
    h[iat_dd + 4..iat_dd + 8].copy_from_slice(&layout.idata.iat_size.to_le_bytes());

    p = 0x148;
    for sec in &sections {
        h[p..p + 8].copy_from_slice(&sec.name);
        p += 8;
        put_u32(&mut h, &mut p, sec.vsize);
        put_u32(&mut h, &mut p, sec.rva);
        put_u32(&mut h, &mut p, sec.raw_size);
        put_u32(&mut h, &mut p, sec.raw_ptr);
        put_u32(&mut h, &mut p, 0);
        put_u32(&mut h, &mut p, 0);
        put_u16(&mut h, &mut p, 0);
        put_u16(&mut h, &mut p, 0);
        put_u32(&mut h, &mut p, sec.characteristics);
    }
    debug_assert!(p <= HEADERS_RAW_SIZE);

    h
}
