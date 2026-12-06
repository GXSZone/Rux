//! Windows x86_64 PE32+ DLL (`.dll`) container emitter with `.edata`, optional `.idata`/`.data`,
//! and `.reloc` base relocations for `cdylib` / `dylib` / `proc-macro` crates.

use super::{
    align_up, put_u16, put_u32, put_u64, FILE_ALIGNMENT, SECTION_ALIGNMENT, TEXT_RVA,
};
use crate::core::TargetTriple;
use crate::emit::EmittedBinary;
use crate::link::{DynImportPatch, DynImportPatchKind, ExportSymbol, LinkedImage, Win64Import};

const DLL_IMAGE_BASE: u64 = 0x0000_0001_8000_0000;
const DLL_HEADERS_RAW_SIZE: usize = 0x0400;
const DLL_TEXT_RAW_PTR: u32 = 0x0400;

const IMAGE_FILE_EXECUTABLE_IMAGE: u16 = 0x0002;
const IMAGE_FILE_LARGE_ADDRESS_AWARE: u16 = 0x0020;
const IMAGE_FILE_DLL: u16 = 0x2000;

const IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA: u16 = 0x0020;
const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;
const IMAGE_DLLCHARACTERISTICS_TERMINAL_SERVER_AWARE: u16 = 0x8000;

const IMAGE_REL_BASED_DIR64: u16 = 10;

struct DllImportGroup {
    name: String,
    symbols: Vec<String>,
}

struct PltThunk {
    dll_idx: usize,
    sym_slot: usize,
    offset_in_text: usize,
}

struct SectionInfo {
    name: [u8; 8],
    vsize: u32,
    rva: u32,
    raw_size: u32,
    raw_ptr: u32,
    characteristics: u32,
}

struct IdataBlob {
    bytes: Vec<u8>,
    iat_rva: u32,
    iat_size: u32,
    idt_size: u32,
    slot_rvas: Vec<Vec<u32>>,
}

/// Packages a relocated `LinkedImage` into a Windows x86_64 PE32+ DLL (`.dll`).
pub(super) fn emit_dll(image: &LinkedImage) -> Result<EmittedBinary, String> {
    // 1. Minimal DllMain stub returning TRUE (1) in EAX, padded to 16 bytes.
    let dll_main_stub: [u8; 16] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (TRUE)
        0xC3, // ret
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    ];
    let stub_len = dll_main_stub.len();

    // 2. Collect optional KERNEL32 Win64Import patches and external DLL imports.
    let mut win64_imports: Vec<Win64Import> = Vec::new();
    for patch in &image.win64_iat_patches {
        if !win64_imports.contains(&patch.import) {
            win64_imports.push(patch.import);
        }
    }
    let mut win64_slot_map = [None; Win64Import::COUNT];
    let mut dll_groups: Vec<DllImportGroup> = Vec::new();
    if !win64_imports.is_empty() {
        let mut syms = Vec::with_capacity(win64_imports.len());
        for (idx, &imp) in win64_imports.iter().enumerate() {
            syms.push(imp.name().to_string());
            win64_slot_map[imp.slot_index()] = Some(idx);
        }
        dll_groups.push(DllImportGroup {
            name: "KERNEL32.dll".to_string(),
            symbols: syms,
        });
    }

    let mut ext_slot_map: Vec<Vec<(usize, usize)>> = Vec::with_capacity(image.ext_dyn_imports.len());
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

    // 3. Plan PLT thunks and validate DynImportPatch bounds.
    let mut plt_thunks: Vec<PltThunk> = Vec::new();
    let mut text_cursor = stub_len + image.code.len();
    for group in &image.ext_dyn_imports {
        for patch in &group.patches {
            let (dll_idx, sym_slot) = resolve_slot(&ext_slot_map, patch)?;
            let width = match patch.kind {
                DynImportPatchKind::X64RipDisp32 => 6,
                DynImportPatchKind::X64Rel32Plt => {
                    if !plt_thunks
                        .iter()
                        .any(|t| t.dll_idx == dll_idx && t.sym_slot == sym_slot)
                    {
                        plt_thunks.push(PltThunk {
                            dll_idx,
                            sym_slot,
                            offset_in_text: text_cursor,
                        });
                        text_cursor += 6;
                    }
                    5
                }
                DynImportPatchKind::Abs64 => 8,
                DynImportPatchKind::AArch64Bl26 | DynImportPatchKind::AArch64AdrpLdr => {
                    return Err(
                        "AArch64 DynImportPatchKind is unsupported in x86_64 PE32+ DLL emitter"
                            .to_string(),
                    );
                }
            };
            let end = patch
                .patch_offset_in_code
                .checked_add(width)
                .ok_or_else(|| "PE DLL DynImportPatch offset overflow".to_string())?;
            if end > image.code.len() {
                return Err(format!(
                    "PE DLL DynImportPatch offset {}..{} exceeds code size {}",
                    patch.patch_offset_in_code,
                    end,
                    image.code.len()
                ));
            }
        }
    }

    // 4. Plan section RVAs and raw file offsets.
    let text_vsize = text_cursor.max(1) as u32;
    let text_raw_size = align_up(text_cursor.max(1), FILE_ALIGNMENT);
    let text_aligned_vsize = align_up(text_cursor.max(1), SECTION_ALIGNMENT);

    let mut next_rva = TEXT_RVA
        .checked_add(text_aligned_vsize as u32)
        .ok_or_else(|| "PE DLL section RVA overflow after .text".to_string())?;
    let mut next_raw_ptr = DLL_TEXT_RAW_PTR
        .checked_add(text_raw_size as u32)
        .ok_or_else(|| "PE DLL PointerToRawData overflow after .text".to_string())?;

    let mut sections = Vec::with_capacity(5);
    sections.push(SectionInfo {
        name: *b".text\0\0\0",
        vsize: text_vsize,
        rva: TEXT_RVA,
        raw_size: text_raw_size as u32,
        raw_ptr: DLL_TEXT_RAW_PTR,
        characteristics: 0x6000_0020, // CNT_CODE | MEM_EXECUTE | MEM_READ
    });

    // Optional `.idata`
    let idata_blob = if !dll_groups.is_empty() {
        let idata_rva = next_rva;
        let blob = build_dll_idata(idata_rva, &dll_groups);
        let raw_size = align_up(blob.bytes.len().max(1), FILE_ALIGNMENT);
        let aligned_vsize = align_up(blob.bytes.len().max(1), SECTION_ALIGNMENT);
        sections.push(SectionInfo {
            name: *b".idata\0\0",
            vsize: blob.bytes.len() as u32,
            rva: idata_rva,
            raw_size: raw_size as u32,
            raw_ptr: next_raw_ptr,
            characteristics: 0xC000_0040, // CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE
        });
        next_rva = next_rva
            .checked_add(aligned_vsize as u32)
            .ok_or_else(|| "PE DLL RVA overflow after .idata".to_string())?;
        next_raw_ptr = next_raw_ptr
            .checked_add(raw_size as u32)
            .ok_or_else(|| "PE DLL file offset overflow after .idata".to_string())?;
        Some((idata_rva, blob, raw_size))
    } else {
        None
    };

    // Optional `.data` / `.bss`
    let data_info = if !image.rw_data.is_empty() || image.bss_size > 0 {
        let vsize_usize = image
            .rw_data
            .len()
            .checked_add(image.bss_size)
            .ok_or_else(|| "PE DLL .data virtual size overflow".to_string())?;
        let raw_size = if image.rw_data.is_empty() {
            0
        } else {
            align_up(image.rw_data.len(), FILE_ALIGNMENT)
        };
        let raw_ptr = if raw_size == 0 { 0 } else { next_raw_ptr };
        let chars = if image.rw_data.is_empty() {
            0xC000_0080
        } else {
            0xC000_0040
        };
        let data_rva = next_rva;
        let aligned_vsize = align_up(vsize_usize.max(1), SECTION_ALIGNMENT);
        sections.push(SectionInfo {
            name: *b".data\0\0\0",
            vsize: vsize_usize as u32,
            rva: data_rva,
            raw_size: raw_size as u32,
            raw_ptr,
            characteristics: chars,
        });
        next_rva = next_rva
            .checked_add(aligned_vsize as u32)
            .ok_or_else(|| "PE DLL RVA overflow after .data".to_string())?;
        next_raw_ptr = next_raw_ptr
            .checked_add(raw_size as u32)
            .ok_or_else(|| "PE DLL file offset overflow after .data".to_string())?;
        Some((data_rva, vsize_usize as u32, raw_size))
    } else {
        None
    };

    // Optional `.edata`
    let edata_info = if !image.exports.is_empty() {
        let edata_rva = next_rva;
        let bytes = build_dll_edata(
            edata_rva,
            stub_len,
            image.code.len(),
            data_info.map(|(r, vs, _)| (r, vs)),
            &image.exports,
        )?;
        let raw_size = align_up(bytes.len().max(1), FILE_ALIGNMENT);
        let aligned_vsize = align_up(bytes.len().max(1), SECTION_ALIGNMENT);
        sections.push(SectionInfo {
            name: *b".edata\0\0",
            vsize: bytes.len() as u32,
            rva: edata_rva,
            raw_size: raw_size as u32,
            raw_ptr: next_raw_ptr,
            characteristics: 0x4000_0040, // CNT_INITIALIZED_DATA | MEM_READ
        });
        next_rva = next_rva
            .checked_add(aligned_vsize as u32)
            .ok_or_else(|| "PE DLL RVA overflow after .edata".to_string())?;
        next_raw_ptr = next_raw_ptr
            .checked_add(raw_size as u32)
            .ok_or_else(|| "PE DLL file offset overflow after .edata".to_string())?;
        Some((edata_rva, bytes, raw_size))
    } else {
        None
    };

    // 5. Assemble `.text` and patch imports / collect `.reloc` entries.
    let mut text_section = vec![0u8; text_raw_size];
    text_section[..stub_len].copy_from_slice(&dll_main_stub);
    text_section[stub_len..stub_len + image.code.len()].copy_from_slice(&image.code);

    if let Some((_, ref idata, _)) = idata_blob {
        for thunk in &plt_thunks {
            let off = thunk.offset_in_text;
            text_section[off] = 0xFF;
            text_section[off + 1] = 0x25;
            let slot_rva = idata.slot_rvas[thunk.dll_idx][thunk.sym_slot] as i64;
            let next_rip_rva = (TEXT_RVA as i64) + (off as i64) + 6;
            let disp32 = i32::try_from(slot_rva - next_rip_rva)
                .map_err(|_| "PE DLL PLT thunk IAT disp32 overflow".to_string())?;
            text_section[off + 2..off + 6].copy_from_slice(&disp32.to_le_bytes());
        }

        for patch in &image.win64_iat_patches {
            let slot = win64_slot_map[patch.import.slot_index()].ok_or_else(|| {
                format!(
                    "Win64 IAT patch import `{}` missing from DLL imports",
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
            let target_slot_rva = idata.slot_rvas[0][slot] as i64;
            let disp32 = i32::try_from(target_slot_rva - next_rip_rva)
                .map_err(|_| "Win64 IAT patch disp32 overflow".to_string())?;
            text_section[disp_pos..disp_pos + 4].copy_from_slice(&disp32.to_le_bytes());
        }
    }

    let mut dir64_reloc_rvas: Vec<u32> = Vec::new();
    if let Some((_, ref idata, _)) = idata_blob {
        for group in &image.ext_dyn_imports {
            for patch in &group.patches {
                let (dll_idx, sym_slot) = resolve_slot(&ext_slot_map, patch)?;
                let target_slot_rva = idata.slot_rvas[dll_idx][sym_slot];
                let pos = stub_len + patch.patch_offset_in_code;
                match patch.kind {
                    DynImportPatchKind::X64RipDisp32 => {
                        let (disp_pos, insn_len) =
                            if pos + 7 <= text_section.len()
                                && (text_section[pos] & 0xF0) == 0x40
                                && matches!(text_section[pos + 1], 0x8B | 0x8D)
                            {
                                (pos + 3, 7i64)
                            } else {
                                (pos + 2, 6i64)
                            };
                        let next_rip_rva = (TEXT_RVA as i64) + (pos as i64) + insn_len;
                        let disp32 = i32::try_from((target_slot_rva as i64) - next_rip_rva)
                            .map_err(|_| "PE DLL DynImportPatch X64RipDisp32 overflow".to_string())?;
                        text_section[disp_pos..disp_pos + 4]
                            .copy_from_slice(&disp32.to_le_bytes());
                    }
                    DynImportPatchKind::X64Rel32Plt => {
                        let thunk = plt_thunks
                            .iter()
                            .find(|t| t.dll_idx == dll_idx && t.sym_slot == sym_slot)
                            .ok_or_else(|| "Missing PE DLL PLT thunk".to_string())?;
                        let disp_pos = pos + 1;
                        let thunk_rva = (TEXT_RVA as i64) + (thunk.offset_in_text as i64);
                        let next_rip_rva = (TEXT_RVA as i64) + (pos as i64) + 5;
                        let rel32 = i32::try_from(thunk_rva - next_rip_rva)
                            .map_err(|_| "PE DLL DynImportPatch X64Rel32Plt overflow".to_string())?;
                        text_section[disp_pos..disp_pos + 4]
                            .copy_from_slice(&rel32.to_le_bytes());
                    }
                    DynImportPatchKind::Abs64 => {
                        let va = DLL_IMAGE_BASE + (target_slot_rva as u64);
                        text_section[pos..pos + 8].copy_from_slice(&va.to_le_bytes());
                        dir64_reloc_rvas.push(TEXT_RVA + pos as u32);
                    }
                    DynImportPatchKind::AArch64Bl26 | DynImportPatchKind::AArch64AdrpLdr => {
                        unreachable!()
                    }
                }
            }
        }
    }

    // 6. Build `.reloc` section (DataDirectory[5]).
    let reloc_rva = next_rva;
    let reloc_bytes = build_base_reloc(&mut dir64_reloc_rvas);
    let reloc_raw_size = align_up(reloc_bytes.len().max(1), FILE_ALIGNMENT);
    let reloc_aligned_vsize = align_up(reloc_bytes.len().max(1), SECTION_ALIGNMENT);
    sections.push(SectionInfo {
        name: *b".reloc\0\0",
        vsize: reloc_bytes.len() as u32,
        rva: reloc_rva,
        raw_size: reloc_raw_size as u32,
        raw_ptr: next_raw_ptr,
        characteristics: 0x4200_0040, // CNT_INITIALIZED_DATA | MEM_DISCARDABLE | MEM_READ
    });
    let size_of_image = next_rva
        .checked_add(reloc_aligned_vsize as u32)
        .ok_or_else(|| "PE DLL SizeOfImage overflow after .reloc".to_string())?;

    // 7. Build headers and write all sections.
    let headers = build_dll_headers(
        &sections,
        text_raw_size as u32,
        idata_blob.as_ref().map(|(r, b, _)| (*r, b.idt_size, b.iat_rva, b.iat_size)),
        edata_info.as_ref().map(|(r, b, _)| (*r, b.len() as u32)),
        (reloc_rva, reloc_bytes.len() as u32),
        size_of_image,
    );

    let total_bytes = DLL_HEADERS_RAW_SIZE
        + sections.iter().map(|s| s.raw_size as usize).sum::<usize>();
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&headers);
    out.extend_from_slice(&text_section);

    if let Some((_, blob, raw_size)) = idata_blob {
        let mut sec = vec![0u8; raw_size];
        sec[..blob.bytes.len()].copy_from_slice(&blob.bytes);
        out.extend_from_slice(&sec);
    }

    if let Some((_, _, raw_size)) = data_info {
        if raw_size > 0 {
            let mut sec = vec![0u8; raw_size];
            sec[..image.rw_data.len()].copy_from_slice(&image.rw_data);
            out.extend_from_slice(&sec);
        }
    }

    if let Some((_, bytes, raw_size)) = edata_info {
        let mut sec = vec![0u8; raw_size];
        sec[..bytes.len()].copy_from_slice(&bytes);
        out.extend_from_slice(&sec);
    }

    let mut reloc_sec = vec![0u8; reloc_raw_size];
    reloc_sec[..reloc_bytes.len()].copy_from_slice(&reloc_bytes);
    out.extend_from_slice(&reloc_sec);

    debug_assert_eq!(out.len(), total_bytes);

    Ok(EmittedBinary {
        target: TargetTriple::X86_64Windows,
        bytes: out,
        entry_vaddr: DLL_IMAGE_BASE + (TEXT_RVA as u64),
    })
}

fn resolve_slot(
    ext_slot_map: &[Vec<(usize, usize)>],
    patch: &DynImportPatch,
) -> Result<(usize, usize), String> {
    ext_slot_map
        .get(patch.import_group_idx as usize)
        .and_then(|syms| syms.get(patch.sym_idx as usize))
        .copied()
        .ok_or_else(|| {
            format!(
                "PE DLL DynImportPatch target ({}, {}) out of bounds",
                patch.import_group_idx, patch.sym_idx
            )
        })
}

fn build_dll_idata(idata_rva: u32, dll_groups: &[DllImportGroup]) -> IdataBlob {
    let idt_size = (dll_groups.len() + 1) * 20;
    let ilt_start = align_up(idt_size, 8);
    let total_entries: usize = dll_groups.iter().map(|g| g.symbols.len() + 1).sum();
    let total_table_bytes = total_entries * 8;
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

    let mut hint_name_rvas = Vec::with_capacity(dll_groups.len());
    let mut hint_name_blob = Vec::new();
    for group in dll_groups {
        let mut rvas = Vec::with_capacity(group.symbols.len());
        for sym in &group.symbols {
            rvas.push(idata_rva + (names_start + name_blob.len() + hint_name_blob.len()) as u32);
            hint_name_blob.extend_from_slice(&0u16.to_le_bytes());
            hint_name_blob.extend_from_slice(sym.as_bytes());
            hint_name_blob.push(0);
            if hint_name_blob.len() % 2 != 0 {
                hint_name_blob.push(0);
            }
        }
        hint_name_rvas.push(rvas);
    }

    let mut buf = vec![0u8; names_start + name_blob.len() + hint_name_blob.len()];
    let mut ilt_cur = ilt_start;
    let mut iat_cur = iat_start;
    let mut slot_rvas = Vec::with_capacity(dll_groups.len());

    for (dll_idx, group) in dll_groups.iter().enumerate() {
        let idt_off = dll_idx * 20;
        let group_ilt_rva = idata_rva + ilt_cur as u32;
        let group_iat_rva = idata_rva + iat_cur as u32;
        buf[idt_off..idt_off + 4].copy_from_slice(&group_ilt_rva.to_le_bytes());
        buf[idt_off + 12..idt_off + 16].copy_from_slice(&dll_name_rvas[dll_idx].to_le_bytes());
        buf[idt_off + 16..idt_off + 20].copy_from_slice(&group_iat_rva.to_le_bytes());

        let mut slots = Vec::with_capacity(group.symbols.len());
        for &hn_rva in &hint_name_rvas[dll_idx] {
            let val = (hn_rva as u64).to_le_bytes();
            buf[ilt_cur..ilt_cur + 8].copy_from_slice(&val);
            buf[iat_cur..iat_cur + 8].copy_from_slice(&val);
            slots.push(idata_rva + iat_cur as u32);
            ilt_cur += 8;
            iat_cur += 8;
        }
        ilt_cur += 8;
        iat_cur += 8;
        slot_rvas.push(slots);
    }

    buf[names_start..names_start + name_blob.len()].copy_from_slice(&name_blob);
    buf[names_start + name_blob.len()..].copy_from_slice(&hint_name_blob);

    IdataBlob {
        bytes: buf,
        iat_rva: idata_rva + iat_start as u32,
        iat_size: total_table_bytes as u32,
        idt_size: idt_size as u32,
        slot_rvas,
    }
}

fn build_dll_edata(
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

    let mut str_blob = b"rux_module.dll\0".to_vec();
    let dll_name_rva = edata_rva + str_off as u32;
    let mut name_rvas = Vec::with_capacity(count);
    let mut eat_rvas = Vec::with_capacity(count);
    let rw_vbase_compat = align_up(code_len, SECTION_ALIGNMENT);

    for exp in &sorted {
        if exp.is_data {
            let (data_rva, data_vsize) = data_range.ok_or_else(|| {
                format!("Data export `{}` has no .data section in DLL", exp.name)
            })?;
            let local_off = if exp.offset_in_code < data_vsize as usize {
                exp.offset_in_code
            } else if exp.offset_in_code >= rw_vbase_compat
                && (exp.offset_in_code - rw_vbase_compat) < data_vsize as usize
            {
                exp.offset_in_code - rw_vbase_compat
            } else {
                return Err(format!(
                    "Data export `{}` offset {} exceeds .data virtual size {}",
                    exp.name, exp.offset_in_code, data_vsize
                ));
            };
            eat_rvas.push(data_rva + local_off as u32);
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
    put_u32(&mut buf, &mut p, dll_name_rva);
    put_u32(&mut buf, &mut p, 1); // OrdinalBase
    put_u32(&mut buf, &mut p, count as u32); // NumberOfFunctions
    put_u32(&mut buf, &mut p, count as u32); // NumberOfNames
    put_u32(&mut buf, &mut p, edata_rva + eat_off as u32);
    put_u32(&mut buf, &mut p, edata_rva + npt_off as u32);
    put_u32(&mut buf, &mut p, edata_rva + ord_off as u32);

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

fn build_base_reloc(rvas: &mut Vec<u32>) -> Vec<u8> {
    if rvas.is_empty() {
        // Minimal 12-byte base relocation block with no-op IMAGE_REL_BASED_ABSOLUTE entries.
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&TEXT_RVA.to_le_bytes());
        out.extend_from_slice(&12u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        return out;
    }
    rvas.sort_unstable();
    rvas.dedup();

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < rvas.len() {
        let page_rva = rvas[i] & !0x0FFF;
        let mut entries = Vec::new();
        while i < rvas.len() && (rvas[i] & !0x0FFF) == page_rva {
            let off = (rvas[i] & 0x0FFF) as u16;
            entries.push((IMAGE_REL_BASED_DIR64 << 12) | off);
            i += 1;
        }
        if entries.len() % 2 != 0 {
            entries.push(0); // IMAGE_REL_BASED_ABSOLUTE padding for 4-byte alignment
        }
        let block_size = (8 + entries.len() * 2) as u32;
        out.extend_from_slice(&page_rva.to_le_bytes());
        out.extend_from_slice(&block_size.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    out
}

fn build_dll_headers(
    sections: &[SectionInfo],
    text_raw_size: u32,
    idata_dd: Option<(u32, u32, u32, u32)>,
    edata_dd: Option<(u32, u32)>,
    reloc_dd: (u32, u32),
    size_of_image: u32,
) -> [u8; DLL_HEADERS_RAW_SIZE] {
    let mut h = [0u8; DLL_HEADERS_RAW_SIZE];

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
    put_u16(
        &mut h,
        &mut p,
        IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE | IMAGE_FILE_DLL,
    );

    let init_data_raw: u32 = sections
        .iter()
        .skip(1)
        .filter(|s| (s.characteristics & 0x0000_0040) != 0)
        .map(|s| s.raw_size)
        .sum();
    let uninit_data_size: u32 = sections
        .iter()
        .filter(|s| (s.characteristics & 0x0000_0080) != 0)
        .map(|s| s.vsize)
        .sum();

    put_u16(&mut h, &mut p, 0x020B); // PE32+
    h[p] = 14;
    h[p + 1] = 0;
    p += 2;
    put_u32(&mut h, &mut p, text_raw_size);
    put_u32(&mut h, &mut p, init_data_raw);
    put_u32(&mut h, &mut p, uninit_data_size);
    put_u32(&mut h, &mut p, TEXT_RVA); // AddressOfEntryPoint -> DllMain
    put_u32(&mut h, &mut p, TEXT_RVA); // BaseOfCode
    put_u64(&mut h, &mut p, DLL_IMAGE_BASE);
    put_u32(&mut h, &mut p, SECTION_ALIGNMENT as u32);
    put_u32(&mut h, &mut p, FILE_ALIGNMENT as u32);
    put_u16(&mut h, &mut p, 6);
    put_u16(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 6);
    put_u16(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, size_of_image);
    put_u32(&mut h, &mut p, DLL_HEADERS_RAW_SIZE as u32);
    put_u32(&mut h, &mut p, 0);
    put_u16(&mut h, &mut p, 3); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    put_u16(
        &mut h,
        &mut p,
        IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA
            | IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE
            | IMAGE_DLLCHARACTERISTICS_NX_COMPAT
            | IMAGE_DLLCHARACTERISTICS_TERMINAL_SERVER_AWARE,
    );
    put_u64(&mut h, &mut p, 0x0010_0000);
    put_u64(&mut h, &mut p, 0x0000_4000);
    put_u64(&mut h, &mut p, 0x0010_0000);
    put_u64(&mut h, &mut p, 0x0000_1000);
    put_u32(&mut h, &mut p, 0);
    put_u32(&mut h, &mut p, 16);
    debug_assert_eq!(p, 0xC8);

    // DataDirectory[0]: Export Table (.edata)
    if let Some((rva, size)) = edata_dd {
        h[0xC8..0xCC].copy_from_slice(&rva.to_le_bytes());
        h[0xCC..0xD0].copy_from_slice(&size.to_le_bytes());
    }
    // DataDirectory[1] & DataDirectory[12]: Import Table & IAT (.idata)
    if let Some((idata_rva, idt_size, iat_rva, iat_size)) = idata_dd {
        let import_dd = 0xC8 + 8;
        h[import_dd..import_dd + 4].copy_from_slice(&idata_rva.to_le_bytes());
        h[import_dd + 4..import_dd + 8].copy_from_slice(&idt_size.to_le_bytes());
        let iat_dd = 0xC8 + 12 * 8;
        h[iat_dd..iat_dd + 4].copy_from_slice(&iat_rva.to_le_bytes());
        h[iat_dd + 4..iat_dd + 8].copy_from_slice(&iat_size.to_le_bytes());
    }
    // DataDirectory[5]: Base Relocation Table (.reloc)
    let reloc_dd_off = 0xC8 + 5 * 8;
    h[reloc_dd_off..reloc_dd_off + 4].copy_from_slice(&reloc_dd.0.to_le_bytes());
    h[reloc_dd_off + 4..reloc_dd_off + 8].copy_from_slice(&reloc_dd.1.to_le_bytes());

    p = 0x148;
    for sec in sections {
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
    debug_assert!(p <= DLL_HEADERS_RAW_SIZE);

    h
}

#[cfg(test)]
mod tests {
    use super::super::PeEmitter;
    use crate::core::{OptLevel, TargetTriple};
    use crate::link::{
        DynImportGroup, DynImportPatch, DynImportPatchKind, ExportSymbol, IcfReport,
        ImageLayoutStats, LinkedImage,
    };
    use std::collections::HashMap;

    fn read_u16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
    }

    fn read_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }

    fn read_cstr(b: &[u8], off: usize) -> &str {
        let end = b[off..].iter().position(|&c| c == 0).unwrap();
        std::str::from_utf8(&b[off..off + end]).unwrap()
    }

    #[test]
    fn test_pe_dll_edata_lex_sort_reloc_and_native_loadlibrary_roundtrip() {
        // Function 0 (+0): `add_i32(ecx, edx) -> ecx + edx` (`lea eax, [rcx + rdx]; ret`)
        // Function 1 (+4): `get_magic() -> 777` (`mov eax, 777; ret`)
        let mut code = vec![0x8D, 0x04, 0x11, 0xC3];
        code.extend_from_slice(&[0xB8]);
        code.extend_from_slice(&777i32.to_le_bytes());
        code.push(0xC3);

        let image = LinkedImage {
            target: TargetTriple::X86_64Windows,
            opt_level: OptLevel::O2,
            code,
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: false,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(),
            rw_data: vec![0x2A, 0, 0, 0],
            bss_size: 64,
            exports: vec![
                ExportSymbol {
                    name: "zeta_magic".to_string(),
                    offset_in_code: 4,
                    is_data: false,
                },
                ExportSymbol {
                    name: "alpha_add".to_string(),
                    offset_in_code: 0,
                    is_data: false,
                },
                ExportSymbol {
                    name: "mid_data".to_string(),
                    offset_in_code: 0,
                    is_data: true,
                },
            ],
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
        };

        let bin = PeEmitter::emit_dll(&image).unwrap();
        assert_eq!(&bin.bytes[0..2], b"MZ");
        assert_eq!(&bin.bytes[0x40..0x44], b"PE\0\0");
        // IMAGE_FILE_DLL (0x2000) set in COFF characteristics
        assert_ne!(read_u16(&bin.bytes, 0x56) & 0x2000, 0);
        // PE32+ magic = 0x020B
        assert_eq!(read_u16(&bin.bytes, 0x58), 0x020B);
        // AddressOfEntryPoint = 0x1000 (DllMain)
        assert_eq!(read_u32(&bin.bytes, 0x68), 0x1000);

        // Verify DataDirectory[0] (.edata) and DataDirectory[5] (.reloc).
        let edata_rva = read_u32(&bin.bytes, 0xC8);
        assert_ne!(edata_rva, 0);
        assert_eq!(read_u32(&bin.bytes, 0xC8 + 8), 0); // no .idata needed
        let reloc_rva = read_u32(&bin.bytes, 0xC8 + 5 * 8);
        assert_ne!(reloc_rva, 0);

        let n_secs = read_u16(&bin.bytes, 0x46) as usize;
        assert_eq!(n_secs, 4); // .text, .data, .edata, .reloc
        let edata_hdr = 0x148 + 2 * 40;
        let edata_raw = read_u32(&bin.bytes, edata_hdr + 20) as usize;
        assert_eq!(read_u32(&bin.bytes, edata_raw + 20), 3); // NumberOfFunctions
        assert_eq!(read_u32(&bin.bytes, edata_raw + 24), 3); // NumberOfNames
        let dll_name_rva = read_u32(&bin.bytes, edata_raw + 12);
        assert_eq!(
            read_cstr(&bin.bytes, edata_raw + (dll_name_rva - edata_rva) as usize),
            "rux_module.dll"
        );
        let npt_rva = read_u32(&bin.bytes, edata_raw + 32);
        let npt_off = edata_raw + (npt_rva - edata_rva) as usize;
        let names: Vec<&str> = (0..3)
            .map(|i| {
                let rva = read_u32(&bin.bytes, npt_off + i * 4);
                read_cstr(&bin.bytes, edata_raw + (rva - edata_rva) as usize)
            })
            .collect();
        assert_eq!(names, vec!["alpha_add", "mid_data", "zeta_magic"]);

        #[cfg(windows)]
        {
            use std::ffi::CString;

            #[link(name = "kernel32")]
            extern "system" {
                fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut u8;
                fn GetProcAddress(h_module: *mut u8, lp_proc_name: *const u8) -> *const u8;
                fn FreeLibrary(h_lib_module: *mut u8) -> i32;
            }

            let dll_path = std::env::temp_dir()
                .join(format!("rux_test_cdylib_{}.dll", std::process::id()));
            std::fs::write(&dll_path, &bin.bytes).unwrap();
            let c_path = CString::new(dll_path.to_str().unwrap()).unwrap();
            let hmod = unsafe { LoadLibraryA(c_path.as_ptr().cast()) };
            assert!(!hmod.is_null(), "LoadLibraryA failed on emitted DLL");

            let sym_add = CString::new("alpha_add").unwrap();
            let ptr_add = unsafe { GetProcAddress(hmod, sym_add.as_ptr().cast()) };
            assert!(!ptr_add.is_null(), "GetProcAddress(alpha_add) failed");
            let add_fn: extern "C" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(ptr_add) };
            assert_eq!(add_fn(19, 23), 42);

            let sym_magic = CString::new("zeta_magic").unwrap();
            let ptr_magic = unsafe { GetProcAddress(hmod, sym_magic.as_ptr().cast()) };
            assert!(!ptr_magic.is_null(), "GetProcAddress(zeta_magic) failed");
            let magic_fn: extern "C" fn() -> i32 = unsafe { std::mem::transmute(ptr_magic) };
            assert_eq!(magic_fn(), 777);

            let sym_data = CString::new("mid_data").unwrap();
            let ptr_data = unsafe { GetProcAddress(hmod, sym_data.as_ptr().cast()) } as *const u32;
            assert!(!ptr_data.is_null(), "GetProcAddress(mid_data) failed");
            assert_eq!(unsafe { *ptr_data }, 0x2A);

            assert_ne!(unsafe { FreeLibrary(hmod) }, 0);
            let _ = std::fs::remove_file(&dll_path);
        }
    }

    #[test]
    fn test_pe_dll_with_idata_abs64_and_dir64_reloc() {
        // +0: call qword ptr [rip + disp32]; ret (6+1=7B)
        // +7: 8-byte Abs64 IAT pointer slot
        let mut code = vec![0xFF, 0x15, 0, 0, 0, 0, 0xC3];
        let abs_off = code.len();
        code.extend_from_slice(&[0u8; 8]);

        let image = LinkedImage {
            target: TargetTriple::X86_64Windows,
            opt_level: OptLevel::O2,
            code,
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: false,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: vec![DynImportGroup {
                lib_name: "msvcrt.dll".to_string(),
                symbols: vec!["abs".to_string()],
                patches: vec![
                    DynImportPatch {
                        patch_offset_in_code: 0,
                        import_group_idx: 0,
                        sym_idx: 0,
                        kind: DynImportPatchKind::X64RipDisp32,
                    },
                    DynImportPatch {
                        patch_offset_in_code: abs_off,
                        import_group_idx: 0,
                        sym_idx: 0,
                        kind: DynImportPatchKind::Abs64,
                    },
                ],
            }],
            rw_data: Vec::new(),
            bss_size: 128,
            exports: vec![ExportSymbol {
                name: "my_abs_wrapper".to_string(),
                offset_in_code: 0,
                is_data: false,
            }],
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
        };

        let bin = PeEmitter::emit_dll(&image).unwrap();
        // 5 sections: .text, .idata, .data, .edata, .reloc
        assert_eq!(read_u16(&bin.bytes, 0x46), 5);
        assert_ne!(read_u32(&bin.bytes, 0xC8 + 8), 0); // DataDirectory[1] .idata
        let reloc_rva = read_u32(&bin.bytes, 0xC8 + 5 * 8);
        let reloc_hdr = 0x148 + 4 * 40;
        assert_eq!(read_u32(&bin.bytes, reloc_hdr + 12), reloc_rva);
        let reloc_raw = read_u32(&bin.bytes, reloc_hdr + 20) as usize;
        // PageRVA == 0x1000, first entry == (10 << 12) | (16 + abs_off)
        assert_eq!(read_u32(&bin.bytes, reloc_raw), 0x1000);
        let entry = read_u16(&bin.bytes, reloc_raw + 8);
        assert_eq!(entry >> 12, 10); // IMAGE_REL_BASED_DIR64
        assert_eq!(entry & 0x0FFF, (16 + abs_off) as u16);
    }
}
