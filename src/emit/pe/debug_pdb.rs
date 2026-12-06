//! Win64 PE32+ debug metadata (`.pdata`, `UNWIND_INFO`, CodeView `RSDS`)
//! and standalone MSF v7.00 `.pdb` builder.

use super::{
    align_up, build_compact_idata, put_u16, put_u32, put_u64, stub, FILE_ALIGNMENT, IMAGE_BASE,
    SECTION_ALIGNMENT, TEXT_RVA,
};
use crate::core::debug_info::{
    DebugFunctionInfo, DebugImageInfo, IsaDebugLine, IsaFrameUnwind, IsaUnwindOp, SourceFileEntry,
};
use crate::core::TargetTriple;
use crate::emit::{ContainerBreakdown, EmittedBinary};
use crate::link::{LinkedImage, Win64Import};

const MSF_PAGE_SIZE: usize = 4096;
const MSF_MAGIC: &[u8; 32] = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0";

const IMAGE_DEBUG_TYPE_CODEVIEW: u32 = 2;
const DEBUG_S_LINES: u32 = 0x0000_00F2;
const DEBUG_S_FILECHKSMS: u32 = 0x0000_00F4;
const CV_SIGNATURE_C13: u32 = 4;
const CV_LINES_HAVE_COLUMNS: u16 = 0x0001;
const S_OBJNAME: u16 = 0x1101;
const S_PUB32: u16 = 0x110E;
const CHKSUM_TYPE_SHA256: u8 = 3;

#[inline]
fn w16(buf: &mut Vec<u8>, v: u16) { buf.extend_from_slice(&v.to_le_bytes()); }
#[inline]
fn w32(buf: &mut Vec<u8>, v: u32) { buf.extend_from_slice(&v.to_le_bytes()); }
#[inline]
fn align4(buf: &mut Vec<u8>) { while buf.len() % 4 != 0 { buf.push(0); } }

#[derive(Clone, Copy)]
struct SectionSpec {
    name: [u8; 8], vsize: u32, rva: u32, raw_size: u32, raw_ptr: u32, characteristics: u32,
}

struct DebugInput<'a> {
    guid: &'a [u8; 16], pdb_age: u32, files: &'a [SourceFileEntry], funcs: Vec<PeDebugFn<'a>>,
}

struct PeDebugFn<'a> {
    name: &'a str, code_offset: u32, code_size: u32, file_id: u16,
    decl_line: u32, decl_col: u32, lines: &'a [IsaDebugLine], unwind: Option<&'a IsaFrameUnwind>,
}

struct DebugPeLayout {
    active_imports: Vec<Win64Import>, slot_map: [Option<usize>; Win64Import::COUNT],
    stub_len: usize, headers_raw_size: usize, text_vsize: u32, text_raw_size: u32,
    idata_bytes: Vec<u8>, idata_rva: u32, idata_raw_ptr: u32, idata_raw_size: u32,
    iat_rva: u32, iat_size: u32, data_spec: Option<SectionSpec>,
    rdata_bytes: Vec<u8>, rdata_spec: SectionSpec, pdata_bytes: Vec<u8>, pdata_spec: Option<SectionSpec>,
    debug_dir_rva: u32, size_of_image: u32, total_bytes: usize,
}

fn unpack_debug_info<'a>(
    debug: &'a DebugImageInfo,
    code_len: usize,
) -> Result<DebugInput<'a>, String> {
    let DebugImageInfo { source_files, functions, image_guid, pdb_age, .. } = debug;
    let mut funcs = Vec::with_capacity(functions.len());
    for f in functions {
        let DebugFunctionInfo {
            symbol_name, code_offset, code_size, file_id, decl_line, decl_col, lines, unwind, ..
        } = f;
        if *code_size == 0 {
            continue;
        }
        let end = code_offset
            .checked_add(*code_size)
            .ok_or_else(|| format!("Debug function `{}` offset overflow", symbol_name))?;
        if (end as usize) > code_len {
            return Err(format!(
                "Debug function `{}` span {}..{} exceeds code length {}",
                symbol_name, code_offset, end, code_len
            ));
        }
        funcs.push(PeDebugFn {
            name: symbol_name,
            code_offset: *code_offset,
            code_size: *code_size,
            file_id: *file_id,
            decl_line: *decl_line,
            decl_col: *decl_col,
            lines: lines.as_slice(),
            unwind: unwind.as_ref(),
        });
    }
    funcs.sort_by_key(|f| (f.code_offset, f.code_size));
    Ok(DebugInput { guid: image_guid, pdb_age: *pdb_age, files: source_files.files(), funcs })
}

pub(super) fn breakdown_debug_pe(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
    let debug = image
        .debug_info
        .as_ref()
        .ok_or_else(|| "Missing debug_info for debug PE breakdown".to_string())?;
    let input = unpack_debug_info(debug, image.code.len())?;
    let stub_len = if image.uses_cli_args {
        stub::build_win64_cli_start_stub(0, 0).0.len()
    } else {
        stub::build_win64_minimal_start_stub(0, 0).0.len()
    };
    let layout = compute_debug_pe_layout(image, &input, stub_len, "rux_module.pdb")?;
    Ok(ContainerBreakdown {
        target: TargetTriple::X86_64Windows,
        header_bytes: layout.headers_raw_size,
        startup_stub_bytes: stub_len,
        text_section_raw: layout.text_raw_size as usize,
        idata_section_raw: layout.idata_raw_size as usize,
        idata_payload_bytes: layout.idata_bytes.len(),
        rodata_bytes: image.sections.rodata_bytes + layout.rdata_bytes.len(),
        linkedit_bytes: layout.pdata_bytes.len(),
        total_bytes: layout.total_bytes,
        active_imports: layout.active_imports,
    })
}

pub(super) fn emit_pe_with_pdb(
    image: &LinkedImage,
    arg0: i32,
    arg1: i32,
    pdb_name: &str,
) -> Result<(EmittedBinary, Vec<u8>), String> {
    let debug = image
        .debug_info
        .as_ref()
        .ok_or_else(|| "Missing debug_info for PE+PDB emission".to_string())?;
    let input = unpack_debug_info(debug, image.code.len())?;

    let (mut start_stub, gcl_disp_pos, entry_rel_pos, exit_disp_pos) = if image.uses_cli_args {
        let (s, gcl, entry, exit) = stub::build_win64_cli_start_stub(arg0, arg1);
        (s, Some(gcl), entry, exit)
    } else {
        let (s, entry, exit) = stub::build_win64_minimal_start_stub(arg0, arg1);
        (s, None, entry, exit)
    };
    let stub_len = start_stub.len();
    let layout = compute_debug_pe_layout(image, &input, stub_len, pdb_name)?;
    patch_relocs(&mut start_stub, image, gcl_disp_pos, entry_rel_pos, exit_disp_pos, &layout)?;

    let mut text_section = vec![0u8; layout.text_raw_size as usize];
    text_section[..stub_len].copy_from_slice(&start_stub);
    text_section[stub_len..stub_len + image.code.len()].copy_from_slice(&image.code);
    patch_win64_iats(&mut text_section, image, &layout)?;

    let (headers, sec_headers) = build_debug_headers(&layout);
    let mut out = Vec::with_capacity(layout.total_bytes);
    out.extend_from_slice(&headers);
    out.extend_from_slice(&text_section);
    append_padded(&mut out, &layout.idata_bytes, layout.idata_raw_size as usize);
    if let Some(ds) = &layout.data_spec {
        if ds.raw_size > 0 {
            append_padded(&mut out, &image.rw_data, ds.raw_size as usize);
        }
    }
    append_padded(&mut out, &layout.rdata_bytes, layout.rdata_spec.raw_size as usize);
    if let Some(ps) = &layout.pdata_spec {
        append_padded(&mut out, &layout.pdata_bytes, ps.raw_size as usize);
    }
    debug_assert_eq!(out.len(), layout.total_bytes);

    let pdb_bytes = build_pdb(&input, stub_len, layout.text_vsize, &sec_headers);
    let bin = EmittedBinary {
        target: TargetTriple::X86_64Windows,
        bytes: out,
        entry_vaddr: IMAGE_BASE + (TEXT_RVA as u64),
    };
    Ok((bin, pdb_bytes))
}

fn append_padded(out: &mut Vec<u8>, payload: &[u8], raw_size: usize) {
    let start = out.len();
    out.resize(start + raw_size, 0);
    out[start..start + payload.len()].copy_from_slice(payload);
}

fn compute_debug_pe_layout(
    image: &LinkedImage,
    input: &DebugInput<'_>,
    stub_len: usize,
    pdb_name: &str,
) -> Result<DebugPeLayout, String> {
    if !image.ext_dyn_imports.is_empty() || !image.exports.is_empty() {
        return Err("PE debug emission with ext_dyn_imports or exports is unsupported".to_string());
    }
    let active_imports = image.active_win64_imports();
    let mut slot_map = [None; Win64Import::COUNT];
    for (idx, &imp) in active_imports.iter().enumerate() {
        slot_map[imp.slot_index()] = Some(idx);
    }

    let has_data = !image.rw_data.is_empty() || image.bss_size > 0;
    let has_pdata = !input.funcs.is_empty();
    let headers_raw_size = if 3 + usize::from(has_data) + usize::from(has_pdata) <= 4 {
        0x0200
    } else {
        0x0400
    };
    let text_vsize = stub_len + image.code.len();
    let text_raw_size = align_up(text_vsize.max(1), FILE_ALIGNMENT);
    let idata_rva = TEXT_RVA + align_up(text_vsize.max(1), SECTION_ALIGNMENT) as u32;
    let idata_raw_ptr = headers_raw_size as u32 + text_raw_size as u32;
    let (idata_bytes, iat_rva, iat_size) = build_compact_idata(idata_rva, &active_imports);
    let idata_raw_size = align_up(idata_bytes.len().max(1), FILE_ALIGNMENT);

    let mut next_rva = idata_rva + align_up(idata_bytes.len().max(1), SECTION_ALIGNMENT) as u32;
    let mut next_raw = idata_raw_ptr + idata_raw_size as u32;
    let mut total_bytes = headers_raw_size + text_raw_size + idata_raw_size;

    let data_spec = if has_data {
        let vsize = image.rw_data.len() + image.bss_size;
        let raw_size = if image.rw_data.is_empty() {
            0
        } else {
            align_up(image.rw_data.len(), FILE_ALIGNMENT)
        };
        let spec = SectionSpec {
            name: *b".data\0\0\0",
            vsize: vsize as u32,
            rva: next_rva,
            raw_size: raw_size as u32,
            raw_ptr: if raw_size == 0 { 0 } else { next_raw },
            characteristics: if image.rw_data.is_empty() { 0xC000_0080 } else { 0xC000_0040 },
        };
        next_rva += align_up(vsize.max(1), SECTION_ALIGNMENT) as u32;
        next_raw += raw_size as u32;
        total_bytes += raw_size;
        Some(spec)
    } else {
        None
    };

    let rdata_rva = next_rva;
    let (rdata_bytes, unwind_rvas, debug_dir_off) =
        build_rdata_payload(rdata_rva, next_raw, input, pdb_name);
    let rdata_raw_size = align_up(rdata_bytes.len().max(1), FILE_ALIGNMENT);
    let rdata_spec = SectionSpec {
        name: *b".rdata\0\0",
        vsize: rdata_bytes.len() as u32,
        rva: rdata_rva,
        raw_size: rdata_raw_size as u32,
        raw_ptr: next_raw,
        characteristics: 0x4000_0040,
    };
    next_rva += align_up(rdata_bytes.len().max(1), SECTION_ALIGNMENT) as u32;
    next_raw += rdata_raw_size as u32;
    total_bytes += rdata_raw_size;

    let (pdata_bytes, pdata_spec) = if has_pdata {
        let pdata_bytes = build_pdata_bytes(stub_len, &input.funcs, &unwind_rvas);
        let pdata_raw_size = align_up(pdata_bytes.len().max(1), FILE_ALIGNMENT);
        let spec = SectionSpec {
            name: *b".pdata\0\0",
            vsize: pdata_bytes.len() as u32,
            rva: next_rva,
            raw_size: pdata_raw_size as u32,
            raw_ptr: next_raw,
            characteristics: 0x4000_0040,
        };
        next_rva += align_up(pdata_bytes.len().max(1), SECTION_ALIGNMENT) as u32;
        total_bytes += pdata_raw_size;
        (pdata_bytes, Some(spec))
    } else {
        (Vec::new(), None)
    };

    Ok(DebugPeLayout {
        active_imports, slot_map, stub_len, headers_raw_size,
        text_vsize: text_vsize as u32, text_raw_size: text_raw_size as u32,
        idata_bytes, idata_rva, idata_raw_ptr, idata_raw_size: idata_raw_size as u32,
        iat_rva, iat_size, data_spec, rdata_bytes, rdata_spec, pdata_bytes, pdata_spec,
        debug_dir_rva: rdata_rva + debug_dir_off as u32, size_of_image: next_rva, total_bytes,
    })
}

fn build_rdata_payload(
    rdata_rva: u32,
    rdata_raw_ptr: u32,
    input: &DebugInput<'_>,
    pdb_name: &str,
) -> (Vec<u8>, Vec<u32>, usize) {
    let mut rdata = Vec::with_capacity(512);
    let mut unwind_rvas = Vec::with_capacity(input.funcs.len());
    for func in &input.funcs {
        align4(&mut rdata);
        unwind_rvas.push(rdata_rva + rdata.len() as u32);
        rdata.extend_from_slice(&build_unwind_info(func.unwind));
    }

    align4(&mut rdata);
    let debug_dir_off = rdata.len();
    let rsds_off = debug_dir_off + 28;
    let rsds_len = 24 + pdb_name.len() + 1;

    w32(&mut rdata, 0);
    w32(&mut rdata, 0);
    w16(&mut rdata, 0);
    w16(&mut rdata, 0);
    w32(&mut rdata, IMAGE_DEBUG_TYPE_CODEVIEW);
    w32(&mut rdata, rsds_len as u32);
    w32(&mut rdata, rdata_rva + rsds_off as u32);
    w32(&mut rdata, rdata_raw_ptr + rsds_off as u32);

    rdata.extend_from_slice(b"RSDS");
    rdata.extend_from_slice(input.guid);
    w32(&mut rdata, input.pdb_age);
    rdata.extend_from_slice(pdb_name.as_bytes());
    rdata.push(0);

    (rdata, unwind_rvas, debug_dir_off)
}

/// Builds a 4-byte-aligned Win64 `UNWIND_INFO` (Version 1) structure from `IsaFrameUnwind`.
pub fn build_unwind_info(unwind: Option<&IsaFrameUnwind>) -> Vec<u8> {
    let Some(uw) = unwind else { return vec![0x01, 0x00, 0x00, 0x00]; };
    let (mut frame_reg, mut frame_off) = (0u8, 0u8);
    let mut ops_list: Vec<(u8, Vec<u16>)> = Vec::new();

    if uw.ops.is_empty() {
        let mut off = 1u8;
        for &reg in &uw.saved_regs {
            ops_list.push((off, vec![u16::from(off) | (u16::from(reg & 0x0F) << 12)]));
            off = off.saturating_add(2);
        }
        if uw.stack_alloc > 0 {
            push_alloc_codes(off.max(uw.prologue_size), uw.stack_alloc, &mut ops_list);
        }
    } else {
        for &op in &uw.ops {
            match op {
                IsaUnwindOp::PushReg { code_offset, reg } => {
                    ops_list.push((code_offset, vec![u16::from(code_offset) | (u16::from(reg & 0x0F) << 12)]));
                }
                IsaUnwindOp::SubSp { code_offset, bytes } => {
                    push_alloc_codes(code_offset, bytes, &mut ops_list);
                }
                IsaUnwindOp::SetFp { code_offset, fp_reg, fp_offset } => {
                    frame_reg = fp_reg & 0x0F;
                    frame_off = (fp_offset / 16).min(15);
                    ops_list.push((code_offset, vec![u16::from(code_offset) | (3u16 << 8)]));
                }
                IsaUnwindOp::SaveRegPair { .. } => {}
            }
        }
    }

    ops_list.reverse();
    ops_list.sort_by(|a, b| b.0.cmp(&a.0));
    let code_slots: Vec<u16> = ops_list.into_iter().flat_map(|(_, s)| s).collect();
    let count = code_slots.len().min(255);
    let mut out = Vec::with_capacity(4 + align_up(count, 2) * 2);
    out.extend_from_slice(&[0x01, uw.prologue_size, count as u8, (frame_off << 4) | frame_reg]);
    for &slot in code_slots.iter().take(count) { w16(&mut out, slot); }
    if count % 2 != 0 { w16(&mut out, 0); }
    out
}

fn push_alloc_codes(code_offset: u8, bytes: u32, out: &mut Vec<(u8, Vec<u16>)>) {
    if bytes == 0 { return; }
    if bytes <= 128 && bytes % 8 == 0 {
        let info = ((bytes / 8) - 1) as u16;
        out.push((code_offset, vec![u16::from(code_offset) | (2u16 << 8) | (info << 12)]));
    } else if bytes % 8 == 0 && (bytes / 8) <= u32::from(u16::MAX) {
        out.push((code_offset, vec![u16::from(code_offset) | (1u16 << 8), (bytes / 8) as u16]));
    } else {
        let hdr = u16::from(code_offset) | (1u16 << 8) | (1u16 << 12);
        out.push((code_offset, vec![hdr, (bytes & 0xFFFF) as u16, (bytes >> 16) as u16]));
    }
}

fn build_pdata_bytes(stub_len: usize, funcs: &[PeDebugFn<'_>], unwind_rvas: &[u32]) -> Vec<u8> {
    let mut pdata = Vec::with_capacity(funcs.len() * 12);
    for (func, &unwind_rva) in funcs.iter().zip(unwind_rvas.iter()) {
        let begin_rva = TEXT_RVA + stub_len as u32 + func.code_offset;
        w32(&mut pdata, begin_rva);
        w32(&mut pdata, begin_rva + func.code_size);
        w32(&mut pdata, unwind_rva);
    }
    pdata
}

fn patch_relocs(
    start_stub: &mut [u8],
    image: &LinkedImage,
    gcl_disp_pos: Option<usize>,
    entry_rel_pos: usize,
    exit_disp_pos: usize,
    layout: &DebugPeLayout,
) -> Result<(), String> {
    let patch_iat_disp = |buf: &mut [u8], pos: usize, imp: Win64Import| -> Result<(), String> {
        let slot = layout.slot_map[imp.slot_index()]
            .ok_or_else(|| format!("Missing active Win64Import::{} slot", imp.name()))?;
        let disp = i32::try_from(
            (layout.iat_rva as i64) + (slot as i64) * 8 - ((TEXT_RVA as i64) + (pos as i64) + 4),
        ).map_err(|_| "PE IAT RIP displacement overflow".to_string())?;
        buf[pos..pos + 4].copy_from_slice(&disp.to_le_bytes());
        Ok(())
    };
    if let Some(gcl_pos) = gcl_disp_pos {
        patch_iat_disp(start_stub, gcl_pos, Win64Import::GetCommandLineA)?;
    }
    let entry_rel32 = i32::try_from(
        (layout.stub_len + image.entry_offset) as i64 - (entry_rel_pos + 4) as i64,
    ).map_err(|_| "PE entry call rel32 displacement overflow".to_string())?;
    start_stub[entry_rel_pos..entry_rel_pos + 4].copy_from_slice(&entry_rel32.to_le_bytes());
    patch_iat_disp(start_stub, exit_disp_pos, Win64Import::ExitProcess)
}

fn patch_win64_iats(
    text_section: &mut [u8],
    image: &LinkedImage,
    layout: &DebugPeLayout,
) -> Result<(), String> {
    for patch in &image.win64_iat_patches {
        let slot = layout.slot_map[patch.import.slot_index()]
            .ok_or_else(|| format!("Missing IAT patch import `{}`", patch.import.name()))?;
        if patch.disp32_offset_in_code.saturating_add(4) > image.code.len() {
            return Err("Win64 IAT patch offset exceeds code length".to_string());
        }
        let disp_pos = layout.stub_len + patch.disp32_offset_in_code;
        let disp32 = i32::try_from(
            (layout.iat_rva as i64) + (slot as i64) * 8 - ((TEXT_RVA as i64) + (disp_pos as i64) + 4),
        ).map_err(|_| "Win64 IAT patch RIP displacement overflow".to_string())?;
        text_section[disp_pos..disp_pos + 4].copy_from_slice(&disp32.to_le_bytes());
    }
    Ok(())
}

fn build_debug_headers(layout: &DebugPeLayout) -> (Vec<u8>, Vec<u8>) {
    let mut sections = vec![
        SectionSpec {
            name: *b".text\0\0\0", vsize: layout.text_vsize, rva: TEXT_RVA,
            raw_size: layout.text_raw_size, raw_ptr: layout.headers_raw_size as u32,
            characteristics: 0x6000_0020,
        },
        SectionSpec {
            name: *b".idata\0\0", vsize: layout.idata_bytes.len() as u32, rva: layout.idata_rva,
            raw_size: layout.idata_raw_size, raw_ptr: layout.idata_raw_ptr,
            characteristics: 0xC000_0040,
        },
    ];
    let mut init_data_raw = layout.idata_raw_size + layout.rdata_spec.raw_size;
    let mut uninit_data_size = 0u32;
    if let Some(ds) = layout.data_spec {
        if ds.raw_size == 0 { uninit_data_size = ds.vsize; } else { init_data_raw += ds.raw_size; }
        sections.push(ds);
    }
    sections.push(layout.rdata_spec);
    if let Some(ps) = layout.pdata_spec {
        init_data_raw += ps.raw_size;
        sections.push(ps);
    }

    let mut h = vec![0u8; layout.headers_raw_size];
    h[0..2].copy_from_slice(b"MZ");
    h[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    h[0x40..0x44].copy_from_slice(b"PE\0\0");

    let mut p = 0x44usize;
    for v in [0x8664u16, sections.len() as u16] { put_u16(&mut h, &mut p, v); }
    p += 12;
    for v in [240u16, 0x0022, 0x020B] { put_u16(&mut h, &mut p, v); }
    h[p] = 14;
    p += 2;
    for v in [layout.text_raw_size, init_data_raw, uninit_data_size, TEXT_RVA, TEXT_RVA] {
        put_u32(&mut h, &mut p, v);
    }
    put_u64(&mut h, &mut p, IMAGE_BASE);
    for v in [SECTION_ALIGNMENT as u32, FILE_ALIGNMENT as u32] { put_u32(&mut h, &mut p, v); }
    put_u16(&mut h, &mut p, 6);
    p += 6;
    put_u16(&mut h, &mut p, 6);
    p += 6;
    for v in [layout.size_of_image, layout.headers_raw_size as u32, 0] { put_u32(&mut h, &mut p, v); }
    for v in [3u16, 0x8100] { put_u16(&mut h, &mut p, v); }
    for v in [0x0010_0000u64, 0x0000_4000, 0x0010_0000, 0x0000_1000] { put_u64(&mut h, &mut p, v); }
    p += 4;
    put_u32(&mut h, &mut p, 16);

    for (off, rva, sz) in [
        (0xD0usize, layout.idata_rva, 40u32),
        (0xF8, layout.debug_dir_rva, 28),
        (0x128, layout.iat_rva, layout.iat_size),
    ] {
        h[off..off + 4].copy_from_slice(&rva.to_le_bytes());
        h[off + 4..off + 8].copy_from_slice(&sz.to_le_bytes());
    }
    if let Some(ps) = layout.pdata_spec {
        h[0xE0..0xE4].copy_from_slice(&ps.rva.to_le_bytes());
        h[0xE4..0xE8].copy_from_slice(&ps.vsize.to_le_bytes());
    }

    p = 0x148;
    let sec_start = p;
    for sec in &sections {
        h[p..p + 8].copy_from_slice(&sec.name);
        p += 8;
        for v in [sec.vsize, sec.rva, sec.raw_size, sec.raw_ptr] { put_u32(&mut h, &mut p, v); }
        p += 12;
        put_u32(&mut h, &mut p, sec.characteristics);
    }
    let sec_headers = h[sec_start..p].to_vec();
    (h, sec_headers)
}

// ============================================================================
// Standalone MSF v7.00 .pdb Builder
// ============================================================================

fn build_pdb(input: &DebugInput<'_>, stub_len: usize, text_vsize: u32, sec_headers: &[u8]) -> Vec<u8> {
    let (names_stream, name_offsets) = build_names_stream(input.files);
    let (mod_stream, sym_size, c13_size) =
        build_module_c13_stream(input.files, &input.funcs, stub_len, &name_offsets);
    let dbi_stream = build_dbi_stream(
        input.pdb_age, input.files, text_vsize, stub_len, sec_headers, sym_size, c13_size,
    );
    assemble_msf(vec![
        Vec::new(), build_pdb_info_stream(input.guid, input.pdb_age), build_tpi_stream(),
        dbi_stream, sec_headers.to_vec(), names_stream,
        build_publics_stream(&input.funcs, stub_len), mod_stream,
    ])
}

fn build_names_stream(files: &[SourceFileEntry]) -> (Vec<u8>, Vec<u32>) {
    let (mut str_buf, mut name_offsets) = (vec![0u8], Vec::with_capacity(files.len()));
    for entry in files {
        name_offsets.push(str_buf.len() as u32);
        str_buf.extend_from_slice(entry.path.as_bytes());
        str_buf.push(0);
    }
    let hash_count = (files.len() as u32).max(1) + 1;
    let mut out = Vec::with_capacity(20 + str_buf.len() + (hash_count as usize) * 4);
    for v in [0xEFFE_EFFEu32, 1, str_buf.len() as u32] { w32(&mut out, v); }
    out.extend_from_slice(&str_buf);
    w32(&mut out, hash_count);
    for i in 0..hash_count { w32(&mut out, name_offsets.get(i as usize).copied().unwrap_or(0)); }
    w32(&mut out, files.len() as u32);
    (out, name_offsets)
}

fn build_pdb_info_stream(guid: &[u8; 16], pdb_age: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    w32(&mut out, 2000_0404);
    out.extend_from_slice(&guid[0..4]);
    w32(&mut out, pdb_age);
    out.extend_from_slice(guid);
    w32(&mut out, 7);
    out.extend_from_slice(b"/names\0");
    for v in [1u32, 2, 1, 1, 0, 0, 5] { w32(&mut out, v); }
    out
}

fn build_tpi_stream() -> Vec<u8> {
    let mut out = vec![0u8; 56];
    out[0..4].copy_from_slice(&2004_0203u32.to_le_bytes());
    out[4..8].copy_from_slice(&56u32.to_le_bytes());
    out[8..12].copy_from_slice(&0x1000u32.to_le_bytes());
    out[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
    out[20..24].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    out[24..28].copy_from_slice(&4u32.to_le_bytes());
    out[28..32].copy_from_slice(&0x3_FFFFu32.to_le_bytes());
    out
}

fn build_publics_stream(funcs: &[PeDebugFn<'_>], stub_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(funcs.len() * 32);
    for func in funcs {
        let body_start = out.len() + 2;
        w16(&mut out, 0);
        w16(&mut out, S_PUB32);
        w32(&mut out, 2);
        w32(&mut out, stub_len as u32 + func.code_offset);
        w16(&mut out, 1);
        out.extend_from_slice(func.name.as_bytes());
        out.push(0);
        align4(&mut out);
        let reclen = (out.len() - body_start) as u16;
        out[body_start - 2..body_start].copy_from_slice(&reclen.to_le_bytes());
    }
    out
}

fn build_module_c13_stream(
    files: &[SourceFileEntry],
    funcs: &[PeDebugFn<'_>],
    stub_len: usize,
    name_offsets: &[u32],
) -> (Vec<u8>, u32, u32) {
    let mut out = Vec::with_capacity(512);
    w32(&mut out, CV_SIGNATURE_C13);

    let obj_start = out.len() + 2;
    w16(&mut out, 0);
    w16(&mut out, S_OBJNAME);
    w32(&mut out, 0);
    out.extend_from_slice(b"rux_module.obj\0");
    align4(&mut out);
    let obj_len = (out.len() - obj_start) as u16;
    out[obj_start - 2..obj_start].copy_from_slice(&obj_len.to_le_bytes());

    let sym_size = out.len() as u32;
    let c13_start = out.len();

    let mut chksms = Vec::with_capacity(files.len() * 40);
    let mut file_chk_offsets = Vec::with_capacity(files.len());
    for (idx, entry) in files.iter().enumerate() {
        file_chk_offsets.push(chksms.len() as u32);
        w32(&mut chksms, name_offsets.get(idx).copied().unwrap_or(0));
        chksms.extend_from_slice(&[32, CHKSUM_TYPE_SHA256]);
        chksms.extend_from_slice(&entry.content_sha256);
        chksms.extend_from_slice(&[0, 0]);
    }
    w32(&mut out, DEBUG_S_FILECHKSMS);
    w32(&mut out, chksms.len() as u32);
    out.extend_from_slice(&chksms);

    for func in funcs {
        let lines_payload = build_func_c13_lines(func, stub_len, &file_chk_offsets);
        if !lines_payload.is_empty() {
            w32(&mut out, DEBUG_S_LINES);
            w32(&mut out, lines_payload.len() as u32);
            out.extend_from_slice(&lines_payload);
        }
    }
    let c13_size = (out.len() - c13_start) as u32;
    (out, sym_size, c13_size)
}

fn build_func_c13_lines(func: &PeDebugFn<'_>, stub_len: usize, file_chk_offsets: &[u32]) -> Vec<u8> {
    if file_chk_offsets.is_empty() {
        return Vec::new();
    }
    let fallback = [IsaDebugLine {
        code_offset: 0, file_id: func.file_id, line: func.decl_line.max(1), col: func.decl_col.max(1),
    }];
    let entries: &[IsaDebugLine] = if func.lines.is_empty() { &fallback } else { func.lines };

    let mut payload = Vec::with_capacity(24 + entries.len() * 12);
    w32(&mut payload, stub_len as u32 + func.code_offset);
    w16(&mut payload, 1);
    w16(&mut payload, CV_LINES_HAVE_COLUMNS);
    w32(&mut payload, func.code_size);

    let mut idx = 0usize;
    while idx < entries.len() {
        let fid = entries[idx].file_id;
        let end = idx + entries[idx..].iter().take_while(|e| e.file_id == fid).count();
        let block = &entries[idx..end];
        let n_lines = block.len() as u32;
        w32(&mut payload, file_chk_offsets.get(fid as usize).copied().unwrap_or(0));
        w32(&mut payload, n_lines);
        w32(&mut payload, 12 + n_lines * 12);
        for e in block {
            w32(&mut payload, e.code_offset);
            w32(&mut payload, (e.line.max(1) & 0x00FF_FFFF) | 0x8000_0000);
        }
        for e in block {
            w16(&mut payload, e.col.min(u32::from(u16::MAX)) as u16);
            w16(&mut payload, 0);
        }
        idx = end;
    }
    payload
}

fn build_dbi_stream(
    pdb_age: u32,
    files: &[SourceFileEntry],
    text_vsize: u32,
    stub_len: usize,
    sec_headers: &[u8],
    sym_size: u32,
    c13_size: u32,
) -> Vec<u8> {
    let mut mod_info = Vec::with_capacity(96);
    w32(&mut mod_info, 0);
    write_sec_contrib(&mut mod_info, 1, stub_len as i32, text_vsize as i32, 0x6000_0020);
    for v in [0u16, 7] { w16(&mut mod_info, v); }
    for v in [sym_size, 0, c13_size] { w32(&mut mod_info, v); }
    w16(&mut mod_info, files.len() as u16);
    for _ in 0..7 { w16(&mut mod_info, 0); }
    mod_info.extend_from_slice(b"rux_module.obj\0rux_module.obj\0");
    align4(&mut mod_info);

    let mut sec_contrib = Vec::with_capacity(32);
    w32(&mut sec_contrib, 0xEFFE_0000u32.wrapping_add(1997_0605));
    write_sec_contrib(&mut sec_contrib, 1, 0, text_vsize as i32, 0x6000_0020);

    let num_secs = (sec_headers.len() / 40) as u16;
    let mut sec_map = Vec::with_capacity(4 + usize::from(num_secs) * 20);
    w16(&mut sec_map, num_secs);
    w16(&mut sec_map, num_secs);
    for i in 0..usize::from(num_secs) {
        let sh = &sec_headers[i * 40..(i + 1) * 40];
        let vsize = u32::from_le_bytes(sh[8..12].try_into().unwrap_or([0; 4]));
        let chars = u32::from_le_bytes(sh[36..40].try_into().unwrap_or([0; 4]));
        w16(&mut sec_map, if (chars & 0x2000_0000) != 0 { 0x010D } else { 0x0109 });
        w32(&mut sec_map, 0);
        w16(&mut sec_map, (i as u16) + 1);
        for v in [u32::MAX, 0, vsize] { w32(&mut sec_map, v); }
    }

    let mut file_info = Vec::with_capacity(64);
    for v in [1u16, files.len() as u16, 0, files.len() as u16] { w16(&mut file_info, v); }
    let mut names_buf = Vec::new();
    for entry in files {
        w32(&mut file_info, names_buf.len() as u32);
        names_buf.extend_from_slice(entry.path.as_bytes());
        names_buf.push(0);
    }
    file_info.extend_from_slice(&names_buf);
    align4(&mut file_info);

    let mut dbi = Vec::with_capacity(64 + mod_info.len() + sec_contrib.len() + sec_map.len() + file_info.len() + 12);
    for v in [u32::MAX, 1999_0903, pdb_age] { w32(&mut dbi, v); }
    for v in [0xFFFFu16, 0x8E00, 0xFFFF, 0, 6, 0] { w16(&mut dbi, v); }
    for v in [mod_info.len() as u32, sec_contrib.len() as u32, sec_map.len() as u32, file_info.len() as u32, 0, 0, 12, 0] {
        w32(&mut dbi, v);
    }
    w16(&mut dbi, 0);
    w16(&mut dbi, 0x8664);
    w32(&mut dbi, 0);
    dbi.extend_from_slice(&mod_info);
    dbi.extend_from_slice(&sec_contrib);
    dbi.extend_from_slice(&sec_map);
    dbi.extend_from_slice(&file_info);
    for slot in [0xFFFFu16, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 4] { w16(&mut dbi, slot); }
    dbi
}

fn write_sec_contrib(buf: &mut Vec<u8>, sec: u16, off: i32, size: i32, chars: u32) {
    w16(buf, sec);
    w16(buf, 0);
    for v in [off as u32, size as u32, chars, 0, 0, 0] { w32(buf, v); }
}

fn assemble_msf(streams: Vec<Vec<u8>>) -> Vec<u8> {
    let mut next_page = 3u32;
    let mut stream_blocks: Vec<Vec<u32>> = Vec::with_capacity(streams.len());
    let mut stream_sizes: Vec<u32> = Vec::with_capacity(streams.len());
    let mut data_pages: Vec<Vec<u8>> = Vec::new();
    for s in &streams {
        stream_sizes.push(s.len() as u32);
        let mut blocks = Vec::new();
        for chunk in s.chunks(MSF_PAGE_SIZE) {
            let mut page = vec![0u8; MSF_PAGE_SIZE];
            page[..chunk.len()].copy_from_slice(chunk);
            data_pages.push(page);
            blocks.push(next_page);
            next_page += 1;
        }
        stream_blocks.push(blocks);
    }

    let mut dir = Vec::new();
    w32(&mut dir, streams.len() as u32);
    for &sz in &stream_sizes { w32(&mut dir, sz); }
    for blocks in &stream_blocks {
        for &b in blocks { w32(&mut dir, b); }
    }

    let dir_page_count = dir.len().div_ceil(MSF_PAGE_SIZE).max(1);
    let mut dir_pages = Vec::with_capacity(dir_page_count);
    let mut dir_page_indices = Vec::with_capacity(dir_page_count);
    for i in 0..dir_page_count {
        let mut page = vec![0u8; MSF_PAGE_SIZE];
        let start = i * MSF_PAGE_SIZE;
        if start < dir.len() {
            let end = (start + MSF_PAGE_SIZE).min(dir.len());
            page[..end - start].copy_from_slice(&dir[start..end]);
        }
        dir_pages.push(page);
        dir_page_indices.push(next_page);
        next_page += 1;
    }

    let block_map_page = next_page;
    next_page += 1;
    let mut block_map = vec![0u8; MSF_PAGE_SIZE];
    for (i, &p) in dir_page_indices.iter().enumerate() {
        block_map[i * 4..(i + 1) * 4].copy_from_slice(&p.to_le_bytes());
    }
    let num_blocks = next_page;

    let mut superblock = vec![0u8; MSF_PAGE_SIZE];
    superblock[0..32].copy_from_slice(MSF_MAGIC);
    superblock[32..36].copy_from_slice(&(MSF_PAGE_SIZE as u32).to_le_bytes());
    superblock[36..40].copy_from_slice(&1u32.to_le_bytes());
    superblock[40..44].copy_from_slice(&num_blocks.to_le_bytes());
    superblock[44..48].copy_from_slice(&(dir.len() as u32).to_le_bytes());
    superblock[52..56].copy_from_slice(&block_map_page.to_le_bytes());

    let mut fpm1 = vec![0xFFu8; MSF_PAGE_SIZE];
    for p in 0..num_blocks as usize {
        if p / 8 < MSF_PAGE_SIZE { fpm1[p / 8] &= !(1u8 << (p % 8)); }
    }

    let mut pdb = Vec::with_capacity((num_blocks as usize) * MSF_PAGE_SIZE);
    pdb.extend_from_slice(&superblock);
    pdb.extend_from_slice(&fpm1);
    pdb.extend_from_slice(&vec![0xFFu8; MSF_PAGE_SIZE]);
    for page in data_pages.into_iter().chain(dir_pages) { pdb.extend_from_slice(&page); }
    pdb.extend_from_slice(&block_map);
    pdb
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::debug_info::{DebugInfoLevel, SourceFileTable};
    use crate::core::OptLevel;
    use crate::emit::PeEmitter;
    use crate::link::{IcfReport, ImageLayoutStats};
    use std::collections::HashMap;

    fn r16(b: &[u8], off: usize) -> u16 { u16::from_le_bytes(b[off..off + 2].try_into().unwrap()) }
    fn r32(b: &[u8], off: usize) -> u32 { u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) }

    fn sample_debug_image() -> LinkedImage {
        let mut files = SourceFileTable::new();
        let f0 = files.register_file("src/main.rs", "fn helper() -> i32 { 1 }\nfn main() -> i32 {\n    42\n}\n");
        let f1 = files.register_file("src/util.rs", "pub fn util() -> i32 {\n    7\n}\n");
        let code = vec![
            0x55, 0x48, 0x89, 0xE5, 0x53, 0x48, 0x83, 0xEC, 0x20, 0xB8, 0x01, 0x00, 0x00, 0x00,
            0x55, 0x48, 0x89, 0xE5, 0x48, 0x81, 0xEC, 0x00, 0x02, 0x00, 0x00, 0xB8, 0x2A, 0x00,
            0x00, 0x00, 0x48, 0x89, 0xEC, 0x5D, 0xC3,
        ];
        let guid = DebugImageInfo::derive_guid(&code, &files);
        let ln = |o, id, l, c| IsaDebugLine { code_offset: o, file_id: id, line: l, col: c };
        let mut dbg = DebugImageInfo {
            level: DebugInfoLevel::Full, dwarf_version: 4, source_files: files, image_guid: guid, pdb_age: 3,
            functions: vec![
                DebugFunctionInfo {
                    symbol_name: "main".into(), code_offset: 14, code_size: 21, file_id: f0, decl_line: 2, decl_col: 1,
                    lines: vec![ln(0, f0, 2, 1), ln(11, f0, 3, 5)], locals: Vec::new(),
                    unwind: Some(IsaFrameUnwind {
                        prologue_size: 11, stack_alloc: 512, saved_regs: vec![5],
                        ops: vec![IsaUnwindOp::PushReg { code_offset: 1, reg: 5 }, IsaUnwindOp::SetFp { code_offset: 4, fp_reg: 5, fp_offset: 0 }, IsaUnwindOp::SubSp { code_offset: 11, bytes: 512 }],
                    }),
                },
                DebugFunctionInfo {
                    symbol_name: "helper".into(), code_offset: 0, code_size: 14, file_id: f1, decl_line: 1, decl_col: 1,
                    lines: vec![ln(0, f1, 1, 1), ln(9, f1, 2, 5)], locals: Vec::new(),
                    unwind: Some(IsaFrameUnwind {
                        prologue_size: 9, stack_alloc: 32, saved_regs: vec![5, 3],
                        ops: vec![IsaUnwindOp::PushReg { code_offset: 1, reg: 5 }, IsaUnwindOp::SetFp { code_offset: 4, fp_reg: 5, fp_offset: 0 }, IsaUnwindOp::PushReg { code_offset: 5, reg: 3 }, IsaUnwindOp::SubSp { code_offset: 9, bytes: 32 }],
                    }),
                },
            ],
        };
        dbg.sort_functions_by_offset();
        LinkedImage {
            target: TargetTriple::X86_64Windows, opt_level: OptLevel::O2, code, entry_offset: 14,
            has_console_io: false, has_sys_io: false, uses_cli_args: false, win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::from([("helper".into(), 0), ("main".into(), 14)]),
            icf: IcfReport::default(), sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(), rw_data: Vec::new(), bss_size: 0, exports: Vec::new(),
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: Some(dbg),
        }
    }

    fn decode_msf_streams(pdb: &[u8]) -> Vec<Vec<u8>> {
        assert_eq!(&pdb[0..32], MSF_MAGIC);
        let page_size = r32(pdb, 32) as usize;
        assert_eq!((page_size, r32(pdb, 36)), (MSF_PAGE_SIZE, 1));
        let num_blocks = r32(pdb, 40) as usize;
        assert_eq!(pdb.len(), num_blocks * page_size);
        let (dir_bytes, map_off) = (r32(pdb, 44) as usize, (r32(pdb, 52) as usize) * page_size);
        let fpm1 = &pdb[page_size..2 * page_size];
        for p in 0..num_blocks { assert_eq!((fpm1[p / 8] >> (p % 8)) & 1, 0); }
        let mut dir = Vec::with_capacity(dir_bytes);
        for i in 0..dir_bytes.div_ceil(page_size) {
            let p = r32(pdb, map_off + i * 4) as usize;
            let take = (dir_bytes - dir.len()).min(page_size);
            dir.extend_from_slice(&pdb[p * page_size..p * page_size + take]);
        }
        let n_streams = r32(&dir, 0) as usize;
        let sizes: Vec<usize> = (0..n_streams).map(|s| r32(&dir, 4 + s * 4) as usize).collect();
        let (mut cursor, mut streams) = (4 + n_streams * 4, Vec::with_capacity(n_streams));
        for sz in sizes {
            if sz == 0 || sz == u32::MAX as usize { streams.push(Vec::new()); continue; }
            let mut buf = Vec::with_capacity(sz);
            for _ in 0..sz.div_ceil(page_size) {
                let p = r32(&dir, cursor) as usize;
                cursor += 4;
                let take = (sz - buf.len()).min(page_size);
                buf.extend_from_slice(&pdb[p * page_size..p * page_size + take]);
            }
            streams.push(buf);
        }
        streams
    }

    #[test]
    fn test_pe_pdata_monotonicity_and_unwind_info_encoding() {
        let image = sample_debug_image();
        let (pe_bin, pdb_opt) = PeEmitter::emit_pe_with_pdb(&image, 0, 0, "sample.pdb").unwrap();
        assert!(pdb_opt.is_some());
        let bytes = &pe_bin.bytes;
        assert_eq!(r16(bytes, 0x46), 4);
        let exc_rva = r32(bytes, 0xC8 + 3 * 8);
        assert_eq!(r32(bytes, 0xC8 + 3 * 8 + 4), 24);
        let (rdata_rva, rdata_raw) = (r32(bytes, 0x148 + 2 * 40 + 12), r32(bytes, 0x148 + 2 * 40 + 20) as usize);
        assert_eq!(r32(bytes, 0x148 + 3 * 40 + 12), exc_rva);
        let pdata_raw = r32(bytes, 0x148 + 3 * 40 + 20) as usize;
        let (b0, e0, uw0) = (r32(bytes, pdata_raw), r32(bytes, pdata_raw + 4), r32(bytes, pdata_raw + 8));
        let (b1, e1, uw1) = (r32(bytes, pdata_raw + 12), r32(bytes, pdata_raw + 16), r32(bytes, pdata_raw + 20));
        assert!(b0 < e0 && e0 <= b1 && b1 < e1 && uw0 % 4 == 0 && uw1 % 4 == 0);
        let uw0_off = rdata_raw + (uw0 - rdata_rva) as usize;
        assert_eq!(&bytes[uw0_off..uw0_off + 6], &[0x01, 9, 4, 5, 9, (3 << 4) | 2]);
        let uw1_off = rdata_raw + (uw1 - rdata_rva) as usize;
        assert_eq!(&bytes[uw1_off..uw1_off + 6], &[0x01, 11, 4, 5, 11, 1]);
        assert_eq!(r16(bytes, uw1_off + 6), 512 / 8);

        #[cfg(windows)]
        {
            let exe = std::env::temp_dir().join("rux_pe_debug_exec_test.exe");
            crate::emit::write_binary_to_file(&pe_bin, &exe).unwrap();
            assert_eq!(std::process::Command::new(&exe).output().unwrap().status.code(), Some(42));
            let _ = std::fs::remove_file(&exe);
        }
    }

    #[test]
    fn test_pe_rsds_and_msf7_pdb_roundtrip_decode() {
        let image = sample_debug_image();
        let dbg = image.debug_info.as_ref().unwrap();
        let (pe_bin, pdb_opt) = PeEmitter::emit_pe_with_pdb(&image, 0, 0, "my_app.pdb").unwrap();
        let (pdb, bytes) = (pdb_opt.unwrap(), &pe_bin.bytes);

        let dbg_rva = r32(bytes, 0xC8 + 6 * 8);
        assert_eq!(r32(bytes, 0xC8 + 6 * 8 + 4), 28);
        let (rdata_rva, rdata_raw) = (r32(bytes, 0x148 + 2 * 40 + 12), r32(bytes, 0x148 + 2 * 40 + 20) as usize);
        let dbg_off = rdata_raw + (dbg_rva - rdata_rva) as usize;
        assert_eq!(r32(bytes, dbg_off + 12), IMAGE_DEBUG_TYPE_CODEVIEW);
        let rsds_raw = r32(bytes, dbg_off + 24) as usize;
        assert_eq!(&bytes[rsds_raw..rsds_raw + 4], b"RSDS");
        assert_eq!(&bytes[rsds_raw + 4..rsds_raw + 20], &dbg.image_guid);
        assert_eq!(r32(bytes, rsds_raw + 20), dbg.pdb_age);
        assert_eq!(&bytes[rsds_raw + 24..rsds_raw + 35], b"my_app.pdb\0");

        let streams = decode_msf_streams(&pdb);
        assert_eq!(streams.len(), 8);
        assert_eq!((r32(&streams[1], 0), r32(&streams[1], 8)), (2000_0404, dbg.pdb_age));
        assert_eq!(&streams[1][12..28], &dbg.image_guid);
        assert_eq!((streams[2].len(), r32(&streams[3], 4), r16(&streams[3], 20), r16(&streams[3], 58)), (56, 1999_0903, 6, 0x8664));

        let (s6, mut pub_names, mut p) = (&streams[6], Vec::new(), 0usize);
        while p < s6.len() {
            let reclen = r16(s6, p) as usize;
            assert_eq!(r16(s6, p + 2), S_PUB32);
            let nul = s6[p + 14..p + 2 + reclen].iter().position(|&c| c == 0).unwrap();
            pub_names.push(std::str::from_utf8(&s6[p + 14..p + 14 + nul]).unwrap().to_string());
            p += 2 + reclen;
        }
        assert_eq!(pub_names, vec!["helper", "main"]);

        let s7 = &streams[7];
        assert_eq!(r32(s7, 0), CV_SIGNATURE_C13);
        let c13_start = 4 + 2 + r16(s7, 4) as usize;
        assert_eq!(r32(s7, c13_start), DEBUG_S_FILECHKSMS);
        let chk_len = r32(s7, c13_start + 4) as usize;
        assert_eq!(chk_len, 80);

        let (mut line_pos, mut decoded) = (c13_start + 8 + chk_len, Vec::new());
        while line_pos < s7.len() {
            assert_eq!(r32(s7, line_pos), DEBUG_S_LINES);
            let sub_len = r32(s7, line_pos + 4) as usize;
            let sub = &s7[line_pos + 8..line_pos + 8 + sub_len];
            let fn_off = r32(sub, 0);
            for i in 0..r32(sub, 16) as usize {
                decoded.push((fn_off + r32(sub, 24 + i * 8), r32(sub, 24 + i * 8 + 4) & 0x00FF_FFFF));
            }
            line_pos += 8 + sub_len;
        }
        assert_eq!(decoded, vec![(32, 1), (41, 2), (46, 2), (57, 3)]);
    }

    #[test]
    fn test_zero_bloat_fast_path_when_debug_info_is_none() {
        let mut img = sample_debug_image();
        img.debug_info = None;
        let bin_emit = PeEmitter::emit(&img, 0, 0).unwrap();
        let (bin_with_pdb, pdb_opt) = PeEmitter::emit_pe_with_pdb(&img, 0, 0, "ignored.pdb").unwrap();
        assert!(pdb_opt.is_none());
        assert_eq!(bin_emit.bytes, bin_with_pdb.bytes);
        assert_eq!(bin_emit.bytes.len(), 1536);
    }
}
