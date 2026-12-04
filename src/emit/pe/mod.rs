//! Windows x86_64 PE32+ standalone native executable emitter.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::link` (plus parent
//! `ContainerBreakdown` / `EmittedBinary`), maintaining complete orthogonality from all
//! frontend, MIR, ISA, and sibling `emit` backends.

mod debug_pdb;
mod edata;
mod idata_ext;
mod stub;
#[cfg(test)]
mod tests;

use crate::core::TargetTriple;
use crate::emit::{ContainerBreakdown, EmittedBinary};
use crate::link::{LinkedImage, Win64Import};

pub(super) const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
pub(super) const FILE_ALIGNMENT: usize = 0x0200; // 512 Bytes
pub(super) const SECTION_ALIGNMENT: usize = 0x1000; // 4096 Bytes
pub(super) const HEADERS_RAW_SIZE: usize = 0x0200; // 512 Bytes
pub(super) const TEXT_RAW_PTR: u32 = 0x0200;
pub(super) const TEXT_RVA: u32 = 0x1000;

#[inline]
pub(super) const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[inline]
fn is_compact_fast_path(image: &LinkedImage) -> bool {
    image.ext_dyn_imports.is_empty()
        && image.rw_data.is_empty()
        && image.bss_size == 0
        && image.exports.is_empty()
        && image.debug_info.is_none()
}

pub struct PeEmitter;

impl PeEmitter {
    /// Returns the exact Win64 PE32+ container byte breakdown for `image`.
    pub fn breakdown(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
        Self::validate_image(image)?;
        if image.debug_info.is_some() {
            return debug_pdb::breakdown_debug_pe(image);
        }
        if !is_compact_fast_path(image) {
            return idata_ext::breakdown_extended(image);
        }

        let active_imports = image.active_win64_imports();
        let startup_stub_bytes = if image.uses_cli_args {
            stub::build_win64_cli_start_stub(0, 0).0.len()
        } else {
            stub::build_win64_minimal_start_stub(0, 0).0.len()
        };
        let text_virtual_size = startup_stub_bytes + image.code.len();
        let text_section_raw = align_up(text_virtual_size.max(1), FILE_ALIGNMENT);
        let text_aligned_vsize = align_up(text_virtual_size.max(1), SECTION_ALIGNMENT);
        let idata_rva = TEXT_RVA
            .checked_add(text_aligned_vsize as u32)
            .ok_or_else(|| "PE .idata RVA overflow".to_string())?;
        let (idata_content, _, _) = build_compact_idata(idata_rva, &active_imports);
        let idata_payload_bytes = idata_content.len();
        let idata_section_raw = align_up(idata_payload_bytes.max(1), FILE_ALIGNMENT);
        let total_bytes = HEADERS_RAW_SIZE + text_section_raw + idata_section_raw;

        Ok(ContainerBreakdown {
            target: TargetTriple::X86_64Windows,
            header_bytes: HEADERS_RAW_SIZE,
            startup_stub_bytes,
            text_section_raw,
            idata_section_raw,
            idata_payload_bytes,
            rodata_bytes: image.sections.rodata_bytes,
            linkedit_bytes: 0,
            total_bytes,
            active_imports,
        })
    }

    /// Packages a relocated `LinkedImage` into a standalone Windows x86_64 PE32+ executable.
    ///
    /// - Executes the zero-bloat compact PE path when `ext_dyn_imports`, `rw_data`, `bss_size`,
    ///   and `exports` are all empty.
    /// - Otherwise emits multi-DLL `.idata`, optional `.data` (`.rw_data` + `.bss`), optional `.edata`,
    ///   and patches all `DynImportPatch` IAT slots.
    pub fn emit(image: &LinkedImage, arg0: i32, arg1: i32) -> Result<EmittedBinary, String> {
        Self::validate_image(image)?;
        if image.debug_info.is_some() {
            let (bin, _) = debug_pdb::emit_pe_with_pdb(image, arg0, arg1, "rux_module.pdb")?;
            return Ok(bin);
        }
        if !is_compact_fast_path(image) {
            return idata_ext::emit_extended(image, arg0, arg1);
        }

        // 0. Build active KERNEL32.dll import list and compact slot remapping table.
        let active_imports = image.active_win64_imports();
        let mut slot_map = [None; Win64Import::COUNT];
        for (compact_idx, &imp) in active_imports.iter().enumerate() {
            slot_map[imp.slot_index()] = Some(compact_idx);
        }

        // 1. Build `_start` stub (full CLI parser if `uses_cli_args`, otherwise minimal 32B stub).
        let (mut stub, gcl_disp_pos, entry_rel_pos, exit_disp_pos) = if image.uses_cli_args {
            let (s, gcl, entry, exit) = stub::build_win64_cli_start_stub(arg0, arg1);
            (s, Some(gcl), entry, exit)
        } else {
            let (s, entry, exit) = stub::build_win64_minimal_start_stub(arg0, arg1);
            (s, None, entry, exit)
        };
        let stub_len = stub.len();

        // 2. Compute `.text` section layout.
        let text_virtual_size = stub_len + image.code.len();
        let text_raw_size = align_up(text_virtual_size.max(1), FILE_ALIGNMENT);
        let text_aligned_vsize = align_up(text_virtual_size.max(1), SECTION_ALIGNMENT);

        // 3. Compute `.idata` RVA, raw file pointer, and trimmed active import table contents.
        let idata_rva = TEXT_RVA
            .checked_add(text_aligned_vsize as u32)
            .ok_or_else(|| "PE .idata RVA overflow".to_string())?;
        let idata_raw_ptr = TEXT_RAW_PTR
            .checked_add(text_raw_size as u32)
            .ok_or_else(|| "PE .idata PointerToRawData overflow".to_string())?;

        let (idata_content, iat_rva, iat_byte_len) = build_compact_idata(idata_rva, &active_imports);
        let idata_virtual_size = idata_content.len() as u32;
        let idata_raw_size = align_up(idata_content.len().max(1), FILE_ALIGNMENT);
        let idata_aligned_vsize = align_up(idata_content.len().max(1), SECTION_ALIGNMENT);

        let size_of_image = idata_rva
            .checked_add(idata_aligned_vsize as u32)
            .ok_or_else(|| "PE SizeOfImage overflow".to_string())?;

        // 4. Patch `_start` stub relocations (`GetCommandLineA` if present, user `entry`, and `ExitProcess`).
        if let Some(gcl_pos) = gcl_disp_pos {
            let gcl_compact = slot_map[Win64Import::GetCommandLineA.slot_index()]
                .ok_or_else(|| "Missing active Win64Import::GetCommandLineA slot".to_string())?;
            let gcl_slot_rva = (iat_rva as i64) + (gcl_compact as i64) * 8;
            let gcl_next_rva = (TEXT_RVA as i64) + (gcl_pos as i64) + 4;
            let gcl_disp32 = i32::try_from(gcl_slot_rva - gcl_next_rva)
                .map_err(|_| "PE GetCommandLineA IAT RIP displacement overflow".to_string())?;
            stub[gcl_pos..gcl_pos + 4].copy_from_slice(&gcl_disp32.to_le_bytes());
        }

        let entry_target_in_text = (stub_len + image.entry_offset) as i64;
        let entry_next_in_text = (entry_rel_pos + 4) as i64;
        let entry_rel32 = i32::try_from(entry_target_in_text - entry_next_in_text)
            .map_err(|_| "PE entry call rel32 displacement overflow".to_string())?;
        stub[entry_rel_pos..entry_rel_pos + 4].copy_from_slice(&entry_rel32.to_le_bytes());

        let exit_compact = slot_map[Win64Import::ExitProcess.slot_index()]
            .ok_or_else(|| "Missing active Win64Import::ExitProcess slot".to_string())?;
        let exit_slot_rva = (iat_rva as i64) + (exit_compact as i64) * 8;
        let exit_next_rva = (TEXT_RVA as i64) + (exit_disp_pos as i64) + 4;
        let exit_disp32 = i32::try_from(exit_slot_rva - exit_next_rva)
            .map_err(|_| "PE ExitProcess IAT RIP displacement overflow".to_string())?;
        stub[exit_disp_pos..exit_disp_pos + 4].copy_from_slice(&exit_disp32.to_le_bytes());

        // 5. Assemble `.text` section and remap `LinkedImage::win64_iat_patches` via `slot_map`.
        let mut text_section = vec![0u8; text_raw_size];
        text_section[..stub_len].copy_from_slice(&stub);
        text_section[stub_len..stub_len + image.code.len()].copy_from_slice(&image.code);

        for patch in &image.win64_iat_patches {
            let slot = patch.import.slot_index();
            let compact_slot = slot_map
                .get(slot)
                .and_then(|&s| s)
                .ok_or_else(|| {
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

            let disp_pos_in_text = stub_len + patch.disp32_offset_in_code;
            let next_rip_rva = (TEXT_RVA as i64) + (disp_pos_in_text as i64) + 4;
            let target_slot_rva = (iat_rva as i64) + (compact_slot as i64) * 8;
            let disp32 = i32::try_from(target_slot_rva - next_rip_rva)
                .map_err(|_| "Win64 IAT patch RIP displacement overflow".to_string())?;
            text_section[disp_pos_in_text..disp_pos_in_text + 4]
                .copy_from_slice(&disp32.to_le_bytes());
        }

        // 6. Emit 512B PE32+ headers + `.text` + `.idata`.
        let total_size = HEADERS_RAW_SIZE + text_raw_size + idata_raw_size;
        let mut out = Vec::with_capacity(total_size);
        let headers = build_compact_headers(
            text_virtual_size as u32,
            text_raw_size as u32,
            idata_rva,
            idata_virtual_size,
            idata_raw_ptr,
            idata_raw_size as u32,
            iat_rva,
            iat_byte_len,
            size_of_image,
        );
        out.extend_from_slice(&headers);
        out.extend_from_slice(&text_section);

        let mut idata_section = vec![0u8; idata_raw_size];
        idata_section[..idata_content.len()].copy_from_slice(&idata_content);
        out.extend_from_slice(&idata_section);

        debug_assert_eq!(out.len(), total_size);

        Ok(EmittedBinary {
            target: TargetTriple::X86_64Windows,
            bytes: out,
            entry_vaddr: IMAGE_BASE + (TEXT_RVA as u64),
        })
    }

    /// Packages a relocated `LinkedImage` into a PE32+ executable and optional standalone `.pdb`.
    ///
    /// Returns `(pe_binary, None)` when `image.debug_info` is `None`, preserving the exact
    /// zero-bloat non-debug output.
    pub fn emit_pe_with_pdb(
        image: &LinkedImage,
        arg0: i32,
        arg1: i32,
        pdb_name: &str,
    ) -> Result<(EmittedBinary, Option<Vec<u8>>), String> {
        Self::validate_image(image)?;
        if image.debug_info.is_none() {
            return Ok((Self::emit(image, arg0, arg1)?, None));
        }
        let (bin, pdb) = debug_pdb::emit_pe_with_pdb(image, arg0, arg1, pdb_name)?;
        Ok((bin, Some(pdb)))
    }

    /// Packages a relocated `LinkedImage` into a Windows x86_64 PE32+ DLL (`.dll`).
    pub fn emit_dll(image: &LinkedImage) -> Result<EmittedBinary, String> {
        Self::validate_image(image)?;
        edata::emit_dll(image)
    }

    fn validate_image(image: &LinkedImage) -> Result<(), String> {
        if image.target != TargetTriple::X86_64Windows {
            return Err(format!(
                "PeEmitter requires target `x86_64-windows`, got `{}`",
                image.target.as_str()
            ));
        }
        if !image.code.is_empty() && image.entry_offset >= image.code.len() {
            return Err(format!(
                "Entry offset {} out of bounds for code length {}",
                image.entry_offset,
                image.code.len()
            ));
        }
        Ok(())
    }
}

/// Builds the compact `.idata` section containing only active `Win64Import` slots.
/// Returns `(idata_bytes, iat_rva, iat_byte_size)`.
pub(super) fn build_compact_idata(
    idata_rva: u32,
    active_imports: &[Win64Import],
) -> (Vec<u8>, u32, u32) {
        let num_imports = active_imports.len();

        // IDT: 2 * 20B = 40B (KERNEL32 descriptor + null terminator)
        let idt_size = 40usize;
        // ILT & IAT: (num_imports + 1) * 8B each
        let table_size = (num_imports + 1) * 8;
        let ilt_off = idt_size;
        let iat_off = ilt_off + table_size;
        let dll_name_off = iat_off + table_size;

        // "KERNEL32.dll\0" (13B) + 1B pad = 14B (keeps Hint/Name entries 2-byte aligned)
        let dll_name_padded = b"KERNEL32.dll\0\0";
        let mut hn_off = dll_name_off + dll_name_padded.len();

        let mut hint_name_rvas = Vec::with_capacity(num_imports);
        let mut hint_name_blob = Vec::with_capacity(num_imports * 16);

        for &imp in active_imports {
            let name = imp.name();
            hint_name_rvas.push(idata_rva + (hn_off as u32));
            hint_name_blob.extend_from_slice(&0u16.to_le_bytes()); // Hint = 0
            hint_name_blob.extend_from_slice(name.as_bytes());
            hint_name_blob.push(0); // NUL terminator
            if hint_name_blob.len() % 2 != 0 {
                hint_name_blob.push(0); // 2-byte alignment pad per PE/COFF spec
            }
            hn_off = dll_name_off + dll_name_padded.len() + hint_name_blob.len();
        }

        let ilt_rva = idata_rva + (ilt_off as u32);
        let iat_rva = idata_rva + (iat_off as u32);
        let dll_name_rva = idata_rva + (dll_name_off as u32);

        let mut buf = Vec::with_capacity(hn_off);

        // 1. Import Directory Table (Entry 0: KERNEL32.dll, Entry 1: Null)
        buf.extend_from_slice(&ilt_rva.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&dll_name_rva.to_le_bytes());
        buf.extend_from_slice(&iat_rva.to_le_bytes());
        buf.extend_from_slice(&[0u8; 20]);

        // 2. Import Lookup Table (ILT)
        for &rva in &hint_name_rvas {
            buf.extend_from_slice(&(rva as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0u64.to_le_bytes());

        // 3. Import Address Table (IAT)
        for &rva in &hint_name_rvas {
            buf.extend_from_slice(&(rva as u64).to_le_bytes());
        }
        buf.extend_from_slice(&0u64.to_le_bytes());

        // 4. DLL Name + Hint/Name Table
        buf.extend_from_slice(dll_name_padded);
        buf.extend_from_slice(&hint_name_blob);

        (buf, iat_rva, table_size as u32)
    }

#[allow(clippy::too_many_arguments)]
fn build_compact_headers(
        text_vsize: u32,
        text_raw_size: u32,
        idata_rva: u32,
        idata_vsize: u32,
        idata_raw_ptr: u32,
        idata_raw_size: u32,
        iat_rva: u32,
        iat_size: u32,
        size_of_image: u32,
    ) -> [u8; HEADERS_RAW_SIZE] {
        let mut h = [0u8; HEADERS_RAW_SIZE];

        // DOS Header (0x00..0x40)
        h[0..2].copy_from_slice(b"MZ");
        h[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());

        // PE Signature (0x40..0x44)
        h[0x40..0x44].copy_from_slice(b"PE\0\0");

        // COFF File Header (0x44..0x58, 20 Bytes)
        let mut p = 0x44usize;
        put_u16(&mut h, &mut p, 0x8664); // IMAGE_FILE_MACHINE_AMD64
        put_u16(&mut h, &mut p, 2); // NumberOfSections (.text, .idata)
        put_u32(&mut h, &mut p, 0); // TimeDateStamp
        put_u32(&mut h, &mut p, 0); // PointerToSymbolTable
        put_u32(&mut h, &mut p, 0); // NumberOfSymbols
        put_u16(&mut h, &mut p, 240); // SizeOfOptionalHeader (PE32+)
        put_u16(&mut h, &mut p, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
        debug_assert_eq!(p, 0x58);

        // Optional Header PE32+ (0x58..0x148, 240 Bytes)
        put_u16(&mut h, &mut p, 0x020B); // PE32+
        h[p] = 14;
        h[p + 1] = 0;
        p += 2;
        put_u32(&mut h, &mut p, text_raw_size);
        put_u32(&mut h, &mut p, idata_raw_size);
        put_u32(&mut h, &mut p, 0);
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
        put_u32(&mut h, &mut p, size_of_image);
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

        // Data Directories (0xC8..0x148)
        let import_dd = 0xC8 + 8;
        h[import_dd..import_dd + 4].copy_from_slice(&idata_rva.to_le_bytes());
        h[import_dd + 4..import_dd + 8].copy_from_slice(&40u32.to_le_bytes());

        let iat_dd = 0xC8 + 12 * 8;
        h[iat_dd..iat_dd + 4].copy_from_slice(&iat_rva.to_le_bytes());
        h[iat_dd + 4..iat_dd + 8].copy_from_slice(&iat_size.to_le_bytes());
        p = 0x148;

        // Section Header 0: .text (RX)
        h[p..p + 8].copy_from_slice(b".text\0\0\0");
        p += 8;
        put_u32(&mut h, &mut p, text_vsize);
        put_u32(&mut h, &mut p, TEXT_RVA);
        put_u32(&mut h, &mut p, text_raw_size);
        put_u32(&mut h, &mut p, TEXT_RAW_PTR);
        put_u32(&mut h, &mut p, 0);
        put_u32(&mut h, &mut p, 0);
        put_u16(&mut h, &mut p, 0);
        put_u16(&mut h, &mut p, 0);
        put_u32(&mut h, &mut p, 0x6000_0020); // CNT_CODE | MEM_EXECUTE | MEM_READ

        // Section Header 1: .idata (RW)
        h[p..p + 8].copy_from_slice(b".idata\0\0");
        p += 8;
        put_u32(&mut h, &mut p, idata_vsize);
        put_u32(&mut h, &mut p, idata_rva);
        put_u32(&mut h, &mut p, idata_raw_size);
        put_u32(&mut h, &mut p, idata_raw_ptr);
        put_u32(&mut h, &mut p, 0);
        put_u32(&mut h, &mut p, 0);
        put_u16(&mut h, &mut p, 0);
        put_u16(&mut h, &mut p, 0);
        put_u32(&mut h, &mut p, 0xC000_0040); // CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE
        debug_assert_eq!(p, 0x198);

        h
    }

#[inline]
pub(super) fn put_u16(buf: &mut [u8], pos: &mut usize, val: u16) {
    buf[*pos..*pos + 2].copy_from_slice(&val.to_le_bytes());
    *pos += 2;
}

#[inline]
pub(super) fn put_u32(buf: &mut [u8], pos: &mut usize, val: u32) {
    buf[*pos..*pos + 4].copy_from_slice(&val.to_le_bytes());
    *pos += 4;
}

#[inline]
pub(super) fn put_u64(buf: &mut [u8], pos: &mut usize, val: u64) {
    buf[*pos..*pos + 8].copy_from_slice(&val.to_le_bytes());
    *pos += 8;
}
