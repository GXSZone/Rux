//! Windows x86_64 PE32+ standalone native executable emitter.
//!
//! Boundary invariant: depends strictly on `crate::core` and `crate::link` (plus parent
//! `EmittedBinary`), maintaining complete orthogonality from all frontend, MIR, ISA,
//! and sibling `emit` backends.

use crate::core::TargetTriple;
use crate::link::{LinkedImage, Win64Import};

use super::{ContainerBreakdown, EmittedBinary};

const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const FILE_ALIGNMENT: usize = 0x0200; // 512 Bytes
const SECTION_ALIGNMENT: usize = 0x1000; // 4096 Bytes
const HEADERS_RAW_SIZE: usize = 0x0200; // 512 Bytes
const TEXT_RAW_PTR: u32 = 0x0200;
const TEXT_RVA: u32 = 0x1000;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

pub struct PeEmitter;

impl PeEmitter {
    /// Returns the exact Win64 PE32+ container byte breakdown for `image`.
    pub fn breakdown(image: &LinkedImage) -> Result<ContainerBreakdown, String> {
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

        let active_imports = image.active_win64_imports();
        let startup_stub_bytes = if image.uses_cli_args {
            Self::build_win64_cli_start_stub(0, 0).0.len()
        } else {
            Self::build_win64_minimal_start_stub(0, 0).0.len()
        };
        let text_virtual_size = startup_stub_bytes + image.code.len();
        let text_section_raw = align_up(text_virtual_size.max(1), FILE_ALIGNMENT);
        let text_aligned_vsize = align_up(text_virtual_size.max(1), SECTION_ALIGNMENT);
        let idata_rva = TEXT_RVA
            .checked_add(text_aligned_vsize as u32)
            .ok_or_else(|| "PE .idata RVA overflow".to_string())?;
        let (idata_content, _, _) = Self::build_idata(idata_rva, &active_imports);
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
    /// - Emits a demand-trimmed `KERNEL32.dll` `.idata` import table containing only `image.active_win64_imports()`.
    /// - When `image.uses_cli_args` is true, synthesizes a dynamic `GetCommandLineA` parser in `_start`;
    ///   otherwise emits a minimal 32B `_start` stub skipping `GetCommandLineA` parsing.
    pub fn emit(image: &LinkedImage, arg0: i32, arg1: i32) -> Result<EmittedBinary, String> {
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

        // 0. Build active KERNEL32.dll import list and compact slot remapping table.
        let active_imports = image.active_win64_imports();
        let mut slot_map = [None; Win64Import::COUNT];
        for (compact_idx, &imp) in active_imports.iter().enumerate() {
            slot_map[imp.slot_index()] = Some(compact_idx);
        }

        // 1. Build `_start` stub (full CLI parser if `uses_cli_args`, otherwise minimal 32B stub).
        let (mut stub, gcl_disp_pos, entry_rel_pos, exit_disp_pos) = if image.uses_cli_args {
            let (s, gcl, entry, exit) = Self::build_win64_cli_start_stub(arg0, arg1);
            (s, Some(gcl), entry, exit)
        } else {
            let (s, entry, exit) = Self::build_win64_minimal_start_stub(arg0, arg1);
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

        let (idata_content, iat_rva, iat_byte_len) = Self::build_idata(idata_rva, &active_imports);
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
        let headers = Self::build_headers(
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

    /// Synthesizes a minimal 32-byte Win64 `_start` stub when the entry function requires no CLI args.
    /// Returns `(stub_bytes, entry_rel32_pos, exit_disp32_pos)`.
    fn build_win64_minimal_start_stub(arg0: i32, arg1: i32) -> (Vec<u8>, usize, usize) {
        let mut buf = Vec::with_capacity(32);
        // sub rsp, 40 (32B Win64 shadow space + 8B 16-byte stack alignment)
        buf.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
        if arg0 == 0 {
            buf.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        } else {
            buf.push(0xB9); // mov ecx, imm32
            buf.extend_from_slice(&arg0.to_le_bytes());
        }
        if arg1 == 0 {
            buf.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        } else {
            buf.push(0xBA); // mov edx, imm32
            buf.extend_from_slice(&arg1.to_le_bytes());
        }
        // call entry
        buf.push(0xE8);
        let entry_rel_pos = buf.len();
        buf.extend_from_slice(&[0, 0, 0, 0]);
        // mov ecx, eax
        buf.extend_from_slice(&[0x89, 0xC1]);
        // call qword ptr [rip + ExitProcess_IAT]
        buf.extend_from_slice(&[0xFF, 0x15]);
        let exit_disp_pos = buf.len();
        buf.extend_from_slice(&[0, 0, 0, 0]);

        let aligned = align_up(buf.len(), 16);
        buf.resize(aligned, 0xCC);
        (buf, entry_rel_pos, exit_disp_pos)
    }

    /// Synthesizes the Win64 `_start` entry stub with pure-register `GetCommandLineA` parsing.
    /// Returns `(stub_bytes, gcl_disp32_pos, entry_rel32_pos, exit_disp32_pos)`.
    fn build_win64_cli_start_stub(arg0: i32, arg1: i32) -> (Vec<u8>, usize, usize, usize) {
        const L_SKIP_WS0: u8 = 0;
        const L_SCAN_PROG: u8 = 1;
        const L_PROG_QUOTED: u8 = 2;
        const L_PROG_UNQUOTED: u8 = 3;
        const L_PARSE_ARGS: u8 = 4;
        const L_ARG_LOOP: u8 = 5;
        const L_SKIP_WS_ARG: u8 = 6;
        const L_CHECK_SIGN: u8 = 7;
        const L_CHECK_PLUS: u8 = 8;
        const L_DIGITS_INIT: u8 = 9;
        const L_DIGIT_LOOP: u8 = 10;
        const L_SKIP_TAIL: u8 = 11;
        const L_COMMIT_ARG: u8 = 12;
        const L_STORE_ARG: u8 = 13;
        const L_STORE_ARG1: u8 = 14;
        const L_NEXT_ARG: u8 = 15;
        const L_RUN_ENTRY: u8 = 16;

        let mut a = X64StubAsm::new();

        // sub rsp, 40 (32B Win64 shadow space + 8B 16-byte stack alignment)
        a.emit(&[0x48, 0x83, 0xEC, 0x28]);
        // Load compile-time defaults into non-volatile r12d (arg0) and r13d (arg1)
        a.emit(&[0x41, 0xBC]);
        a.emit(&arg0.to_le_bytes());
        a.emit(&[0x41, 0xBD]);
        a.emit(&arg1.to_le_bytes());

        // call qword ptr [rip + GetCommandLineA_IAT]
        a.emit(&[0xFF, 0x15]);
        let gcl_disp_pos = a.pos();
        a.emit(&[0, 0, 0, 0]);

        // test rax, rax; jz L_RUN_ENTRY
        a.emit(&[0x48, 0x85, 0xC0]);
        a.jcc32(0x4, L_RUN_ENTRY);
        // mov rsi, rax (cursor p)
        a.emit(&[0x48, 0x89, 0xC6]);

        // Skip leading whitespace before argv[0]
        a.bind(L_SKIP_WS0);
        a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
        a.emit(&[0x84, 0xC0]); // test al, al
        a.jcc32(0x4, L_RUN_ENTRY); // jz L_RUN_ENTRY
        a.emit(&[0x3C, 0x20]); // cmp al, ' '
        a.jcc8(0x77, L_SCAN_PROG); // ja L_SCAN_PROG
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        a.jcc8(0xEB, L_SKIP_WS0);

        // Skip argv[0] (quoted or unquoted)
        a.bind(L_SCAN_PROG);
        a.emit(&[0x3C, b'"']);
        a.jcc8(0x75, L_PROG_UNQUOTED); // jne L_PROG_UNQUOTED
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi (skip opening '"')

        a.bind(L_PROG_QUOTED);
        a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
        a.emit(&[0x84, 0xC0]); // test al, al
        a.jcc32(0x4, L_RUN_ENTRY);
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi (advance past char / closing '"')
        a.emit(&[0x3C, b'"']);
        a.jcc8(0x75, L_PROG_QUOTED);
        a.jcc8(0xEB, L_PARSE_ARGS);

        a.bind(L_PROG_UNQUOTED);
        a.emit(&[0x0F, 0xB6, 0x06]);
        a.emit(&[0x84, 0xC0]);
        a.jcc32(0x4, L_RUN_ENTRY);
        a.emit(&[0x3C, 0x20]);
        a.jcc8(0x76, L_PARSE_ARGS); // jbe L_PARSE_ARGS
        a.emit(&[0x48, 0xFF, 0xC6]);
        a.jcc8(0xEB, L_PROG_UNQUOTED);

        // Parse up to 2 signed decimal CLI integers (arg_idx in edi = 0..2)
        a.bind(L_PARSE_ARGS);
        a.emit(&[0x31, 0xFF]); // xor edi, edi

        a.bind(L_ARG_LOOP);
        a.emit(&[0x83, 0xFF, 0x02]); // cmp edi, 2
        a.jcc32(0x3, L_RUN_ENTRY); // jae L_RUN_ENTRY

        a.bind(L_SKIP_WS_ARG);
        a.emit(&[0x0F, 0xB6, 0x06]);
        a.emit(&[0x84, 0xC0]);
        a.jcc32(0x4, L_RUN_ENTRY);
        a.emit(&[0x3C, 0x20]);
        a.jcc8(0x77, L_CHECK_SIGN); // ja L_CHECK_SIGN
        a.emit(&[0x48, 0xFF, 0xC6]);
        a.jcc8(0xEB, L_SKIP_WS_ARG);

        a.bind(L_CHECK_SIGN);
        a.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (neg_flag = 0)
        a.emit(&[0x3C, b'-']);
        a.jcc8(0x75, L_CHECK_PLUS);
        a.emit(&[0x41, 0xB8, 1, 0, 0, 0]); // mov r8d, 1
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        a.jcc8(0xEB, L_DIGITS_INIT);

        a.bind(L_CHECK_PLUS);
        a.emit(&[0x3C, b'+']);
        a.jcc8(0x75, L_DIGITS_INIT);
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi

        a.bind(L_DIGITS_INIT);
        a.emit(&[0x31, 0xC9]); // xor ecx, ecx (acc = 0)
        a.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (digit_count = 0)

        a.bind(L_DIGIT_LOOP);
        a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
        a.emit(&[0x83, 0xE8, b'0']); // sub eax, '0'
        a.emit(&[0x83, 0xF8, 0x09]); // cmp eax, 9
        a.jcc8(0x77, L_SKIP_TAIL); // ja L_SKIP_TAIL
        a.emit(&[0x6B, 0xC9, 0x0A]); // imul ecx, ecx, 10
        a.emit(&[0x01, 0xC1]); // add ecx, eax
        a.emit(&[0x41, 0xFF, 0xC1]); // inc r9d
        a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        a.jcc8(0xEB, L_DIGIT_LOOP);

        // Advance past any remaining non-whitespace characters of the current token
        a.bind(L_SKIP_TAIL);
        a.emit(&[0x0F, 0xB6, 0x06]);
        a.emit(&[0x84, 0xC0]);
        a.jcc8(0x74, L_COMMIT_ARG);
        a.emit(&[0x3C, 0x20]);
        a.jcc8(0x76, L_COMMIT_ARG);
        a.emit(&[0x48, 0xFF, 0xC6]);
        a.jcc8(0xEB, L_SKIP_TAIL);

        a.bind(L_COMMIT_ARG);
        a.emit(&[0x45, 0x85, 0xC9]); // test r9d, r9d
        a.jcc8(0x74, L_NEXT_ARG);
        a.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
        a.jcc8(0x74, L_STORE_ARG);
        a.emit(&[0xF7, 0xD9]); // neg ecx

        a.bind(L_STORE_ARG);
        a.emit(&[0x85, 0xFF]); // test edi, edi
        a.jcc8(0x75, L_STORE_ARG1);
        a.emit(&[0x41, 0x89, 0xCC]); // mov r12d, ecx
        a.jcc8(0xEB, L_NEXT_ARG);

        a.bind(L_STORE_ARG1);
        a.emit(&[0x41, 0x89, 0xCD]); // mov r13d, ecx

        a.bind(L_NEXT_ARG);
        a.emit(&[0xFF, 0xC7]); // inc edi
        a.jmp32(L_ARG_LOOP);

        // Invoke user entry(ecx=r12d, edx=r13d) and terminate via ExitProcess(eax)
        a.bind(L_RUN_ENTRY);
        a.emit(&[0x44, 0x89, 0xE1]); // mov ecx, r12d
        a.emit(&[0x44, 0x89, 0xEA]); // mov edx, r13d
        a.emit(&[0xE8]);
        let entry_rel_pos = a.pos();
        a.emit(&[0, 0, 0, 0]);
        a.emit(&[0x89, 0xC1]); // mov ecx, eax
        a.emit(&[0xFF, 0x15]);
        let exit_disp_pos = a.pos();
        a.emit(&[0, 0, 0, 0]);

        let mut stub = a.finish();
        let aligned = align_up(stub.len(), 16);
        stub.resize(aligned, 0xCC);
        (stub, gcl_disp_pos, entry_rel_pos, exit_disp_pos)
    }

    /// Builds the `.idata` section containing only the active `Win64Import` slots in compact order.
    /// Returns `(idata_bytes, iat_rva, iat_byte_size)`.
    fn build_idata(idata_rva: u32, active_imports: &[Win64Import]) -> (Vec<u8>, u32, u32) {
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
    fn build_headers(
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
}

struct X64StubAsm {
    buf: Vec<u8>,
    labels: [Option<usize>; 24],
    fix8: Vec<(usize, u8)>,
    fix32: Vec<(usize, u8)>,
}

impl X64StubAsm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(224),
            labels: [None; 24],
            fix8: Vec::new(),
            fix32: Vec::new(),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    fn bind(&mut self, label: u8) {
        self.labels[label as usize] = Some(self.buf.len());
    }

    #[inline]
    fn jcc8(&mut self, opcode: u8, label: u8) {
        self.buf.push(opcode);
        self.fix8.push((self.buf.len(), label));
        self.buf.push(0);
    }

    #[inline]
    fn jcc32(&mut self, cc: u8, label: u8) {
        self.buf.push(0x0F);
        self.buf.push(0x80 | (cc & 0x0F));
        self.fix32.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    #[inline]
    fn jmp32(&mut self, label: u8) {
        self.buf.push(0xE9);
        self.fix32.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    fn finish(mut self) -> Vec<u8> {
        for (disp_pos, label) in self.fix8 {
            let target = self.labels[label as usize].expect("unbound PE stub rel8 label");
            let delta = (target as isize) - ((disp_pos + 1) as isize);
            debug_assert!((-128..=127).contains(&delta), "PE stub rel8 overflow");
            self.buf[disp_pos] = delta as i8 as u8;
        }
        for (disp_pos, label) in self.fix32 {
            let target = self.labels[label as usize].expect("unbound PE stub rel32 label");
            let delta = (target as isize) - ((disp_pos + 4) as isize);
            self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
        }
        self.buf
    }
}

#[inline]
fn put_u16(buf: &mut [u8], pos: &mut usize, val: u16) {
    buf[*pos..*pos + 2].copy_from_slice(&val.to_le_bytes());
    *pos += 2;
}

#[inline]
fn put_u32(buf: &mut [u8], pos: &mut usize, val: u32) {
    buf[*pos..*pos + 4].copy_from_slice(&val.to_le_bytes());
    *pos += 4;
}

#[inline]
fn put_u64(buf: &mut [u8], pos: &mut usize, val: u64) {
    buf[*pos..*pos + 8].copy_from_slice(&val.to_le_bytes());
    *pos += 8;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::OptLevel;
    use crate::link::{IatPatch, IcfReport, ImageLayoutStats};
    use std::collections::HashMap;

    #[test]
    fn test_pe_breakdown_matches_emitted_size_and_trims_idata() {
        let image = LinkedImage {
            target: TargetTriple::X86_64Windows,
            opt_level: OptLevel::O2,
            // mov eax, 42; ret
            code: vec![0xB8, 42, 0, 0, 0, 0xC3],
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: false,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::from([("main".to_string(), 0)]),
            icf: IcfReport::default(),
            sections: ImageLayoutStats {
                user_code_bytes: 6,
                runtime_stub_bytes: 0,
                rodata_bytes: 0,
                function_spans: vec![("main".to_string(), 0, 6)],
            },
            ext_dyn_imports: Vec::new(),
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
        };

        let bd = PeEmitter::breakdown(&image).unwrap();
        let bin = PeEmitter::emit(&image, 0, 0).unwrap();
        assert_eq!(bd.total_bytes, bin.bytes.len());
        assert_eq!(bd.startup_stub_bytes, 32);
        assert_eq!(bd.active_imports, vec![Win64Import::ExitProcess]);
        // 40B IDT + 16B ILT + 16B IAT + 14B KERNEL32.dll + 14B ExitProcess = 100B (down from 408B!)
        assert_eq!(bd.idata_payload_bytes, 100);
        assert_eq!(bd.total_bytes, 1536);

        #[cfg(windows)]
        {
            let exe = std::env::temp_dir().join("rux_pe_minimal_trim_test.exe");
            crate::emit::write_binary_to_file(&bin, &exe).unwrap();
            let out = std::process::Command::new(&exe).output().unwrap();
            assert_eq!(out.status.code(), Some(42));
            let _ = std::fs::remove_file(&exe);
        }
    }

    #[test]
    fn test_pe_dynamic_iat_remapping_preserves_cli_args_and_patches() {
        // Test 1: Verify `IatPatch` `disp32` is dynamically remapped to compact IAT slot 2 (`VirtualAlloc`)
        // when active imports are `[ExitProcess (0), GetCommandLineA (1), VirtualAlloc (2)]`.
        let patched_img = LinkedImage {
            target: TargetTriple::X86_64Windows,
            opt_level: OptLevel::O2,
            // call qword ptr [rip + disp32]; ret
            code: vec![0xFF, 0x15, 0, 0, 0, 0, 0xC3],
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: true,
            uses_cli_args: true,
            win64_iat_patches: vec![IatPatch {
                disp32_offset_in_code: 2,
                import: Win64Import::VirtualAlloc,
            }],
            symbol_offsets: HashMap::from([("main".to_string(), 0)]),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(),
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
        };
        let patched_bd = PeEmitter::breakdown(&patched_img).unwrap();
        let patched_bin = PeEmitter::emit(&patched_img, 0, 0).unwrap();
        assert_eq!(patched_bd.total_bytes, patched_bin.bytes.len());
        assert_eq!(
            patched_bd.active_imports,
            vec![
                Win64Import::ExitProcess,
                Win64Import::GetCommandLineA,
                Win64Import::VirtualAlloc,
            ]
        );
        // Expected `.idata` RVA = TEXT_RVA (0x1000) + align_up(stub + 7, 0x1000) = 0x2000;
        // IDT=40B, ILT=(3+1)*8=32B => iat_rva = 0x2000 + 72; VirtualAlloc is slot 2 => +16.
        let stub_len = patched_bd.startup_stub_bytes;
        let disp_file_off = HEADERS_RAW_SIZE + stub_len + 2;
        let actual_disp32 = i32::from_le_bytes(
            patched_bin.bytes[disp_file_off..disp_file_off + 4]
                .try_into()
                .unwrap(),
        );
        let expected_slot_rva = (0x2000 + 40 + 32 + 2 * 8) as i64;
        let expected_next_rip = (TEXT_RVA as usize + stub_len + 6) as i64;
        assert_eq!(actual_disp32 as i64, expected_slot_rva - expected_next_rip);

        // Test 2: Live execution on Windows with default args (10, 4) and CLI overrides (25, -8).
        let cli_image = LinkedImage {
            target: TargetTriple::X86_64Windows,
            opt_level: OptLevel::O2,
            // mov eax, ecx; add eax, edx; ret
            code: vec![0x89, 0xC8, 0x01, 0xD0, 0xC3],
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: false,
            uses_cli_args: true,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::from([("main".to_string(), 0)]),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(),
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
        };

        let bd = PeEmitter::breakdown(&cli_image).unwrap();
        let bin = PeEmitter::emit(&cli_image, 10, 4).unwrap();
        assert_eq!(bd.total_bytes, bin.bytes.len());
        assert_eq!(
            bd.active_imports,
            vec![Win64Import::ExitProcess, Win64Import::GetCommandLineA]
        );
        assert!(bd.startup_stub_bytes > 32);

        #[cfg(windows)]
        {
            let exe = std::env::temp_dir().join("rux_pe_cli_remap_test.exe");
            crate::emit::write_binary_to_file(&bin, &exe).unwrap();
            let out_def = std::process::Command::new(&exe).output().unwrap();
            assert_eq!(out_def.status.code(), Some(14));
            let out_cli = std::process::Command::new(&exe)
                .args(["25", "-8"])
                .output()
                .unwrap();
            assert_eq!(out_cli.status.code(), Some(17));
            let _ = std::fs::remove_file(&exe);
        }
    }
}
