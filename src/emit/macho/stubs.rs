//! Mach-O constants, header/signature helpers, dyld opcodes, export trie, symtab, stubs, and patches.

use crate::core::hash::sha256;
use crate::link::{DynImportPatch, DynImportPatchKind, ExportSymbol};

pub(super) const MH_MAGIC_64: u32 = 0xFEED_FACF;
pub(super) const CPU_TYPE_ARM64: u32 = 0x0100_000C;
pub(super) const CPU_SUBTYPE_ARM64_ALL: u32 = 0x0000_0000;
pub(super) const MH_EXECUTE: u32 = 2;
pub(super) const MH_NOUNDEFS: u32 = 0x0000_0001;
pub(super) const MH_DYLDLINK: u32 = 0x0000_0004;
pub(super) const MH_TWOLEVEL: u32 = 0x0000_0080;
pub(super) const MH_PIE: u32 = 0x0020_0000;

pub(super) const LC_SYMTAB: u32 = 0x0000_0002;
pub(super) const LC_DYSYMTAB: u32 = 0x0000_000B;
pub(super) const LC_LOAD_DYLIB: u32 = 0x0000_000C;
pub(super) const LC_LOAD_DYLINKER: u32 = 0x0000_000E;
pub(super) const LC_SEGMENT_64: u32 = 0x0000_0019;
pub(super) const LC_CODE_SIGNATURE: u32 = 0x0000_001D;
pub(super) const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
pub(super) const LC_MAIN: u32 = 0x8000_0028;

pub(super) const VM_PROT_NONE: u32 = 0x00;
pub(super) const VM_PROT_READ: u32 = 0x01;
pub(super) const VM_PROT_WRITE: u32 = 0x02;
pub(super) const VM_PROT_EXECUTE: u32 = 0x04;

pub(super) const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
pub(super) const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

pub(super) const PAGEZERO_VMSIZE: u64 = 0x0000_0001_0000_0000;
pub(super) const TEXT_VMADDR: u64 = 0x0000_0001_0000_0000;
pub(super) const MACHO_SEG_ALIGN: usize = 0x4000;
pub(super) const CODESIG_PAGE_SIZE: usize = 0x1000;
pub(super) const TEXT_SECT_OFFSET: usize = 0x0400;

const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CD_VERSION_EXECSEG: u32 = 0x0002_0400;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_EXECSEG_MAIN_BINARY: u64 = 0x0000_0000_0000_0001;
const CS_HASHTYPE_SHA256: u8 = 2;
pub(super) const SHA256_HASH_SIZE: u8 = 32;
const CS_PAGE_SIZE_LOG2: u8 = 12;
pub(super) const IDENT_PADDED: &[u8; 20] = b"rux-macho-arm64\0\0\0\0\0";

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
fn pad_segname(name: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    let n = name.len().min(16);
    out[..n].copy_from_slice(&name[..n]);
    out
}

pub(super) fn codesig_dimensions(code_limit: usize) -> (usize, usize, usize, usize, usize) {
    let n_code_slots = code_limit.div_ceil(CODESIG_PAGE_SIZE);
    let cd_header_len = 88usize;
    let cd_hash_offset = cd_header_len + IDENT_PADDED.len();
    let cd_total_len = cd_hash_offset + n_code_slots * (SHA256_HASH_SIZE as usize);
    let superblob_total_len = 20 + cd_total_len;
    (
        cd_header_len,
        cd_hash_offset,
        cd_total_len,
        superblob_total_len,
        n_code_slots,
    )
}

pub(super) fn build_adhoc_signature(
    signed_bytes: &[u8],
    exec_seg_limit: u64,
    n_code_slots: usize,
    cd_header_len: usize,
    cd_hash_offset: usize,
    cd_total_len: usize,
    superblob_total_len: usize,
) -> Vec<u8> {
    let mut sig = Vec::with_capacity(superblob_total_len);

    push_be_u32(&mut sig, CSMAGIC_EMBEDDED_SIGNATURE);
    push_be_u32(&mut sig, superblob_total_len as u32);
    push_be_u32(&mut sig, 1);
    push_be_u32(&mut sig, CSSLOT_CODEDIRECTORY);
    push_be_u32(&mut sig, 20);
    debug_assert_eq!(sig.len(), 20);

    let cd_start = sig.len();
    push_be_u32(&mut sig, CSMAGIC_CODEDIRECTORY);
    push_be_u32(&mut sig, cd_total_len as u32);
    push_be_u32(&mut sig, CD_VERSION_EXECSEG);
    push_be_u32(&mut sig, CS_ADHOC | CS_LINKER_SIGNED);
    push_be_u32(&mut sig, cd_hash_offset as u32);
    push_be_u32(&mut sig, cd_header_len as u32);
    push_be_u32(&mut sig, 0);
    push_be_u32(&mut sig, n_code_slots as u32);
    push_be_u32(&mut sig, signed_bytes.len() as u32);
    sig.push(SHA256_HASH_SIZE);
    sig.push(CS_HASHTYPE_SHA256);
    sig.push(0);
    sig.push(CS_PAGE_SIZE_LOG2);
    push_be_u32(&mut sig, 0);
    push_be_u32(&mut sig, 0);
    push_be_u32(&mut sig, 0);
    push_be_u32(&mut sig, 0);
    push_be_u64(&mut sig, 0);
    push_be_u64(&mut sig, 0);
    push_be_u64(&mut sig, exec_seg_limit);
    push_be_u64(&mut sig, CS_EXECSEG_MAIN_BINARY);
    debug_assert_eq!(sig.len() - cd_start, cd_header_len);

    sig.extend_from_slice(IDENT_PADDED);
    debug_assert_eq!(sig.len() - cd_start, cd_hash_offset);

    for page in signed_bytes.chunks(CODESIG_PAGE_SIZE) {
        let digest = sha256(page);
        sig.extend_from_slice(&digest);
    }

    debug_assert_eq!(sig.len() - cd_start, cd_total_len);
    debug_assert_eq!(sig.len(), superblob_total_len);
    sig
}

pub(super) fn push_load_dylinker(out: &mut Vec<u8>) {
    push_le_u32(out, LC_LOAD_DYLINKER);
    push_le_u32(out, 32);
    push_le_u32(out, 12);
    let mut dylinker_path = [0u8; 20];
    let dyld_bytes = b"/usr/lib/dyld\0";
    dylinker_path[..dyld_bytes.len()].copy_from_slice(dyld_bytes);
    out.extend_from_slice(&dylinker_path);
}

pub(super) fn push_load_dylib(out: &mut Vec<u8>, path: &[u8], current_version: u32) -> usize {
    let cmdsize = align_up(24 + path.len() + 1, 8);
    push_le_u32(out, LC_LOAD_DYLIB);
    push_le_u32(out, cmdsize as u32);
    push_le_u32(out, 24);
    push_le_u32(out, 2);
    push_le_u32(out, current_version);
    push_le_u32(out, 0x0001_0000);
    let start = out.len();
    out.extend_from_slice(path);
    out.push(0);
    out.resize(start + (cmdsize - 24), 0);
    cmdsize
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_segment_64(
    out: &mut Vec<u8>,
    cmdsize: u32,
    segname: &[u8],
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
    flags: u32,
) {
    push_le_u32(out, LC_SEGMENT_64);
    push_le_u32(out, cmdsize);
    out.extend_from_slice(&pad_segname(segname));
    push_le_u64(out, vmaddr);
    push_le_u64(out, vmsize);
    push_le_u64(out, fileoff);
    push_le_u64(out, filesize);
    push_le_u32(out, maxprot);
    push_le_u32(out, initprot);
    push_le_u32(out, nsects);
    push_le_u32(out, flags);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_section_64(
    out: &mut Vec<u8>,
    sectname: &[u8],
    segname: &[u8],
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
    reserved1: u32,
    reserved2: u32,
) {
    out.extend_from_slice(&pad_segname(sectname));
    out.extend_from_slice(&pad_segname(segname));
    push_le_u64(out, addr);
    push_le_u64(out, size);
    push_le_u32(out, offset);
    push_le_u32(out, align);
    push_le_u32(out, reloff);
    push_le_u32(out, nreloc);
    push_le_u32(out, flags);
    push_le_u32(out, reserved1);
    push_le_u32(out, reserved2);
    push_le_u32(out, 0);
}

#[inline]
pub(super) fn push_le_u32(out: &mut Vec<u8>, val: u32) {
    out.extend_from_slice(&val.to_le_bytes());
}

#[inline]
pub(super) fn push_le_u64(out: &mut Vec<u8>, val: u64) {
    out.extend_from_slice(&val.to_le_bytes());
}

#[inline]
fn push_be_u32(out: &mut Vec<u8>, val: u32) {
    out.extend_from_slice(&val.to_be_bytes());
}

#[inline]
fn push_be_u64(out: &mut Vec<u8>, val: u64) {
    out.extend_from_slice(&val.to_be_bytes());
}

const BIND_OPCODE_DONE: u8 = 0x00;
const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
const BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB: u8 = 0x20;
const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
const BIND_OPCODE_DO_BIND: u8 = 0x90;
const BIND_TYPE_POINTER: u8 = 1;

pub(super) const STUB_STRIDE: usize = 12;
pub(super) const STUB_HELPER_COMMON_SIZE: usize = 24;
pub(super) const STUB_HELPER_ENTRY_SIZE: usize = 12;

pub(super) struct DynSymEntry {
    pub(super) ordinal: u32,
    pub(super) mach_name: String,
}

pub(super) fn is_libsystem(name: &str) -> bool {
    name.eq_ignore_ascii_case("libSystem.B.dylib")
        || name.eq_ignore_ascii_case("/usr/lib/libSystem.B.dylib")
        || name.eq_ignore_ascii_case("System")
}

pub(super) fn to_macho_symbol(sym: &str) -> String {
    if sym.starts_with('_') {
        sym.to_string()
    } else {
        format!("_{}", sym)
    }
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_bind_dylib_ordinal(out: &mut Vec<u8>, ordinal: u32) {
    if ordinal <= 15 {
        out.push(BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | (ordinal as u8));
    } else {
        out.push(BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB);
        push_uleb128(out, ordinal as u64);
    }
}

pub(super) fn build_bind_opcodes(
    imports: &[DynSymEntry],
    got_off_in_data: usize,
    la_ptr_off_in_data: usize,
    has_imports: bool,
    bind_la_eagerly: bool,
) -> (Vec<u8>, Vec<u8>, Vec<u32>) {
    if !has_imports {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut bind = Vec::new();
    bind.push(BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | 1);
    bind.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
    bind.extend_from_slice(b"dyld_stub_binder\0");
    bind.push(BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER);
    bind.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 2);
    push_uleb128(&mut bind, got_off_in_data as u64);
    bind.push(BIND_OPCODE_DO_BIND);

    if bind_la_eagerly {
        for (i, imp) in imports.iter().enumerate() {
            push_bind_dylib_ordinal(&mut bind, imp.ordinal);
            bind.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
            bind.extend_from_slice(imp.mach_name.as_bytes());
            bind.push(0);
            bind.push(BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER);
            bind.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 2);
            push_uleb128(&mut bind, (la_ptr_off_in_data + i * 8) as u64);
            bind.push(BIND_OPCODE_DO_BIND);
        }
    }
    bind.push(BIND_OPCODE_DONE);

    let mut lazy_bind = Vec::new();
    let mut lazy_offsets = Vec::with_capacity(imports.len());
    for (i, imp) in imports.iter().enumerate() {
        lazy_offsets.push(lazy_bind.len() as u32);
        lazy_bind.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 2);
        push_uleb128(&mut lazy_bind, (la_ptr_off_in_data + i * 8) as u64);
        push_bind_dylib_ordinal(&mut lazy_bind, imp.ordinal);
        lazy_bind.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
        lazy_bind.extend_from_slice(imp.mach_name.as_bytes());
        lazy_bind.push(0);
        lazy_bind.push(BIND_OPCODE_DO_BIND);
        lazy_bind.push(BIND_OPCODE_DONE);
    }

    (bind, lazy_bind, lazy_offsets)
}

pub(super) fn build_export_trie(exports: &[ExportSymbol], code_vaddr: u64) -> Vec<u8> {
    if exports.is_empty() {
        return Vec::new();
    }
    let mut nodes: Vec<(String, u64)> = exports
        .iter()
        .map(|e| {
            let sym_vaddr = code_vaddr + e.offset_in_code as u64;
            (to_macho_symbol(&e.name), sym_vaddr - TEXT_VMADDR)
        })
        .collect();
    nodes.sort_by(|a, b| a.0.cmp(&b.0));

    let mut leaf_blobs: Vec<Vec<u8>> = Vec::with_capacity(nodes.len());
    for (_, img_off) in &nodes {
        let mut info = Vec::new();
        push_uleb128(&mut info, 0);
        push_uleb128(&mut info, *img_off);
        let mut node = Vec::new();
        push_uleb128(&mut node, info.len() as u64);
        node.extend_from_slice(&info);
        node.push(0);
        leaf_blobs.push(node);
    }

    let mut leaf_offsets = vec![0u64; nodes.len()];
    for _ in 0..4 {
        let mut root_preview = Vec::new();
        root_preview.push(0);
        root_preview.push(nodes.len() as u8);
        for (i, (name, _)) in nodes.iter().enumerate() {
            root_preview.extend_from_slice(name.as_bytes());
            root_preview.push(0);
            push_uleb128(&mut root_preview, leaf_offsets[i]);
        }
        let mut cur = root_preview.len() as u64;
        let mut changed = false;
        for (i, leaf) in leaf_blobs.iter().enumerate() {
            if leaf_offsets[i] != cur {
                leaf_offsets[i] = cur;
                changed = true;
            }
            cur += leaf.len() as u64;
        }
        if !changed {
            for leaf in &leaf_blobs {
                root_preview.extend_from_slice(leaf);
            }
            return root_preview;
        }
    }

    let mut out = Vec::new();
    out.push(0);
    out.push(nodes.len() as u8);
    for (i, (name, _)) in nodes.iter().enumerate() {
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        push_uleb128(&mut out, leaf_offsets[i]);
    }
    for leaf in &leaf_blobs {
        out.extend_from_slice(leaf);
    }
    out
}

pub(super) fn build_symtab(
    imports: &[DynSymEntry],
    exports: &[ExportSymbol],
    code_vaddr: u64,
) -> (Vec<u8>, Vec<u8>, Vec<u32>) {
    let mut strtab = vec![0u8];
    let mut symtab = Vec::with_capacity((exports.len() + imports.len()) * 16);

    for exp in exports {
        let name = to_macho_symbol(&exp.name);
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let sym_vaddr = code_vaddr + exp.offset_in_code as u64;
        push_nlist_64(&mut symtab, strx, 0x0F, 1, 0, sym_vaddr);
    }

    let undef_start = exports.len() as u32;
    for imp in imports {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(imp.mach_name.as_bytes());
        strtab.push(0);
        let n_desc = ((imp.ordinal as u16) & 0xFF) << 8;
        push_nlist_64(&mut symtab, strx, 0x01, 0, n_desc, 0);
    }

    let mut indirect = Vec::with_capacity(imports.len() * 2);
    for _pass in 0..2 {
        for i in 0..imports.len() {
            indirect.push(undef_start + i as u32);
        }
    }
    (symtab, strtab, indirect)
}

fn push_nlist_64(
    out: &mut Vec<u8>,
    n_strx: u32,
    n_type: u8,
    n_sect: u8,
    n_desc: u16,
    n_value: u64,
) {
    out.extend_from_slice(&n_strx.to_le_bytes());
    out.push(n_type);
    out.push(n_sect);
    out.extend_from_slice(&n_desc.to_le_bytes());
    out.extend_from_slice(&n_value.to_le_bytes());
}

pub(super) fn build_arm64_stubs(
    num_imports: usize,
    stubs_vaddr: u64,
    stub_helper_vaddr: u64,
    la_ptr_vaddr: u64,
    got_vaddr: u64,
    dyld_private_vaddr: u64,
    lazy_bind_offsets: &[u32],
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
    let mut stubs = Vec::with_capacity(num_imports * STUB_STRIDE);
    let mut stub_helper =
        Vec::with_capacity(STUB_HELPER_COMMON_SIZE + num_imports * STUB_HELPER_ENTRY_SIZE);
    let mut la_ptrs = Vec::with_capacity(num_imports * 8);

    let (adrp17, add17) = encode_adrp_add(17, stub_helper_vaddr, dyld_private_vaddr)?;
    let adrp16 = encode_adrp(16, stub_helper_vaddr + 12, got_vaddr)?;
    let ldr16 = encode_ldr_uoff(16, 16, got_vaddr)?;
    for inst in [
        adrp17,
        add17,
        0xA9BF_47F0u32,
        adrp16,
        ldr16,
        0xD61F_0200u32,
    ] {
        stub_helper.extend_from_slice(&inst.to_le_bytes());
    }
    debug_assert_eq!(stub_helper.len(), STUB_HELPER_COMMON_SIZE);

    for i in 0..num_imports {
        let la_slot_vaddr = la_ptr_vaddr + (i * 8) as u64;
        let stub_vaddr = stubs_vaddr + (i * STUB_STRIDE) as u64;
        let helper_vaddr =
            stub_helper_vaddr + (STUB_HELPER_COMMON_SIZE + i * STUB_HELPER_ENTRY_SIZE) as u64;

        let s_adrp = encode_adrp(16, stub_vaddr, la_slot_vaddr)?;
        let s_ldr = encode_ldr_uoff(16, 16, la_slot_vaddr)?;
        for inst in [s_adrp, s_ldr, 0xD61F_0200u32] {
            stubs.extend_from_slice(&inst.to_le_bytes());
        }

        let delta_words = ((stub_helper_vaddr as i64 - (helper_vaddr + 4) as i64) >> 2) as i32;
        let b_common = 0x1400_0000 | ((delta_words as u32) & 0x03FF_FFFF);
        stub_helper.extend_from_slice(&0x1800_0050u32.to_le_bytes());
        stub_helper.extend_from_slice(&b_common.to_le_bytes());
        stub_helper.extend_from_slice(&lazy_bind_offsets[i].to_le_bytes());

        la_ptrs.extend_from_slice(&helper_vaddr.to_le_bytes());
    }

    Ok((stubs, stub_helper, la_ptrs))
}

fn encode_adrp(reg: u32, pc_vaddr: u64, target_vaddr: u64) -> Result<u32, String> {
    let page_delta = ((target_vaddr as i64) >> 12) - ((pc_vaddr as i64) >> 12);
    if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
        return Err(format!("Mach-O ADRP page overflow: {}", page_delta));
    }
    let pu = (page_delta as i32) as u32;
    Ok(0x9000_0000 | ((pu & 3) << 29) | (((pu >> 2) & 0x7FFFF) << 5) | (reg & 31))
}

fn encode_adrp_add(reg: u32, pc_vaddr: u64, target_vaddr: u64) -> Result<(u32, u32), String> {
    let adrp = encode_adrp(reg, pc_vaddr, target_vaddr)?;
    let lo12 = (target_vaddr & 0xFFF) as u32;
    let add = 0x9100_0000 | (lo12 << 10) | ((reg & 31) << 5) | (reg & 31);
    Ok((adrp, add))
}

fn encode_ldr_uoff(rt: u32, rn: u32, target_vaddr: u64) -> Result<u32, String> {
    if target_vaddr & 7 != 0 {
        return Err(format!(
            "Unaligned Mach-O symbol pointer address: 0x{:X}",
            target_vaddr
        ));
    }
    let imm12 = ((target_vaddr & 0xFFF) >> 3) as u32;
    Ok(0xF940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31))
}

pub(super) fn resolve_patch_slot(
    import_map: &[Vec<usize>],
    group_idx: usize,
    patch: &DynImportPatch,
) -> Result<usize, String> {
    if patch.import_group_idx as usize != group_idx {
        return Err(format!(
            "DynImportPatch group mismatch: patch says {}, parent group is {}",
            patch.import_group_idx, group_idx
        ));
    }
    import_map
        .get(group_idx)
        .and_then(|syms| syms.get(patch.sym_idx as usize))
        .copied()
        .ok_or_else(|| {
            format!(
                "DynImportPatch target ({}, {}) out of bounds",
                patch.import_group_idx, patch.sym_idx
            )
        })
}

pub(super) fn apply_macho_patch(
    code: &mut [u8],
    code_vaddr: u64,
    patch: &DynImportPatch,
    stub_vaddr: u64,
    la_slot_vaddr: u64,
) -> Result<(), String> {
    let off = patch.patch_offset_in_code;
    let patch_vaddr = code_vaddr + off as u64;
    match patch.kind {
        DynImportPatchKind::AArch64Bl26 => {
            if off + 4 > code.len() || off % 4 != 0 {
                return Err(format!("Invalid Mach-O AArch64Bl26 offset {}", off));
            }
            let delta = stub_vaddr as i64 - patch_vaddr as i64;
            if delta % 4 != 0 || !(-(1 << 27)..(1 << 27)).contains(&delta) {
                return Err(format!("Mach-O AArch64Bl26 displacement overflow: {}", delta));
            }
            let orig = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            let op = match orig & 0xFC00_0000 {
                0x1400_0000 => 0x1400_0000,
                _ => 0x9400_0000,
            };
            let inst = op | (((delta >> 2) as u32) & 0x03FF_FFFF);
            code[off..off + 4].copy_from_slice(&inst.to_le_bytes());
        }
        DynImportPatchKind::AArch64AdrpLdr => {
            if off + 8 > code.len() || off % 4 != 0 {
                return Err(format!("Invalid Mach-O AArch64AdrpLdr offset {}", off));
            }
            let w0 = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            let w1 =
                u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
            let rd = w0 & 0x1F;
            let adrp = encode_adrp(rd, patch_vaddr, la_slot_vaddr)?;
            let (rt, rn) = if (w1 & 0xFFC0_0000) == 0xF940_0000 {
                (w1 & 0x1F, (w1 >> 5) & 0x1F)
            } else {
                (rd, rd)
            };
            let ldr = encode_ldr_uoff(rt, rn, la_slot_vaddr)?;
            code[off..off + 4].copy_from_slice(&adrp.to_le_bytes());
            code[off + 4..off + 8].copy_from_slice(&ldr.to_le_bytes());
        }
        DynImportPatchKind::Abs64 => {
            if off + 8 > code.len() {
                return Err(format!("Mach-O Abs64 offset {} out of bounds", off));
            }
            code[off..off + 8].copy_from_slice(&stub_vaddr.to_le_bytes());
        }
        other => {
            return Err(format!(
                "Incompatible DynImportPatchKind {:?} for Mach-O ARM64",
                other
            ));
        }
    }
    Ok(())
}
