//! ELF64 constants, headers, dynamic symbol hash tables, `.dynamic`, `.plt`/`.got.plt`, and `DynImportPatch` logic.

use crate::link::{DynImportPatch, DynImportPatchKind, ExportSymbol};

pub(super) const BASE_VADDR: u64 = 0x0040_0000;
pub(super) const EHDR_SIZE: usize = 64;
pub(super) const PHDR_SIZE: usize = 56;
pub(super) const HEADER_TOTAL_SIZE: usize = EHDR_SIZE + PHDR_SIZE;

pub(super) const EM_X86_64: u16 = 62;
pub(super) const EM_AARCH64: u16 = 183;

pub(super) const PT_LOAD: u32 = 1;
pub(super) const PF_X: u32 = 1;
pub(super) const PF_W: u32 = 2;
pub(super) const PF_R: u32 = 4;

const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_PLTRELSZ: i64 = 2;
const DT_PLTGOT: i64 = 3;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_STRSZ: i64 = 10;
const DT_SYMENT: i64 = 11;
const DT_PLTREL: i64 = 20;
const DT_JMPREL: i64 = 23;
const DT_FLAGS: i64 = 30;
const DF_BIND_NOW: u64 = 0x8;
const DT_GNU_HASH: i64 = 0x6FFF_FEF5;
const DT_RELA: u64 = 7;

#[derive(Clone, Copy)]
pub(super) enum ElfArch {
    X86_64,
    AArch64,
}

impl ElfArch {
    pub(super) const fn e_machine(self) -> u16 {
        match self {
            Self::X86_64 => EM_X86_64,
            Self::AArch64 => EM_AARCH64,
        }
    }

    pub(super) const fn seg_align(self) -> usize {
        match self {
            Self::X86_64 => 0x1000,
            Self::AArch64 => 0x1_0000,
        }
    }

    pub(super) const fn interp(self) -> &'static [u8] {
        match self {
            Self::X86_64 => b"/lib64/ld-linux-x86-64.so.2\0",
            Self::AArch64 => b"/lib/ld-linux-aarch64.so.1\0",
        }
    }

    pub(super) const fn jump_slot_reloc(self) -> u64 {
        match self {
            Self::X86_64 => 7,     // R_X86_64_JUMP_SLOT
            Self::AArch64 => 1026, // R_AARCH64_JUMP_SLOT
        }
    }

    pub(super) const fn plt0_size(self) -> usize {
        match self {
            Self::X86_64 => 16,
            Self::AArch64 => 32,
        }
    }

    pub(super) const fn plt_entry_size(self) -> usize {
        16
    }
}

pub(super) fn push_dynstr(dynstr: &mut Vec<u8>, s: &str) -> u32 {
    let off = dynstr.len() as u32;
    dynstr.extend_from_slice(s.as_bytes());
    dynstr.push(0);
    off
}

pub(super) fn read_cstr(dynstr: &[u8], off: u32) -> &[u8] {
    let start = off as usize;
    let end = dynstr[start..]
        .iter()
        .position(|&b| b == 0)
        .map(|p| start + p)
        .unwrap_or(dynstr.len());
    &dynstr[start..end]
}

pub(super) fn push_elf64_sym(
    out: &mut Vec<u8>,
    st_name: u32,
    st_info: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    out.extend_from_slice(&st_name.to_le_bytes());
    out.push(st_info);
    out.push(0);
    out.extend_from_slice(&st_shndx.to_le_bytes());
    out.extend_from_slice(&st_value.to_le_bytes());
    out.extend_from_slice(&st_size.to_le_bytes());
}

fn elf_sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(b as u32);
        let g = h & 0xF000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

pub(super) fn gnu_sym_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
    }
    h
}

pub(super) fn build_sysv_hash(
    total_syms: usize,
    import_names: &[u32],
    export_str_offs: &[u32],
    dynstr: &[u8],
) -> Vec<u8> {
    let nbucket = total_syms.max(1);
    let nchain = total_syms;
    let mut buckets = vec![0u32; nbucket];
    let mut chains = vec![0u32; nchain];

    for (i, &str_off) in import_names.iter().enumerate() {
        let sym_idx = 1 + i;
        let b = (elf_sysv_hash(read_cstr(dynstr, str_off)) as usize) % nbucket;
        chains[sym_idx] = buckets[b];
        buckets[b] = sym_idx as u32;
    }
    for (i, &str_off) in export_str_offs.iter().enumerate() {
        let sym_idx = 1 + import_names.len() + i;
        let b = (elf_sysv_hash(read_cstr(dynstr, str_off)) as usize) % nbucket;
        chains[sym_idx] = buckets[b];
        buckets[b] = sym_idx as u32;
    }

    let mut out = Vec::with_capacity(8 + (nbucket + nchain) * 4);
    out.extend_from_slice(&(nbucket as u32).to_le_bytes());
    out.extend_from_slice(&(nchain as u32).to_le_bytes());
    for v in buckets {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in chains {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn build_gnu_hash(symoffset: usize, sorted_export_hashes: &[u32]) -> Vec<u8> {
    let nbuckets: u32 = sorted_export_hashes.len().max(1) as u32;
    let bloom_size: u32 = 1;
    let bloom_shift: u32 = 6;
    let mut bloom: u64 = 0;
    let mut buckets = vec![0u32; nbuckets as usize];
    let mut hashvals = vec![0u32; sorted_export_hashes.len()];

    if !sorted_export_hashes.is_empty() {
        let mut prev_bucket: Option<u32> = None;
        for (pos, &h) in sorted_export_hashes.iter().enumerate() {
            let sym_idx = (symoffset + pos) as u32;
            let b = h % nbuckets;
            bloom |= 1u64 << ((h as u64) % 64);
            bloom |= 1u64 << (((h >> bloom_shift) as u64) % 64);
            if prev_bucket != Some(b) {
                buckets[b as usize] = sym_idx;
                if pos > 0 {
                    hashvals[pos - 1] |= 1;
                }
                prev_bucket = Some(b);
            }
            hashvals[pos] = h & !1;
        }
        if let Some(last) = hashvals.last_mut() {
            *last |= 1;
        }
    }

    let mut out = Vec::with_capacity(16 + 8 + (nbuckets as usize + hashvals.len()) * 4);
    out.extend_from_slice(&nbuckets.to_le_bytes());
    out.extend_from_slice(&(symoffset as u32).to_le_bytes());
    out.extend_from_slice(&bloom_size.to_le_bytes());
    out.extend_from_slice(&bloom_shift.to_le_bytes());
    out.extend_from_slice(&bloom.to_le_bytes());
    for b in buckets {
        out.extend_from_slice(&b.to_le_bytes());
    }
    for hv in hashvals {
        out.extend_from_slice(&hv.to_le_bytes());
    }
    out
}

pub(super) fn count_dynamic_entries(num_needed: usize, has_plt: bool, bind_now: bool) -> usize {
    let mut count = num_needed + 6;
    if has_plt {
        count += 4;
    }
    if bind_now {
        count += 1;
    }
    count + 1
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_dynamic_table(
    needed_offs: &[u32],
    hash_vaddr: u64,
    gnu_hash_vaddr: u64,
    dynstr_vaddr: u64,
    dynsym_vaddr: u64,
    dynstr_sz: u64,
    got_plt_vaddr: u64,
    rela_plt_vaddr: u64,
    rela_plt_sz: u64,
    has_plt: bool,
    bind_now: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut push = |tag: i64, val: u64| {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    };
    for &off in needed_offs {
        push(DT_NEEDED, off as u64);
    }
    push(DT_HASH, hash_vaddr);
    push(DT_GNU_HASH, gnu_hash_vaddr);
    push(DT_STRTAB, dynstr_vaddr);
    push(DT_SYMTAB, dynsym_vaddr);
    push(DT_STRSZ, dynstr_sz);
    push(DT_SYMENT, 24);
    if has_plt {
        push(DT_PLTGOT, got_plt_vaddr);
        push(DT_PLTRELSZ, rela_plt_sz);
        push(DT_PLTREL, DT_RELA);
        push(DT_JMPREL, rela_plt_vaddr);
    }
    if bind_now {
        push(DT_FLAGS, DF_BIND_NOW);
    }
    push(DT_NULL, 0);
    out
}

pub(super) fn build_plt_and_got(
    arch: ElfArch,
    num_imports: usize,
    plt_vaddr: u64,
    got_plt_vaddr: u64,
    dynamic_vaddr: u64,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut plt = Vec::with_capacity(arch.plt0_size() + num_imports * arch.plt_entry_size());
    let mut got = vec![0u8; (3 + num_imports) * 8];
    got[0..8].copy_from_slice(&dynamic_vaddr.to_le_bytes());

    match arch {
        ElfArch::X86_64 => {
            let got1_disp = i32::try_from((got_plt_vaddr + 8) as i64 - (plt_vaddr + 6) as i64)
                .map_err(|_| "ELF64 x86_64 PLT0 got[1] disp32 overflow".to_string())?;
            let got2_disp = i32::try_from((got_plt_vaddr + 16) as i64 - (plt_vaddr + 12) as i64)
                .map_err(|_| "ELF64 x86_64 PLT0 got[2] disp32 overflow".to_string())?;
            plt.extend_from_slice(&[0xFF, 0x35]);
            plt.extend_from_slice(&got1_disp.to_le_bytes());
            plt.extend_from_slice(&[0xFF, 0x25]);
            plt.extend_from_slice(&got2_disp.to_le_bytes());
            plt.extend_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);

            for i in 0..num_imports {
                let entry_vaddr = plt_vaddr + (16 + i * 16) as u64;
                let slot_vaddr = got_plt_vaddr + ((3 + i) * 8) as u64;
                let slot_disp = i32::try_from(slot_vaddr as i64 - (entry_vaddr + 6) as i64)
                    .map_err(|_| "ELF64 x86_64 PLT[i] disp32 overflow".to_string())?;
                let plt0_rel = i32::try_from(plt_vaddr as i64 - (entry_vaddr + 16) as i64)
                    .map_err(|_| "ELF64 x86_64 PLT[i] rel32 overflow".to_string())?;

                plt.extend_from_slice(&[0xFF, 0x25]);
                plt.extend_from_slice(&slot_disp.to_le_bytes());
                plt.push(0x68);
                plt.extend_from_slice(&(i as u32).to_le_bytes());
                plt.push(0xE9);
                plt.extend_from_slice(&plt0_rel.to_le_bytes());

                let got_off = (3 + i) * 8;
                got[got_off..got_off + 8].copy_from_slice(&(entry_vaddr + 6).to_le_bytes());
            }
        }
        ElfArch::AArch64 => {
            let got2_vaddr = got_plt_vaddr + 16;
            let (adrp0, add0) = encode_adrp_add(16, plt_vaddr + 4, got2_vaddr)?;
            let ldr_x17 = encode_ldr_uoff(17, 16, got2_vaddr)?;
            for inst in [
                0xA9BF_7BF0u32,
                adrp0,
                ldr_x17,
                add0,
                0xD61F_0220u32,
                0xD503_201Fu32,
                0xD503_201Fu32,
                0xD503_201Fu32,
            ] {
                plt.extend_from_slice(&inst.to_le_bytes());
            }

            for i in 0..num_imports {
                let entry_vaddr = plt_vaddr + (32 + i * 16) as u64;
                let slot_vaddr = got_plt_vaddr + ((3 + i) * 8) as u64;
                let (adrp, add) = encode_adrp_add(16, entry_vaddr, slot_vaddr)?;
                let ldr = encode_ldr_uoff(17, 16, slot_vaddr)?;
                for inst in [adrp, ldr, add, 0xD61F_0220u32] {
                    plt.extend_from_slice(&inst.to_le_bytes());
                }

                let got_off = (3 + i) * 8;
                got[got_off..got_off + 8].copy_from_slice(&plt_vaddr.to_le_bytes());
            }
        }
    }

    Ok((plt, got))
}

fn encode_adrp_add(reg: u32, pc_vaddr: u64, target_vaddr: u64) -> Result<(u32, u32), String> {
    let page_delta = ((target_vaddr as i64) >> 12) - ((pc_vaddr as i64) >> 12);
    if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
        return Err(format!("ELF AArch64 ADRP page overflow: {}", page_delta));
    }
    let pu = (page_delta as i32) as u32;
    let adrp = 0x9000_0000 | ((pu & 3) << 29) | (((pu >> 2) & 0x7FFFF) << 5) | (reg & 31);
    let lo12 = (target_vaddr & 0xFFF) as u32;
    let add = 0x9100_0000 | (lo12 << 10) | ((reg & 31) << 5) | (reg & 31);
    Ok((adrp, add))
}

fn encode_ldr_uoff(rt: u32, rn: u32, target_vaddr: u64) -> Result<u32, String> {
    if target_vaddr & 7 != 0 {
        return Err(format!("Unaligned GOT slot address: 0x{:X}", target_vaddr));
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

pub(super) fn apply_elf_patch(
    arch: ElfArch,
    code: &mut [u8],
    code_vaddr: u64,
    patch: &DynImportPatch,
    plt_entry_vaddr: u64,
    got_slot_vaddr: u64,
) -> Result<(), String> {
    let off = patch.patch_offset_in_code;
    let patch_vaddr = code_vaddr + off as u64;
    match (arch, patch.kind) {
        (ElfArch::X86_64, DynImportPatchKind::X64RipDisp32) => {
            let (disp_off, insn_len) = if off + 6 <= code.len()
                && code[off] == 0xFF
                && matches!(code[off + 1], 0x15 | 0x25)
            {
                (off + 2, 6)
            } else if off + 7 <= code.len()
                && (code[off] & 0xF0) == 0x40
                && matches!(code[off + 1], 0x8B | 0x8D)
            {
                (off + 3, 7)
            } else if off + 4 <= code.len() {
                (off, 4)
            } else {
                return Err(format!("X64RipDisp32 offset {} out of bounds", off));
            };
            let disp = i32::try_from(got_slot_vaddr as i64 - (patch_vaddr + insn_len) as i64)
                .map_err(|_| "ELF64 X64RipDisp32 overflow".to_string())?;
            code[disp_off..disp_off + 4].copy_from_slice(&disp.to_le_bytes());
        }
        (ElfArch::X86_64, DynImportPatchKind::X64Rel32Plt) => {
            let (disp_off, insn_len) =
                if off + 5 <= code.len() && matches!(code[off], 0xE8 | 0xE9) {
                    (off + 1, 5)
                } else if off + 4 <= code.len() {
                    (off, 4)
                } else {
                    return Err(format!("X64Rel32Plt offset {} out of bounds", off));
                };
            let disp = i32::try_from(plt_entry_vaddr as i64 - (patch_vaddr + insn_len) as i64)
                .map_err(|_| "ELF64 X64Rel32Plt overflow".to_string())?;
            code[disp_off..disp_off + 4].copy_from_slice(&disp.to_le_bytes());
        }
        (ElfArch::AArch64, DynImportPatchKind::AArch64Bl26) => {
            if off + 4 > code.len() || off % 4 != 0 {
                return Err(format!("Invalid AArch64Bl26 offset {}", off));
            }
            let delta = plt_entry_vaddr as i64 - patch_vaddr as i64;
            if delta % 4 != 0 || !(-(1 << 27)..(1 << 27)).contains(&delta) {
                return Err(format!("ELF64 AArch64Bl26 displacement overflow: {}", delta));
            }
            let orig = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            let op = match orig & 0xFC00_0000 {
                0x1400_0000 => 0x1400_0000,
                _ => 0x9400_0000,
            };
            let inst = op | (((delta >> 2) as u32) & 0x03FF_FFFF);
            code[off..off + 4].copy_from_slice(&inst.to_le_bytes());
        }
        (ElfArch::AArch64, DynImportPatchKind::AArch64AdrpLdr) => {
            if off + 8 > code.len() || off % 4 != 0 {
                return Err(format!("Invalid AArch64AdrpLdr offset {}", off));
            }
            let w0 = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            let w1 =
                u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
            let rd = w0 & 0x1F;
            let page_delta = ((got_slot_vaddr as i64) >> 12) - ((patch_vaddr as i64) >> 12);
            if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                return Err(format!("ELF64 AArch64AdrpLdr page overflow: {}", page_delta));
            }
            let pu = (page_delta as i32) as u32;
            let adrp = 0x9000_0000 | ((pu & 3) << 29) | (((pu >> 2) & 0x7FFFF) << 5) | rd;
            let (rt, rn) = if (w1 & 0xFFC0_0000) == 0xF940_0000 {
                (w1 & 0x1F, (w1 >> 5) & 0x1F)
            } else {
                (rd, rd)
            };
            let ldr = encode_ldr_uoff(rt, rn, got_slot_vaddr)?;
            code[off..off + 4].copy_from_slice(&adrp.to_le_bytes());
            code[off + 4..off + 8].copy_from_slice(&ldr.to_le_bytes());
        }
        (_, DynImportPatchKind::Abs64) => {
            if off + 8 > code.len() {
                return Err(format!("Abs64 offset {} out of bounds", off));
            }
            code[off..off + 8].copy_from_slice(&plt_entry_vaddr.to_le_bytes());
        }
        (_, other) => {
            return Err(format!(
                "Incompatible DynImportPatchKind {:?} for ELF target {}",
                other,
                arch.e_machine()
            ));
        }
    }
    Ok(())
}

pub(super) fn sort_exports<'a>(
    exports: &'a [ExportSymbol],
    dynstr: &mut Vec<u8>,
) -> Vec<(&'a ExportSymbol, u32, u32)> {
    let mut sorted: Vec<(&ExportSymbol, u32, u32)> = exports
        .iter()
        .map(|e| {
            let str_off = push_dynstr(dynstr, &e.name);
            let h = gnu_sym_hash(read_cstr(dynstr, str_off));
            (e, str_off, h)
        })
        .collect();
    let nbuckets = sorted.len().max(1) as u32;
    sorted.sort_by_key(|&(_, _, h)| h % nbuckets);
    sorted
}

pub(super) fn write_ehdr(out: &mut Vec<u8>, e_machine: u16, entry_vaddr: u64, phnum: u16) {
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    out.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&entry_vaddr.to_le_bytes());
    out.extend_from_slice(&(EHDR_SIZE as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    out.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    out.extend_from_slice(&phnum.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_phdr(
    out: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    out.extend_from_slice(&p_type.to_le_bytes());
    out.extend_from_slice(&p_flags.to_le_bytes());
    out.extend_from_slice(&p_offset.to_le_bytes());
    out.extend_from_slice(&p_vaddr.to_le_bytes());
    out.extend_from_slice(&p_vaddr.to_le_bytes());
    out.extend_from_slice(&p_filesz.to_le_bytes());
    out.extend_from_slice(&p_memsz.to_le_bytes());
    out.extend_from_slice(&p_align.to_le_bytes());
}
