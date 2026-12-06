//! ELF64 shared object (`.so`, `ET_DYN`) emitter for `x86_64-linux` and `aarch64-linux`.
//!
//! Emits PIC segments without `PT_INTERP`: `PT_PHDR`, `PT_LOAD` (RX), `PT_LOAD` (RW),
//! and `PT_DYNAMIC`, along with `.dynsym`, `.dynstr`, `.hash`, `.gnu.hash`,
//! `.rela.dyn`, `.rela.plt`, `.plt`, `.got.plt`, `.data`, `.bss`, and section headers.

use crate::core::TargetTriple;
use crate::link::{DynImportPatchKind, LinkedImage};

use super::tables::{
    apply_elf_patch, build_gnu_hash, build_plt_and_got, build_sysv_hash, push_dynstr,
    push_elf64_sym, resolve_patch_slot, sort_exports, write_phdr, ElfArch, EHDR_SIZE, PF_R, PF_W,
    PF_X, PHDR_SIZE, PT_LOAD,
};
use crate::emit::EmittedBinary;

const ET_DYN: u16 = 3;
const PT_DYNAMIC: u32 = 2;
const PT_PHDR: u32 = 6;

const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_PLTRELSZ: i64 = 2;
const DT_PLTGOT: i64 = 3;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_RELA: i64 = 7;
const DT_RELASZ: i64 = 8;
const DT_RELAENT: i64 = 9;
const DT_STRSZ: i64 = 10;
const DT_SYMENT: i64 = 11;
const DT_PLTREL: i64 = 20;
const DT_JMPREL: i64 = 23;
const DT_FLAGS: i64 = 30;
const DF_BIND_NOW: u64 = 0x8;
const DT_GNU_HASH: i64 = 0x6FFF_FEF5;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_HASH: u32 = 5;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOBITS: u32 = 8;
const SHT_DYNSYM: u32 = 11;
const SHT_GNU_HASH: u32 = 0x6FFF_FFF6;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const R_X86_64_64: u64 = 1;
const R_AARCH64_ABS64: u64 = 257;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

struct ShdrEntry {
    name_off: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

fn push_shstr(shstrtab: &mut Vec<u8>, name: &str) -> u32 {
    let off = shstrtab.len() as u32;
    shstrtab.extend_from_slice(name.as_bytes());
    shstrtab.push(0);
    off
}

/// Packages a relocated `LinkedImage` into a PIC ELF64 `ET_DYN` shared library (`.so`).
pub(super) fn emit_shared(image: &LinkedImage) -> Result<EmittedBinary, String> {
    let arch = match image.target {
        TargetTriple::X86_64Linux => ElfArch::X86_64,
        TargetTriple::AArch64Linux => ElfArch::AArch64,
        other => {
            return Err(format!(
                "ElfEmitter::emit_shared requires `x86_64-linux` or `aarch64-linux`, got `{}`",
                other.as_str()
            ));
        }
    };

    // 1. Collect DT_NEEDED libraries, imported symbols, and `.rela.dyn` Abs64 sites.
    let mut dynstr = Vec::with_capacity(256);
    dynstr.push(0);
    let mut needed_str_offs = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut import_map: Vec<Vec<usize>> = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut import_names: Vec<u32> = Vec::new();
    let mut needs_bind_now = false;
    let mut abs64_reloc_count = 0usize;
    let mut plt_slot_needed = false;

    for group in &image.ext_dyn_imports {
        needed_str_offs.push(push_dynstr(&mut dynstr, &group.lib_name));
        let mut group_slots = Vec::with_capacity(group.symbols.len());
        for sym in &group.symbols {
            let slot_idx = import_names.len();
            import_names.push(push_dynstr(&mut dynstr, sym));
            group_slots.push(slot_idx);
        }
        for patch in &group.patches {
            match patch.kind {
                DynImportPatchKind::Abs64 => abs64_reloc_count += 1,
                DynImportPatchKind::AArch64AdrpLdr => {
                    needs_bind_now = true;
                    plt_slot_needed = true;
                }
                _ => {
                    plt_slot_needed = true;
                }
            }
        }
        import_map.push(group_slots);
    }

    let num_imports = import_names.len();
    let symoffset = 1 + num_imports;
    let has_plt = num_imports > 0 && (plt_slot_needed || abs64_reloc_count == 0);

    let sorted_exports = sort_exports(&image.exports, &mut dynstr);
    let export_str_offs: Vec<u32> = sorted_exports.iter().map(|&(_, s, _)| s).collect();
    let export_hashes: Vec<u32> = sorted_exports.iter().map(|&(_, _, h)| h).collect();

    let total_syms = symoffset + sorted_exports.len();
    let dynsym_bytes_len = total_syms * 24;

    let hash_bytes = build_sysv_hash(total_syms, &import_names, &export_str_offs, &dynstr);
    let gnu_hash_bytes = build_gnu_hash(symoffset, &export_hashes);

    // 2. Plan RX segment layout starting at base virtual address 0 (PIC).
    let phnum: usize = 4; // PT_PHDR, PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC (NO PT_INTERP)
    let mut cursor = align_up(EHDR_SIZE + phnum * PHDR_SIZE, 8);

    let hash_off = cursor;
    cursor = align_up(hash_off + hash_bytes.len(), 8);
    let gnu_hash_off = cursor;
    cursor = align_up(gnu_hash_off + gnu_hash_bytes.len(), 8);
    let dynsym_off = cursor;
    cursor = align_up(dynsym_off + dynsym_bytes_len, 8);
    let dynstr_off = cursor;
    cursor = align_up(dynstr_off + dynstr.len(), 8);

    let rela_dyn_off = cursor;
    let rela_dyn_len = abs64_reloc_count * 24;
    cursor = align_up(rela_dyn_off + rela_dyn_len, 8);

    let rela_plt_off = cursor;
    let rela_plt_len = if has_plt { num_imports * 24 } else { 0 };
    cursor = align_up(rela_plt_off + rela_plt_len, 16);

    let plt_off = cursor;
    let plt_len = if has_plt {
        arch.plt0_size() + num_imports * arch.plt_entry_size()
    } else {
        0
    };
    cursor = align_up(plt_off + plt_len, 16);

    let code_off = cursor;
    let code_vaddr = code_off as u64;
    let rx_end = code_off + image.code.len();
    let plt_vaddr = plt_off as u64;

    // 3. Plan RW segment layout (page-aligned after RX, vaddr == fileoff for PIC load bias 0).
    let seg_align = arch.seg_align();
    let rw_fileoff = align_up(rx_end, seg_align);
    let rw_vaddr = rw_fileoff as u64;
    let mut rw_cursor = rw_fileoff;

    let dynamic_off = rw_cursor;
    let dynamic_entries = count_shared_dynamic_entries(
        needed_str_offs.len(),
        rela_dyn_len > 0,
        has_plt,
        needs_bind_now,
    );
    let dynamic_len = dynamic_entries * 16;
    rw_cursor = align_up(dynamic_off + dynamic_len, 8);

    let got_plt_off = rw_cursor;
    let got_plt_slots = if has_plt { 3 + num_imports } else { 0 };
    let got_plt_len = got_plt_slots * 8;
    rw_cursor = align_up(got_plt_off + got_plt_len, 16);

    let data_off = rw_cursor;
    let data_vaddr = data_off as u64;
    rw_cursor = data_off + image.rw_data.len();

    let rw_filesz = rw_cursor - rw_fileoff;
    let bss_off = align_up(rw_cursor, 16);
    let bss_vaddr = bss_off as u64;
    let bss_padded = if image.bss_size > 0 {
        (bss_off - rw_cursor) + image.bss_size
    } else {
        0
    };
    let rw_memsz = rw_filesz + bss_padded;

    let dynamic_vaddr = dynamic_off as u64;
    let got_plt_vaddr = got_plt_off as u64;

    // 4. Determine section indices for `.dynsym` (`st_shndx`) and section header layout.
    let text_shndx: u16 = 1;
    let has_data = !image.rw_data.is_empty();
    let has_bss = image.bss_size > 0;
    // Count fixed sections before `.data`/`.bss` to know `data_shndx` / `bss_shndx`.
    // Order: [0]=NULL, [1]=.text, [2]=.hash, [3]=.gnu.hash, [4]=.dynsym, [5]=.dynstr,
    //        optional .rela.dyn, optional .rela.plt, optional .plt, .dynamic, optional .got.plt,
    //        optional .data, optional .bss, .shstrtab
    let mut pre_data_secs: u16 = 6; // NULL, .text, .hash, .gnu.hash, .dynsym, .dynstr
    if rela_dyn_len > 0 {
        pre_data_secs += 1;
    }
    if has_plt {
        pre_data_secs += 2; // .rela.plt, .plt
    }
    pre_data_secs += 1; // .dynamic
    if has_plt {
        pre_data_secs += 1; // .got.plt
    }
    let data_shndx = pre_data_secs;
    let bss_shndx = if has_data { pre_data_secs + 1 } else { pre_data_secs };

    // 5. Build `.dynsym` exporting all `image.exports` as `STB_GLOBAL` `STT_FUNC`/`STT_OBJECT`.
    let mut dynsym = vec![0u8; 24];
    for &str_off in &import_names {
        push_elf64_sym(&mut dynsym, str_off, 0x12, 0, 0, 0);
    }

    let data_total_vsize = image.rw_data.len() + bss_padded;
    let rw_vbase_compat = align_up(image.code.len(), 4096);
    for &(exp, str_off, _) in &sorted_exports {
        if exp.is_data {
            if !has_data && !has_bss {
                return Err(format!(
                    "Data export `{}` has no .data or .bss section in ELF shared library",
                    exp.name
                ));
            }
            let local_off = if exp.offset_in_code < data_total_vsize {
                exp.offset_in_code
            } else if exp.offset_in_code >= rw_vbase_compat
                && (exp.offset_in_code - rw_vbase_compat) < data_total_vsize
            {
                exp.offset_in_code - rw_vbase_compat
            } else {
                return Err(format!(
                    "Data export `{}` offset {} out of bounds for RW size {}",
                    exp.name, exp.offset_in_code, data_total_vsize
                ));
            };
            let (shndx, vaddr) = if has_data && local_off < image.rw_data.len() {
                (data_shndx, data_vaddr + local_off as u64)
            } else if has_bss {
                let bss_local = local_off.saturating_sub(image.rw_data.len());
                (bss_shndx, bss_vaddr + bss_local as u64)
            } else {
                (data_shndx, data_vaddr + local_off as u64)
            };
            push_elf64_sym(&mut dynsym, str_off, 0x11, shndx, vaddr, 0);
        } else {
            if !image.code.is_empty() && exp.offset_in_code >= image.code.len() {
                return Err(format!(
                    "Code export `{}` offset {} exceeds code length {}",
                    exp.name,
                    exp.offset_in_code,
                    image.code.len()
                ));
            }
            let sym_vaddr = code_vaddr + exp.offset_in_code as u64;
            push_elf64_sym(&mut dynsym, str_off, 0x12, text_shndx, sym_vaddr, 0);
        }
    }
    debug_assert_eq!(dynsym.len(), dynsym_bytes_len);

    // 6. Build `.rela.dyn`, `.rela.plt`, `.plt`, `.got.plt`, `.dynamic`, and patch code.
    let abs64_reloc_type = match arch {
        ElfArch::X86_64 => R_X86_64_64,
        ElfArch::AArch64 => R_AARCH64_ABS64,
    };
    let mut rela_dyn = Vec::with_capacity(rela_dyn_len);
    let mut rela_plt = Vec::with_capacity(rela_plt_len);
    if has_plt {
        for i in 0..num_imports {
            let slot_vaddr = got_plt_vaddr + ((3 + i) * 8) as u64;
            let dynsym_idx = (1 + i) as u64;
            let r_info = (dynsym_idx << 32) | arch.jump_slot_reloc();
            rela_plt.extend_from_slice(&slot_vaddr.to_le_bytes());
            rela_plt.extend_from_slice(&r_info.to_le_bytes());
            rela_plt.extend_from_slice(&0i64.to_le_bytes());
        }
    }

    let (plt_bytes, got_plt_bytes) = if has_plt {
        build_plt_and_got(arch, num_imports, plt_vaddr, got_plt_vaddr, dynamic_vaddr)?
    } else {
        (Vec::new(), Vec::new())
    };

    let mut patched_code = image.code.clone();
    for (g_idx, group) in image.ext_dyn_imports.iter().enumerate() {
        for patch in &group.patches {
            let slot_idx = resolve_patch_slot(&import_map, g_idx, patch)?;
            if matches!(patch.kind, DynImportPatchKind::Abs64) {
                let off = patch.patch_offset_in_code;
                if off + 8 > patched_code.len() {
                    return Err(format!("Abs64 patch offset {} out of bounds", off));
                }
                patched_code[off..off + 8].copy_from_slice(&0u64.to_le_bytes());
                let r_offset = code_vaddr + off as u64;
                let dynsym_idx = (1 + slot_idx) as u64;
                let r_info = (dynsym_idx << 32) | abs64_reloc_type;
                rela_dyn.extend_from_slice(&r_offset.to_le_bytes());
                rela_dyn.extend_from_slice(&r_info.to_le_bytes());
                rela_dyn.extend_from_slice(&0i64.to_le_bytes());
            } else {
                let plt_entry_vaddr =
                    plt_vaddr + (arch.plt0_size() + slot_idx * arch.plt_entry_size()) as u64;
                let got_slot_vaddr = got_plt_vaddr + ((3 + slot_idx) * 8) as u64;
                apply_elf_patch(
                    arch,
                    &mut patched_code,
                    code_vaddr,
                    patch,
                    plt_entry_vaddr,
                    got_slot_vaddr,
                )?;
            }
        }
    }
    debug_assert_eq!(rela_dyn.len(), rela_dyn_len);

    let dynamic_bytes = build_shared_dynamic(
        &needed_str_offs,
        hash_off as u64,
        gnu_hash_off as u64,
        dynstr_off as u64,
        dynsym_off as u64,
        dynstr.len() as u64,
        rela_dyn_off as u64,
        rela_dyn_len as u64,
        got_plt_vaddr,
        rela_plt_off as u64,
        rela_plt_len as u64,
        has_plt,
        needs_bind_now,
    );
    debug_assert_eq!(dynamic_bytes.len(), dynamic_len);

    // 7. Build Section Headers and `.shstrtab` appended after RW file bytes.
    let mut shstrtab = vec![0u8];
    let mut shdrs = Vec::with_capacity(14);
    shdrs.push(ShdrEntry {
        name_off: 0,
        sh_type: SHT_NULL,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: 0,
        sh_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 0,
        sh_entsize: 0,
    });
    // [1] .text
    shdrs.push(ShdrEntry {
        name_off: push_shstr(&mut shstrtab, ".text"),
        sh_type: SHT_PROGBITS,
        sh_flags: SHF_ALLOC | SHF_EXECINSTR,
        sh_addr: code_vaddr,
        sh_offset: code_off as u64,
        sh_size: patched_code.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 16,
        sh_entsize: 0,
    });
    // [2] .hash (links to .dynsym = 4)
    shdrs.push(ShdrEntry {
        name_off: push_shstr(&mut shstrtab, ".hash"),
        sh_type: SHT_HASH,
        sh_flags: SHF_ALLOC,
        sh_addr: hash_off as u64,
        sh_offset: hash_off as u64,
        sh_size: hash_bytes.len() as u64,
        sh_link: 4,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 4,
    });
    // [3] .gnu.hash (links to .dynsym = 4)
    shdrs.push(ShdrEntry {
        name_off: push_shstr(&mut shstrtab, ".gnu.hash"),
        sh_type: SHT_GNU_HASH,
        sh_flags: SHF_ALLOC,
        sh_addr: gnu_hash_off as u64,
        sh_offset: gnu_hash_off as u64,
        sh_size: gnu_hash_bytes.len() as u64,
        sh_link: 4,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 0,
    });
    // [4] .dynsym (links to .dynstr = 5)
    shdrs.push(ShdrEntry {
        name_off: push_shstr(&mut shstrtab, ".dynsym"),
        sh_type: SHT_DYNSYM,
        sh_flags: SHF_ALLOC,
        sh_addr: dynsym_off as u64,
        sh_offset: dynsym_off as u64,
        sh_size: dynsym.len() as u64,
        sh_link: 5,
        sh_info: 1, // index of first non-local symbol
        sh_addralign: 8,
        sh_entsize: 24,
    });
    // [5] .dynstr
    shdrs.push(ShdrEntry {
        name_off: push_shstr(&mut shstrtab, ".dynstr"),
        sh_type: SHT_STRTAB,
        sh_flags: SHF_ALLOC,
        sh_addr: dynstr_off as u64,
        sh_offset: dynstr_off as u64,
        sh_size: dynstr.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });
    if rela_dyn_len > 0 {
        shdrs.push(ShdrEntry {
            name_off: push_shstr(&mut shstrtab, ".rela.dyn"),
            sh_type: SHT_RELA,
            sh_flags: SHF_ALLOC,
            sh_addr: rela_dyn_off as u64,
            sh_offset: rela_dyn_off as u64,
            sh_size: rela_dyn_len as u64,
            sh_link: 4,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 24,
        });
    }
    if has_plt {
        let plt_shndx = (shdrs.len() + 1) as u32;
        shdrs.push(ShdrEntry {
            name_off: push_shstr(&mut shstrtab, ".rela.plt"),
            sh_type: SHT_RELA,
            sh_flags: SHF_ALLOC | 0x40, // SHF_INFO_LINK
            sh_addr: rela_plt_off as u64,
            sh_offset: rela_plt_off as u64,
            sh_size: rela_plt_len as u64,
            sh_link: 4,
            sh_info: plt_shndx,
            sh_addralign: 8,
            sh_entsize: 24,
        });
        shdrs.push(ShdrEntry {
            name_off: push_shstr(&mut shstrtab, ".plt"),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_EXECINSTR,
            sh_addr: plt_vaddr,
            sh_offset: plt_off as u64,
            sh_size: plt_len as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 16,
        });
    }
    shdrs.push(ShdrEntry {
        name_off: push_shstr(&mut shstrtab, ".dynamic"),
        sh_type: SHT_DYNAMIC,
        sh_flags: SHF_ALLOC | SHF_WRITE,
        sh_addr: dynamic_vaddr,
        sh_offset: dynamic_off as u64,
        sh_size: dynamic_len as u64,
        sh_link: 5,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 16,
    });
    if has_plt {
        shdrs.push(ShdrEntry {
            name_off: push_shstr(&mut shstrtab, ".got.plt"),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            sh_addr: got_plt_vaddr,
            sh_offset: got_plt_off as u64,
            sh_size: got_plt_len as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 8,
        });
    }
    if has_data {
        debug_assert_eq!(shdrs.len() as u16, data_shndx);
        shdrs.push(ShdrEntry {
            name_off: push_shstr(&mut shstrtab, ".data"),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            sh_addr: data_vaddr,
            sh_offset: data_off as u64,
            sh_size: image.rw_data.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        });
    }
    if has_bss {
        debug_assert_eq!(shdrs.len() as u16, bss_shndx);
        shdrs.push(ShdrEntry {
            name_off: push_shstr(&mut shstrtab, ".bss"),
            sh_type: SHT_NOBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            sh_addr: bss_vaddr,
            sh_offset: bss_off as u64,
            sh_size: image.bss_size as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        });
    }
    let shstr_idx = shdrs.len() as u16;
    let shstr_name = push_shstr(&mut shstrtab, ".shstrtab");
    let shstrtab_off = rw_fileoff + rw_filesz;
    shdrs.push(ShdrEntry {
        name_off: shstr_name,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: shstrtab_off as u64,
        sh_size: shstrtab.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });

    let shoff = align_up(shstrtab_off + shstrtab.len(), 8);
    let total_file_size = shoff + shdrs.len() * 64;
    let mut out = vec![0u8; total_file_size];

    // 8. Write ELF64 Header (`ET_DYN`), Program Headers, segments, and Section Headers.
    let mut hdr = Vec::with_capacity(EHDR_SIZE + phnum * PHDR_SIZE);
    write_shared_ehdr(
        &mut hdr,
        arch.e_machine(),
        phnum as u16,
        shoff as u64,
        shdrs.len() as u16,
        shstr_idx,
    );
    write_phdr(
        &mut hdr,
        PT_PHDR,
        PF_R,
        EHDR_SIZE as u64,
        EHDR_SIZE as u64,
        (phnum * PHDR_SIZE) as u64,
        (phnum * PHDR_SIZE) as u64,
        8,
    );
    write_phdr(
        &mut hdr,
        PT_LOAD,
        PF_R | PF_X,
        0,
        0,
        rx_end as u64,
        rx_end as u64,
        seg_align as u64,
    );
    write_phdr(
        &mut hdr,
        PT_LOAD,
        PF_R | PF_W,
        rw_fileoff as u64,
        rw_vaddr,
        rw_filesz as u64,
        rw_memsz as u64,
        seg_align as u64,
    );
    write_phdr(
        &mut hdr,
        PT_DYNAMIC,
        PF_R | PF_W,
        dynamic_off as u64,
        dynamic_vaddr,
        dynamic_len as u64,
        dynamic_len as u64,
        8,
    );
    out[..hdr.len()].copy_from_slice(&hdr);

    out[hash_off..hash_off + hash_bytes.len()].copy_from_slice(&hash_bytes);
    out[gnu_hash_off..gnu_hash_off + gnu_hash_bytes.len()].copy_from_slice(&gnu_hash_bytes);
    out[dynsym_off..dynsym_off + dynsym.len()].copy_from_slice(&dynsym);
    out[dynstr_off..dynstr_off + dynstr.len()].copy_from_slice(&dynstr);
    if !rela_dyn.is_empty() {
        out[rela_dyn_off..rela_dyn_off + rela_dyn.len()].copy_from_slice(&rela_dyn);
    }
    if !rela_plt.is_empty() {
        out[rela_plt_off..rela_plt_off + rela_plt.len()].copy_from_slice(&rela_plt);
    }
    if !plt_bytes.is_empty() {
        out[plt_off..plt_off + plt_bytes.len()].copy_from_slice(&plt_bytes);
    }
    out[code_off..code_off + patched_code.len()].copy_from_slice(&patched_code);

    out[dynamic_off..dynamic_off + dynamic_bytes.len()].copy_from_slice(&dynamic_bytes);
    if !got_plt_bytes.is_empty() {
        out[got_plt_off..got_plt_off + got_plt_bytes.len()].copy_from_slice(&got_plt_bytes);
    }
    if !image.rw_data.is_empty() {
        out[data_off..data_off + image.rw_data.len()].copy_from_slice(&image.rw_data);
    }

    out[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);
    let mut sh_cur = shoff;
    for s in &shdrs {
        write_shdr(&mut out[sh_cur..sh_cur + 64], s);
        sh_cur += 64;
    }

    Ok(EmittedBinary {
        target: image.target,
        bytes: out,
        entry_vaddr: 0,
    })
}

fn count_shared_dynamic_entries(
    num_needed: usize,
    has_rela_dyn: bool,
    has_plt: bool,
    bind_now: bool,
) -> usize {
    let mut count = num_needed + 6; // HASH, GNU_HASH, STRTAB, SYMTAB, STRSZ, SYMENT
    if has_rela_dyn {
        count += 3; // DT_RELA, DT_RELASZ, DT_RELAENT
    }
    if has_plt {
        count += 4; // DT_PLTGOT, DT_PLTRELSZ, DT_PLTREL, DT_JMPREL
    }
    if bind_now {
        count += 1; // DT_FLAGS
    }
    count + 1 // DT_NULL
}

#[allow(clippy::too_many_arguments)]
fn build_shared_dynamic(
    needed_offs: &[u32],
    hash_vaddr: u64,
    gnu_hash_vaddr: u64,
    dynstr_vaddr: u64,
    dynsym_vaddr: u64,
    dynstr_sz: u64,
    rela_dyn_vaddr: u64,
    rela_dyn_sz: u64,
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
    if rela_dyn_sz > 0 {
        push(DT_RELA, rela_dyn_vaddr);
        push(DT_RELASZ, rela_dyn_sz);
        push(DT_RELAENT, 24);
    }
    if has_plt {
        push(DT_PLTGOT, got_plt_vaddr);
        push(DT_PLTRELSZ, rela_plt_sz);
        push(DT_PLTREL, DT_RELA as u64);
        push(DT_JMPREL, rela_plt_vaddr);
    }
    if bind_now {
        push(DT_FLAGS, DF_BIND_NOW);
    }
    push(DT_NULL, 0);
    out
}

fn write_shared_ehdr(
    out: &mut Vec<u8>,
    e_machine: u16,
    phnum: u16,
    shoff: u64,
    shnum: u16,
    shstrndx: u16,
) {
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    out.extend_from_slice(&ET_DYN.to_le_bytes());
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // e_entry = 0
    out.extend_from_slice(&(EHDR_SIZE as u64).to_le_bytes());
    out.extend_from_slice(&shoff.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    out.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    out.extend_from_slice(&phnum.to_le_bytes());
    out.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&shnum.to_le_bytes());
    out.extend_from_slice(&shstrndx.to_le_bytes());
}

fn write_shdr(dst: &mut [u8], s: &ShdrEntry) {
    dst[0..4].copy_from_slice(&s.name_off.to_le_bytes());
    dst[4..8].copy_from_slice(&s.sh_type.to_le_bytes());
    dst[8..16].copy_from_slice(&s.sh_flags.to_le_bytes());
    dst[16..24].copy_from_slice(&s.sh_addr.to_le_bytes());
    dst[24..32].copy_from_slice(&s.sh_offset.to_le_bytes());
    dst[32..40].copy_from_slice(&s.sh_size.to_le_bytes());
    dst[40..44].copy_from_slice(&s.sh_link.to_le_bytes());
    dst[44..48].copy_from_slice(&s.sh_info.to_le_bytes());
    dst[48..56].copy_from_slice(&s.sh_addralign.to_le_bytes());
    dst[56..64].copy_from_slice(&s.sh_entsize.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::super::ElfEmitter;
    use crate::core::{OptLevel, TargetTriple};
    use crate::link::{
        DynImportGroup, DynImportPatch, DynImportPatchKind, ExportSymbol, IcfReport,
        ImageLayoutStats, LinkedImage,
    };
    use std::collections::HashMap;

    fn read_u16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([b[off], b[off + 1]])
    }
    fn read_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }
    fn read_i64(b: &[u8], off: usize) -> i64 {
        i64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }
    fn read_u64(b: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }
    fn read_cstr(b: &[u8], off: usize) -> &str {
        let end = b[off..].iter().position(|&c| c == 0).unwrap();
        std::str::from_utf8(&b[off..off + end]).unwrap()
    }

    #[test]
    fn test_elf_shared_x64_and_aarch64_et_dyn_no_interp_exports_and_relas() {
        for (target, expected_machine, abs_patch, rel_patch, expected_abs_r, expected_jmp_r) in [
            (
                TargetTriple::X86_64Linux,
                62u16,
                DynImportPatchKind::Abs64,
                DynImportPatchKind::X64Rel32Plt,
                1u64,
                7u64,
            ),
            (
                TargetTriple::AArch64Linux,
                183u16,
                DynImportPatchKind::Abs64,
                DynImportPatchKind::AArch64Bl26,
                257u64,
                1026u64,
            ),
        ] {
            // +0: call/bl import; +8: ret; +12..20: Abs64 slot; +20: exported fn
            let mut code = vec![0xE8, 0, 0, 0, 0, 0, 0, 0, 0xC3, 0, 0, 0];
            let abs_off = code.len();
            code.extend_from_slice(&[0u8; 8]);
            let fn_off = code.len();
            code.extend_from_slice(&[0xB8, 9, 0, 0, 0, 0xC3]);

            let img = LinkedImage {
                target,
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
                    lib_name: "libc.so.6".to_string(),
                    symbols: vec!["puts".to_string()],
                    patches: vec![
                        DynImportPatch {
                            patch_offset_in_code: 0,
                            import_group_idx: 0,
                            sym_idx: 0,
                            kind: rel_patch,
                        },
                        DynImportPatch {
                            patch_offset_in_code: abs_off,
                            import_group_idx: 0,
                            sym_idx: 0,
                            kind: abs_patch,
                        },
                    ],
                }],
                rw_data: vec![1, 2, 3, 4],
                bss_size: 32,
                exports: vec![
                    ExportSymbol {
                        name: "rux_fn".to_string(),
                        offset_in_code: fn_off,
                        is_data: false,
                    },
                    ExportSymbol {
                        name: "rux_global".to_string(),
                        offset_in_code: 0,
                        is_data: true,
                    },
                ],
                std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
            };

            let bin = ElfEmitter::emit_shared(&img).unwrap();
            assert_eq!(&bin.bytes[0..4], b"\x7FELF");
            assert_eq!(read_u16(&bin.bytes, 16), 3); // ET_DYN
            assert_eq!(read_u16(&bin.bytes, 18), expected_machine);
            assert_eq!(read_u64(&bin.bytes, 24), 0); // e_entry == 0

            let phoff = read_u64(&bin.bytes, 32) as usize;
            let phnum = read_u16(&bin.bytes, 56) as usize;
            assert_eq!(phnum, 4);
            let mut ph_types = Vec::new();
            let mut dyn_off = 0usize;
            let mut dyn_sz = 0usize;
            for i in 0..phnum {
                let p = phoff + i * 56;
                let pt = read_u32(&bin.bytes, p);
                ph_types.push(pt);
                if pt == 2 {
                    dyn_off = read_u64(&bin.bytes, p + 8) as usize;
                    dyn_sz = read_u64(&bin.bytes, p + 32) as usize;
                }
            }
            // No PT_INTERP (3)!
            assert!(!ph_types.contains(&3));
            assert_eq!(ph_types, vec![6, 1, 1, 2]); // PT_PHDR, PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC

            let mut tags = HashMap::new();
            for off in (dyn_off..dyn_off + dyn_sz).step_by(16) {
                let tag = read_i64(&bin.bytes, off);
                let val = read_u64(&bin.bytes, off + 8);
                if tag == 0 {
                    break;
                }
                tags.insert(tag, val);
            }
            assert!(tags.contains_key(&4)); // DT_HASH
            assert!(tags.contains_key(&0x6FFF_FEF5)); // DT_GNU_HASH
            assert!(tags.contains_key(&7)); // DT_RELA
            assert!(tags.contains_key(&23)); // DT_JMPREL

            let rela_dyn_off = tags[&7] as usize;
            assert_eq!(read_u64(&bin.bytes, rela_dyn_off + 8) & 0xFFFF_FFFF, expected_abs_r);
            let jmprel_off = tags[&23] as usize;
            assert_eq!(read_u64(&bin.bytes, jmprel_off + 8) & 0xFFFF_FFFF, expected_jmp_r);

            let dynsym_off = tags[&6] as usize;
            let dynstr_off = tags[&5] as usize;
            let mut found_fn = false;
            let mut found_data = false;
            for s in 0..4 {
                let sym = dynsym_off + s * 24;
                let name_off = read_u32(&bin.bytes, sym) as usize;
                let st_info = bin.bytes[sym + 4];
                let st_shndx = read_u16(&bin.bytes, sym + 6);
                let st_value = read_u64(&bin.bytes, sym + 8);
                let name = read_cstr(&bin.bytes, dynstr_off + name_off);
                if name == "rux_fn" {
                    assert_eq!(st_info, 0x12); // STB_GLOBAL | STT_FUNC
                    assert_ne!(st_shndx, 0);
                    assert_ne!(st_value, 0);
                    found_fn = true;
                } else if name == "rux_global" {
                    assert_eq!(st_info, 0x11); // STB_GLOBAL | STT_OBJECT
                    assert_ne!(st_shndx, 0);
                    assert_ne!(st_value, 0);
                    found_data = true;
                }
            }
            assert!(found_fn && found_data);
        }
    }
}
