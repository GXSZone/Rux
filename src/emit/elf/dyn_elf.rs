//! Dynamic ELF64 builder (`PT_PHDR`, `PT_INTERP`, `PT_LOAD` RX/RW, `PT_DYNAMIC`,
//! `.dynsym`, `.dynstr`, `.hash`, `.gnu.hash`, `.rela.plt`, `.plt`, `.got.plt`, `.data`, `.bss`).

use crate::core::TargetTriple;
use crate::link::{DynImportPatchKind, LinkedImage};

use super::tables::{
    apply_elf_patch, build_dynamic_table, build_gnu_hash, build_plt_and_got, build_sysv_hash,
    count_dynamic_entries, push_dynstr, push_elf64_sym, resolve_patch_slot, sort_exports,
    write_ehdr, write_phdr, ElfArch, BASE_VADDR, EHDR_SIZE, PF_R, PF_W, PF_X, PHDR_SIZE, PT_LOAD,
};
use crate::emit::{ContainerBreakdown, EmittedBinary};

const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn arch_from_target(target: TargetTriple) -> Result<ElfArch, String> {
    match target {
        TargetTriple::X86_64Linux => Ok(ElfArch::X86_64),
        TargetTriple::AArch64Linux => Ok(ElfArch::AArch64),
        other => Err(format!(
            "ElfEmitter requires `x86_64-linux` or `aarch64-linux`, got `{}`",
            other.as_str()
        )),
    }
}

pub(super) fn dynamic_breakdown(
    image: &LinkedImage,
    stub: &[u8],
) -> Result<ContainerBreakdown, String> {
    let bin = emit_dynamic(image, stub)?;
    let startup_stub_bytes = stub.len();
    let has_dyn = !image.ext_dyn_imports.is_empty() || !image.exports.is_empty();
    let phnum = if has_dyn { 5 } else { 2 };
    let header_bytes = EHDR_SIZE + phnum * PHDR_SIZE;
    Ok(ContainerBreakdown {
        target: image.target,
        header_bytes,
        startup_stub_bytes,
        text_section_raw: startup_stub_bytes + image.code.len(),
        idata_section_raw: 0,
        idata_payload_bytes: 0,
        rodata_bytes: image.sections.rodata_bytes,
        linkedit_bytes: 0,
        total_bytes: bin.bytes.len(),
        active_imports: Vec::new(),
    })
}

pub(super) fn emit_dynamic(
    image: &LinkedImage,
    stub: &[u8],
) -> Result<EmittedBinary, String> {
    let arch = arch_from_target(image.target)?;

    if image.ext_dyn_imports.is_empty() && image.exports.is_empty() {
        return emit_static_with_rw_data(image, arch, stub);
    }

    // 1. Collect imported symbols and build `.dynstr` + `.dynsym` metadata.
    let mut dynstr = Vec::with_capacity(256);
    dynstr.push(0);
    let mut needed_str_offs = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut import_map: Vec<Vec<usize>> = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut import_names: Vec<u32> = Vec::new();
    let mut needs_bind_now = false;

    for group in &image.ext_dyn_imports {
        needed_str_offs.push(push_dynstr(&mut dynstr, &group.lib_name));
        let mut group_slots = Vec::with_capacity(group.symbols.len());
        for sym in &group.symbols {
            let slot_idx = import_names.len();
            import_names.push(push_dynstr(&mut dynstr, sym));
            group_slots.push(slot_idx);
        }
        if group
            .patches
            .iter()
            .any(|p| matches!(p.kind, DynImportPatchKind::AArch64AdrpLdr))
        {
            needs_bind_now = true;
        }
        import_map.push(group_slots);
    }

    let num_imports = import_names.len();
    let symoffset = 1 + num_imports;

    // 2. Plan RX segment layout (headers, .interp, .hash, .gnu.hash, .dynsym, .dynstr, .rela.plt, .plt, stub, code).
    let phnum: usize = 5;
    let interp = arch.interp();
    let interp_off = EHDR_SIZE + phnum * PHDR_SIZE;
    let mut cursor = align_up(interp_off + interp.len(), 8);

    let sorted_exports = sort_exports(&image.exports, &mut dynstr);
    let export_str_offs: Vec<u32> = sorted_exports.iter().map(|&(_, s, _)| s).collect();
    let export_hashes: Vec<u32> = sorted_exports.iter().map(|&(_, _, h)| h).collect();

    let total_syms = symoffset + sorted_exports.len();
    let dynsym_bytes_len = total_syms * 24;

    let hash_bytes = build_sysv_hash(total_syms, &import_names, &export_str_offs, &dynstr);
    let gnu_hash_bytes = build_gnu_hash(symoffset, &export_hashes);

    let hash_off = cursor;
    cursor = align_up(hash_off + hash_bytes.len(), 8);
    let gnu_hash_off = cursor;
    cursor = align_up(gnu_hash_off + gnu_hash_bytes.len(), 8);
    let dynsym_off = cursor;
    cursor = align_up(dynsym_off + dynsym_bytes_len, 8);
    let dynstr_off = cursor;
    cursor = align_up(dynstr_off + dynstr.len(), 8);

    let rela_plt_off = cursor;
    let rela_plt_len = num_imports * 24;
    cursor = align_up(rela_plt_off + rela_plt_len, 16);

    let plt_off = cursor;
    let plt_len = if num_imports > 0 {
        arch.plt0_size() + num_imports * arch.plt_entry_size()
    } else {
        0
    };
    cursor = align_up(plt_off + plt_len, 16);

    let stub_off = cursor;
    let code_off = stub_off + stub.len();
    let rx_end = code_off + image.code.len();

    let entry_vaddr = BASE_VADDR + stub_off as u64;
    let code_vaddr = BASE_VADDR + code_off as u64;
    let plt_vaddr = BASE_VADDR + plt_off as u64;

    // 3. Plan RW segment layout (page-aligned after RX): .dynamic, .got.plt, .data, .bss.
    let seg_align = arch.seg_align();
    let rw_fileoff = align_up(rx_end, seg_align);
    let rw_vaddr = BASE_VADDR + rw_fileoff as u64;
    let mut rw_cursor = rw_fileoff;

    let dynamic_off = rw_cursor;
    let dynamic_entries = count_dynamic_entries(needed_str_offs.len(), num_imports > 0, needs_bind_now);
    let dynamic_len = dynamic_entries * 16;
    rw_cursor = align_up(dynamic_off + dynamic_len, 8);

    let got_plt_off = rw_cursor;
    let got_plt_slots = if num_imports > 0 { 3 + num_imports } else { 0 };
    let got_plt_len = got_plt_slots * 8;
    rw_cursor = align_up(got_plt_off + got_plt_len, 16);

    let data_off = rw_cursor;
    rw_cursor = data_off + image.rw_data.len();

    let rw_filesz = rw_cursor - rw_fileoff;
    let bss_padded = if image.bss_size > 0 {
        align_up(rw_cursor, 16) - rw_cursor + image.bss_size
    } else {
        0
    };
    let rw_memsz = rw_filesz + bss_padded;

    let dynamic_vaddr = BASE_VADDR + dynamic_off as u64;
    let got_plt_vaddr = BASE_VADDR + got_plt_off as u64;

    // 4. Build `.dynsym`, `.rela.plt`, `.plt`, `.got.plt`, and `.dynamic`.
    let mut dynsym = vec![0u8; 24];
    for &str_off in &import_names {
        push_elf64_sym(&mut dynsym, str_off, 0x12, 0, 0, 0);
    }
    for &(exp, str_off, _) in &sorted_exports {
        let st_info = if exp.is_data { 0x11 } else { 0x12 };
        let sym_vaddr = code_vaddr + exp.offset_in_code as u64;
        push_elf64_sym(&mut dynsym, str_off, st_info, 1, sym_vaddr, 0);
    }
    debug_assert_eq!(dynsym.len(), dynsym_bytes_len);

    let mut rela_plt = Vec::with_capacity(rela_plt_len);
    for i in 0..num_imports {
        let slot_vaddr = got_plt_vaddr + ((3 + i) * 8) as u64;
        let dynsym_idx = (1 + i) as u64;
        let r_info = (dynsym_idx << 32) | arch.jump_slot_reloc();
        rela_plt.extend_from_slice(&slot_vaddr.to_le_bytes());
        rela_plt.extend_from_slice(&r_info.to_le_bytes());
        rela_plt.extend_from_slice(&0i64.to_le_bytes());
    }

    let (plt_bytes, got_plt_bytes) = if num_imports > 0 {
        build_plt_and_got(arch, num_imports, plt_vaddr, got_plt_vaddr, dynamic_vaddr)?
    } else {
        (Vec::new(), Vec::new())
    };

    let dynamic_bytes = build_dynamic_table(
        &needed_str_offs,
        BASE_VADDR + hash_off as u64,
        BASE_VADDR + gnu_hash_off as u64,
        BASE_VADDR + dynstr_off as u64,
        BASE_VADDR + dynsym_off as u64,
        dynstr.len() as u64,
        got_plt_vaddr,
        BASE_VADDR + rela_plt_off as u64,
        rela_plt_len as u64,
        num_imports > 0,
        needs_bind_now,
    );
    debug_assert_eq!(dynamic_bytes.len(), dynamic_len);

    // 5. Patch `DynImportPatch` sites in a mutable copy of `image.code`.
    let mut patched_code = image.code.clone();
    for (g_idx, group) in image.ext_dyn_imports.iter().enumerate() {
        for patch in &group.patches {
            let slot_idx = resolve_patch_slot(&import_map, g_idx, patch)?;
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

    // 6. Assemble final ELF64 binary.
    let total_file_size = rw_fileoff + rw_filesz;
    let mut out = vec![0u8; total_file_size];

    let mut hdr = Vec::with_capacity(EHDR_SIZE + phnum * PHDR_SIZE);
    write_ehdr(&mut hdr, arch.e_machine(), entry_vaddr, phnum as u16);
    write_phdr(
        &mut hdr,
        PT_PHDR,
        PF_R,
        EHDR_SIZE as u64,
        BASE_VADDR + EHDR_SIZE as u64,
        (phnum * PHDR_SIZE) as u64,
        (phnum * PHDR_SIZE) as u64,
        8,
    );
    write_phdr(
        &mut hdr,
        PT_INTERP,
        PF_R,
        interp_off as u64,
        BASE_VADDR + interp_off as u64,
        interp.len() as u64,
        interp.len() as u64,
        1,
    );
    write_phdr(
        &mut hdr,
        PT_LOAD,
        PF_R | PF_X,
        0,
        BASE_VADDR,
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

    out[interp_off..interp_off + interp.len()].copy_from_slice(interp);
    out[hash_off..hash_off + hash_bytes.len()].copy_from_slice(&hash_bytes);
    out[gnu_hash_off..gnu_hash_off + gnu_hash_bytes.len()].copy_from_slice(&gnu_hash_bytes);
    out[dynsym_off..dynsym_off + dynsym.len()].copy_from_slice(&dynsym);
    out[dynstr_off..dynstr_off + dynstr.len()].copy_from_slice(&dynstr);
    if !rela_plt.is_empty() {
        out[rela_plt_off..rela_plt_off + rela_plt.len()].copy_from_slice(&rela_plt);
    }
    if !plt_bytes.is_empty() {
        out[plt_off..plt_off + plt_bytes.len()].copy_from_slice(&plt_bytes);
    }
    out[stub_off..stub_off + stub.len()].copy_from_slice(stub);
    out[code_off..code_off + patched_code.len()].copy_from_slice(&patched_code);

    out[dynamic_off..dynamic_off + dynamic_bytes.len()].copy_from_slice(&dynamic_bytes);
    if !got_plt_bytes.is_empty() {
        out[got_plt_off..got_plt_off + got_plt_bytes.len()].copy_from_slice(&got_plt_bytes);
    }
    if !image.rw_data.is_empty() {
        out[data_off..data_off + image.rw_data.len()].copy_from_slice(&image.rw_data);
    }

    Ok(EmittedBinary {
        target: image.target,
        bytes: out,
        entry_vaddr,
    })
}

fn emit_static_with_rw_data(
    image: &LinkedImage,
    arch: ElfArch,
    stub: &[u8],
) -> Result<EmittedBinary, String> {
    let hdr_size = EHDR_SIZE + 2 * PHDR_SIZE;
    let entry_vaddr = BASE_VADDR + hdr_size as u64;
    let rx_end = hdr_size + stub.len() + image.code.len();
    let seg_align = arch.seg_align();
    let rw_fileoff = align_up(rx_end, seg_align);
    let rw_vaddr = BASE_VADDR + rw_fileoff as u64;
    let rw_filesz = image.rw_data.len();
    let bss_pad = if image.bss_size > 0 {
        align_up(rw_filesz, 16) - rw_filesz + image.bss_size
    } else {
        0
    };
    let rw_memsz = rw_filesz + bss_pad;
    let total_file = rw_fileoff + rw_filesz;

    let mut out = vec![0u8; total_file];
    let mut hdr = Vec::with_capacity(hdr_size);
    write_ehdr(&mut hdr, arch.e_machine(), entry_vaddr, 2);
    write_phdr(
        &mut hdr,
        PT_LOAD,
        PF_R | PF_X,
        0,
        BASE_VADDR,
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
    out[..hdr.len()].copy_from_slice(&hdr);
    out[hdr_size..hdr_size + stub.len()].copy_from_slice(stub);
    out[hdr_size + stub.len()..rx_end].copy_from_slice(&image.code);
    if !image.rw_data.is_empty() {
        out[rw_fileoff..rw_fileoff + rw_filesz].copy_from_slice(&image.rw_data);
    }

    Ok(EmittedBinary {
        target: image.target,
        bytes: out,
        entry_vaddr,
    })
}
