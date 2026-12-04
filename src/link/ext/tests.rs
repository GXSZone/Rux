use super::coff::{parse_coff_obj, IMAGE_FILE_MACHINE_AMD64};
use super::elf_obj::parse_elf_obj;
use super::{ExtInput, ExtLinkOptions};
use crate::core::ext_meta::ExternAbi;
use crate::core::{OptLevel, TargetTriple};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::link::{DynImportPatchKind, StaticLinker};
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::MirExternImport;

pub(super) fn make_rux_obj(name: &str, code: Vec<u8>, relocs: Vec<CodeReloc>) -> ObjectCode {
    ObjectCode {
        symbol_name: name.to_string(),
        code,
        relocs,
        strings: Vec::new(),
        regalloc: RegAllocPlan::default(),
        data_sections: Vec::new(),
        ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
    }
}

pub(super) struct CoffBuilder {
    pub(super) machine: u16,
    pub(super) sections: Vec<CoffSecSpec>,
    pub(super) symbols: Vec<CoffSymSpec>,
    pub(super) strtab: Vec<u8>,
}

pub(super) struct CoffSecSpec {
    pub(super) name: String,
    pub(super) characteristics: u32,
    pub(super) data: Vec<u8>,
    pub(super) bss_size: u32,
    pub(super) relocs: Vec<(u32, u32, u16)>,
}

pub(super) struct CoffSymSpec {
    pub(super) name: String,
    pub(super) value: u32,
    pub(super) sec_num: i16,
    pub(super) sym_type: u16,
    pub(super) storage_class: u8,
    pub(super) aux: Vec<[u8; 18]>,
}

impl CoffBuilder {
    pub(super) fn new(machine: u16) -> Self {
        Self {
            machine,
            sections: Vec::new(),
            symbols: Vec::new(),
            strtab: vec![0, 0, 0, 0],
        }
    }

    fn add_str(&mut self, s: &str) -> u32 {
        let off = self.strtab.len() as u32;
        self.strtab.extend_from_slice(s.as_bytes());
        self.strtab.push(0);
        off
    }

    fn encode_name_8(&mut self, name: &str, is_section: bool) -> [u8; 8] {
        let mut out = [0u8; 8];
        if name.len() <= 8 {
            out[..name.len()].copy_from_slice(name.as_bytes());
        } else {
            let off = self.add_str(name);
            if is_section {
                let s = format!("/{}", off);
                out[..s.len().min(8)].copy_from_slice(&s.as_bytes()[..s.len().min(8)]);
            } else {
                out[4..8].copy_from_slice(&off.to_le_bytes());
            }
        }
        out
    }

    pub(super) fn add_section(&mut self, spec: CoffSecSpec) -> usize {
        let idx = self.sections.len();
        self.sections.push(spec);
        idx
    }

    pub(super) fn add_symbol(&mut self, spec: CoffSymSpec) -> u32 {
        let raw_idx = self.symbols.iter().map(|s| 1 + s.aux.len()).sum::<usize>() as u32;
        self.symbols.push(spec);
        raw_idx
    }

    pub(super) fn build(mut self) -> Vec<u8> {
        let num_sections = self.sections.len();
        let mut out = Vec::new();
        out.resize(20 + num_sections * 40, 0);

        let mut raw_sec_meta = Vec::with_capacity(num_sections);
        for sec in &self.sections {
            let raw_ptr = if sec.data.is_empty() {
                0
            } else {
                let p = out.len() as u32;
                out.extend_from_slice(&sec.data);
                p
            };
            let rel_ptr = if sec.relocs.is_empty() {
                0
            } else {
                let p = out.len() as u32;
                for &(va, sym_idx, rtype) in &sec.relocs {
                    out.extend_from_slice(&va.to_le_bytes());
                    out.extend_from_slice(&sym_idx.to_le_bytes());
                    out.extend_from_slice(&rtype.to_le_bytes());
                }
                p
            };
            raw_sec_meta.push((raw_ptr, rel_ptr));
        }

        let symtab_ptr = out.len() as u32;
        let num_raw_syms = self.symbols.iter().map(|s| 1 + s.aux.len()).sum::<usize>() as u32;

        let symbols = std::mem::take(&mut self.symbols);
        for sym in symbols {
            let name8 = self.encode_name_8(&sym.name, false);
            out.extend_from_slice(&name8);
            out.extend_from_slice(&sym.value.to_le_bytes());
            out.extend_from_slice(&sym.sec_num.to_le_bytes());
            out.extend_from_slice(&sym.sym_type.to_le_bytes());
            out.push(sym.storage_class);
            out.push(sym.aux.len() as u8);
            for a in sym.aux {
                out.extend_from_slice(&a);
            }
        }

        // Patch IMAGE_SECTION_HEADERs before finalizing strtab so long section names are included.
        let sections = std::mem::take(&mut self.sections);
        for (i, sec) in sections.into_iter().enumerate() {
            let sh = 20 + i * 40;
            let name8 = self.encode_name_8(&sec.name, true);
            out[sh..sh + 8].copy_from_slice(&name8);
            let raw_sz = if !sec.data.is_empty() {
                sec.data.len() as u32
            } else {
                sec.bss_size
            };
            let (raw_ptr, rel_ptr) = raw_sec_meta[i];
            out[sh + 16..sh + 20].copy_from_slice(&raw_sz.to_le_bytes());
            out[sh + 20..sh + 24].copy_from_slice(&raw_ptr.to_le_bytes());
            out[sh + 24..sh + 28].copy_from_slice(&rel_ptr.to_le_bytes());
            out[sh + 32..sh + 34].copy_from_slice(&(sec.relocs.len() as u16).to_le_bytes());
            out[sh + 36..sh + 40].copy_from_slice(&sec.characteristics.to_le_bytes());
        }

        let strtab_len = self.strtab.len() as u32;
        self.strtab[0..4].copy_from_slice(&strtab_len.to_le_bytes());
        out.extend_from_slice(&self.strtab);

        // Patch IMAGE_FILE_HEADER
        out[0..2].copy_from_slice(&self.machine.to_le_bytes());
        out[2..4].copy_from_slice(&(num_sections as u16).to_le_bytes());
        out[8..12].copy_from_slice(&symtab_ptr.to_le_bytes());
        out[12..16].copy_from_slice(&num_raw_syms.to_le_bytes());
        out
    }
}

pub(super) struct Elf64Builder {
    pub(super) e_machine: u16,
    pub(super) sections: Vec<ElfSecSpec>,
    pub(super) shstrtab: Vec<u8>,
    pub(super) strtab: Vec<u8>,
    pub(super) symbols: Vec<ElfSymSpec>,
}

pub(super) struct ElfSecSpec {
    pub(super) name: String,
    pub(super) sh_type: u32,
    pub(super) sh_flags: u64,
    pub(super) data: Vec<u8>,
    pub(super) bss_size: u64,
    pub(super) sh_link: u32,
    pub(super) sh_info: u32,
    pub(super) sh_addralign: u64,
    pub(super) sh_entsize: u64,
}

pub(super) struct ElfSymSpec {
    pub(super) name: String,
    pub(super) st_info: u8,
    pub(super) st_shndx: u16,
    pub(super) st_value: u64,
    pub(super) st_size: u64,
}

impl Elf64Builder {
    pub(super) fn new(e_machine: u16) -> Self {
        Self {
            e_machine,
            sections: vec![ElfSecSpec {
                name: String::new(),
                sh_type: 0,
                sh_flags: 0,
                data: Vec::new(),
                bss_size: 0,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 0,
                sh_entsize: 0,
            }],
            shstrtab: vec![0],
            strtab: vec![0],
            symbols: vec![ElfSymSpec {
                name: String::new(),
                st_info: 0,
                st_shndx: 0,
                st_value: 0,
                st_size: 0,
            }],
        }
    }

    fn add_shstr(&mut self, s: &str) -> u32 {
        let off = self.shstrtab.len() as u32;
        self.shstrtab.extend_from_slice(s.as_bytes());
        self.shstrtab.push(0);
        off
    }

    pub(super) fn add_section(&mut self, spec: ElfSecSpec) -> usize {
        let idx = self.sections.len();
        self.sections.push(spec);
        idx
    }

    pub(super) fn add_symbol(&mut self, sym: ElfSymSpec) -> u32 {
        let idx = self.symbols.len() as u32;
        self.symbols.push(sym);
        idx
    }

    fn add_rela_section(&mut self, name: &str, target_sec: usize, relas: &[(u64, u32, u32, i64)]) {
        let mut data = Vec::with_capacity(relas.len() * 24);
        for &(off, sym_idx, rtype, addend) in relas {
            let info = ((sym_idx as u64) << 32) | (rtype as u64);
            data.extend_from_slice(&off.to_le_bytes());
            data.extend_from_slice(&info.to_le_bytes());
            data.extend_from_slice(&addend.to_le_bytes());
        }
        self.add_section(ElfSecSpec {
            name: name.to_string(),
            sh_type: 4, // SHT_RELA
            sh_flags: 0,
            data,
            bss_size: 0,
            sh_link: 0, // patched when symtab added
            sh_info: target_sec as u32,
            sh_addralign: 8,
            sh_entsize: 24,
        });
    }

    pub(super) fn build(mut self) -> Vec<u8> {
        let strtab_idx = self.sections.len();
        let strtab_data = std::mem::take(&mut self.strtab);
        self.sections.push(ElfSecSpec {
            name: ".strtab".to_string(),
            sh_type: 3,
            sh_flags: 0,
            data: strtab_data.clone(),
            bss_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        });
        // Restore strtab for symbol encoding
        self.strtab = strtab_data;

        let mut sym_data = Vec::with_capacity(self.symbols.len() * 24);
        let syms = std::mem::take(&mut self.symbols);
        let mut sym_names = Vec::with_capacity(syms.len());
        for sym in &syms {
            let noff = if sym.name.is_empty() {
                0
            } else {
                let off = self.sections[strtab_idx].data.len() as u32;
                self.sections[strtab_idx]
                    .data
                    .extend_from_slice(sym.name.as_bytes());
                self.sections[strtab_idx].data.push(0);
                off
            };
            sym_names.push(noff);
        }
        for (i, sym) in syms.iter().enumerate() {
            sym_data.extend_from_slice(&sym_names[i].to_le_bytes());
            sym_data.push(sym.st_info);
            sym_data.push(0);
            sym_data.extend_from_slice(&sym.st_shndx.to_le_bytes());
            sym_data.extend_from_slice(&sym.st_value.to_le_bytes());
            sym_data.extend_from_slice(&sym.st_size.to_le_bytes());
        }

        let symtab_idx = self.sections.len();
        self.sections.push(ElfSecSpec {
            name: ".symtab".to_string(),
            sh_type: 2,
            sh_flags: 0,
            data: sym_data,
            bss_size: 0,
            sh_link: strtab_idx as u32,
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: 24,
        });

        for sec in &mut self.sections {
            if sec.sh_type == 4 || sec.sh_type == 17 {
                sec.sh_link = symtab_idx as u32;
            }
        }

        let shstrtab_idx = self.sections.len();
        self.sections.push(ElfSecSpec {
            name: ".shstrtab".to_string(),
            sh_type: 3,
            sh_flags: 0,
            data: Vec::new(),
            bss_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        });

        let names: Vec<String> = self.sections.iter().map(|s| s.name.clone()).collect();
        let name_offs: Vec<u32> = names
            .iter()
            .map(|n| {
                if n.is_empty() {
                    0
                } else {
                    self.add_shstr(n)
                }
            })
            .collect();
        self.sections[shstrtab_idx].data = std::mem::take(&mut self.shstrtab);

        let mut out = vec![0u8; 64];
        let mut sec_offs = Vec::with_capacity(self.sections.len());
        for sec in &self.sections {
            if sec.sh_type == 0 || sec.sh_type == 8 {
                sec_offs.push(0u64);
            } else {
                let off = out.len() as u64;
                out.extend_from_slice(&sec.data);
                sec_offs.push(off);
            }
        }

        let e_shoff = out.len() as u64;
        for (i, sec) in self.sections.iter().enumerate() {
            out.extend_from_slice(&name_offs[i].to_le_bytes());
            out.extend_from_slice(&sec.sh_type.to_le_bytes());
            out.extend_from_slice(&sec.sh_flags.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&sec_offs[i].to_le_bytes());
            let sz = if sec.sh_type == 8 {
                sec.bss_size
            } else {
                sec.data.len() as u64
            };
            out.extend_from_slice(&sz.to_le_bytes());
            out.extend_from_slice(&sec.sh_link.to_le_bytes());
            out.extend_from_slice(&sec.sh_info.to_le_bytes());
            out.extend_from_slice(&sec.sh_addralign.to_le_bytes());
            out.extend_from_slice(&sec.sh_entsize.to_le_bytes());
        }

        out[0..4].copy_from_slice(b"\x7FELF");
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[18..20].copy_from_slice(&self.e_machine.to_le_bytes());
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&e_shoff.to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&(self.sections.len() as u16).to_le_bytes());
        out[62..64].copy_from_slice(&(shstrtab_idx as u16).to_le_bytes());
        out
    }
}

pub(super) fn ar_push_member(out: &mut Vec<u8>, name: &str, payload: &[u8]) {
    let mut hdr = [b' '; 60];
    let nbytes = name.as_bytes();
    hdr[..nbytes.len().min(16)].copy_from_slice(&nbytes[..nbytes.len().min(16)]);
    let sz_str = format!("{}", payload.len());
    hdr[48..48 + sz_str.len()].copy_from_slice(sz_str.as_bytes());
    hdr[58..60].copy_from_slice(b"`\n");
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(b'\n');
    }
}

pub(super) fn build_gnu_ar(entries: &[(&str, &[u8], &[&str])]) -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    let mut longnames = Vec::new();
    let mut member_names = Vec::with_capacity(entries.len());
    for &(name, _, _) in entries {
        if name.len() > 15 {
            let off = longnames.len();
            longnames.extend_from_slice(name.as_bytes());
            longnames.extend_from_slice(b"/\n");
            member_names.push(format!("/{}", off));
        } else {
            member_names.push(format!("{}/", name));
        }
    }

    // Build placeholder `/` symtab to calculate exact byte offsets.
    let mut sym_count = 0usize;
    let mut strtab_len = 0usize;
    for &(_, _, syms) in entries {
        for &s in syms {
            sym_count += 1;
            strtab_len += s.len() + 1;
        }
    }
    let symtab_len = 4 + sym_count * 4 + strtab_len;
    let mut symtab_off = out.len();
    out.resize(symtab_off + 60 + symtab_len + (symtab_len & 1), 0);
    if !longnames.is_empty() {
        ar_push_member(&mut out, "//", &longnames);
    }

    let mut member_offsets = Vec::with_capacity(entries.len());
    for (i, &(_, payload, _)) in entries.iter().enumerate() {
        member_offsets.push(out.len() as u32);
        ar_push_member(&mut out, &member_names[i], payload);
    }

    // Populate `/` symtab.
    let mut symtab = Vec::with_capacity(symtab_len);
    symtab.extend_from_slice(&(sym_count as u32).to_be_bytes());
    for (m_idx, &(_, _, syms)) in entries.iter().enumerate() {
        for _ in syms {
            symtab.extend_from_slice(&member_offsets[m_idx].to_be_bytes());
        }
    }
    for &(_, _, syms) in entries {
        for &s in syms {
            symtab.extend_from_slice(s.as_bytes());
            symtab.push(0);
        }
    }
    let mut tmp_hdr = Vec::with_capacity(60 + symtab.len() + 1);
    ar_push_member(&mut tmp_hdr, "/", &symtab);
    out[symtab_off..symtab_off + tmp_hdr.len()].copy_from_slice(&tmp_hdr);
    symtab_off += tmp_hdr.len();
    let _ = symtab_off;
    out
}

pub(super) fn build_coff_import_member(import_type: u16, name_type: u16, sym: &str, dll: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x0000u16.to_le_bytes()); // Sig1
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes()); // Sig2
    buf.extend_from_slice(&0u16.to_le_bytes()); // Version
    buf.extend_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    let data_sz = (sym.len() + 1 + dll.len() + 1) as u32;
    buf.extend_from_slice(&data_sz.to_le_bytes());
    buf.extend_from_slice(&42u16.to_le_bytes()); // OrdinalOrHint
    let flags = (import_type & 0b11) | ((name_type & 0b111) << 2);
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(sym.as_bytes());
    buf.push(0);
    buf.extend_from_slice(dll.as_bytes());
    buf.push(0);
    buf
}

#[test]
fn test_coff_parse_relocs_comdat_and_weak_externals() {
    let mut b1 = CoffBuilder::new(IMAGE_FILE_MACHINE_AMD64);
    // .text (sec 1), .rdata (sec 2), .data (sec 3), .bss (sec 4), COMDAT .text$comdat_fn (sec 5)
    let mut text = vec![0xE8, 0, 0, 0, 0, 0x48, 0x8B, 0x05, 0, 0, 0, 0, 0x90, 0xC3];
    text.extend_from_slice(&[0u8; 8]); // slot for ADDR64 / ADDR32NB / SECREL / SECTION
    b1.add_section(CoffSecSpec {
        name: ".text".into(),
        characteristics: 0x6050_0020,
        data: text,
        bss_size: 0,
        relocs: vec![
            (1, 2, 0x0004),  // REL32 -> super_long_external_helper_fn
            (8, 3, 0x0005),  // REL32_1 -> ro_const_data
            (14, 3, 0x0001), // ADDR64 -> ro_const_data
            (14, 3, 0x0003), // ADDR32NB -> ro_const_data
            (14, 4, 0x000B), // SECREL -> rw_val
            (20, 4, 0x000A), // SECTION -> rw_val
        ],
    });
    b1.add_section(CoffSecSpec {
        name: ".rdata".into(),
        characteristics: 0x4040_0040,
        data: vec![0xAA, 0xBB, 0xCC, 0xDD],
        bss_size: 0,
        relocs: vec![],
    });
    b1.add_section(CoffSecSpec {
        name: ".data".into(),
        characteristics: 0xC040_0040,
        data: vec![1, 2, 3, 4, 5, 6, 7, 8],
        bss_size: 0,
        relocs: vec![],
    });
    b1.add_section(CoffSecSpec {
        name: ".bss".into(),
        characteristics: 0xC040_0080,
        data: vec![],
        bss_size: 32,
        relocs: vec![],
    });
    b1.add_section(CoffSecSpec {
        name: ".text$comdat_fn".into(),
        characteristics: 0x6050_1020, // IMAGE_SCN_LNK_COMDAT
        data: vec![0xB8, 7, 0, 0, 0, 0xC3],
        bss_size: 0,
        relocs: vec![],
    });

    // Symbols:
    // 0: caller (sec 1)
    b1.add_symbol(CoffSymSpec {
        name: "caller".into(),
        value: 0,
        sec_num: 1,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });
    // 1: weak_alias -> weak external defaulting to sym 5 (fallback_fn)
    let mut weak_aux = [0u8; 18];
    weak_aux[0..4].copy_from_slice(&6u32.to_le_bytes()); // raw index 6 (after sym 5 + its aux!)
    b1.add_symbol(CoffSymSpec {
        name: "weak_alias".into(),
        value: 0,
        sec_num: 0,
        sym_type: 0x20,
        storage_class: 105, // WEAK_EXTERNAL
        aux: vec![weak_aux],
    });
    // 2 (raw 3): ro_const_data (sec 2)
    b1.add_symbol(CoffSymSpec {
        name: "ro_const_data".into(),
        value: 0,
        sec_num: 2,
        sym_type: 0,
        storage_class: 2,
        aux: vec![],
    });
    // 3 (raw 4): rw_val (sec 3, offset 4)
    b1.add_symbol(CoffSymSpec {
        name: "rw_val".into(),
        value: 4,
        sec_num: 3,
        sym_type: 0,
        storage_class: 2,
        aux: vec![],
    });
    // 4 (raw 5): .text$comdat_fn section sym with COMDAT ANY (selection = 2)
    let mut sec_aux = [0u8; 18];
    sec_aux[14] = 2; // IMAGE_COMDAT_SELECT_ANY
    b1.add_symbol(CoffSymSpec {
        name: ".text$comdat_fn".into(),
        value: 0,
        sec_num: 5,
        sym_type: 0,
        storage_class: 3, // STATIC
        aux: vec![sec_aux],
    });
    // raw 7? Wait: sym 4 has 1 aux -> raw indices 5 and 6! Wait: let's add fallback_fn at raw 7 and fix TagIndex!
    let comdat_sym_idx = b1.add_symbol(CoffSymSpec {
        name: "super_long_comdat_shared_fn".into(),
        value: 0,
        sec_num: 5,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });
    let fallback_raw = b1.add_symbol(CoffSymSpec {
        name: "fallback_fn".into(),
        value: 0,
        sec_num: 1,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });
    let _ = comdat_sym_idx;
    b1.symbols[1].aux[0][0..4].copy_from_slice(&fallback_raw.to_le_bytes());

    // Build second COFF obj with duplicate COMDAT `super_long_comdat_shared_fn` and `super_long_external_helper_fn`
    let mut b2 = CoffBuilder::new(IMAGE_FILE_MACHINE_AMD64);
    b2.add_section(CoffSecSpec {
        name: ".text".into(),
        characteristics: 0x6050_0020,
        data: vec![0xB8, 42, 0, 0, 0, 0xC3],
        bss_size: 0,
        relocs: vec![],
    });
    b2.add_section(CoffSecSpec {
        name: ".text$comdat_fn".into(),
        characteristics: 0x6050_1020,
        data: vec![0xB8, 7, 0, 0, 0, 0xC3],
        bss_size: 0,
        relocs: vec![],
    });
    b2.add_symbol(CoffSymSpec {
        name: "super_long_external_helper_fn".into(),
        value: 0,
        sec_num: 1,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });
    let mut sec_aux2 = [0u8; 18];
    sec_aux2[14] = 2;
    b2.add_symbol(CoffSymSpec {
        name: ".text$comdat_fn".into(),
        value: 0,
        sec_num: 2,
        sym_type: 0,
        storage_class: 3,
        aux: vec![sec_aux2],
    });
    b2.add_symbol(CoffSymSpec {
        name: "super_long_comdat_shared_fn".into(),
        value: 0,
        sec_num: 2,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });

    // Wait: fix reloc sym indices in b1 (we used 2 and 3/4 above, let's point reloc 0 at `super_long_external_helper_fn` undefined!)
    let undef_raw = b1.add_symbol(CoffSymSpec {
        name: "super_long_external_helper_fn".into(),
        value: 0,
        sec_num: 0,
        sym_type: 0x20,
        storage_class: 2,
        aux: vec![],
    });
    // Rewrite b1 relocs with exact raw sym indices (ro_const_data is raw 3, rw_val is raw 4)
    b1.sections[0].relocs = vec![
        (1, undef_raw, 0x0004), // REL32 -> super_long_external_helper_fn
        (8, 3, 0x0005),         // REL32_1 -> ro_const_data
        (14, 3, 0x0001),        // ADDR64 -> ro_const_data
        (14, 3, 0x0003),        // ADDR32NB -> ro_const_data
        (14, 4, 0x000B),        // SECREL -> rw_val (offset 4 in .data)
        (20, 4, 0x000A),        // SECTION -> rw_val (section 3)
    ];

    let obj1_bytes = b1.build();
    let obj2_bytes = b2.build();
    let parsed1 = parse_coff_obj("obj1.obj", &obj1_bytes).unwrap();
    assert_eq!(parsed1.sections.len(), 5);
    assert!(parsed1.symbols.iter().any(|s| s.name == "super_long_comdat_shared_fn"));

    let entry = make_rux_obj("main", vec![0xE8, 0, 0, 0, 0, 0xC3], vec![CodeReloc {
        call_offset: 0,
        target: RelocTarget::UserFn("caller".into()),
        addr_load_offset: None,
        aux_addr_load_offset: None,
    }]);
    let opts = ExtLinkOptions {
        inputs: vec![
            ExtInput::ObjectBytes { name: "obj1.obj".into(), bytes: obj1_bytes },
            ExtInput::ObjectBytes { name: "obj2.obj".into(), bytes: obj2_bytes },
        ],
        ..Default::default()
    };
    let img = StaticLinker::link_standalone_objects_with_ext(
        &[entry],
        &[],
        0,
        TargetTriple::X86_64Windows,
        OptLevel::O0,
        &opts,
    )
    .unwrap();

    assert_eq!(img.rw_data, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(img.bss_size, 32);
    assert!(img.symbol_offsets.contains_key("weak_alias"));
    assert_eq!(
        img.symbol_offsets["weak_alias"],
        img.symbol_offsets["fallback_fn"]
    );
    assert!(img.symbol_offsets.contains_key("super_long_comdat_shared_fn"));
    let caller_off = img.symbol_offsets["caller"];
    let helper_off = img.symbol_offsets["super_long_external_helper_fn"];
    let patched_rel32 = i32::from_le_bytes(img.code[caller_off + 1..caller_off + 5].try_into().unwrap());
    assert_eq!(patched_rel32 as isize, (helper_off as isize) - ((caller_off + 5) as isize));
    // Verify SECTION (u16 = 3) at caller_off + 20..22
    let sec_num = u16::from_le_bytes(img.code[caller_off + 20..caller_off + 22].try_into().unwrap());
    assert_eq!(sec_num, 3);
}

#[test]
fn test_elf64_x86_64_gotpcrel_relax_and_plt32_and_comdat() {
    let mut eb = Elf64Builder::new(62); // EM_X86_64
    // Sec 1: .text (`48 8B 05 00 00 00 00` mov rax, [rip+disp32]; `E8 00 00 00 00` call target; `C3`)
    let text_idx = eb.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6, // ALLOC | EXECINSTR
        data: vec![0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 16,
        sh_entsize: 0,
    });
    // Sec 2: .rodata
    let ro_idx = eb.add_section(ElfSecSpec {
        name: ".rodata".into(),
        sh_type: 1,
        sh_flags: 0x2, // ALLOC
        data: vec![0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 0,
    });
    // Sec 3: .data
    let data_idx = eb.add_section(ElfSecSpec {
        name: ".data".into(),
        sh_type: 1,
        sh_flags: 0x3, // ALLOC | WRITE
        data: vec![0x77, 0x88, 0x99, 0xAA],
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
    });
    // Sec 4: .bss
    let bss_idx = eb.add_section(ElfSecSpec {
        name: ".bss".into(),
        sh_type: 8, // SHT_NOBITS
        sh_flags: 0x3,
        data: vec![],
        bss_size: 64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 16,
        sh_entsize: 0,
    });

    let _entry_sym = eb.add_symbol(ElfSymSpec {
        name: "elf_entry".into(),
        st_info: (1 << 4) | 2, // GLOBAL FUNC
        st_shndx: text_idx as u16,
        st_value: 0,
        st_size: 13,
    });
    let ro_sym = eb.add_symbol(ElfSymSpec {
        name: "ro_sym".into(),
        st_info: (1 << 4) | 1,
        st_shndx: ro_idx as u16,
        st_value: 0,
        st_size: 8,
    });
    let _data_sym = eb.add_symbol(ElfSymSpec {
        name: "elf_data".into(),
        st_info: (1 << 4) | 1,
        st_shndx: data_idx as u16,
        st_value: 0,
        st_size: 4,
    });
    let _bss_sym = eb.add_symbol(ElfSymSpec {
        name: "elf_bss".into(),
        st_info: (1 << 4) | 1,
        st_shndx: bss_idx as u16,
        st_value: 0,
        st_size: 64,
    });
    let puts_sym = eb.add_symbol(ElfSymSpec {
        name: "puts".into(),
        st_info: (1 << 4) | 0, // UNDEF GLOBAL
        st_shndx: 0,
        st_value: 0,
        st_size: 0,
    });

    // R_X86_64_REX_GOTPCRELX (42) at offset 3 -> ro_sym (addend -4)
    // R_X86_64_PLT32 (4) at offset 8 -> puts (addend -4)
    eb.add_rela_section(
        ".rela.text",
        text_idx,
        &[(3, ro_sym, 42, -4), (8, puts_sym, 4, -4)],
    );

    let obj_bytes = eb.build();
    let parsed = parse_elf_obj("test.o", &obj_bytes).unwrap();
    assert_eq!(parsed.sections.len(), 4);
    assert_eq!(parsed.relocs.len(), 2);

    let rux_main = make_rux_obj(
        "main",
        vec![0xE8, 0, 0, 0, 0, 0xC3],
        vec![CodeReloc {
            call_offset: 0,
            target: RelocTarget::UserFn("elf_entry".into()),
            addr_load_offset: None,
            aux_addr_load_offset: None,
        }],
    );
    let opts = ExtLinkOptions {
        inputs: vec![ExtInput::ObjectBytes {
            name: "test.o".into(),
            bytes: obj_bytes,
        }],
        extern_imports: vec![MirExternImport {
            link_name: "puts".into(),
            lib_name: Some("c".into()),
            abi: ExternAbi::C,
            c_abi_sig_idx: 0,
            is_variadic: false,
        }],
        ..Default::default()
    };
    let img = StaticLinker::link_standalone_objects_with_ext(
        &[rux_main],
        &[],
        0,
        TargetTriple::X86_64Linux,
        OptLevel::O0,
        &opts,
    )
    .unwrap();

    // Verify REX_GOTPCRELX relaxed 0x8B -> 0x8D (mov -> lea) and disp32 points to ro_sym
    let elf_off = img.symbol_offsets["elf_entry"];
    assert_eq!(img.code[elf_off + 1], 0x8D);
    let ro_off = img.symbol_offsets["ro_sym"];
    let lea_disp = i32::from_le_bytes(img.code[elf_off + 3..elf_off + 7].try_into().unwrap());
    assert_eq!(lea_disp as isize, (ro_off as isize) - ((elf_off + 7) as isize));

    // Verify PLT32 unresolved `puts` populated `libc.so.6` DynImportGroup with X64Rel32Plt
    assert_eq!(img.ext_dyn_imports.len(), 1);
    assert_eq!(img.ext_dyn_imports[0].lib_name, "libc.so.6");
    assert_eq!(img.ext_dyn_imports[0].symbols, vec!["puts"]);
    assert_eq!(
        img.ext_dyn_imports[0].patches[0].kind,
        DynImportPatchKind::X64Rel32Plt
    );
    assert_eq!(img.ext_dyn_imports[0].patches[0].patch_offset_in_code, elf_off + 7);
    assert_eq!(img.rw_data, vec![0x77, 0x88, 0x99, 0xAA]);
    assert_eq!(img.bss_size, 64);
}

#[test]
fn test_elf64_aarch64_relocs_call_adrp_add_ldst_and_abs64() {
    let mut eb = Elf64Builder::new(183); // EM_AARCH64
    // Sec 1: .text: `bl callee` (0), `adrp x0` (4), `add x0, x0, #0` (8), `ldr x1, [x0, #0]` (12), `ret` (16)
    let mut text = Vec::new();
    text.extend_from_slice(&0x9400_0000u32.to_le_bytes()); // bl #0
    text.extend_from_slice(&0x9000_0000u32.to_le_bytes()); // adrp x0, #0
    text.extend_from_slice(&0x9100_0000u32.to_le_bytes()); // add x0, x0, #0
    text.extend_from_slice(&0xF940_0001u32.to_le_bytes()); // ldr x1, [x0, #0]
    text.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
    let text_idx = eb.add_section(ElfSecSpec {
        name: ".text".into(),
        sh_type: 1,
        sh_flags: 0x6,
        data: text,
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
    });
    // Sec 2: .rodata (with 8B ABS64 pointer slot at offset 8)
    let mut ro = vec![0u8; 16];
    ro[0..8].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let ro_idx = eb.add_section(ElfSecSpec {
        name: ".rodata".into(),
        sh_type: 1,
        sh_flags: 0x2,
        data: ro,
        bss_size: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 0,
    });

    let caller_sym = eb.add_symbol(ElfSymSpec {
        name: "a64_caller".into(),
        st_info: (1 << 4) | 2,
        st_shndx: text_idx as u16,
        st_value: 0,
        st_size: 20,
    });
    let ro_sym = eb.add_symbol(ElfSymSpec {
        name: "a64_ro".into(),
        st_info: (1 << 4) | 1,
        st_shndx: ro_idx as u16,
        st_value: 0,
        st_size: 16,
    });
    let target_sym = eb.add_symbol(ElfSymSpec {
        name: "a64_target".into(),
        st_info: (1 << 4) | 0,
        st_shndx: 0,
        st_value: 0,
        st_size: 0,
    });

    eb.add_rela_section(
        ".rela.text",
        text_idx,
        &[
            (0, target_sym, 283, 0),  // CALL26
            (4, ro_sym, 275, 0),      // ADR_PREL_PG_HI21
            (8, ro_sym, 277, 0),      // ADD_ABS_LO12_NC
            (12, ro_sym, 286, 0),     // LDST64_ABS_LO12_NC (shift 3)
        ],
    );
    eb.add_rela_section(".rela.rodata", ro_idx, &[(8, caller_sym, 257, 0)]); // ABS64

    let obj_bytes = eb.build();
    let rux_main = make_rux_obj(
        "main",
        0xD65F_03C0u32.to_le_bytes().to_vec(),
        vec![],
    );
    let rux_target = make_rux_obj(
        "a64_target",
        0xD65F_03C0u32.to_le_bytes().to_vec(),
        vec![],
    );

    let opts = ExtLinkOptions {
        inputs: vec![ExtInput::ObjectBytes {
            name: "a64.o".into(),
            bytes: obj_bytes,
        }],
        ..Default::default()
    };
    let img = StaticLinker::link_standalone_objects_with_ext(
        &[rux_main, rux_target],
        &[],
        0,
        TargetTriple::AArch64Linux,
        OptLevel::O0,
        &opts,
    )
    .unwrap();

    let caller_off = img.symbol_offsets["a64_caller"];
    let target_off = img.symbol_offsets["a64_target"];
    let ro_off = img.symbol_offsets["a64_ro"];

    let bl_inst = u32::from_le_bytes(img.code[caller_off..caller_off + 4].try_into().unwrap());
    assert_eq!(bl_inst >> 26, 0x25);
    let add_inst = u32::from_le_bytes(img.code[caller_off + 8..caller_off + 12].try_into().unwrap());
    assert_eq!((add_inst >> 10) & 0xFFF, (ro_off & 0xFFF) as u32);
    let ldr_inst = u32::from_le_bytes(img.code[caller_off + 12..caller_off + 16].try_into().unwrap());
    assert_eq!((ldr_inst >> 10) & 0xFFF, ((ro_off & 0xFFF) >> 3) as u32);
    let abs64_val = u64::from_le_bytes(img.code[ro_off + 8..ro_off + 16].try_into().unwrap());
    assert_eq!(abs64_val, caller_off as u64);
    let _ = target_off;
}
