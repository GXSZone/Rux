//! COMDAT & Weak-ODR symbol deduplication across external `.obj`/`.o`/`.a`/`.rlib` inputs.

use super::{align_up, ExtObject, ExtSymBinding, PlacedSection, ResolvedExtSym};
use crate::core::hash::fnv1a_64;
use std::collections::{HashMap, HashSet};

const COMDAT_SELECT_NODUPLICATES: u8 = 1;
const COMDAT_SELECT_SAME_SIZE: u8 = 3;
const COMDAT_SELECT_EXACT_MATCH: u8 = 4;

/// Returns `true` when `name` uses the Phase C monomorphized Weak-ODR `_RM_` mangling prefix.
#[inline]
pub fn is_weak_odr_symbol(name: &str) -> bool {
    name.starts_with("_RM_")
}

#[derive(Clone, Copy)]
struct ComdatWinner {
    size: usize,
    bss_size: usize,
    data_hash: u64,
}

/// Computes which sections in `objects` are kept after COMDAT and Weak-ODR deduplication.
pub(super) fn plan_comdat_and_weak_dedup(
    objects: &[ExtObject],
    pre_defined_weak_odr: &HashSet<String>,
) -> Result<Vec<Vec<bool>>, String> {
    let mut seen_comdats: HashMap<String, ComdatWinner> = HashMap::new();
    let mut seen_weak_odr: HashSet<String> = pre_defined_weak_odr.clone();
    let mut kept_sections = Vec::with_capacity(objects.len());

    for obj in objects {
        let mut obj_kept = vec![true; obj.sections.len()];
        let mut sec_syms: Vec<Vec<&super::ExtSymbol>> = vec![Vec::new(); obj.sections.len()];
        for sym in &obj.symbols {
            if !sym.name.is_empty()
                && !sym.is_section_sym
                && matches!(sym.binding, ExtSymBinding::Global | ExtSymBinding::Weak)
            {
                if let Some(si) = sym.section_idx.filter(|&i| i < sec_syms.len()) {
                    sec_syms[si].push(sym);
                }
            }
        }

        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if sec.comdat_assoc_section.is_some() {
                continue;
            }
            if let Some(ref key) = sec.comdat_key {
                if pre_defined_weak_odr.contains(key) {
                    if sec.comdat_selection == COMDAT_SELECT_NODUPLICATES {
                        return Err(format!("Duplicate NODUPLICATES COMDAT `{}` in `{}`", key, obj.name));
                    }
                    obj_kept[s_idx] = false;
                    continue;
                }
                let data_hash = fnv1a_64(&sec.data);
                if let Some(winner) = seen_comdats.get(key) {
                    match sec.comdat_selection {
                        COMDAT_SELECT_NODUPLICATES => {
                            return Err(format!("Duplicate NODUPLICATES COMDAT `{}` in `{}`", key, obj.name));
                        }
                        COMDAT_SELECT_SAME_SIZE if sec.data.len() != winner.size || sec.bss_size != winner.bss_size => {
                            return Err(format!("COMDAT SAME_SIZE mismatch for `{}` in `{}`", key, obj.name));
                        }
                        COMDAT_SELECT_EXACT_MATCH
                            if sec.data.len() != winner.size || sec.bss_size != winner.bss_size || data_hash != winner.data_hash =>
                        {
                            return Err(format!("COMDAT EXACT_MATCH mismatch for `{}` in `{}`", key, obj.name));
                        }
                        _ => {}
                    }
                    obj_kept[s_idx] = false;
                } else {
                    seen_comdats.insert(key.clone(), ComdatWinner { size: sec.data.len(), bss_size: sec.bss_size, data_hash });
                    for sym in &sec_syms[s_idx] {
                        if sym.binding == ExtSymBinding::Weak || is_weak_odr_symbol(&sym.name) {
                            seen_weak_odr.insert(sym.name.clone());
                        }
                    }
                }
                continue;
            }

            let exported = &sec_syms[s_idx];
            if !exported.is_empty() && exported.iter().all(|s| s.binding == ExtSymBinding::Weak || is_weak_odr_symbol(&s.name)) {
                if exported.iter().all(|s| seen_weak_odr.contains(&s.name)) {
                    obj_kept[s_idx] = false;
                } else {
                    for s in exported {
                        seen_weak_odr.insert(s.name.clone());
                    }
                }
            }
        }

        for (s_idx, sec) in obj.sections.iter().enumerate() {
            if let Some(parent) = sec.comdat_assoc_section {
                obj_kept[s_idx] = obj_kept.get(parent).copied().unwrap_or(false);
            }
        }
        kept_sections.push(obj_kept);
    }

    Ok(kept_sections)
}

/// Resolves global external symbols, enforcing Weak-ODR first-definition-wins deduplication,
/// strong-over-weak replacement, `Common` allocation, and `WeakExternal` fallback.
pub(super) fn resolve_ext_symbols(
    symbol_offsets: &mut HashMap<String, usize>,
    ext_objects: &[ExtObject],
    ext_sec_placed: &[Vec<Option<PlacedSection>>],
    bss_vbase: usize,
    bss_size: &mut usize,
) -> Result<HashMap<String, ResolvedExtSym>, String> {
    let mut table: HashMap<String, ResolvedExtSym> = symbol_offsets
        .iter()
        .map(|(n, &v)| (n.clone(), ResolvedExtSym { vaddr: v, sec_vbase: 0, coff_sec_num: 1, is_weak: is_weak_odr_symbol(n) }))
        .collect();

    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for sym in &obj.symbols {
            if sym.name.is_empty() { continue; }
            match sym.binding {
                ExtSymBinding::Global | ExtSymBinding::Weak => {
                    let (Some(si), Some(placed)) = (sym.section_idx, sym.section_idx.and_then(|i| ext_sec_placed[o_idx][i])) else {
                        continue;
                    };
                    let vaddr = placed.vaddr + (sym.offset as usize);
                    let is_weak = sym.binding == ExtSymBinding::Weak || is_weak_odr_symbol(&sym.name);
                    let entry = ResolvedExtSym { vaddr, sec_vbase: placed.vaddr, coff_sec_num: obj.sections[si].coff_section_number, is_weak };
                    match table.get(&sym.name) {
                        None => { table.insert(sym.name.clone(), entry); symbol_offsets.insert(sym.name.clone(), vaddr); }
                        Some(existing) if existing.is_weak && !is_weak => { table.insert(sym.name.clone(), entry); symbol_offsets.insert(sym.name.clone(), vaddr); }
                        Some(existing) if existing.is_weak || is_weak => {}
                        Some(_) => return Err(format!("Duplicate strong symbol `{}` defined in `{}`", sym.name, obj.name)),
                    }
                }
                ExtSymBinding::Absolute => {
                    table.entry(sym.name.clone()).or_insert(ResolvedExtSym { vaddr: sym.offset as usize, sec_vbase: 0, coff_sec_num: 0, is_weak: false });
                }
                ExtSymBinding::Common if !table.contains_key(&sym.name) => {
                    let c_align = sym.size.clamp(1, 16).next_power_of_two();
                    *bss_size = align_up(*bss_size, c_align);
                    let vaddr = bss_vbase + *bss_size;
                    *bss_size += sym.size.max(1);
                    table.insert(sym.name.clone(), ResolvedExtSym { vaddr, sec_vbase: bss_vbase, coff_sec_num: 0, is_weak: true });
                    symbol_offsets.insert(sym.name.clone(), vaddr);
                }
                _ => {}
            }
        }
    }

    for (o_idx, obj) in ext_objects.iter().enumerate() {
        for sym in &obj.symbols {
            if sym.binding != ExtSymBinding::WeakExternal || table.contains_key(&sym.name) { continue; }
            if let Some(def_sym) = sym.weak_default_sym_idx.and_then(|i| obj.symbols.get(i)) {
                if let Some(&res) = table.get(&def_sym.name) {
                    table.insert(sym.name.clone(), res);
                    symbol_offsets.insert(sym.name.clone(), res.vaddr);
                } else if let (Some(si), Some(placed)) = (def_sym.section_idx, def_sym.section_idx.and_then(|i| ext_sec_placed[o_idx][i])) {
                    let vaddr = placed.vaddr + (def_sym.offset as usize);
                    let res = ResolvedExtSym { vaddr, sec_vbase: placed.vaddr, coff_sec_num: obj.sections[si].coff_section_number, is_weak: true };
                    table.insert(sym.name.clone(), res);
                    symbol_offsets.insert(sym.name.clone(), vaddr);
                }
            }
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rmeta::{mangle_crate_pub_symbol, mangle_mono_symbol};
    use crate::core::{OptLevel, TargetTriple};
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
    use crate::link::ext::reloc_emit::emit_relocatable_object;
    use crate::link::ext::tests::build_gnu_ar;
    use crate::link::ext::{parse_ext_object, ExtInput, ExtLinkOptions};
    use crate::link::StaticLinker;
    use crate::mir::regalloc::RegAllocPlan;

    fn make_obj(name: &str, code: Vec<u8>, relocs: Vec<CodeReloc>) -> ObjectCode {
        ObjectCode { symbol_name: name.into(), code, relocs, strings: vec![], regalloc: RegAllocPlan::default(), data_sections: vec![], ext_relocs: vec![], debug_lines: Vec::new(), frame_unwind: None }
    }

    #[test]
    fn two_crate_weak_odr_dedup_coff_elf_and_rlib_archives() {
        let mono_sym = mangle_mono_symbol(0x1122334455667788, "Vec::<i32>::push");
        assert!(is_weak_odr_symbol(&mono_sym));
        let pub_a = mangle_crate_pub_symbol(0xAAAA_0001, "crate_a", "", "entry_a");
        let pub_b = mangle_crate_pub_symbol(0xBBBB_0002, "crate_b", "", "entry_b");

        for target in [TargetTriple::X86_64Windows, TargetTriple::X86_64Linux, TargetTriple::AArch64Linux] {
            let (call_stub, push1, push2, main_stub) = if target == TargetTriple::AArch64Linux {
                (
                    [0xA9BF_7BFDu32, 0x9400_0000, 0xA8C1_7BFDu32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
                    [0x5280_02A0u32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(), // mov w0, #21; ret
                    [0x5280_0C60u32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(), // mov w0, #99; ret
                    [0xA9BF_7BFDu32, 0x9400_0000, 0xAA00_03F3, 0x9400_0000, 0x0B00_0260, 0xA8C1_7BFDu32, 0xD65F_03C0].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
                )
            } else {
                (
                    vec![0xE8, 0, 0, 0, 0, 0xC3],
                    vec![0xB8, 21, 0, 0, 0, 0xC3],
                    vec![0xB8, 99, 0, 0, 0, 0xC3],
                    vec![0xE8, 0, 0, 0, 0, 0x50, 0xE8, 0, 0, 0, 0, 0x5A, 0x01, 0xD0, 0xC3],
                )
            };
            let call_off = if target == TargetTriple::AArch64Linux { 4 } else { 0 };
            let obj_a = emit_relocatable_object(
                target, "crate_a", 0xAAAA_0001,
                &[
                    make_obj("entry_a", call_stub.clone(), vec![CodeReloc { call_offset: call_off, target: RelocTarget::UserFn(mono_sym.clone()), addr_load_offset: None, aux_addr_load_offset: None }]),
                    make_obj(&mono_sym, push1, vec![]),
                ],
                &[], &[("entry_a".into(), pub_a.clone())],
            ).unwrap();
            let obj_b = emit_relocatable_object(
                target, "crate_b", 0xBBBB_0002,
                &[
                    make_obj("entry_b", call_stub, vec![CodeReloc { call_offset: call_off, target: RelocTarget::UserFn(mono_sym.clone()), addr_load_offset: None, aux_addr_load_offset: None }]),
                    make_obj(&mono_sym, push2, vec![]),
                ],
                &[], &[("entry_b".into(), pub_b.clone())],
            ).unwrap();

            let parsed_a = parse_ext_object("a", &obj_a).unwrap();
            let parsed_b = parse_ext_object("b", &obj_b).unwrap();
            let plan = plan_comdat_and_weak_dedup(&[parsed_a, parsed_b], &HashSet::new()).unwrap();
            assert_eq!(plan.iter().flatten().filter(|&&k| !k).count(), 1);

            let ar_a = build_gnu_ar(&[("crate_a.o", &obj_a, &[pub_a.as_str(), mono_sym.as_str()])]);
            let ar_b = build_gnu_ar(&[("crate_b.o", &obj_b, &[pub_b.as_str(), mono_sym.as_str()])]);
            let (c1, c2) = if target == TargetTriple::AArch64Linux { (4, 12) } else { (0, 6) };
            let main_obj = make_obj("main", main_stub, vec![
                CodeReloc { call_offset: c1, target: RelocTarget::UserFn(pub_a.clone()), addr_load_offset: None, aux_addr_load_offset: None },
                CodeReloc { call_offset: c2, target: RelocTarget::UserFn(pub_b.clone()), addr_load_offset: None, aux_addr_load_offset: None },
            ]);
            let img = StaticLinker::link_standalone_objects_with_ext(
                &[main_obj], &[], 0, target, OptLevel::O0,
                &ExtLinkOptions {
                    inputs: vec![
                        ExtInput::ArchiveBytes { name: "libcrate_a.rlib".into(), bytes: ar_a },
                        ExtInput::ArchiveBytes { name: "libcrate_b.rlib".into(), bytes: ar_b },
                    ],
                    ..Default::default()
                },
            ).unwrap();
            assert!(img.symbol_offsets.contains_key(&mono_sym));
            if target == TargetTriple::AArch64Linux {
                let res = Arm64VerifierVm::execute_at(&img.code, img.entry_offset, 0, 0).unwrap();
                assert_eq!(res, 42);
            }
        }
    }

    #[test]
    fn dedup_rejects_strong_collision_and_dedups_fallback_weak_sections() {
        use super::super::{ExtSection, ExtSectionKind, ExtSymbol};
        let mk_weak_no_comdat = |name: &str, sym: &str| ExtObject {
            name: name.into(), arch: super::super::ExtObjectArch::X86_64,
            sections: vec![ExtSection { name: ".text.weak".into(), kind: ExtSectionKind::Code, data: vec![0xC3], bss_size: 0, align: 1, comdat_key: None, comdat_selection: 0, comdat_assoc_section: None, coff_section_number: 0 }],
            symbols: vec![ExtSymbol { name: sym.into(), section_idx: Some(0), offset: 0, size: 1, binding: ExtSymBinding::Weak, is_func: true, weak_default_sym_idx: None, is_section_sym: false }],
            relocs: vec![],
        };
        let plan = plan_comdat_and_weak_dedup(&[mk_weak_no_comdat("1", "_RM_0001_f"), mk_weak_no_comdat("2", "_RM_0001_f")], &HashSet::new()).unwrap();
        assert_eq!(plan, vec![vec![true], vec![false]]);

        let mk_strong = |name: &str| ExtObject {
            name: name.into(), arch: super::super::ExtObjectArch::X86_64,
            sections: vec![ExtSection { name: ".text".into(), kind: ExtSectionKind::Code, data: vec![0xC3], bss_size: 0, align: 1, comdat_key: None, comdat_selection: 0, comdat_assoc_section: None, coff_section_number: 0 }],
            symbols: vec![ExtSymbol { name: "collide".into(), section_idx: Some(0), offset: 0, size: 1, binding: ExtSymBinding::Global, is_func: true, weak_default_sym_idx: None, is_section_sym: false }],
            relocs: vec![],
        };
        let placed = vec![vec![Some(PlacedSection { in_rw_data: false, in_bss: false, local_offset: 0, vaddr: 0 })], vec![Some(PlacedSection { in_rw_data: false, in_bss: false, local_offset: 16, vaddr: 16 })]];
        let err = resolve_ext_symbols(&mut HashMap::new(), &[mk_strong("a.o"), mk_strong("b.o")], &placed, 0, &mut 0).err().unwrap();
        assert!(err.contains("Duplicate strong symbol"));
    }
}
