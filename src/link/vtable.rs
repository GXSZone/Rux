//! VTable-Base-Relative PIC vtable pool emission for `.rodata`, symbol resolution, and MIR conversion.

use crate::isa::{ObjectCode, RelocTarget};
use crate::link::runtime::align_buf;
use crate::link::LinkVTable;
use crate::mir::MirVTable;
use std::collections::HashMap;

/// Converts `MirModule::vtables` into linker-ready [`LinkVTable`] carriers.
pub(super) fn link_vtables_from_mir(mir_vtables: &[MirVTable]) -> Vec<LinkVTable> {
    mir_vtables
        .iter()
        .map(|vt| LinkVTable {
            symbol_name: vt.symbol_name.clone(),
            concrete_size: vt.concrete_size,
            concrete_align: vt.concrete_align,
            drop_fn: vt.drop_fn.clone(),
            methods: vt.methods.clone(),
        })
        .collect()
}

/// Resolves a user function symbol offset using exact match, monomorphized prefix, and module-stripped fallback.
pub(super) fn resolve_user_fn(
    callee_name: &str,
    objects: &[ObjectCode],
    symbol_offsets: &HashMap<String, usize>,
) -> Option<usize> {
    if let Some(&off) = symbol_offsets.get(callee_name) {
        return Some(off);
    }

    let mono_prefix = format!("{}$mono_", callee_name);
    for obj in objects {
        if obj.symbol_name.starts_with(&mono_prefix) {
            if let Some(&off) = symbol_offsets.get(&obj.symbol_name) {
                return Some(off);
            }
        }
    }

    let short_name = callee_name.rsplit("::").next().unwrap_or(callee_name);
    if let Some(&off) = symbol_offsets.get(short_name) {
        return Some(off);
    }
    let short_mono = format!("{}$mono_", short_name);
    for obj in objects {
        if obj.symbol_name.starts_with(&short_mono) {
            if let Some(&off) = symbol_offsets.get(&obj.symbol_name) {
                return Some(off);
            }
        }
    }
    for obj in objects {
        let obj_short = obj
            .symbol_name
            .rsplit("::")
            .next()
            .unwrap_or(obj.symbol_name.as_str());
        if obj_short == short_name || obj_short.starts_with(&short_mono) {
            if let Some(&off) = symbol_offsets.get(&obj.symbol_name) {
                return Some(off);
            }
        }
    }

    None
}

/// Appends 8-byte-aligned VTable-Base-Relative PIC vtables into `code` (`.rodata`),
/// appending zero bytes when `vtables` is empty or all vtables are unreachable under O2 GC.
/// When `enable_icf` is true, identical resolved vtables share a single `.rodata` entry.
pub(super) fn append_vtable_pool(
    code: &mut Vec<u8>,
    vtables: &[LinkVTable],
    objects: &[ObjectCode],
    emitted_offsets: &[Option<usize>],
    enable_icf: bool,
    prune_dead_vtables: bool,
    symbol_offsets: &mut HashMap<String, usize>,
) -> Result<Vec<Option<usize>>, String> {
    if vtables.is_empty() {
        return Ok(Vec::new());
    }

    let live_vtables: Vec<bool> = if prune_dead_vtables {
        let mut live = vec![false; vtables.len()];
        for (obj_idx, obj) in objects.iter().enumerate() {
            if emitted_offsets.get(obj_idx).copied().flatten().is_none() {
                continue;
            }
            for reloc in &obj.relocs {
                if let RelocTarget::VTableAddr { vtable_idx } = reloc.target {
                    if let Some(slot) = live.get_mut(vtable_idx as usize) {
                        *slot = true;
                    }
                }
            }
        }
        live
    } else {
        vec![true; vtables.len()]
    };

    let mut offsets: Vec<Option<usize>> = Vec::with_capacity(vtables.len());
    let mut dedup: HashMap<(u64, u64, Option<usize>, Vec<usize>), usize> = HashMap::new();

    for (idx, vt) in vtables.iter().enumerate() {
        if !live_vtables[idx] {
            offsets.push(None);
            continue;
        }

        let drop_off = match &vt.drop_fn {
            Some(fn_name) => Some(resolve_user_fn(fn_name, objects, symbol_offsets).ok_or_else(
                || {
                    format!(
                        "Undefined vtable drop function `{}` in vtable `{}`",
                        fn_name, vt.symbol_name
                    )
                },
            )?),
            None => None,
        };

        let mut method_offs = Vec::with_capacity(vt.methods.len());
        for method_name in &vt.methods {
            let method_off = resolve_user_fn(method_name, objects, symbol_offsets).ok_or_else(
                || {
                    format!(
                        "Undefined vtable method `{}` in vtable `{}`",
                        method_name, vt.symbol_name
                    )
                },
            )?;
            method_offs.push(method_off);
        }

        if enable_icf {
            let key = (vt.concrete_size, vt.concrete_align, drop_off, method_offs.clone());
            if let Some(&shared_off) = dedup.get(&key) {
                if !vt.symbol_name.is_empty() {
                    symbol_offsets
                        .entry(vt.symbol_name.clone())
                        .or_insert(shared_off);
                }
                offsets.push(Some(shared_off));
                continue;
            }
        }

        align_buf(code, 8);
        let vtable_off = code.len();
        debug_assert_eq!(vtable_off % 8, 0);

        code.extend_from_slice(&vt.concrete_size.to_le_bytes());
        code.extend_from_slice(&vt.concrete_align.to_le_bytes());

        let drop_rel: i64 = match drop_off {
            Some(off) => (off as i64) - (vtable_off as i64),
            None => 0,
        };
        code.extend_from_slice(&drop_rel.to_le_bytes());

        for &method_off in &method_offs {
            let method_rel = (method_off as i64) - (vtable_off as i64);
            code.extend_from_slice(&method_rel.to_le_bytes());
        }

        if enable_icf {
            let key = (vt.concrete_size, vt.concrete_align, drop_off, method_offs);
            dedup.insert(key, vtable_off);
        }
        if !vt.symbol_name.is_empty() {
            symbol_offsets
                .entry(vt.symbol_name.clone())
                .or_insert(vtable_off);
        }
        offsets.push(Some(vtable_off));
    }
    Ok(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{OptLevel, TargetTriple};
    use crate::isa::aarch64::Arm64VerifierVm;
    use crate::isa::{CodeReloc, RelocTarget};
    use crate::link::StaticLinker;
    use crate::mir::regalloc::RegAllocPlan;

    #[test]
    fn test_static_linker_emits_and_patches_pic_vtable_for_arm64_vm() {
        // Object 0: `main` loads vtable[0] address via ADR (patched by StaticLinker) into x0,
        // reads size_of (offset +0) and method_0_rel (offset +24), resolves method_0 = vtable + rel,
        // calls `blr x1`, and returns the result (`42`).
        let main_code: Vec<u8> = [
            0x00u32,    // +0x00: placeholder ADR x0, #0 -> patched to vtable_off
            0xD503_201F, // +0x04: NOP (ADRP+ADD fallback slot)
            0xF940_0002, // +0x08: LDR x2, [x0, #0]   (concrete_size = 16)
            0xF940_0C01, // +0x0C: LDR x1, [x0, #24]  (method_0_rel)
            0x8B00_0021, // +0x10: ADD x1, x1, x0     (PIC: method_0 = vtable_base + rel)
            0xA9BF_7BFD, // +0x14: STP x29, x30, [sp, #-16]!
            0xD63F_0020, // +0x18: BLR x1
            0xA8C1_7BFD, // +0x1C: LDP x29, x30, [sp], #16
            0x8B02_0000, // +0x20: ADD x0, x0, x2     (26 + 16 = 42)
            0xD65F_03C0, // +0x24: RET
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

        // Object 1: `impl_method` (unreferenced directly; kept alive by O2 GC via vtable[0]).
        let method_code: Vec<u8> = [
            0x5280_0340u32, // MOV w0, #26
            0xD65F_03C0,    // RET
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

        let objects = vec![
            ObjectCode {
                symbol_name: "main".to_string(),
                code: main_code,
                relocs: vec![CodeReloc {
                    call_offset: 0,
                    target: RelocTarget::VTableAddr { vtable_idx: 0 },
                    addr_load_offset: Some(0),
                    aux_addr_load_offset: None,
                }],
                strings: Vec::new(),
                regalloc: RegAllocPlan::default(),
                data_sections: Vec::new(),
                ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
            },
            ObjectCode {
                symbol_name: "Impl::method".to_string(),
                code: method_code,
                relocs: Vec::new(),
                strings: Vec::new(),
                regalloc: RegAllocPlan::default(),
                data_sections: Vec::new(),
                ext_relocs: Vec::new(), debug_lines: Vec::new(), frame_unwind: None,
            },
        ];

        let vtables = vec![LinkVTable {
            symbol_name: "__vtable_Impl_for_Trait".to_string(),
            concrete_size: 16,
            concrete_align: 8,
            drop_fn: None,
            methods: vec!["Impl::method".to_string()],
        }];

        let img = StaticLinker::link_standalone_objects_with_vtables(
            &objects,
            &vtables,
            0,
            TargetTriple::AArch64Linux,
            OptLevel::O2,
        )
        .expect("vtable link must succeed");

        // Verify `.rodata` layout: `[size(u64)=16, align(u64)=8, drop_rel(i64)=0, m0_rel(i64)]`
        let vt_off = img.symbol_offsets["__vtable_Impl_for_Trait"];
        assert_eq!(vt_off % 8, 0);
        let size = u64::from_le_bytes(img.code[vt_off..vt_off + 8].try_into().unwrap());
        let align = u64::from_le_bytes(img.code[vt_off + 8..vt_off + 16].try_into().unwrap());
        let drop_rel = i64::from_le_bytes(img.code[vt_off + 16..vt_off + 24].try_into().unwrap());
        let m0_rel = i64::from_le_bytes(img.code[vt_off + 24..vt_off + 32].try_into().unwrap());
        assert_eq!(size, 16);
        assert_eq!(align, 8);
        assert_eq!(drop_rel, 0);
        assert_eq!((vt_off as i64) + m0_rel, img.symbol_offsets["Impl::method"] as i64);

        let ret = Arm64VerifierVm::execute_at(&img.code, img.entry_offset, 0, 0)
            .expect("Arm64VerifierVm execution failed");
        assert_eq!(ret, 42);
    }
}
