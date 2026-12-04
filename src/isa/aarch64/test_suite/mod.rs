//! Unit test suite for `isa::aarch64`.

mod abi_tests;
mod b2_tests;
mod b3_tests;
mod enc_tests;
mod intrinsics_tests;
mod phase_b_tests;

use super::*;
use crate::core::SymbolId;
use crate::mir::MirOptStats;

pub(super) fn make_test_fn(insts: Vec<MirInst>) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "test_fn".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: Vec::new(),
        insts,
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool: Vec::new(),
        ptr_offsets: Vec::new(),
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(), is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    }
}


pub(super) fn link_objects_for_verifier(objs: &[ObjectCode]) -> Vec<u8> {
    let mut offsets = HashMap::new();
    let mut image = Vec::new();
    for obj in objs {
        offsets.insert(obj.symbol_name.clone(), image.len());
        image.extend_from_slice(&obj.code);
    }
    let mut base = 0usize;
    for obj in objs {
        for reloc in &obj.relocs {
            if let RelocTarget::UserFn(ref target_name) = reloc.target {
                let call_site = base + reloc.call_offset;
                let target_off = offsets[target_name];
                let delta = (target_off as isize - call_site as isize) as i32;
                image[call_site..call_site + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
            }
        }
        base += obj.code.len();
    }
    image
}

