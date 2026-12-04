//! Unit test suite for `isa::x86_64`.

mod abi_tests;
mod b2_tests;
mod b3_tests;
mod enc_tests;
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


pub(super) fn imm64(dst: u16, val: i64) -> MirInst {
    let u = val as u64;
    MirInst::LoadImm64 {
        dst,
        lo: u as u32,
        hi: (u >> 32) as u32,
    }
}

