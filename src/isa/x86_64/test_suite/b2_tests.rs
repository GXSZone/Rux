use super::super::*;
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, MirOptStats};

fn make_fn(
    name: &str,
    agg_slots: usize,
    callees: Vec<String>,
    call_args_pool: Vec<CallArgEntry>,
    insts: Vec<MirInst>,
) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
        agg_slots,
        strings: Vec::new(),
        callees,
        float_consts: Vec::new(),
        inline_asms: Vec::new(),
        call_args_pool,
        ptr_offsets: Vec::new(),
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    }
}

#[test]
fn test_x64_fn_addr_and_call_indirect_encoding_win64_and_sysv64() {
    let caller = make_fn(
        "caller",
        4,
        vec!["target_fn".to_string()],
        vec![
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
            CallArgEntry::new(2, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
        ],
        vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::LoadImm64 { dst: 1, lo: 7, hi: 1 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 2,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::FnAddr {
                dst_slot: 0,
                fn_idx: 0,
            },
            MirInst::CallIndirect {
                dst: 3,
                fn_ptr_slot: 0,
                arg_start: 0,
                arg_count: 4,
                ret_flags: CallArgEntry::IS_WIDE64,
            },
            MirInst::Ret { src: 3 },
        ],
    );

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&caller, abi, o2);
            assert!(obj.regalloc.has_calls);
            assert!(obj.regalloc.is_wide_vreg(3));
            assert_eq!(obj.regalloc.vreg_float_kind(2), Some(true));

            // Expect one `RelocTarget::UserFnAddr` pointing to a 7-byte `lea rax, [rip + 0]`.
            assert_eq!(obj.relocs.len(), 1);
            let rel = &obj.relocs[0];
            assert_eq!(
                rel.target,
                RelocTarget::UserFnAddr {
                    fn_name: "target_fn".to_string()
                }
            );
            let lea_off = rel.addr_load_offset.expect("addr_load_offset must be set");
            assert_eq!(
                &obj.code[lea_off..lea_off + 7],
                &[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]
            );

            // Expect `call rax` (`FF D0`) for `CallIndirect`.
            assert!(
                obj.code.windows(2).any(|w| w == [0xFF, 0xD0]),
                "expected `call rax` (`FF D0`) in x86_64 codegen for {:?} o2={}",
                abi,
                o2
            );
        }
    }
}

#[test]
fn test_x64_call_indirect_stack_spill_args_win64_and_sysv64() {
    let mut pool = Vec::new();
    let mut insts = Vec::new();
    for i in 0..8u16 {
        insts.push(MirInst::LoadImm {
            dst: i,
            imm: (i as i32) + 1,
        });
        pool.push(CallArgEntry::new(i, 0, CallArgEntry::KIND_GP32));
    }
    insts.push(MirInst::FnAddr {
        dst_slot: 0,
        fn_idx: 0,
    });
    insts.push(MirInst::CallIndirect {
        dst: 8,
        fn_ptr_slot: 0,
        arg_start: 0,
        arg_count: 8,
        ret_flags: CallArgEntry::IS_FP,
    });
    insts.push(MirInst::Ret { src: 8 });

    let caller = make_fn("spill_caller", 2, vec!["many_args".to_string()], pool, insts);
    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&caller, abi, o2);
            assert!(obj.regalloc.has_calls);
            assert_eq!(obj.regalloc.vreg_float_kind(8), Some(false));
            assert!(obj.code.windows(2).any(|w| w == [0xFF, 0xD0]));
        }
    }
}

#[test]
fn test_x64_call_indirect_9_fp_args_and_sret_deref_encoding() {
    let mut pool = Vec::new();
    let mut insts = Vec::new();
    let mut consts = Vec::new();
    for i in 0..9u16 {
        consts.push((1.25 + i as f64).to_bits());
        insts.push(MirInst::FloatOp(MirFloatOp::LoadConst {
            dst: i,
            pool_idx: i as u32,
            is_f64: true,
        }));
        pool.push(CallArgEntry::new(
            i,
            CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
            CallArgEntry::KIND_F64,
        ));
    }
    pool.push(CallArgEntry::new(
        2,
        CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
        CallArgEntry::KIND_PTR,
    ));
    insts.push(MirInst::FnAddr {
        dst_slot: 0,
        fn_idx: 0,
    });
    insts.push(MirInst::CallIndirect {
        dst: 9,
        fn_ptr_slot: 0,
        arg_start: 0,
        arg_count: 10,
        ret_flags: CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64,
    });
    insts.push(MirInst::Ret { src: 9 });

    let caller = MirFunction {
        name_sym: SymbolId(0),
        symbol_name: "fp_sret_caller".to_string(),
        agg_slots: 4,
        strings: Vec::new(),
        callees: vec!["fp_target".to_string()],
        float_consts: consts,
        inline_asms: Vec::new(),
        call_args_pool: pool,
        ptr_offsets: Vec::new(),
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    };

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&caller, abi, o2);
            assert!(obj.regalloc.has_calls);
            assert_eq!(obj.regalloc.vreg_float_kind(9), Some(true));
            assert!(obj.code.windows(2).any(|w| w == [0xFF, 0xD0]));
        }
    }
}
