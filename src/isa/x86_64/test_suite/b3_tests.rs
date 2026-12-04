use super::super::*;
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, MirOptStats};

fn make_fn(
    name: &str,
    agg_slots: usize,
    callees: Vec<String>,
    call_args_pool: Vec<CallArgEntry>,
    float_consts: Vec<u64>,
    insts: Vec<MirInst>,
) -> MirFunction {
    MirFunction {
        name_sym: SymbolId(0),
        symbol_name: name.to_string(),
        agg_slots,
        strings: Vec::new(),
        callees,
        float_consts,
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
fn test_x64_vtable_addr_and_load_method_encoding_small_and_large_slots() {
    // Tests `VTableAddr` (`lea rax, [rip + disp32]`) and `VTableLoadMethod` for both
    // disp8 (`method_slot = 1`, offset 32 <= 127) and disp32 (`method_slot = 20`, offset 184 > 127).
    let caller = make_fn(
        "vt_caller",
        6,
        vec![],
        vec![CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32)],
        vec![],
        vec![
            MirInst::VTableAddr {
                dst_slot: 0,
                vtable_idx: 2,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 2,
                vtable_ptr_slot: 0,
                method_slot: 1,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 4,
                vtable_ptr_slot: 0,
                method_slot: 20,
            },
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::CallIndirect {
                dst: 1,
                fn_ptr_slot: 4,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            },
            MirInst::Ret { src: 1 },
        ],
    );

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj = emit_object(&caller, abi, o2);
            assert!(obj.regalloc.has_calls);
            assert_eq!(obj.relocs.len(), 1);
            assert_eq!(obj.relocs[0].target, RelocTarget::VTableAddr { vtable_idx: 2 });
            let lea_off = obj.relocs[0]
                .addr_load_offset
                .expect("VTableAddr must record addr_load_offset");
            assert_eq!(
                &obj.code[lea_off..lea_off + 7],
                &[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00]
            );
            // Verify disp8 `[rcx + 32]` (`48 8B 41 20`) + `add rax, rcx` (`48 01 C8`).
            assert!(
                obj.code
                    .windows(7)
                    .any(|w| w == [0x48, 0x8B, 0x41, 32, 0x48, 0x01, 0xC8]),
                "missing disp8 VTableLoadMethod sequence ({:?}, o2={})",
                abi,
                o2
            );
            // Verify disp32 `[rcx + 184]` (`48 8B 81 B8 00 00 00`) + `add rax, rcx` (`48 01 C8`).
            assert!(
                obj.code
                    .windows(10)
                    .any(|w| w == [0x48, 0x8B, 0x81, 184, 0, 0, 0, 0x48, 0x01, 0xC8]),
                "missing disp32 VTableLoadMethod sequence ({:?}, o2={})",
                abi,
                o2
            );
            // Verify `call rax` (`FF D0`).
            assert!(obj.code.windows(2).any(|w| w == [0xFF, 0xD0]));
        }
    }
}

#[test]
fn test_x64_16b_dyn_trait_aggregate_param_sret_and_call_indirect_abi() {
    // Models a 16B `&dyn Trait` fat pointer (`slots 0..2 = data_ptr`, `slots 2..4 = vtable_ptr`):
    // 1. Calls a helper `make_dyn` passing an SRET destination for a 16B `&dyn Trait` (4 slots).
    // 2. Passes the returned 16B `&dyn Trait` by pointer (`IS_PTR`) to `dispatch_dyn` alongside
    //    `i32` + `f64` + `i64` args, and returns an `i64` via `CallIndirect`.
    let mut make_dyn_callee = make_fn(
        "make_dyn",
        6,
        vec![],
        vec![],
        vec![],
        vec![
            // param 0 = &concrete_val, param 1 = SRET out (&mut [u32; 4])
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 2,
                param_idx: 1,
            }),
            MirInst::VTableAddr {
                dst_slot: 4,
                vtable_idx: 0,
            },
            // Write [data_ptr (0..2), vtable_ptr (4..6)] into SRET destination (4 slots).
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 2,
                src_slot: 0,
                slot_count: 2,
            }),
            MirInst::PtrOp(MirPtrOp::OffsetBytes {
                spec_idx: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 2,
                src_slot: 4,
                slot_count: 2,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::Ret { src: 0 },
        ],
    );
    make_dyn_callee.ptr_offsets.push(crate::mir::MirPtrOffsetSpec {
        dst_ptr_slot: 2,
        src_ptr_slot: 2,
        static_bytes: 8,
        elem_bytes: 0,
    });

    let mut dispatch_fn = make_fn(
        "dispatch_dyn",
        8,
        vec![],
        vec![
            // Implicit self `data_ptr` (deref from fat_ptr[0..2]), scale: i32, bias: f64, extra: i64
            CallArgEntry::new(2, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
        ],
        vec![],
        vec![
            // param 0 = &dyn Trait (16B fat pointer)
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 4,
            }),
            MirInst::LoadParam { dst: 0, param_idx: 1 },
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 1,
                param_idx: 2,
                is_f64: true,
            }),
            MirInst::LoadParam64 { dst: 2, param_idx: 3 },
            // vtable_ptr sits in slots 4..6; load method 1 into slots 6..8.
            MirInst::VTableLoadMethod {
                dst_fn_slot: 6,
                vtable_ptr_slot: 4,
                method_slot: 1,
            },
            MirInst::CallIndirect {
                dst: 3,
                fn_ptr_slot: 6,
                arg_start: 0,
                arg_count: 4,
                ret_flags: CallArgEntry::IS_WIDE64,
            },
            MirInst::Ret { src: 3 },
        ],
    );
    dispatch_fn.agg_slots = 8;

    let mut caller = make_fn(
        "dyn_caller",
        8,
        vec!["make_dyn".to_string(), "dispatch_dyn".to_string()],
        vec![
            // Call 0: make_dyn(&concrete@0, &sret_fat@2)
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            // Call 1: dispatch_dyn(&fat@2, 3i32, 2.5f64, 100i64)
            CallArgEntry::new(2, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
        ],
        vec![2.5f64.to_bits()],
        vec![
            MirInst::LoadImm { dst: 0, imm: 3 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::LoadImm64 {
                dst: 2,
                lo: 100,
                hi: 0,
            },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::Call {
                dst: 3,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            MirInst::Call {
                dst: 4,
                callee_idx: 1,
                arg_start: 2,
                arg_count: 4,
                ret_flags: CallArgEntry::IS_WIDE64,
            },
            MirInst::Ret { src: 4 },
        ],
    );
    caller.agg_slots = 8;

    for abi in [AbiKind::Win64, AbiKind::SysV64] {
        for o2 in [false, true] {
            let obj_mk = emit_object(&make_dyn_callee, abi, o2);
            let obj_dp = emit_object(&dispatch_fn, abi, o2);
            let obj_caller = emit_object(&caller, abi, o2);
            assert_eq!(obj_mk.relocs.len(), 1);
            assert_eq!(obj_mk.relocs[0].target, RelocTarget::VTableAddr { vtable_idx: 0 });
            assert!(obj_dp.regalloc.has_calls);
            assert!(obj_dp.regalloc.is_wide_vreg(3));
            assert!(obj_dp.code.windows(2).any(|w| w == [0xFF, 0xD0]));
            assert!(obj_caller.regalloc.has_calls);
            assert!(obj_caller.regalloc.is_wide_vreg(4));
        }
    }
}
