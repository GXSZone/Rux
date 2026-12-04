use super::super::*;
use crate::core::SymbolId;
use crate::mir::{CallArgEntry, FloatCvtKind, MirFloatOp, MirOptStats, MirPtrOffsetSpec};

fn make_fn(
    name: &str,
    agg_slots: usize,
    callees: Vec<String>,
    call_args_pool: Vec<CallArgEntry>,
    float_consts: Vec<u64>,
    ptr_offsets: Vec<MirPtrOffsetSpec>,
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
        ptr_offsets,
        insts,
        opt_stats: MirOptStats::default(),
        inline_hint: Default::default(),
        is_cold: false,
        c_abi_sig_idx: None, export_symbol: None, c_call_metas: Vec::new(), debug_meta: None,
    }
}

fn link_a64_objects_with_vtables_for_vm(
    objs: &[ObjectCode],
    vtables: &[(&str, u64, u64, &[&str])],
) -> Vec<u8> {
    let mut offsets = HashMap::new();
    let mut image = Vec::new();
    for obj in objs {
        while image.len() % 4 != 0 {
            image.push(0);
        }
        offsets.insert(obj.symbol_name.clone(), image.len());
        image.extend_from_slice(&obj.code);
    }

    let mut float_offs = HashMap::new();
    for obj in objs {
        for reloc in &obj.relocs {
            if let RelocTarget::FloatConst { bits, is_f64 } = reloc.target {
                float_offs.entry((bits, is_f64)).or_insert_with(|| {
                    while image.len() % 8 != 0 {
                        image.push(0);
                    }
                    let off = image.len();
                    if is_f64 {
                        image.extend_from_slice(&bits.to_le_bytes());
                    } else {
                        image.extend_from_slice(&(bits as u32).to_le_bytes());
                        image.extend_from_slice(&[0u8; 4]);
                    }
                    off
                });
            }
        }
    }

    let mut vt_offs = Vec::with_capacity(vtables.len());
    for &(sym, size, align, methods) in vtables {
        while image.len() % 8 != 0 {
            image.push(0);
        }
        let vt_off = image.len();
        image.extend_from_slice(&size.to_le_bytes());
        image.extend_from_slice(&align.to_le_bytes());
        image.extend_from_slice(&0i64.to_le_bytes()); // drop_rel = 0
        for &m in methods {
            let m_off = offsets[m];
            let rel = (m_off as i64) - (vt_off as i64);
            image.extend_from_slice(&rel.to_le_bytes());
        }
        offsets.insert(sym.to_string(), vt_off);
        vt_offs.push(vt_off);
    }

    let mut base = 0usize;
    for obj in objs {
        while base % 4 != 0 {
            base += 1;
        }
        for reloc in &obj.relocs {
            match &reloc.target {
                RelocTarget::UserFn(target_name) => {
                    let call_site = base + reloc.call_offset;
                    let target_off = offsets[target_name];
                    let delta = (target_off as isize - call_site as isize) as i32;
                    image[call_site..call_site + 4].copy_from_slice(&enc_bl(delta).to_le_bytes());
                }
                RelocTarget::VTableAddr { vtable_idx } => {
                    let load_pos = base + reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    let target_off = vt_offs[*vtable_idx as usize];
                    let orig = u32::from_le_bytes([
                        image[load_pos],
                        image[load_pos + 1],
                        image[load_pos + 2],
                        image[load_pos + 3],
                    ]);
                    let rd = (orig & 0x1F) as u8;
                    let delta = (target_off as isize - load_pos as isize) as i32;
                    image[load_pos..load_pos + 4]
                        .copy_from_slice(&enc_adr_x(rd, delta).to_le_bytes());
                }
                RelocTarget::FloatConst { bits, is_f64 } => {
                    let load_pos = base + reloc.addr_load_offset.unwrap_or(reloc.call_offset);
                    let target_off = float_offs[&(*bits, *is_f64)];
                    let orig = u32::from_le_bytes([
                        image[load_pos],
                        image[load_pos + 1],
                        image[load_pos + 2],
                        image[load_pos + 3],
                    ]);
                    let rd = (orig & 0x1F) as u8;
                    let delta = (target_off as isize - load_pos as isize) as i32;
                    image[load_pos..load_pos + 4]
                        .copy_from_slice(&enc_adr_x(rd, delta).to_le_bytes());
                }
                _ => {}
            }
        }
        base += obj.code.len();
    }
    image
}

#[test]
fn test_a64_vtable_addr_and_load_method_encoding_incl_large_slot_and_leaf() {
    // Leaf function using `VTableAddr` + `VTableLoadMethod` (both small slot 1 and large slot 5000 > 32760)
    // alongside live GP vregs to verify `LEAF_POOL` (`x9`) is never clobbered.
    let leaf = make_fn(
        "leaf_vt",
        6,
        vec![],
        vec![],
        vec![],
        vec![],
        vec![
            MirInst::LoadImm { dst: 0, imm: 10 },
            MirInst::LoadImm { dst: 1, imm: 20 },
            MirInst::LoadImm { dst: 2, imm: 30 },
            MirInst::VTableAddr {
                dst_slot: 0,
                vtable_idx: 1,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 2,
                vtable_ptr_slot: 0,
                method_slot: 1,
            },
            MirInst::VTableLoadMethod {
                dst_fn_slot: 4,
                vtable_ptr_slot: 0,
                method_slot: 5000, // byte_off = 24 + 40000 = 40024 > 32760
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 3,
                lhs: 0,
                rhs: 1,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 3,
                rhs: 2,
            },
            MirInst::Ret { src: 4 },
        ],
    );

    for o2 in [false, true] {
        let obj = emit_object(&leaf, o2);
        assert!(!obj.regalloc.has_calls);
        assert_eq!(obj.relocs.len(), 1);
        assert_eq!(obj.relocs[0].target, RelocTarget::VTableAddr { vtable_idx: 1 });
        let adr_off = obj.relocs[0].addr_load_offset.unwrap();
        let w0 = u32::from_le_bytes(obj.code[adr_off..adr_off + 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(obj.code[adr_off + 4..adr_off + 8].try_into().unwrap());
        assert_eq!(w0, enc_adr_x(SCRATCH2, 0));
        assert_eq!(w1, 0xD503_201F); // nop
        // Large offset uses `add x16, vt_reg, x16` (`enc_add_x_lsl(16, 17, 16, 0)` in leaf).
        let expected_add = enc_add_x_lsl(SCRATCH0, SCRATCH1, SCRATCH0, 0);
        assert!(
            obj.code
                .chunks_exact(4)
                .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == expected_add),
            "expected large-offset `add x16, x17, x16` in leaf function (o2={})",
            o2
        );
    }
}

#[test]
fn test_a64_polymorphic_dyn_trait_multi_impl_multi_method_vm_o0_and_o2() {
    // Concrete type 0: `Rect { w: i32, h: i32 }` (8B)
    // - method 0: `Rect::area(&self, scale: i32) -> i32 = (w * h) * scale`
    // - method 1: `Rect::bonus(&self, bias: f64, extra: i64) -> i64 = (w + h) as i64 + trunc(bias) + extra`
    let rect_area = make_fn(
        "Rect::area",
        2,
        vec![],
        vec![],
        vec![],
        vec![],
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::LoadParam { dst: 0, param_idx: 1 },
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 1,
                ptr_slot: 0,
                byte_offset: 0,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 2,
                ptr_slot: 0,
                byte_offset: 4,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: 3,
                lhs: 1,
                rhs: 2,
            },
            MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: 4,
                lhs: 3,
                rhs: 0,
            },
            MirInst::Ret { src: 4 },
        ],
    );

    let rect_bonus = make_fn(
        "Rect::bonus",
        2,
        vec![],
        vec![],
        vec![],
        vec![],
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 0,
                param_idx: 1,
                is_f64: true,
            }),
            MirInst::LoadParam64 { dst: 1, param_idx: 2 },
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 2,
                ptr_slot: 0,
                byte_offset: 0,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 3,
                ptr_slot: 0,
                byte_offset: 4,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 2,
                rhs: 3,
            },
            MirInst::IntCvt {
                dst: 5,
                src: 4,
                src_bits: 32,
                dst_bits: 64,
                signed: true,
            },
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI64,
                dst: 6,
                src: 0,
            }),
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 7,
                lhs: 5,
                rhs: 6,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 8,
                lhs: 7,
                rhs: 1,
            },
            MirInst::Ret { src: 8 },
        ],
    );

    // Concrete type 1: `Weighted { val: i32, pad: i32, weight: i64 }` (16B)
    // - method 0: `Weighted::area(&self, scale: i32) -> i32 = val + scale * 10`
    // - method 1: `Weighted::bonus(&self, bias: f64, extra: i64) -> i64 = weight + trunc(bias) * 2 + extra`
    let weighted_area = make_fn(
        "Weighted::area",
        2,
        vec![],
        vec![],
        vec![],
        vec![],
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::LoadParam { dst: 0, param_idx: 1 },
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 1,
                ptr_slot: 0,
                byte_offset: 0,
                width_bytes: 4,
                signed: true,
            }),
            MirInst::LoadImm { dst: 2, imm: 10 },
            MirInst::BinOp {
                op: BinaryOp::Mul,
                dst: 3,
                lhs: 0,
                rhs: 2,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 4,
                lhs: 1,
                rhs: 3,
            },
            MirInst::Ret { src: 4 },
        ],
    );

    let weighted_bonus = make_fn(
        "Weighted::bonus",
        2,
        vec![],
        vec![],
        vec![],
        vec![],
        vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::FloatOp(MirFloatOp::LoadParam {
                dst: 0,
                param_idx: 1,
                is_f64: true,
            }),
            MirInst::LoadParam64 { dst: 1, param_idx: 2 },
            MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst: 2,
                ptr_slot: 0,
                byte_offset: 8,
                width_bytes: 8,
                signed: true,
            }),
            MirInst::FloatOp(MirFloatOp::Cvt {
                kind: FloatCvtKind::F64ToI64,
                dst: 3,
                src: 0,
            }),
            MirInst::LoadImm64 { dst: 4, lo: 2, hi: 0 },
            MirInst::BinOp64 {
                op: BinaryOp::Mul,
                dst: 5,
                lhs: 3,
                rhs: 4,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 6,
                lhs: 2,
                rhs: 5,
            },
            MirInst::BinOp64 {
                op: BinaryOp::Add,
                dst: 7,
                lhs: 6,
                rhs: 1,
            },
            MirInst::Ret { src: 7 },
        ],
    );

    // Helper returning a 16B `&dyn Shape` fat pointer via SRET:
    // `make_dyn_rect(data: *const Rect, sret_out: &mut [u32; 4])`
    let make_dyn_rect = make_fn(
        "make_dyn_rect",
        6,
        vec![],
        vec![],
        vec![],
        vec![MirPtrOffsetSpec {
            dst_ptr_slot: 2,
            src_ptr_slot: 2,
            static_bytes: 8,
            elem_bytes: 0,
        }],
        vec![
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

    // Polymorphic dispatcher taking a 16B `&dyn Shape` fat pointer + `(scale: i32, bias: f64, extra: i64)`
    // and calling both method_0 (`area`) and method_1 (`bonus`) via `VTableLoadMethod` + `CallIndirect`.
    let dispatch = make_fn(
        "dispatch_shape",
        8,
        vec![],
        vec![
            // Call 0 args (0..2): (data_ptr, scale)
            CallArgEntry::new(2, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            // Call 1 args (2..5): (data_ptr, bias, extra)
            CallArgEntry::new(2, CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF, CallArgEntry::KIND_PTR),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
        ],
        vec![],
        vec![],
        vec![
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
            // Method 0: area(scale) -> i32
            MirInst::VTableLoadMethod {
                dst_fn_slot: 6,
                vtable_ptr_slot: 4,
                method_slot: 0,
            },
            MirInst::CallIndirect {
                dst: 3,
                fn_ptr_slot: 6,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            // Method 1: bonus(bias, extra) -> i64
            MirInst::VTableLoadMethod {
                dst_fn_slot: 6,
                vtable_ptr_slot: 4,
                method_slot: 1,
            },
            MirInst::CallIndirect {
                dst: 4,
                fn_ptr_slot: 6,
                arg_start: 2,
                arg_count: 3,
                ret_flags: CallArgEntry::IS_WIDE64,
            },
            MirInst::IntCvt {
                dst: 5,
                src: 4,
                src_bits: 64,
                dst_bits: 32,
                signed: true,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 6,
                lhs: 3,
                rhs: 5,
            },
            MirInst::Ret { src: 6 },
        ],
    );

    // Main constructs Rect(3, 4) -> SRET 16B &dyn Shape via `make_dyn_rect`,
    // constructs Weighted(5, weight=100) -> inline 16B &dyn Shape,
    // dispatches both via `dispatch_shape`, and sums the results:
    // - Rect(3, 4): area(scale=2) = 3*4*2 = 24; bonus(bias=7.5, extra=10) = 7+7+10 = 24 => 48.
    // - Weighted(5, 100): area(scale=2) = 5+20 = 25; bonus(bias=7.5, extra=10) = 100+14+10 = 124 => 149.
    // - Total = 48 + 149 = 197.
    let main_fn = make_fn(
        "main",
        16,
        vec!["make_dyn_rect".to_string(), "dispatch_shape".to_string()],
        vec![
            // Call 0: make_dyn_rect(&rect@0, &fat_rect@6)
            CallArgEntry::new(0, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(6, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            // Call 1: dispatch_shape(&fat_rect@6, 2, 7.5, 10)
            CallArgEntry::new(6, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
            // Call 2: dispatch_shape(&fat_weighted@10, 2, 7.5, 10)
            CallArgEntry::new(10, CallArgEntry::IS_PTR, CallArgEntry::KIND_PTR),
            CallArgEntry::new(0, 0, CallArgEntry::KIND_GP32),
            CallArgEntry::new(1, CallArgEntry::IS_FP | CallArgEntry::IS_WIDE64, CallArgEntry::KIND_F64),
            CallArgEntry::new(2, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
        ],
        vec![7.5f64.to_bits()],
        vec![],
        vec![
            // Initialize Rect(3, 4) at agg_slots[0..2]
            MirInst::LoadImm { dst: 10, imm: 3 },
            MirInst::LoadImm { dst: 11, imm: 4 },
            MirInst::StackStore {
                base_slot: 0,
                index_reg: 0,
                has_index: false,
                src: 10,
            },
            MirInst::StackStore {
                base_slot: 1,
                index_reg: 0,
                has_index: false,
                src: 11,
            },
            // Initialize Weighted(5, 0, 100) at agg_slots[2..6]
            MirInst::LoadImm { dst: 12, imm: 5 },
            MirInst::LoadImm64 {
                dst: 13,
                lo: 100,
                hi: 0,
            },
            MirInst::StackStore {
                base_slot: 2,
                index_reg: 0,
                has_index: false,
                src: 12,
            },
            MirInst::StackStore64 {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 13,
            },
            // Build 16B &dyn Shape for Rect at agg_slots[6..10] via SRET call
            MirInst::Call {
                dst: 14,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 2,
                ret_flags: 0,
            },
            // Build 16B &dyn Shape for Weighted at agg_slots[10..14] directly
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 10,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::VTableAddr {
                dst_slot: 12,
                vtable_idx: 1,
            },
            // Shared args: scale=2, bias=7.5, extra=10
            MirInst::LoadImm { dst: 0, imm: 2 },
            MirInst::FloatOp(MirFloatOp::LoadConst {
                dst: 1,
                pool_idx: 0,
                is_f64: true,
            }),
            MirInst::LoadImm64 {
                dst: 2,
                lo: 10,
                hi: 0,
            },
            // Dispatch Rect
            MirInst::Call {
                dst: 15,
                callee_idx: 1,
                arg_start: 2,
                arg_count: 4,
                ret_flags: 0,
            },
            // Dispatch Weighted
            MirInst::Call {
                dst: 16,
                callee_idx: 1,
                arg_start: 6,
                arg_count: 4,
                ret_flags: 0,
            },
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 17,
                lhs: 15,
                rhs: 16,
            },
            MirInst::Ret { src: 17 },
        ],
    );

    let fns = [
        main_fn,
        make_dyn_rect,
        dispatch,
        rect_area,
        rect_bonus,
        weighted_area,
        weighted_bonus,
    ];
    let vtables: [(&str, u64, u64, &[&str]); 2] = [
        ("__vt_Rect_Shape", 8, 4, &["Rect::area", "Rect::bonus"]),
        ("__vt_Weighted_Shape", 16, 8, &["Weighted::area", "Weighted::bonus"]),
    ];

    for o2 in [false, true] {
        let objs: Vec<ObjectCode> = fns.iter().map(|f| emit_object(f, o2)).collect();
        let code = link_a64_objects_with_vtables_for_vm(&objs, &vtables);
        let res = Arm64VerifierVm::execute_at(&code, 0, 0, 0)
            .expect("Arm64VerifierVm polymorphic dyn dispatch failed");
        assert_eq!(res, 197, "unexpected polymorphic dyn dispatch result (o2={})", o2);
    }
}
