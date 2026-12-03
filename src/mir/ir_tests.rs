use super::*;

#[test]
fn test_mir_inst_and_float_op_remain_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<FloatBinOp>();
    assert_copy::<FloatCmpOp>();
    assert_copy::<FloatCvtKind>();
    assert_copy::<MirFloatOp>();
    assert_copy::<MirPtrOp>();
    assert_copy::<AtomicOrdering>();
    assert_copy::<AtomicRmwOp>();
    assert_copy::<MirAtomicOp>();
    assert_copy::<BitIntrinsicKind>();
    assert_copy::<MirIntrinsicOp>();
    assert_copy::<StdRtOp>();
    assert_copy::<CallArgEntry>();
    assert_copy::<MirPtrOffsetSpec>();
    assert_copy::<MirInst>();
    assert!(
        std::mem::size_of::<MirInst>() <= 16,
        "MirInst size {} exceeds 16 bytes",
        std::mem::size_of::<MirInst>()
    );
    assert_eq!(std::mem::size_of::<CallArgEntry>(), 4);

    let ptr_ops = [
        MirPtrOp::OffsetBytes {
            spec_idx: 0,
            index_reg: 1,
            has_index: true,
        },
        MirPtrOp::LoadFromPtrBytes {
            dst: 3,
            ptr_slot: 0,
            byte_offset: 1,
            width_bytes: 2,
            signed: true,
        },
        MirPtrOp::StoreToPtrBytes {
            ptr_slot: 0,
            byte_offset: 2,
            src: 3,
            width_bytes: 1,
        },
        MirPtrOp::LoadFloatFromPtr {
            dst: 4,
            ptr_slot: 0,
            byte_offset: 8,
            is_f64: true,
        },
        MirPtrOp::StoreFloatToPtr {
            ptr_slot: 0,
            byte_offset: 8,
            src: 4,
            is_f64: false,
        },
        MirPtrOp::StackLoadBytes {
            dst: 5,
            base_slot: 4,
            byte_offset: 3,
            width_bytes: 1,
            signed: false,
        },
        MirPtrOp::StackStoreBytes {
            base_slot: 4,
            byte_offset: 3,
            src: 5,
            width_bytes: 2,
        },
        MirPtrOp::PtrFromInt {
            dst_ptr_slot: 6,
            addr_reg: 7,
        },
        MirPtrOp::PtrToInt {
            dst: 8,
            ptr_slot: 6,
        },
        MirPtrOp::CopyPtrSlot {
            dst_ptr_slot: 8,
            src_ptr_slot: 6,
        },
    ];
    for op in ptr_ops {
        let wrapped = MirInst::PtrOp(op);
        let copied = wrapped;
        assert_eq!(wrapped, copied);
    }

    let inst = MirInst::FloatOp(MirFloatOp::LoadConst {
        dst: 0,
        pool_idx: 1,
        is_f64: true,
    });
    let copied = inst;
    assert_eq!(inst, copied);

    let a3_insts = [
        MirInst::LoadImm64 { dst: 1, lo: 2, hi: 3 },
        MirInst::BinOp64 {
            op: BinaryOp::Add,
            dst: 4,
            lhs: 1,
            rhs: 1,
        },
        MirInst::IntCvt {
            dst: 5,
            src: 4,
            src_bits: 64,
            dst_bits: 32,
            signed: true,
        },
        MirInst::LoadParam64 { dst: 6, param_idx: 0 },
        MirInst::StackLoad64 {
            dst: 7,
            base_slot: 0,
            index_reg: 5,
            has_index: true,
        },
        MirInst::StackStore64 {
            base_slot: 0,
            index_reg: 5,
            has_index: false,
            src: 7,
        },
        MirInst::PrintInt64 {
            src: 7,
            signed: false,
            newline: true,
        },
        MirInst::AtomicOp(MirAtomicOp::Cas {
            dst_old: 8,
            dst_ok: 9,
            ptr_slot: 2,
            expected_reg: 6,
            new_reg: 7,
            width_bytes: 8,
            ord_pair: MirAtomicOp::pack_cas_ord(
                AtomicOrdering::AcqRel,
                AtomicOrdering::Acquire,
            ),
        }),
        MirInst::AtomicOp(MirAtomicOp::Rmw {
            op: AtomicRmwOp::Xor,
            dst_old: 10,
            ptr_slot: 2,
            val_reg: 7,
            width_bytes: 8,
            ordering: AtomicOrdering::SeqCst,
        }),
        MirInst::AtomicOp(MirAtomicOp::Fence {
            ordering: AtomicOrdering::SeqCst,
            compiler_only: false,
        }),
        MirInst::InlineAsm { spec_idx: 0 },
        MirInst::Intrinsic(MirIntrinsicOp::MemCopy {
            dst_ptr_slot: 0,
            src_ptr_slot: 2,
            count_reg: 1,
            elem_bytes: 4,
            nonoverlapping: true,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::MemWriteBytes {
            dst_ptr_slot: 0,
            byte_reg: 1,
            count_reg: 2,
            elem_bytes: 4,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BitOp {
            op: BitIntrinsicKind::Ctlz,
            is_64: true,
            dst: 3,
            src: 4,
            shift_reg: 0,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::BlackBox {
            dst: 5,
            src: 4,
            is_64: false,
        }),
        MirInst::Intrinsic(MirIntrinsicOp::Abort),
        MirInst::Select {
            dst: 11,
            cond_reg: 1,
            true_val: 2,
            false_val: 3,
        },
        MirInst::VecOp(MirVecOp::GetUnchecked {
            dst: 12,
            base_slot: 0,
            index_reg: 1,
        }),
        MirInst::VecOp(MirVecOp::SetUnchecked {
            base_slot: 0,
            index_reg: 1,
            val_reg: 2,
        }),
        MirInst::VecOp(MirVecOp::GetSlotField {
            dst: 13,
            base_slot: 0,
            index_reg: 1,
            stride_slots: 4,
            field_offset_slots: 2,
        }),
        MirInst::VecOp(MirVecOp::SetSlotField {
            base_slot: 0,
            index_reg: 1,
            src: 13,
            stride_slots: 4,
            field_offset_slots: 3,
        }),
        MirInst::FnAddr {
            dst_slot: 4,
            fn_idx: 12,
        },
        MirInst::CallIndirect {
            dst: 14,
            fn_ptr_slot: 4,
            arg_start: 0,
            arg_count: 3,
            ret_flags: CallArgEntry::IS_WIDE64,
        },
        MirInst::CallExtern {
            dst: 15,
            ext_idx: 0,
            arg_start: 3,
            arg_count: 2,
            ret_flags: CallArgEntry::IS_FP,
        },
        MirInst::VTableAddr {
            dst_slot: 6,
            vtable_idx: 1,
        },
        MirInst::VTableLoadMethod {
            dst_fn_slot: 8,
            vtable_ptr_slot: 6,
            method_slot: 2,
        },
    ];
    for inst in a3_insts {
        let copied = inst;
        assert_eq!(inst, copied);
    }
    let mut byval_entry = CallArgEntry::new(12, 0, CallArgEntry::KIND_C_BYVAL_COPY);
    let mut sret_entry = CallArgEntry::new(14, CallArgEntry::IS_PTR, CallArgEntry::KIND_C_SRET);
    let mut sig_entry = CallArgEntry::new(7, 1, CallArgEntry::KIND_C_ABI_SIG);
    assert!(byval_entry.is_stack_slot());
    assert!(sret_entry.is_stack_slot());
    byval_entry.rewrite_vreg(|r| r + 100);
    sret_entry.rewrite_vreg(|r| r + 100);
    sig_entry.rewrite_vreg(|r| r + 100);
    assert_eq!(byval_entry.reg_or_slot, 12);
    assert_eq!(sret_entry.reg_or_slot, 14);
    assert_eq!(sig_entry.reg_or_slot, 7);
    let ext = MirExternImport {
        link_name: "puts".to_string(),
        lib_name: None,
        abi: ExternAbi::C,
        c_abi_sig_idx: 0,
        is_variadic: false,
    };
    assert_eq!(ext.abi, ExternAbi::C);
    let vt = MirVTable {
        symbol_name: "__vt".to_string(),
        concrete_size: 16,
        concrete_align: 8,
        drop_fn: None,
        methods: vec!["Impl::m0".to_string()],
    };
    assert_eq!(vt.methods.len(), 1);

    let std_rt_insts = [
        MirInst::StdRt {
            op: StdRtOp::Alloc,
            dst: 3,
            a: 1,
            b: 2,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::AllocZeroed,
            dst: 4,
            a: 1,
            b: 2,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::Realloc,
            dst: 5,
            a: 3,
            b: 1,
            c: 2,
        },
        MirInst::StdRt {
            op: StdRtOp::Dealloc,
            dst: u16::MAX,
            a: 5,
            b: 1,
            c: 2,
        },
        MirInst::StdRt {
            op: StdRtOp::TlsGet,
            dst: 6,
            a: 4,
            b: u16::MAX,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::PanicAbort,
            dst: u16::MAX,
            a: 1,
            b: 2,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::CatchUnwind,
            dst: 7,
            a: 1,
            b: 2,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::UnwindPush,
            dst: 8,
            a: 1,
            b: u16::MAX,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::UnwindPop,
            dst: u16::MAX,
            a: 8,
            b: u16::MAX,
            c: u16::MAX,
        },
        MirInst::StdRt {
            op: StdRtOp::UnwindRaise,
            dst: u16::MAX,
            a: 9,
            b: u16::MAX,
            c: u16::MAX,
        },
    ];
    for inst in std_rt_insts {
        let copied = inst;
        assert_eq!(inst, copied);
    }

    let mut visited = Vec::new();
    StdRtOp::Dealloc.visit_vregs(99, 5, 1, u16::MAX, |r, is_def| visited.push((r, is_def)));
    assert_eq!(visited, vec![(5, false), (1, false)]);
    assert_eq!(StdRtOp::Dealloc.dst_vreg(99), None);
    assert_eq!(StdRtOp::Dealloc.max_vreg(99, 5, 1, u16::MAX), 5);

    let mut visited_alloc = Vec::new();
    StdRtOp::Alloc.visit_vregs(7, 2, 4, u16::MAX, |r, is_def| {
        visited_alloc.push((r, is_def))
    });
    assert_eq!(visited_alloc, vec![(2, false), (4, false), (7, true)]);
    assert_eq!(StdRtOp::Alloc.dst_vreg(7), Some(7));
    assert_eq!(StdRtOp::Alloc.max_vreg(7, 2, 4, u16::MAX), 7);

    let (mut d, mut a, mut b, mut c) = (7, 2, 4, u16::MAX);
    StdRtOp::Alloc.rewrite_vregs(&mut d, &mut a, &mut b, &mut c, false, |r| r + 10);
    assert_eq!((d, a, b, c), (7, 12, 14, u16::MAX));
    StdRtOp::Alloc.rewrite_vregs(&mut d, &mut a, &mut b, &mut c, true, |r| r + 1);
    assert_eq!((d, a, b, c), (8, 13, 15, u16::MAX));
}
