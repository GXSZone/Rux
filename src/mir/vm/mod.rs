//! # DP4 `mir::vm` — Authoritative Reference MIR Virtual Machine
//!
//! Executes platform-independent three-address MIR with deterministic two's-complement 32-bit
//! arithmetic, packed 32-bit byte slices, and zero-libc OS intrinsics.

mod a3_vm;
mod float_vm;
mod ptr_vm;
mod simd;
mod std_rt_vm;
mod sys_heap;

pub use sys_heap::HeapAudit;
use std_rt_vm::VmStdRtState;
use sys_heap::{VmHeapState, VM_STACK_PTR_TAG};
use crate::core::BinaryOp;
use crate::mir::{MirAtomicOp, MirInst, MirModule, MirPtrOp, MirVecOp};
use float_vm::{float_max_vreg, VmRegFile};
use ptr_vm::{
    exec_byte_ptr_op, is_stack_ptr_tag, stack_ptr_abs_bytes, stack_read_byte, stack_write_byte,
};
use std::collections::HashMap;
/// Sentinel upper-32 tag for valid function-pointer handles in `MirVm` stack slots.
/// Must have bits `[62:32] == 0` so `PtrToInt` / `PtrFromInt` preserves it without colliding with heap IDs.
const VM_FN_PTR_TAG: i32 = i32::MIN;
/// Sentinel upper-32 tag for VTable handle addresses in `MirVm` stack slots.
const VM_VTABLE_TAG: i32 = -0x4000_0000;

/// Authoritative multi-function MIR reference interpreter.
pub struct MirVm;

impl MirVm {
    pub fn execute(module: &MirModule, args: &[i32]) -> (i32, String) {
        Self::execute_audited(module, args)
            .map(|(ret, stdout, _)| (ret, stdout))
            .unwrap_or((0, String::new()))
    }

    pub fn execute_audited(
        module: &MirModule,
        args: &[i32],
    ) -> Result<(i32, String, HeapAudit), String> {
        Self::execute_audited_with_cli(module, args, &[])
    }

    pub fn execute_audited_with_cli(
        module: &MirModule,
        args: &[i32],
        cli_args: &[String],
    ) -> Result<(i32, String, HeapAudit), String> {
        if module.functions.is_empty() {
            return Ok((0, String::new(), HeapAudit::default()));
        }
        if module.entry_index >= module.functions.len() {
            return Err(format!(
                "Invalid MIR entry index {} for {} functions",
                module.entry_index,
                module.functions.len()
            ));
        }
        let mut rodata = Vec::new();
        let mut fn_slice_handles: Vec<Vec<i32>> = Vec::with_capacity(module.functions.len());
        let mut fn_str_spans: Vec<Vec<(usize, usize)>> = Vec::with_capacity(module.functions.len());
        let mut pool_dedup: HashMap<Vec<u8>, usize> = HashMap::new();

        for mf in &module.functions {
            let mut handles = Vec::with_capacity(mf.strings.len());
            let mut spans = Vec::with_capacity(mf.strings.len());
            for s in &mf.strings {
                let bytes = s.as_bytes().to_vec();
                let off = *pool_dedup.entry(bytes.clone()).or_insert_with(|| {
                    let pos = rodata.len();
                    rodata.extend_from_slice(&bytes);
                    rodata.push(0);
                    pos
                });
                spans.push((off, bytes.len()));
                let len = bytes.len().min(0xFFFF);
                handles.push((((off & 0xFFFF) << 16) | len) as i32);
            }
            fn_slice_handles.push(handles);
            fn_str_spans.push(spans);
        }

        let mut stdout = String::new();
        let mut heap = VmHeapState::default();
        let mut rt = VmStdRtState::default();
        let mut vm_stack: Vec<i32> = Vec::new();
        let args64: Vec<i64> = args.iter().map(|&a| a as i64).collect();
        let (ret, _, _, _) = Self::eval_fn(
            module,
            module.entry_index,
            &args64,
            cli_args,
            &rodata,
            &fn_slice_handles,
            &fn_str_spans,
            &mut heap,
            &mut rt,
            &mut vm_stack,
            &mut stdout,
            0,
        );
        let null_derefs = heap.null_deref_count();
        let audit = heap.into_audit();
        if null_derefs > 0 {
            return Err(format!(
                "MIR VM null pointer dereference violation: {} access(es)",
                null_derefs
            ));
        }
        if audit.double_frees > 0 || audit.use_after_frees > 0 {
            return Err(format!(
                "MIR VM heap safety violation: {} double-free(s), {} use-after-free(s)",
                audit.double_frees, audit.use_after_frees
            ));
        }
        let final_ret = if audit.assertion_failed.is_some() {
            101
        } else {
            ret
        };
        Ok((final_ret, stdout, audit))
    }

    pub(super) fn resolve_callee_index(module: &MirModule, callee_name: &str) -> Option<usize> {
        if let Some(&idx) = module.name_to_fn.get(callee_name) {
            return Some(idx);
        }
        let mono_prefix = format!("{}$mono_", callee_name);
        module
            .name_to_fn
            .iter()
            .find(|(k, _)| k.starts_with(&mono_prefix))
            .map(|(_, &idx)| idx)
    }

    #[inline]
    pub(super) fn eval_binop(op: BinaryOp, l: i32, r: i32) -> i32 {
        a3_vm::eval_binop(op, l, r)
    }

    fn collect_call_args(
        mf: &crate::mir::MirFunction,
        arg_start: u32,
        arg_count: u16,
        rf: &VmRegFile,
        vm_stack: &[i32],
        frame_base: usize,
        stack_cap: usize,
    ) -> Vec<i64> {
        let entries = mf.call_args(arg_start, arg_count);
        let mut sub = Vec::with_capacity(entries.len());
        for entry in entries {
            if entry.kind == crate::mir::CallArgEntry::KIND_C_ABI_SIG {
                continue;
            }
            if entry.is_ptr() {
                let slot = (entry.reg_or_slot as usize).min(stack_cap - 1);
                if entry.is_deref() {
                    let ps = frame_base + slot.min(stack_cap - 2);
                    let lo = vm_stack[ps] as u32 as u64;
                    let hi = vm_stack[ps + 1] as u32 as u64;
                    sub.push((lo | (hi << 32)) as i64);
                } else {
                    let lo = (frame_base + slot) as u32 as u64;
                    let hi = (VM_STACK_PTR_TAG as u32 as u64) << 32;
                    sub.push((lo | hi) as i64);
                }
            } else {
                let vr = entry.reg_or_slot as usize;
                sub.push(if rf.is_fp[vr] {
                    rf.fp_regs[vr] as i64
                } else {
                    rf.read_i64(entry.reg_or_slot)
                });
            }
        }
        sub
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_fn(
        module: &MirModule,
        fn_idx: usize,
        args: &[i64],
        cli_args: &[String],
        rodata: &[u8],
        fn_slice_handles: &[Vec<i32>],
        fn_str_spans: &[Vec<(usize, usize)>],
        heap: &mut VmHeapState,
        rt: &mut VmStdRtState,
        vm_stack: &mut Vec<i32>,
        stdout: &mut String,
        depth: usize,
    ) -> (i32, u64, bool, bool) {
        if depth > 512 {
            return (0, 0, false, false);
        }
        let mf = &module.functions[fn_idx];
        let max_vreg = mf
            .insts
            .iter()
            .fold(0usize, |m, &inst| match inst {
                MirInst::LoadImm { dst, .. }
                | MirInst::LoadParam { dst, .. }
                | MirInst::LoadByteSlice { dst, .. }
                | MirInst::SysCall { dst, .. } => m.max(dst as usize),
                MirInst::MoveReg { dst, src } | MirInst::SliceLen { dst, src } => {
                    m.max(dst as usize).max(src as usize)
                }
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => m
                    .max(dst as usize)
                    .max(cond_reg as usize)
                    .max(true_val as usize)
                    .max(false_val as usize),
                MirInst::SliceLoadByte { dst, slice, index } => {
                    m.max(dst as usize).max(slice as usize).max(index as usize)
                }
                MirInst::BinOp { dst, lhs, rhs, .. } => {
                    m.max(dst as usize).max(lhs as usize).max(rhs as usize)
                }
                MirInst::StackLoad { dst, index_reg, .. } => {
                    m.max(dst as usize).max(index_reg as usize)
                }
                MirInst::StackStore { index_reg, src, .. } => {
                    m.max(index_reg as usize).max(src as usize)
                }
                MirInst::Call {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                }
                | MirInst::CallIndirect {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                }
                | MirInst::CallExtern {
                    dst,
                    arg_start,
                    arg_count,
                    ..
                } => {
                    let mut x = m.max(dst as usize);
                    for entry in mf.call_args(arg_start, arg_count) {
                        if entry.is_vreg() {
                            x = x.max(entry.reg_or_slot as usize);
                        }
                    }
                    x
                }
                MirInst::FnAddr { .. }
                | MirInst::VTableAddr { .. }
                | MirInst::VTableLoadMethod { .. } => m,
                MirInst::PtrOp(pop) => match pop {
                    MirPtrOp::AddrOfSlot {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | MirPtrOp::OffsetPtr {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | MirPtrOp::OffsetBytes {
                        index_reg,
                        has_index: true,
                        ..
                    }
                    | MirPtrOp::AddrOfVecElem { index_reg, .. } => m.max(index_reg as usize),
                    MirPtrOp::LoadFromPtrBytes { dst, .. }
                    | MirPtrOp::LoadFloatFromPtr { dst, .. }
                    | MirPtrOp::StackLoadBytes { dst, .. }
                    | MirPtrOp::PtrToInt { dst, .. } => m.max(dst as usize),
                    MirPtrOp::StoreToPtrBytes { src, .. }
                    | MirPtrOp::StoreFloatToPtr { src, .. }
                    | MirPtrOp::StackStoreBytes { src, .. }
                    | MirPtrOp::PtrFromInt { addr_reg: src, .. } => m.max(src as usize),
                    _ => m,
                },
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                        m.max(val_reg as usize)
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetUnchecked { dst, index_reg, .. }
                    | MirVecOp::GetSlotField { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        m.max(dst as usize).max(index_reg as usize)
                    }
                    MirVecOp::Set { index_reg, val_reg, .. }
                    | MirVecOp::SetUnchecked { index_reg, val_reg, .. }
                    | MirVecOp::SetSlotField {
                        index_reg,
                        src: val_reg,
                        ..
                    } => {
                        m.max(index_reg as usize).max(val_reg as usize)
                    }
                    MirVecOp::GetSlots { index_reg, .. }
                    | MirVecOp::SetSlots { index_reg, .. } => m.max(index_reg as usize),
                    MirVecOp::Init { .. }
                    | MirVecOp::InitStaticStr { .. }
                    | MirVecOp::PopOption { .. }
                    | MirVecOp::PushSlots { .. }
                    | MirVecOp::PrintDynStr { .. }
                    | MirVecOp::AllocZero { .. }
                    | MirVecOp::Free { .. } => m,
                },
                MirInst::PrintInt { src, .. }
                | MirInst::Ret { src }
                | MirInst::JumpIfZero { cond_reg: src, .. } => m.max(src as usize),
                MirInst::PrintStr { .. } | MirInst::Label(_) | MirInst::Jump(_) => m,
                MirInst::FloatOp(fop) => m.max(float_max_vreg(fop)),
                MirInst::SimdOp(sop) => m
                    .max(sop.dst as usize)
                    .max(sop.a as usize)
                    .max(sop.b as usize)
                    .max(sop.c as usize),
                MirInst::LoadImm64 { dst, .. } | MirInst::LoadParam64 { dst, .. } => {
                    m.max(dst as usize)
                }
                MirInst::BinOp64 { dst, lhs, rhs, .. } => {
                    m.max(dst as usize).max(lhs as usize).max(rhs as usize)
                }
                MirInst::IntCvt { dst, src, .. } => m.max(dst as usize).max(src as usize),
                MirInst::StackLoad64 { dst, index_reg, .. } => {
                    m.max(dst as usize).max(index_reg as usize)
                }
                MirInst::StackStore64 { index_reg, src, .. } => {
                    m.max(index_reg as usize).max(src as usize)
                }
                MirInst::PrintInt64 { src, .. } => m.max(src as usize),
                MirInst::AtomicOp(aop) => match aop {
                    MirAtomicOp::Load { dst, .. } => m.max(dst as usize),
                    MirAtomicOp::Store { val_reg, .. } => m.max(val_reg as usize),
                    MirAtomicOp::Swap { dst, val_reg, .. }
                    | MirAtomicOp::Rmw { dst_old: dst, val_reg, .. } => {
                        m.max(dst as usize).max(val_reg as usize)
                    }
                    MirAtomicOp::Cas { dst_old, dst_ok, expected_reg, new_reg, .. } => m
                        .max(dst_old as usize)
                        .max(dst_ok as usize)
                        .max(expected_reg as usize)
                        .max(new_reg as usize),
                    MirAtomicOp::Fence { .. } => m,
                },
                MirInst::InlineAsm { spec_idx } => {
                    let mut x = m;
                    if let Some(spec) = mf.inline_asms.get(spec_idx as usize) {
                        for op in &spec.operands {
                            x = x.max(op.vreg as usize);
                        }
                    }
                    x
                }
                MirInst::Intrinsic(iop) => m.max(iop.max_vreg() as usize),
                MirInst::StdRt { op, dst, a, b, c } => {
                    m.max(op.max_vreg(dst, a, b, c) as usize)
                }
            });
        let stack_cap = mf.agg_slots.max(512) + 8;
        let frame_base = vm_stack.len();
        vm_stack.resize(frame_base + stack_cap, 0);
        let mut rf = VmRegFile::new(max_vreg + 1);
        let mut labels: HashMap<u16, usize> = HashMap::new();
        for (i, &inst) in mf.insts.iter().enumerate() {
            if let MirInst::Label(l) = inst {
                labels.insert(l, i);
            }
        }

        let mut pc = 0usize;
        let mut steps = 0usize;
        while pc < mf.insts.len() && steps < 2_000_000 {
            steps += 1;
            match mf.insts[pc] {
                MirInst::LoadImm { dst, imm } => rf.set_gp32(dst, imm),
                MirInst::LoadParam { dst, param_idx } => {
                    let raw = args.get(param_idx as usize).copied().unwrap_or(0);
                    rf.set_gp64(dst, raw);
                }
                MirInst::LoadByteSlice { dst, str_idx } => {
                    let val = fn_slice_handles[fn_idx]
                        .get(str_idx as usize)
                        .copied()
                        .unwrap_or(0);
                    rf.set_gp32(dst, val);
                }
                MirInst::SliceLen { dst, src } => {
                    rf.set_gp32(dst, ((rf.regs[src as usize] as u32) & 0xFFFF) as i32);
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    let packed = rf.regs[slice as usize] as u32;
                    let len = packed & 0xFFFF;
                    let idx = rf.regs[index as usize];
                    if idx < 0 || (idx as u32) >= len {
                        rf.set_gp32(dst, 0);
                    } else {
                        let off = ((packed >> 16) as usize) + (idx as usize);
                        rf.set_gp32(dst, rodata.get(off).copied().unwrap_or(0) as i32);
                    }
                }
                MirInst::MoveReg { dst, src } => rf.copy_reg(dst, src),
                MirInst::Select {
                    dst,
                    cond_reg,
                    true_val,
                    false_val,
                } => {
                    let chosen = if rf.read_i64(cond_reg) != 0 {
                        true_val
                    } else {
                        false_val
                    };
                    rf.copy_reg(dst, chosen);
                }
                MirInst::BinOp { op, dst, lhs, rhs } => {
                    let v = Self::eval_binop(op, rf.regs[lhs as usize], rf.regs[rhs as usize]);
                    rf.set_gp32(dst, v);
                }
                MirInst::StackLoad {
                    dst,
                    base_slot,
                    index_reg,
                    has_index,
                } => {
                    let off = if has_index {
                        rf.regs[index_reg as usize].max(0) as usize
                    } else {
                        0
                    };
                    let slot = (base_slot as usize + off).min(stack_cap - 1);
                    rf.set_gp32(dst, vm_stack[frame_base + slot]);
                }
                MirInst::StackStore {
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                } => {
                    let off = if has_index {
                        rf.regs[index_reg as usize].max(0) as usize
                    } else {
                        0
                    };
                    let slot = (base_slot as usize + off).min(stack_cap - 1);
                    vm_stack[frame_base + slot] = rf.regs[src as usize];
                }
                MirInst::Call {
                    dst,
                    callee_idx,
                    arg_start,
                    arg_count,
                    ..
                } => {
                    let sub = Self::collect_call_args(
                        mf,
                        arg_start,
                        arg_count,
                        &rf,
                        vm_stack,
                        frame_base,
                        stack_cap,
                    );
                    let cname = mf
                        .callees
                        .get(callee_idx as usize)
                        .map(|s| s.as_str())
                        .unwrap_or("");
                    if let Some(target_fn_idx) = Self::resolve_callee_index(module, cname) {
                        let (ri, ru, r_fp, r_64) = Self::eval_fn(
                            module,
                            target_fn_idx,
                            &sub,
                            cli_args,
                            rodata,
                            fn_slice_handles,
                            fn_str_spans,
                            heap,
                            rt,
                            vm_stack,
                            stdout,
                            depth + 1,
                        );
                        if heap.has_assertion_failed() {
                            vm_stack.truncate(frame_base);
                            return (101, 101, false, false);
                        }
                        if rt.is_unwinding() {
                            vm_stack.truncate(frame_base);
                            return (0, 0, false, false);
                        }
                        if r_fp {
                            rf.set_fp(dst, ru);
                        } else if r_64 {
                            rf.set_gp64(dst, ru as i64);
                        } else {
                            rf.set_gp32(dst, ri);
                        }
                    } else {
                        rf.set_gp32(dst, sub.iter().map(|&x| x as i32).sum());
                    }
                }
                MirInst::FnAddr { dst_slot, fn_idx } => {
                    let s = frame_base + (dst_slot as usize).min(stack_cap.saturating_sub(2));
                    let resolved_idx = if let Some(cname) = mf.callees.get(fn_idx as usize) {
                        Self::resolve_callee_index(module, cname)
                    } else if mf.callees.is_empty() && (fn_idx as usize) < module.functions.len() {
                        Some(fn_idx as usize)
                    } else {
                        None
                    };
                    if let Some(target_idx) = resolved_idx {
                        vm_stack[s] = target_idx as i32;
                        vm_stack[s + 1] = VM_FN_PTR_TAG;
                    } else {
                        vm_stack[s] = 0;
                        vm_stack[s + 1] = 0;
                    }
                }
                MirInst::VTableAddr {
                    dst_slot,
                    vtable_idx,
                } => {
                    let s = frame_base + (dst_slot as usize).min(stack_cap.saturating_sub(2));
                    if (vtable_idx as usize) < module.vtables.len() {
                        vm_stack[s] = vtable_idx as i32;
                        vm_stack[s + 1] = VM_VTABLE_TAG;
                    } else {
                        vm_stack[s] = 0;
                        vm_stack[s + 1] = 0;
                    }
                }
                MirInst::VTableLoadMethod {
                    dst_fn_slot,
                    vtable_ptr_slot,
                    method_slot,
                } => {
                    let vs = frame_base
                        + (vtable_ptr_slot as usize).min(stack_cap.saturating_sub(2));
                    let vtable_idx = vm_stack[vs] as u32 as usize;
                    let vt_tag = vm_stack[vs + 1];
                    let ds =
                        frame_base + (dst_fn_slot as usize).min(stack_cap.saturating_sub(2));
                    let resolved_idx = if vt_tag == VM_VTABLE_TAG {
                        module
                            .vtables
                            .get(vtable_idx)
                            .and_then(|vt| vt.methods.get(method_slot as usize))
                            .and_then(|mname| Self::resolve_callee_index(module, mname))
                    } else {
                        None
                    };
                    if let Some(target_idx) = resolved_idx {
                        vm_stack[ds] = target_idx as i32;
                        vm_stack[ds + 1] = VM_FN_PTR_TAG;
                    } else {
                        vm_stack[ds] = 0;
                        vm_stack[ds + 1] = 0;
                    }
                }
                MirInst::CallIndirect {
                    dst,
                    fn_ptr_slot,
                    arg_start,
                    arg_count,
                    ret_flags,
                } => {
                    let s = frame_base + (fn_ptr_slot as usize).min(stack_cap.saturating_sub(2));
                    let target_fn_idx = vm_stack[s] as u32 as usize;
                    let fn_tag = vm_stack[s + 1];
                    let sub = Self::collect_call_args(
                        mf,
                        arg_start,
                        arg_count,
                        &rf,
                        vm_stack,
                        frame_base,
                        stack_cap,
                    );
                    if fn_tag == VM_FN_PTR_TAG && target_fn_idx < module.functions.len() {
                        let (ri, ru, r_fp, r_64) = Self::eval_fn(
                            module,
                            target_fn_idx,
                            &sub,
                            cli_args,
                            rodata,
                            fn_slice_handles,
                            fn_str_spans,
                            heap,
                            rt,
                            vm_stack,
                            stdout,
                            depth + 1,
                        );
                        if heap.has_assertion_failed() {
                            vm_stack.truncate(frame_base);
                            return (101, 101, false, false);
                        }
                        if rt.is_unwinding() {
                            vm_stack.truncate(frame_base);
                            return (0, 0, false, false);
                        }
                        if r_fp || (ret_flags & crate::mir::CallArgEntry::IS_FP) != 0 {
                            rf.set_fp(dst, ru);
                        } else if r_64 || (ret_flags & crate::mir::CallArgEntry::IS_WIDE64) != 0 {
                            rf.set_gp64(dst, ru as i64);
                        } else {
                            rf.set_gp32(dst, ri);
                        }
                    } else {
                        heap.record_null_deref();
                        rf.set_gp32(dst, 0);
                    }
                }
                MirInst::CallExtern { dst, .. } => {
                    rf.set_gp32(dst, 0);
                }
                MirInst::SysCall { dst, op } => {
                    let v = Self::eval_sys_intrinsic(
                        mf,
                        op,
                        &mut rf.regs,
                        &mut vm_stack[frame_base..frame_base + stack_cap],
                        rodata,
                        heap,
                        cli_args,
                    );
                    rf.set_gp32(dst, v);
                }
                MirInst::PtrOp(pop) => match pop {
                    MirPtrOp::LoadParamPtr {
                        ptr_slot,
                        param_idx,
                    } => {
                        let raw = args.get(param_idx as usize).copied().unwrap_or(0) as u64;
                        let ps = frame_base + (ptr_slot as usize).min(stack_cap - 2);
                        vm_stack[ps] = (raw & 0xFFFF_FFFF) as u32 as i32;
                        vm_stack[ps + 1] = (raw >> 32) as u32 as i32;
                    }
                    MirPtrOp::CopyFromPtr {
                        dst_slot,
                        ptr_slot,
                        slot_count,
                    } => {
                        let ps = frame_base + (ptr_slot as usize).min(stack_cap - 2);
                        let lo = vm_stack[ps];
                        let hi = vm_stack[ps + 1];
                        let dst_abs = frame_base + (dst_slot as usize);
                        let n = (slot_count as usize).min(stack_cap.saturating_sub(dst_slot as usize));
                        if hi == VM_STACK_PTR_TAG {
                            let remote = lo.max(0) as usize;
                            if remote + n <= vm_stack.len() && dst_abs + n <= vm_stack.len() {
                                vm_stack.copy_within(remote..remote + n, dst_abs);
                            }
                        } else if is_stack_ptr_tag(hi) {
                            let src_b = stack_ptr_abs_bytes(lo, hi);
                            let dst_b = (dst_abs as isize) * 4;
                            for k in 0..(n * 4) as isize {
                                let b = stack_read_byte(vm_stack, src_b + k);
                                stack_write_byte(vm_stack, dst_b + k, b);
                            }
                        } else if hi > 0 {
                            if dst_abs + n <= vm_stack.len() {
                                heap.copy_from_heap_ptr(
                                    hi,
                                    lo.max(0) as usize,
                                    &mut vm_stack[dst_abs..dst_abs + n],
                                );
                            }
                        } else {
                            heap.record_null_deref();
                        }
                    }
                    MirPtrOp::CopyToPtr {
                        ptr_slot,
                        src_slot,
                        slot_count,
                    } => {
                        let ps = frame_base + (ptr_slot as usize).min(stack_cap - 2);
                        let lo = vm_stack[ps];
                        let hi = vm_stack[ps + 1];
                        let src_abs = frame_base + (src_slot as usize);
                        let n = (slot_count as usize).min(stack_cap.saturating_sub(src_slot as usize));
                        if hi == VM_STACK_PTR_TAG {
                            let remote = lo.max(0) as usize;
                            if remote + n <= vm_stack.len() && src_abs + n <= vm_stack.len() {
                                vm_stack.copy_within(src_abs..src_abs + n, remote);
                            }
                        } else if is_stack_ptr_tag(hi) {
                            let dst_b = stack_ptr_abs_bytes(lo, hi);
                            let src_b = (src_abs as isize) * 4;
                            for k in 0..(n * 4) as isize {
                                let b = stack_read_byte(vm_stack, src_b + k);
                                stack_write_byte(vm_stack, dst_b + k, b);
                            }
                        } else if hi > 0 {
                            if src_abs + n <= vm_stack.len() {
                                heap.copy_to_heap_ptr(
                                    hi,
                                    lo.max(0) as usize,
                                    &vm_stack[src_abs..src_abs + n],
                                );
                            }
                        } else {
                            heap.record_null_deref();
                        }
                    }
                    MirPtrOp::AddrOfSlot {
                        ptr_slot,
                        base_slot,
                        index_reg,
                        has_index,
                    } => {
                        let off = if has_index {
                            rf.regs[index_reg as usize].max(0) as usize
                        } else {
                            0
                        };
                        let target = frame_base + (base_slot as usize + off).min(stack_cap - 1);
                        let ps = frame_base + (ptr_slot as usize).min(stack_cap - 2);
                        vm_stack[ps] = target as i32;
                        vm_stack[ps + 1] = VM_STACK_PTR_TAG;
                    }
                    MirPtrOp::OffsetPtr {
                        dst_ptr_slot,
                        src_ptr_slot,
                        word_offset,
                        index_reg,
                        has_index,
                    } => {
                        let sp = frame_base + (src_ptr_slot as usize).min(stack_cap - 2);
                        let lo = vm_stack[sp];
                        let hi = vm_stack[sp + 1];
                        let dyn_words = if has_index {
                            rf.regs[index_reg as usize].max(0) as i32
                        } else {
                            0
                        };
                        let total_words = (word_offset as i32).saturating_add(dyn_words);
                        let dp = frame_base + (dst_ptr_slot as usize).min(stack_cap - 2);
                        if hi == VM_STACK_PTR_TAG {
                            vm_stack[dp] = lo.saturating_add(total_words);
                            vm_stack[dp + 1] = VM_STACK_PTR_TAG;
                        } else if hi > 0 {
                            vm_stack[dp] = lo.saturating_add(total_words.saturating_mul(4));
                            vm_stack[dp + 1] = hi;
                        } else {
                            vm_stack[dp] = 0;
                            vm_stack[dp + 1] = 0;
                        }
                    }
                    MirPtrOp::AddrOfVecElem {
                        ptr_slot,
                        vec_slot,
                        index_reg,
                        stride_slots,
                    } => {
                        let vb = frame_base + (vec_slot as usize).min(stack_cap.saturating_sub(4));
                        let cur_len = vm_stack[vb + 2].max(0) as usize;
                        let vid = vm_stack[vb];
                        let idx = rf.regs[index_reg as usize];
                        let ps = frame_base + (ptr_slot as usize).min(stack_cap - 2);
                        if idx >= 0 && (idx as usize) < cur_len && heap.check_live(vid) {
                            let byte_off =
                                (idx as usize) * (stride_slots.max(1) as usize) * 4;
                            vm_stack[ps] = byte_off as i32;
                            vm_stack[ps + 1] = vid;
                        } else {
                            vm_stack[ps] = 0;
                            vm_stack[ps + 1] = 0;
                        }
                    }
                    MirPtrOp::OffsetBytes { .. }
                    | MirPtrOp::LoadFromPtrBytes { .. }
                    | MirPtrOp::StoreToPtrBytes { .. }
                    | MirPtrOp::LoadFloatFromPtr { .. }
                    | MirPtrOp::StoreFloatToPtr { .. }
                    | MirPtrOp::StackLoadBytes { .. }
                    | MirPtrOp::StackStoreBytes { .. }
                    | MirPtrOp::PtrFromInt { .. }
                    | MirPtrOp::PtrToInt { .. }
                    | MirPtrOp::CopyPtrSlot { .. } => {
                        exec_byte_ptr_op(
                            pop,
                            &mf.ptr_offsets,
                            &mut rf,
                            vm_stack,
                            heap,
                            frame_base,
                            stack_cap,
                        );
                    }
                },
                MirInst::VecOp(vop) => {
                    let frame_slice = &mut vm_stack[frame_base..frame_base + stack_cap];
                    let str_spans = fn_str_spans
                        .get(fn_idx)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    heap.exec_vec_op(vop, &mut rf.regs, frame_slice, rodata, str_spans, stdout);
                }
                MirInst::PrintInt { src, newline } => {
                    stdout.push_str(&rf.regs[src as usize].to_string());
                    if newline {
                        stdout.push('\n');
                    }
                }
                MirInst::PrintStr { str_idx, newline } => {
                    if let Some(s) = mf.strings.get(str_idx as usize) {
                        stdout.push_str(s);
                    }
                    if newline {
                        stdout.push('\n');
                    }
                }
                MirInst::Label(_) => {}
                MirInst::Jump(lbl) => {
                    if let Some(&t) = labels.get(&lbl) {
                        pc = t;
                        continue;
                    }
                }
                MirInst::JumpIfZero {
                    cond_reg,
                    target_label,
                } => {
                    if rf.read_i64(cond_reg) == 0 {
                        if let Some(&t) = labels.get(&target_label) {
                            pc = t;
                            continue;
                        }
                    }
                }
                MirInst::Ret { src } => {
                    let s = src as usize;
                    let ret = if rf.is_fp[s] {
                        (rf.fp_regs[s] as i32, rf.fp_regs[s], true, false)
                    } else if rf.has_gp64[s] {
                        (rf.regs[s], rf.gp64_regs[s] as u64, false, true)
                    } else {
                        (rf.regs[s], rf.regs[s] as i64 as u64, false, false)
                    };
                    vm_stack.truncate(frame_base);
                    return ret;
                }
                MirInst::FloatOp(fop) => {
                    let frame_slice = &mut vm_stack[frame_base..frame_base + stack_cap];
                    rf.exec_float_op(fop, &mf.float_consts, args, frame_slice, stdout);
                }
                MirInst::SimdOp(sop) => {
                    let frame_slice = &mut vm_stack[frame_base..frame_base + stack_cap];
                    let _ = simd::exec_simd_op(sop, &mut rf, &mut Vec::new(), frame_slice, rodata);
                }
                MirInst::StdRt { op, dst, a, b, c } => {
                    std_rt_vm::exec_std_rt_op(
                        module,
                        op,
                        dst,
                        a,
                        b,
                        c,
                        &mut rf,
                        vm_stack,
                        rodata,
                        heap,
                        rt,
                        stdout,
                        &mut |tidx, sub_args, h, stk, rt_state, out| {
                            let (_, ru, _, _) = Self::eval_fn(
                                module,
                                tidx,
                                sub_args,
                                cli_args,
                                rodata,
                                fn_slice_handles,
                                fn_str_spans,
                                h,
                                rt_state,
                                stk,
                                out,
                                depth + 1,
                            );
                            ru
                        },
                    );
                    if heap.has_assertion_failed() {
                        vm_stack.truncate(frame_base);
                        return (101, 101, false, false);
                    }
                    if rt.is_unwinding() {
                        vm_stack.truncate(frame_base);
                        return (0, 0, false, false);
                    }
                }
                MirInst::LoadImm64 { .. }
                | MirInst::BinOp64 { .. }
                | MirInst::IntCvt { .. }
                | MirInst::LoadParam64 { .. }
                | MirInst::StackLoad64 { .. }
                | MirInst::StackStore64 { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::AtomicOp(_)
                | MirInst::Intrinsic(_)
                | MirInst::InlineAsm { .. } => {
                    a3_vm::exec_wave_a3_inst(
                        mf.insts[pc],
                        &mut rf,
                        vm_stack,
                        heap,
                        frame_base,
                        stack_cap,
                        args,
                        &mf.inline_asms,
                        stdout,
                    );
                    if heap.has_assertion_failed() {
                        vm_stack.truncate(frame_base);
                        return (101, 101, false, false);
                    }
                }
            }
            pc += 1;
        }
        let ret = if rf.is_fp[0] {
            (rf.fp_regs[0] as i32, rf.fp_regs[0], true, false)
        } else if rf.has_gp64[0] {
            (rf.regs[0], rf.gp64_regs[0] as u64, false, true)
        } else {
            (rf.regs[0], rf.regs[0] as i64 as u64, false, false)
        };
        vm_stack.truncate(frame_base);
        ret
    }
}


#[cfg(test)]
mod tests;
