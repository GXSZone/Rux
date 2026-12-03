//! Wave A3 MIR VM execution engine: 64-bit integers, atomic operations, and inline assembly.

use super::float_vm::VmRegFile;
use super::ptr_vm::{
    decode_bytes_i64, is_stack_ptr_tag, read_ptr_bytes, stack_ptr_abs_bytes, stack_read_byte,
    stack_write_byte, write_ptr_bytes,
};
use super::VmHeapState;
use crate::core::cold_meta::AsmDir;
use crate::core::BinaryOp;
use crate::mir::{
    AtomicOrdering, AtomicRmwOp, BitIntrinsicKind, MirAsmSpec, MirAtomicOp, MirInst,
    MirIntrinsicOp, StdRtOp,
};
use std::fmt::Write as _;
use std::sync::atomic::{compiler_fence, fence, AtomicU64, Ordering};

#[inline]
pub(super) fn eval_binop(op: BinaryOp, l: i32, r: i32) -> i32 {
    match op {
        BinaryOp::Add => l.wrapping_add(r),
        BinaryOp::Sub => l.wrapping_sub(r),
        BinaryOp::Mul => l.wrapping_mul(r),
        BinaryOp::Div => {
            if r == 0 {
                0
            } else {
                l.wrapping_div(r)
            }
        }
        BinaryOp::Rem => {
            if r == 0 || (l == i32::MIN && r == -1) {
                0
            } else {
                l.wrapping_rem(r)
            }
        }
        BinaryOp::BitAnd => l & r,
        BinaryOp::BitOr => l | r,
        BinaryOp::BitXor => l ^ r,
        BinaryOp::Shl => l.wrapping_shl((r as u32) & 31),
        BinaryOp::Shr => l.wrapping_shr((r as u32) & 31),
        BinaryOp::Eq => i32::from(l == r),
        BinaryOp::Ne => i32::from(l != r),
        BinaryOp::Lt => i32::from(l < r),
        BinaryOp::Le => i32::from(l <= r),
        BinaryOp::Gt => i32::from(l > r),
        BinaryOp::Ge => i32::from(l >= r),
        BinaryOp::UDiv => {
            let ru = r as u32;
            if ru == 0 { 0 } else { (l as u32).wrapping_div(ru) as i32 }
        }
        BinaryOp::URem => {
            let ru = r as u32;
            if ru == 0 { 0 } else { (l as u32).wrapping_rem(ru) as i32 }
        }
        BinaryOp::ULt => i32::from((l as u32) < (r as u32)),
        BinaryOp::ULe => i32::from((l as u32) <= (r as u32)),
        BinaryOp::UGt => i32::from((l as u32) > (r as u32)),
        BinaryOp::UGe => i32::from((l as u32) >= (r as u32)),
        BinaryOp::UShr => (l as u32).wrapping_shr((r as u32) & 31) as i32,
    }
}

static SIM_TSC: AtomicU64 = AtomicU64::new(1000);

#[inline]
fn to_std_ordering(ord: AtomicOrdering) -> Ordering {
    match ord {
        AtomicOrdering::Relaxed => Ordering::Relaxed,
        AtomicOrdering::Acquire => Ordering::Acquire,
        AtomicOrdering::Release => Ordering::Release,
        AtomicOrdering::AcqRel => Ordering::AcqRel,
        AtomicOrdering::SeqCst => Ordering::SeqCst,
    }
}

#[inline]
fn to_load_ordering(ord: AtomicOrdering) -> Ordering {
    match ord {
        AtomicOrdering::Relaxed => Ordering::Relaxed,
        AtomicOrdering::Acquire => Ordering::Acquire,
        AtomicOrdering::SeqCst | AtomicOrdering::Release | AtomicOrdering::AcqRel => Ordering::SeqCst,
    }
}

#[inline]
fn to_store_ordering(ord: AtomicOrdering) -> Ordering {
    match ord {
        AtomicOrdering::Relaxed => Ordering::Relaxed,
        AtomicOrdering::Release => Ordering::Release,
        AtomicOrdering::SeqCst | AtomicOrdering::Acquire | AtomicOrdering::AcqRel => Ordering::SeqCst,
    }
}

#[inline]
fn emit_vm_fence(ord: Ordering, compiler_only: bool) {
    if ord == Ordering::Relaxed {
        return;
    }
    if compiler_only {
        compiler_fence(ord);
    } else {
        fence(ord);
    }
}

#[inline]
fn width_mask(width_bytes: u8) -> u64 {
    match width_bytes {
        1 => 0xFF,
        2 => 0xFFFF,
        4 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

fn read_atomic_ptr_bytes(
    vm_stack: &[i32],
    heap: &mut VmHeapState,
    frame_base: usize,
    stack_cap: usize,
    ptr_slot: u16,
    width_bytes: u8,
) -> u64 {
    let ps = frame_base + (ptr_slot as usize).min(stack_cap.saturating_sub(2));
    let lo = vm_stack[ps];
    let hi = vm_stack[ps + 1];
    let w = (width_bytes as usize).min(8);
    let mut buf = [0u8; 8];
    if is_stack_ptr_tag(hi) {
        let abs = stack_ptr_abs_bytes(lo, hi);
        for (k, b) in buf[..w].iter_mut().enumerate() {
            *b = stack_read_byte(vm_stack, abs + k as isize);
        }
    } else if hi > 0 {
        let off = (lo as isize).max(0) as usize;
        heap.read_heap_bytes(hi, off, &mut buf[..w]);
    } else {
        heap.record_null_deref();
    }
    decode_bytes_i64(&buf, width_bytes, false) as u64
}

fn write_atomic_ptr_bytes(
    vm_stack: &mut [i32],
    heap: &mut VmHeapState,
    frame_base: usize,
    stack_cap: usize,
    ptr_slot: u16,
    width_bytes: u8,
    val: u64,
) {
    let ps = frame_base + (ptr_slot as usize).min(stack_cap.saturating_sub(2));
    let lo = vm_stack[ps];
    let hi = vm_stack[ps + 1];
    let w = (width_bytes as usize).min(8);
    let raw = val.to_le_bytes();
    if is_stack_ptr_tag(hi) {
        let abs = stack_ptr_abs_bytes(lo, hi);
        for (k, &b) in raw[..w].iter().enumerate() {
            stack_write_byte(vm_stack, abs + k as isize, b);
        }
    } else if hi > 0 {
        let off = (lo as isize).max(0) as usize;
        heap.write_heap_bytes(hi, off, &raw[..w]);
    } else {
        heap.record_null_deref();
    }
}

#[inline]
fn write_atomic_result(rf: &mut VmRegFile, dst: u16, width_bytes: u8, val: u64) {
    let masked = val & width_mask(width_bytes);
    if width_bytes == 8 {
        rf.set_gp64(dst, masked as i64);
    } else {
        rf.set_gp32(dst, masked as i32);
    }
}

pub(super) fn exec_wave_a3_inst(
    inst: MirInst,
    rf: &mut VmRegFile,
    vm_stack: &mut [i32],
    heap: &mut VmHeapState,
    frame_base: usize,
    stack_cap: usize,
    args: &[i64],
    inline_asms: &[MirAsmSpec],
    stdout: &mut String,
) {
    match inst {
        MirInst::LoadImm64 { dst, lo, hi } => {
            let bits = ((hi as u64) << 32) | (lo as u64);
            rf.set_gp64(dst, bits as i64);
        }
        MirInst::LoadParam64 { dst, param_idx } => {
            let val = args.get(param_idx as usize).copied().unwrap_or(0);
            rf.set_gp64(dst, val);
        }
        MirInst::BinOp64 { op, dst, lhs, rhs } => {
            let li = rf.read_i64(lhs);
            let ri = rf.read_i64(rhs);
            let lu = rf.read_u64(lhs);
            let ru = rf.read_u64(rhs);
            match op {
                BinaryOp::Add => rf.set_gp64(dst, li.wrapping_add(ri)),
                BinaryOp::Sub => rf.set_gp64(dst, li.wrapping_sub(ri)),
                BinaryOp::Mul => rf.set_gp64(dst, li.wrapping_mul(ri)),
                BinaryOp::Div => rf.set_gp64(dst, if ri == 0 { 0 } else { li.wrapping_div(ri) }),
                BinaryOp::Rem => rf.set_gp64(dst, if ri == 0 { 0 } else { li.wrapping_rem(ri) }),
                BinaryOp::UDiv => {
                    rf.set_gp64(dst, if ru == 0 { 0 } else { lu.wrapping_div(ru) as i64 });
                }
                BinaryOp::URem => {
                    rf.set_gp64(dst, if ru == 0 { 0 } else { lu.wrapping_rem(ru) as i64 });
                }
                BinaryOp::BitAnd => rf.set_gp64(dst, li & ri),
                BinaryOp::BitOr => rf.set_gp64(dst, li | ri),
                BinaryOp::BitXor => rf.set_gp64(dst, li ^ ri),
                BinaryOp::Shl => rf.set_gp64(dst, li.wrapping_shl((ru & 63) as u32)),
                BinaryOp::Shr => rf.set_gp64(dst, li.wrapping_shr((ru & 63) as u32)),
                BinaryOp::UShr => rf.set_gp64(dst, lu.wrapping_shr((ru & 63) as u32) as i64),
                BinaryOp::Eq => rf.set_gp32(dst, i32::from(li == ri)),
                BinaryOp::Ne => rf.set_gp32(dst, i32::from(li != ri)),
                BinaryOp::Lt => rf.set_gp32(dst, i32::from(li < ri)),
                BinaryOp::Le => rf.set_gp32(dst, i32::from(li <= ri)),
                BinaryOp::Gt => rf.set_gp32(dst, i32::from(li > ri)),
                BinaryOp::Ge => rf.set_gp32(dst, i32::from(li >= ri)),
                BinaryOp::ULt => rf.set_gp32(dst, i32::from(lu < ru)),
                BinaryOp::ULe => rf.set_gp32(dst, i32::from(lu <= ru)),
                BinaryOp::UGt => rf.set_gp32(dst, i32::from(lu > ru)),
                BinaryOp::UGe => rf.set_gp32(dst, i32::from(lu >= ru)),
            }
        }
        MirInst::IntCvt {
            dst,
            src,
            src_bits,
            dst_bits,
            signed,
        } => {
            let raw = rf.read_u64(src);
            let val64: i64 = match src_bits {
                1 => (raw & 1) as i64,
                8 => {
                    if signed {
                        (raw as u8 as i8) as i64
                    } else {
                        (raw as u8) as i64
                    }
                }
                16 => {
                    if signed {
                        (raw as u16 as i16) as i64
                    } else {
                        (raw as u16) as i64
                    }
                }
                32 => {
                    if signed {
                        (raw as u32 as i32) as i64
                    } else {
                        (raw as u32) as i64
                    }
                }
                _ => raw as i64,
            };
            match dst_bits {
                64 => rf.set_gp64(dst, val64),
                32 => rf.set_gp32(dst, val64 as i32),
                16 => {
                    let v = if signed {
                        (val64 as u16 as i16) as i32
                    } else {
                        (val64 as u16) as i32
                    };
                    rf.set_gp32(dst, v);
                }
                8 => {
                    let v = if signed {
                        (val64 as u8 as i8) as i32
                    } else {
                        (val64 as u8) as i32
                    };
                    rf.set_gp32(dst, v);
                }
                1 => rf.set_gp32(dst, (val64 & 1) as i32),
                _ => rf.set_gp32(dst, val64 as i32),
            }
        }
        MirInst::StackLoad64 {
            dst,
            base_slot,
            index_reg,
            has_index,
        } => {
            let off = if has_index {
                rf.read_i64(index_reg) as isize
            } else {
                0
            };
            let idx = (frame_base as isize + base_slot as isize + off).max(0) as usize;
            let lo = vm_stack.get(idx).copied().unwrap_or(0) as u32 as u64;
            let hi = vm_stack.get(idx + 1).copied().unwrap_or(0) as u32 as u64;
            rf.set_gp64(dst, ((hi << 32) | lo) as i64);
        }
        MirInst::StackStore64 {
            base_slot,
            index_reg,
            has_index,
            src,
        } => {
            let off = if has_index {
                rf.read_i64(index_reg) as isize
            } else {
                0
            };
            let idx = (frame_base as isize + base_slot as isize + off).max(0) as usize;
            let bits = rf.read_u64(src);
            if idx + 1 < vm_stack.len() {
                vm_stack[idx] = bits as u32 as i32;
                vm_stack[idx + 1] = (bits >> 32) as u32 as i32;
            }
        }
        MirInst::PrintInt64 {
            src,
            signed,
            newline,
        } => {
            let v = rf.read_i64(src);
            if signed {
                let _ = write!(stdout, "{}", v);
            } else {
                let _ = write!(stdout, "{}", v as u64);
            }
            if newline {
                stdout.push('\n');
            }
        }
        MirInst::AtomicOp(aop) => exec_atomic_op(aop, rf, vm_stack, heap, frame_base, stack_cap),
        MirInst::Intrinsic(iop) => {
            exec_intrinsic_op(iop, rf, vm_stack, heap, frame_base, stack_cap);
        }
        MirInst::StdRt { op, dst, .. } => {
            if matches!(op, StdRtOp::PanicAbort | StdRtOp::UnwindRaise) {
                heap.record_assertion_failed(0);
            } else if let Some(d) = op.dst_vreg(dst) {
                rf.set_gp64(d, 0);
            }
        }
        MirInst::InlineAsm { spec_idx } => {
            if let Some(spec) = inline_asms.get(spec_idx as usize) {
                exec_inline_asm(spec, rf);
            }
        }
        _ => {}
    }
}

fn exec_intrinsic_op(
    iop: MirIntrinsicOp,
    rf: &mut VmRegFile,
    vm_stack: &mut [i32],
    heap: &mut VmHeapState,
    frame_base: usize,
    stack_cap: usize,
) {
    match iop {
        MirIntrinsicOp::MemCopy {
            dst_ptr_slot,
            src_ptr_slot,
            count_reg,
            elem_bytes,
            ..
        } => {
            let total = (rf.read_u64(count_reg) as usize)
                .saturating_mul(elem_bytes as usize)
                .min(16 * 1024 * 1024);
            if total == 0 {
                return;
            }
            let sp = frame_base + (src_ptr_slot as usize).min(stack_cap.saturating_sub(2));
            let dp = frame_base + (dst_ptr_slot as usize).min(stack_cap.saturating_sub(2));
            let (slo, shi) = (vm_stack[sp], vm_stack[sp + 1]);
            let (dlo, dhi) = (vm_stack[dp], vm_stack[dp + 1]);
            let mut buf = vec![0u8; total];
            read_ptr_bytes(vm_stack, heap, slo, shi, 0, &mut buf);
            write_ptr_bytes(vm_stack, heap, dlo, dhi, 0, &buf);
        }
        MirIntrinsicOp::MemWriteBytes {
            dst_ptr_slot,
            byte_reg,
            count_reg,
            elem_bytes,
        } => {
            let total = (rf.read_u64(count_reg) as usize)
                .saturating_mul(elem_bytes as usize)
                .min(16 * 1024 * 1024);
            if total == 0 {
                return;
            }
            let dp = frame_base + (dst_ptr_slot as usize).min(stack_cap.saturating_sub(2));
            let (dlo, dhi) = (vm_stack[dp], vm_stack[dp + 1]);
            let byte_val = rf.read_u64(byte_reg) as u8;
            let buf = vec![byte_val; total];
            write_ptr_bytes(vm_stack, heap, dlo, dhi, 0, &buf);
        }
        MirIntrinsicOp::BitOp {
            op,
            is_64,
            dst,
            src,
            shift_reg,
        } => {
            let sh = rf.read_u64(shift_reg) as u32;
            if is_64 {
                let v = rf.read_u64(src);
                match op {
                    BitIntrinsicKind::Ctlz => rf.set_gp32(dst, v.leading_zeros() as i32),
                    BitIntrinsicKind::Cttz => rf.set_gp32(dst, v.trailing_zeros() as i32),
                    BitIntrinsicKind::Ctpop => rf.set_gp32(dst, v.count_ones() as i32),
                    BitIntrinsicKind::Bswap => rf.set_gp64(dst, v.swap_bytes() as i64),
                    BitIntrinsicKind::Rol => rf.set_gp64(dst, v.rotate_left(sh) as i64),
                    BitIntrinsicKind::Ror => rf.set_gp64(dst, v.rotate_right(sh) as i64),
                }
            } else {
                let v = rf.read_u64(src) as u32;
                let res = match op {
                    BitIntrinsicKind::Ctlz => v.leading_zeros(),
                    BitIntrinsicKind::Cttz => v.trailing_zeros(),
                    BitIntrinsicKind::Ctpop => v.count_ones(),
                    BitIntrinsicKind::Bswap => v.swap_bytes(),
                    BitIntrinsicKind::Rol => v.rotate_left(sh),
                    BitIntrinsicKind::Ror => v.rotate_right(sh),
                };
                rf.set_gp32(dst, res as i32);
            }
        }
        MirIntrinsicOp::BlackBox { dst, src, is_64 } => {
            if is_64 {
                rf.set_gp64(dst, rf.read_i64(src));
            } else {
                rf.set_gp32(dst, rf.read_u64(src) as i32);
            }
        }
        MirIntrinsicOp::Abort => {
            heap.record_assertion_failed(0);
        }
    }
}

fn exec_atomic_op(
    aop: MirAtomicOp,
    rf: &mut VmRegFile,
    vm_stack: &mut [i32],
    heap: &mut VmHeapState,
    frame_base: usize,
    stack_cap: usize,
) {
    match aop {
        MirAtomicOp::Load {
            dst,
            ptr_slot,
            width_bytes,
            ordering,
        } => {
            let val = read_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes);
            emit_vm_fence(to_load_ordering(ordering), false);
            write_atomic_result(rf, dst, width_bytes, val);
        }
        MirAtomicOp::Store {
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            emit_vm_fence(to_store_ordering(ordering), false);
            let val = rf.read_u64(val_reg) & width_mask(width_bytes);
            write_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes, val);
        }
        MirAtomicOp::Swap {
            dst,
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            emit_vm_fence(to_std_ordering(ordering), false);
            let old = read_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes);
            let val = rf.read_u64(val_reg) & width_mask(width_bytes);
            write_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes, val);
            emit_vm_fence(to_std_ordering(ordering), false);
            write_atomic_result(rf, dst, width_bytes, old);
        }
        MirAtomicOp::Cas {
            dst_old,
            dst_ok,
            ptr_slot,
            expected_reg,
            new_reg,
            width_bytes,
            ord_pair,
        } => {
            let (success_ord, failure_ord) = MirAtomicOp::unpack_cas_ord(ord_pair);
            let mask = width_mask(width_bytes);
            let old = read_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes);
            let exp = rf.read_u64(expected_reg) & mask;
            if (old & mask) == exp {
                let new_v = rf.read_u64(new_reg) & mask;
                emit_vm_fence(to_std_ordering(success_ord), false);
                write_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes, new_v);
                rf.set_gp32(dst_ok, 1);
            } else {
                emit_vm_fence(to_load_ordering(failure_ord), false);
                rf.set_gp32(dst_ok, 0);
            }
            write_atomic_result(rf, dst_old, width_bytes, old);
        }
        MirAtomicOp::Rmw {
            op,
            dst_old,
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            emit_vm_fence(to_std_ordering(ordering), false);
            let mask = width_mask(width_bytes);
            let old = read_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes) & mask;
            let rhs = rf.read_u64(val_reg) & mask;
            let next = match op {
                AtomicRmwOp::Add => old.wrapping_add(rhs),
                AtomicRmwOp::Sub => old.wrapping_sub(rhs),
                AtomicRmwOp::And => old & rhs,
                AtomicRmwOp::Or => old | rhs,
                AtomicRmwOp::Xor => old ^ rhs,
            } & mask;
            write_atomic_ptr_bytes(vm_stack, heap, frame_base, stack_cap, ptr_slot, width_bytes, next);
            emit_vm_fence(to_std_ordering(ordering), false);
            write_atomic_result(rf, dst_old, width_bytes, old);
        }
        MirAtomicOp::Fence {
            ordering,
            compiler_only,
        } => {
            emit_vm_fence(to_std_ordering(ordering), compiler_only);
        }
    }
}

fn parse_imm_u64(tok: &str) -> Option<u64> {
    let t = tok.trim().trim_start_matches('#').trim_start_matches('$');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if let Some(neg) = t.strip_prefix('-') {
        neg.parse::<i64>().ok().map(|v| (-v) as u64)
    } else {
        t.parse::<i64>().ok().map(|v| v as u64).or_else(|| t.parse::<u64>().ok())
    }
}

fn find_asm_operand(spec: &MirAsmSpec, tok: &str) -> Option<usize> {
    let t = tok.trim();
    if let Some(rest) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        let base = rest.split(':').next().unwrap_or(rest).trim();
        if let Ok(idx) = base.parse::<usize>() {
            return (idx < spec.operands.len()).then_some(idx);
        }
    }
    if let Some(rest) = t.strip_prefix('$') {
        if let Ok(idx) = rest.parse::<usize>() {
            return (idx < spec.operands.len()).then_some(idx);
        }
    }
    let reg_norm = t.to_ascii_lowercase();
    spec.operands.iter().position(|op| {
        op.fixed_reg
            .as_ref()
            .is_some_and(|r| r.eq_ignore_ascii_case(&reg_norm))
    })
}

fn eval_asm_src(spec: &MirAsmSpec, rf: &VmRegFile, tok: &str) -> u64 {
    if let Some(idx) = find_asm_operand(spec, tok) {
        return rf.read_u64(spec.operands[idx].vreg);
    }
    if let Some(imm) = parse_imm_u64(tok) {
        return imm;
    }
    0
}

fn write_asm_dst(spec: &MirAsmSpec, rf: &mut VmRegFile, tok: &str, val: u64) {
    if let Some(idx) = find_asm_operand(spec, tok) {
        rf.set_gp64(spec.operands[idx].vreg, val as i64);
    } else if let Some(first_out) = spec
        .operands
        .iter()
        .find(|op| matches!(op.dir, AsmDir::Out | AsmDir::InOut | AsmDir::LateOut))
    {
        rf.set_gp64(first_out.vreg, val as i64);
    }
}

fn exec_inline_asm(spec: &MirAsmSpec, rf: &mut VmRegFile) {
    for raw_line in spec.template.split(['\n', ';']) {
        let no_comment = raw_line.split("//").next().unwrap_or("").trim();
        if no_comment.is_empty() || no_comment.starts_with('#') {
            continue;
        }
        let mut parts = no_comment.splitn(2, char::is_whitespace);
        let mnem = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim();
        let args: Vec<&str> = if rest.is_empty() {
            Vec::new()
        } else {
            rest.split(',').map(str::trim).collect()
        };

        match mnem.as_str() {
            "nop" | "pause" | "yield" | "wfe" | "wfi" | "sev" => {}
            "mfence" | "lfence" | "sfence" | "dmb" | "dsb" | "isb" => {
                fence(Ordering::SeqCst);
            }
            "rdtsc" => {
                let tsc = SIM_TSC.fetch_add(1, Ordering::Relaxed);
                let mut wrote_specific = false;
                for op in &spec.operands {
                    if !matches!(op.dir, AsmDir::Out | AsmDir::LateOut | AsmDir::InOut) {
                        continue;
                    }
                    if let Some(ref reg) = op.fixed_reg {
                        let r = reg.to_ascii_lowercase();
                        if r == "rax" || r == "eax" {
                            rf.set_gp64(op.vreg, tsc as i64);
                            wrote_specific = true;
                        } else if r == "rdx" || r == "edx" {
                            rf.set_gp64(op.vreg, (tsc >> 32) as i64);
                            wrote_specific = true;
                        }
                    }
                }
                if !wrote_specific {
                    if let Some(op) = spec
                        .operands
                        .iter()
                        .find(|o| matches!(o.dir, AsmDir::Out | AsmDir::LateOut | AsmDir::InOut))
                    {
                        rf.set_gp64(op.vreg, tsc as i64);
                    }
                }
            }
            "mrs" if args.len() >= 2 => {
                if args[1].eq_ignore_ascii_case("cntvct_el0") {
                    let tsc = SIM_TSC.fetch_add(1, Ordering::Relaxed);
                    write_asm_dst(spec, rf, args[0], tsc);
                }
            }
            "mov" | "movq" | "movl" if args.len() >= 2 => {
                let v = eval_asm_src(spec, rf, args[1]);
                write_asm_dst(spec, rf, args[0], v);
            }
            "xchg" if args.len() >= 2 => {
                let v0 = eval_asm_src(spec, rf, args[0]);
                let v1 = eval_asm_src(spec, rf, args[1]);
                write_asm_dst(spec, rf, args[0], v1);
                write_asm_dst(spec, rf, args[1], v0);
            }
            "add" | "sub" | "xor" | "eor" => {
                let (lhs_tok, rhs_tok) = if args.len() >= 3 {
                    (args[1], args[2])
                } else if args.len() == 2 {
                    (args[0], args[1])
                } else {
                    continue;
                };
                let l = eval_asm_src(spec, rf, lhs_tok);
                let r = eval_asm_src(spec, rf, rhs_tok);
                let res = match mnem.as_str() {
                    "add" => l.wrapping_add(r),
                    "sub" => l.wrapping_sub(r),
                    _ => l ^ r,
                };
                write_asm_dst(spec, rf, args[0], res);
            }
            _ => {}
        }
    }
}
