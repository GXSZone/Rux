//! Reference VM interpreter semantics for Wave D1 `MirSimdOp` instructions.

use super::float_vm::VmRegFile;
use super::ptr_vm::{
    is_stack_ptr_tag, stack_ptr_abs_bytes, stack_read_byte, stack_write_byte,
    VM_PTR_HEAP_TAG_BIT, VM_PTR_STACK_TAG_BITS, VM_PTR_STACK_TAG_MASK,
};
use super::sys_heap::VmHeapState;
use crate::mir::{MirSimdKind, MirSimdOp};

enum SimdPtrTarget {
    StackAbs(isize),
    Heap { vid: i32, offset: isize },
    MemOrNull { raw_lo: i32, offset: isize },
}

#[inline]
fn resolve_simd_ptr(lo: i32, hi: i32, byte_delta: isize) -> SimdPtrTarget {
    if is_stack_ptr_tag(hi) {
        return SimdPtrTarget::StackAbs(stack_ptr_abs_bytes(lo, hi).saturating_add(byte_delta));
    }
    let raw = ((hi as u32 as u64) << 32) | (lo as u32 as u64);
    if (raw & VM_PTR_STACK_TAG_MASK) == VM_PTR_STACK_TAG_BITS {
        let base = (raw & !VM_PTR_STACK_TAG_MASK) as isize;
        return SimdPtrTarget::StackAbs(base.saturating_add(byte_delta));
    }
    if (raw & VM_PTR_HEAP_TAG_BIT) != 0 && ((raw >> 32) & 0x7FFF_FFFF) > 0 {
        let vid = ((raw >> 32) & 0x7FFF_FFFF) as i32;
        let base = (raw & 0xFFFF_FFFF) as u32 as isize;
        return SimdPtrTarget::Heap {
            vid,
            offset: base.saturating_add(byte_delta),
        };
    }
    if hi > 0 {
        return SimdPtrTarget::Heap {
            vid: hi,
            offset: (lo as isize).saturating_add(byte_delta),
        };
    }
    SimdPtrTarget::MemOrNull {
        raw_lo: lo,
        offset: (lo as isize).saturating_add(byte_delta),
    }
}

#[inline]
fn read_vec_slots(stack: &[i32], slot: u16) -> Result<[i32; 4], String> {
    let start = slot as usize;
    let end = start
        .checked_add(4)
        .ok_or_else(|| "MirVm SIMD vector slot overflow".to_string())?;
    let slice = stack.get(start..end).ok_or_else(|| {
        format!(
            "MirVm SIMD vector read {}..{} out of stack bounds ({})",
            start,
            end,
            stack.len()
        )
    })?;
    Ok([slice[0], slice[1], slice[2], slice[3]])
}

#[inline]
fn write_vec_slots(stack: &mut [i32], slot: u16, vals: [i32; 4]) -> Result<(), String> {
    let start = slot as usize;
    let end = start
        .checked_add(4)
        .ok_or_else(|| "MirVm SIMD vector slot overflow".to_string())?;
    let stack_len = stack.len();
    let slice = stack.get_mut(start..end).ok_or_else(|| {
        format!(
            "MirVm SIMD vector write {}..{} out of stack bounds ({})",
            start, end, stack_len
        )
    })?;
    slice.copy_from_slice(&vals);
    Ok(())
}

#[inline]
fn read_ptr_pair(stack: &[i32], ptr_slot: u16) -> Result<(i32, i32), String> {
    let start = ptr_slot as usize;
    let end = start
        .checked_add(2)
        .ok_or_else(|| "MirVm SIMD pointer slot overflow".to_string())?;
    let pair = stack.get(start..end).ok_or_else(|| {
        format!(
            "MirVm SIMD pointer slot {}..{} out of stack bounds ({})",
            start,
            end,
            stack.len()
        )
    })?;
    Ok((pair[0], pair[1]))
}

#[inline]
fn bytes16_to_lanes(buf: &[u8; 16]) -> [i32; 4] {
    [
        i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
        i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
        i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        i32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
    ]
}

#[inline]
fn lanes_to_bytes16(lanes: [i32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (k, &lane) in lanes.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&lane.to_le_bytes());
    }
    out
}

#[inline]
fn scaled_byte_delta(regs: &VmRegFile, idx_reg: u16, scale_bytes: u16) -> isize {
    let idx = if (idx_reg as usize) < regs.regs.len() {
        regs.read_i64(idx_reg)
    } else {
        0
    };
    let scale = if scale_bytes == 0 {
        4i64
    } else {
        scale_bytes as i64
    };
    idx.wrapping_mul(scale) as isize
}

fn read_16_at_ptr(
    stack: &[i32],
    mem: &[u8],
    heap: Option<&mut VmHeapState>,
    ptr_slot: u16,
    byte_delta: isize,
) -> Result<[i32; 4], String> {
    let (lo, hi) = read_ptr_pair(stack, ptr_slot)?;
    let mut buf = [0u8; 16];
    match resolve_simd_ptr(lo, hi, byte_delta) {
        SimdPtrTarget::StackAbs(abs) => {
            for (k, b) in buf.iter_mut().enumerate() {
                *b = stack_read_byte(stack, abs + k as isize);
            }
            Ok(bytes16_to_lanes(&buf))
        }
        SimdPtrTarget::Heap { vid, offset } => {
            let h = heap.ok_or_else(|| {
                format!("MirVm SIMD heap pointer (id={}) requires VmHeapState", vid)
            })?;
            h.read_heap_bytes(vid, offset.max(0) as usize, &mut buf);
            Ok(bytes16_to_lanes(&buf))
        }
        SimdPtrTarget::MemOrNull { raw_lo, offset } => {
            if hi == 0 && (raw_lo > 0 || byte_delta > 0) && offset >= 0 && (offset as usize) < mem.len() {
                let start = offset as usize;
                for (k, b) in buf.iter_mut().enumerate() {
                    *b = mem.get(start + k).copied().unwrap_or(0);
                }
                Ok(bytes16_to_lanes(&buf))
            } else {
                if let Some(h) = heap {
                    h.record_null_deref();
                }
                Err("MirVm SIMD null pointer dereference on Load4I32".to_string())
            }
        }
    }
}

fn write_16_at_ptr(
    stack: &mut [i32],
    heap: Option<&mut VmHeapState>,
    ptr_slot: u16,
    byte_delta: isize,
    vals: [i32; 4],
) -> Result<(), String> {
    let (lo, hi) = read_ptr_pair(stack, ptr_slot)?;
    let buf = lanes_to_bytes16(vals);
    match resolve_simd_ptr(lo, hi, byte_delta) {
        SimdPtrTarget::StackAbs(abs) => {
            for (k, &b) in buf.iter().enumerate() {
                stack_write_byte(stack, abs + k as isize, b);
            }
            Ok(())
        }
        SimdPtrTarget::Heap { vid, offset } => {
            let h = heap.ok_or_else(|| {
                format!("MirVm SIMD heap pointer (id={}) requires VmHeapState", vid)
            })?;
            h.write_heap_bytes(vid, offset.max(0) as usize, &buf);
            Ok(())
        }
        SimdPtrTarget::MemOrNull { .. } => {
            if let Some(h) = heap {
                h.record_null_deref();
            }
            Err("MirVm SIMD null pointer dereference on Store4I32".to_string())
        }
    }
}

#[inline]
fn read_f32_bits(regs: &VmRegFile, fp_regs: &[u64], vreg: u16) -> u32 {
    let idx = vreg as usize;
    if regs.is_fp.get(idx).copied().unwrap_or(false) {
        regs.fp_regs.get(idx).copied().unwrap_or(0) as u32
    } else if !fp_regs.is_empty() {
        fp_regs.get(idx).copied().unwrap_or(0) as u32
    } else if let Some(&bits) = regs.fp_regs.get(idx).filter(|&&b| b != 0) {
        bits as u32
    } else {
        regs.regs.get(idx).copied().unwrap_or(0) as u32
    }
}

#[inline]
fn write_f32_bits(regs: &mut VmRegFile, fp_regs: &mut Vec<u64>, vreg: u16, bits: u32) {
    let idx = vreg as usize;
    if idx < regs.fp_regs.len() {
        regs.set_fp(vreg, bits as u64);
    }
    if idx < fp_regs.len() {
        fp_regs[idx] = bits as u64;
    }
}

/// Executes a single `MirInst::SimdOp` against the reference MIR VM registers and stack slots.
pub(super) fn exec_simd_op(
    sop: MirSimdOp,
    regs: &mut VmRegFile,
    fp_regs: &mut Vec<u64>,
    stack: &mut [i32],
    mem: &[u8],
) -> Result<(), String> {
    exec_simd_op_with_heap(sop, regs, fp_regs, stack, mem, None)
}

/// Executes a single `MirInst::SimdOp` with optional heap state for tagged heap pointers.
pub(super) fn exec_simd_op_with_heap(
    sop: MirSimdOp,
    regs: &mut VmRegFile,
    fp_regs: &mut Vec<u64>,
    stack: &mut [i32],
    mem: &[u8],
    heap: Option<&mut VmHeapState>,
) -> Result<(), String> {
    match sop.kind {
        MirSimdKind::Load4I32 => {
            let delta = scaled_byte_delta(regs, sop.b, sop.c);
            let lanes = read_16_at_ptr(stack, mem, heap, sop.a, delta)?;
            write_vec_slots(stack, sop.dst, lanes)
        }
        MirSimdKind::Store4I32 => {
            let delta = scaled_byte_delta(regs, sop.a, sop.c);
            let lanes = read_vec_slots(stack, sop.b)?;
            write_16_at_ptr(stack, heap, sop.dst, delta, lanes)
        }
        MirSimdKind::Load4Local => {
            let lanes = read_vec_slots(stack, sop.a)?;
            write_vec_slots(stack, sop.dst, lanes)
        }
        MirSimdKind::Splat4I32 => {
            let val = regs.regs.get(sop.a as usize).copied().unwrap_or(0);
            write_vec_slots(stack, sop.dst, [val; 4])
        }
        MirSimdKind::Splat4F32 => {
            let bits = read_f32_bits(regs, fp_regs, sop.a) as i32;
            write_vec_slots(stack, sop.dst, [bits; 4])
        }
        MirSimdKind::Add4I32 | MirSimdKind::Sub4I32 | MirSimdKind::Mul4I32 => {
            let va = read_vec_slots(stack, sop.a)?;
            let vb = read_vec_slots(stack, sop.b)?;
            let mut out = [0i32; 4];
            for k in 0..4 {
                out[k] = match sop.kind {
                    MirSimdKind::Add4I32 => va[k].wrapping_add(vb[k]),
                    MirSimdKind::Sub4I32 => va[k].wrapping_sub(vb[k]),
                    MirSimdKind::Mul4I32 => va[k].wrapping_mul(vb[k]),
                    _ => unreachable!(),
                };
            }
            write_vec_slots(stack, sop.dst, out)
        }
        MirSimdKind::Dot4I32 => {
            let va = read_vec_slots(stack, sop.a)?;
            let vb = read_vec_slots(stack, sop.b)?;
            let mut out = if (sop.lane_mask & 1) != 0 {
                read_vec_slots(stack, sop.dst)?
            } else {
                [0i32; 4]
            };
            for k in 0..4 {
                out[k] = out[k].wrapping_add(va[k].wrapping_mul(vb[k]));
            }
            write_vec_slots(stack, sop.dst, out)
        }
        MirSimdKind::Sum4I32 => {
            let va = read_vec_slots(stack, sop.a)?;
            let sum = va[0]
                .wrapping_add(va[1])
                .wrapping_add(va[2])
                .wrapping_add(va[3]);
            if (sop.dst as usize) < regs.regs.len() {
                regs.set_gp32(sop.dst, sum);
            }
            Ok(())
        }
        MirSimdKind::Add4F32 | MirSimdKind::Mul4F32 => {
            let va = read_vec_slots(stack, sop.a)?;
            let vb = read_vec_slots(stack, sop.b)?;
            let mut out = [0i32; 4];
            for k in 0..4 {
                let fa = f32::from_bits(va[k] as u32);
                let fb = f32::from_bits(vb[k] as u32);
                let res = if matches!(sop.kind, MirSimdKind::Add4F32) {
                    fa + fb
                } else {
                    fa * fb
                };
                out[k] = res.to_bits() as i32;
            }
            write_vec_slots(stack, sop.dst, out)
        }
        MirSimdKind::Fma4F32 => {
            let va = read_vec_slots(stack, sop.a)?;
            let vb = read_vec_slots(stack, sop.b)?;
            let vc = read_vec_slots(stack, sop.c)?;
            let mut out = [0i32; 4];
            for k in 0..4 {
                let fa = f32::from_bits(va[k] as u32);
                let fb = f32::from_bits(vb[k] as u32);
                let fc = f32::from_bits(vc[k] as u32);
                out[k] = ((fa * fb) + fc).to_bits() as i32;
            }
            write_vec_slots(stack, sop.dst, out)
        }
        MirSimdKind::Sum4F32 => {
            let va = read_vec_slots(stack, sop.a)?;
            let f0 = f32::from_bits(va[0] as u32);
            let f1 = f32::from_bits(va[1] as u32);
            let f2 = f32::from_bits(va[2] as u32);
            let f3 = f32::from_bits(va[3] as u32);
            let sum = (f0 + f1) + (f2 + f3);
            write_f32_bits(regs, fp_regs, sop.dst, sum.to_bits());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SymbolId;
    use crate::mir::vm::MirVm;
    use crate::mir::{FloatCvtKind, MirFloatOp, MirFunction, MirInst, MirOptStats, MirPtrOp};

    fn sop(kind: MirSimdKind, lane_mask: u8, dst: u16, a: u16, b: u16, c: u16) -> MirSimdOp {
        MirSimdOp {
            kind,
            lane_mask,
            dst,
            a,
            b,
            c,
        }
    }

    #[test]
    fn test_vm_simd_integer_and_dot_ops() {
        let mut regs = VmRegFile::new(8);
        let mut fp = Vec::new();
        let mut stack = vec![0i32; 32];

        // Stack pointer at slot 16 (`VM_STACK_PTR_TAG = -1`), data `[10, -20, i32::MAX, 4]` at slot 16..20.
        stack[16..20].copy_from_slice(&[10, -20, i32::MAX, 4]);
        stack[20..24].copy_from_slice(&[1, 2, 3, 4]);
        stack[0] = 16;
        stack[1] = super::super::VM_STACK_PTR_TAG;
        regs.set_gp32(1, 0);
        regs.set_gp32(2, 1);

        exec_simd_op(sop(MirSimdKind::Load4I32, 0xF, 4, 0, 1, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[4..8], &[10, -20, i32::MAX, 4]);

        // Load with index=1, scale_bytes=16 -> slot 20..24.
        exec_simd_op(sop(MirSimdKind::Load4I32, 0xF, 8, 0, 2, 16), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[8..12], &[1, 2, 3, 4]);

        exec_simd_op(sop(MirSimdKind::Add4I32, 0xF, 12, 4, 8, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[12..16], &[11, -18, i32::MIN + 2, 8]);

        exec_simd_op(sop(MirSimdKind::Sub4I32, 0xF, 12, 4, 8, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[12..16], &[9, -22, i32::MAX - 3, 0]);

        exec_simd_op(sop(MirSimdKind::Mul4I32, 0xF, 12, 4, 8, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[12..16], &[10, -40, i32::MAX.wrapping_mul(3), 16]);

        // Dot4I32 overwrite (lane_mask = 0) then accumulate (lane_mask = 1).
        exec_simd_op(sop(MirSimdKind::Dot4I32, 0, 24, 4, 8, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[24..28], &[10, -40, i32::MAX.wrapping_mul(3), 16]);
        exec_simd_op(sop(MirSimdKind::Dot4I32, 1, 24, 4, 8, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(
            &stack[24..28],
            &[20, -80, i32::MAX.wrapping_mul(3).wrapping_mul(2), 32]
        );

        exec_simd_op(sop(MirSimdKind::Sum4I32, 0xF, 3, 24, 0, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        let expected_sum = 20i32
            .wrapping_add(-80)
            .wrapping_add(i32::MAX.wrapping_mul(6))
            .wrapping_add(32);
        assert_eq!(regs.regs[3], expected_sum);

        // Splat4I32 + Load4Local + Store4I32 back to slot 20..24.
        regs.set_gp32(4, -77);
        exec_simd_op(sop(MirSimdKind::Splat4I32, 0xF, 28, 4, 0, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        exec_simd_op(sop(MirSimdKind::Load4Local, 0xF, 12, 28, 0, 0), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        exec_simd_op(sop(MirSimdKind::Store4I32, 0xF, 0, 2, 12, 16), &mut regs, &mut fp, &mut stack, &[]).unwrap();
        assert_eq!(&stack[20..24], &[-77, -77, -77, -77]);
    }

    #[test]
    fn test_vm_simd_float_ops_and_heap_pointers() {
        let mut regs = VmRegFile::new(8);
        let mut fp = Vec::new();
        let mut stack = vec![0i32; 32];
        let mut heap = VmHeapState::default();

        let vid = heap.alloc_zero(32);
        let mut init_bytes = Vec::new();
        for f in [1.5f32, -2.0, 3.25, 4.5] {
            init_bytes.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        heap.write_heap_bytes(vid, 16, &init_bytes);
        stack[0] = 0;
        stack[1] = vid;
        regs.set_gp32(0, 1);

        exec_simd_op_with_heap(
            sop(MirSimdKind::Load4I32, 0xF, 4, 0, 0, 16),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();

        regs.set_fp(1, 2.0f32.to_bits() as u64);
        exec_simd_op_with_heap(
            sop(MirSimdKind::Splat4F32, 0xF, 8, 1, 0, 0),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();

        exec_simd_op_with_heap(
            sop(MirSimdKind::Add4F32, 0xF, 12, 4, 8, 0),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();
        exec_simd_op_with_heap(
            sop(MirSimdKind::Mul4F32, 0xF, 16, 4, 8, 0),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();
        exec_simd_op_with_heap(
            sop(MirSimdKind::Fma4F32, 0xF, 20, 4, 8, 12),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();

        // Expected: (a * 2.0) + (a + 2.0) = [6.5, -4.0, 11.75, 15.5], sum = 29.75.
        assert_eq!(f32::from_bits(stack[12] as u32), 3.5);
        assert_eq!(f32::from_bits(stack[13] as u32), 0.0);
        assert_eq!(f32::from_bits(stack[16] as u32), 3.0);
        assert_eq!(f32::from_bits(stack[17] as u32), -4.0);
        exec_simd_op_with_heap(
            sop(MirSimdKind::Sum4F32, 0xF, 2, 20, 0, 0),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();
        assert_eq!(f32::from_bits(regs.fp_regs[2] as u32), 29.75f32);

        // Store result vector to heap offset 0 via tagged 64-bit heap pointer.
        let tagged = VM_PTR_HEAP_TAG_BIT | (((vid as u32 as u64) & 0x7FFF_FFFF) << 32);
        stack[2] = (tagged & 0xFFFF_FFFF) as u32 as i32;
        stack[3] = (tagged >> 32) as u32 as i32;
        regs.set_gp32(0, 0);
        exec_simd_op_with_heap(
            sop(MirSimdKind::Store4I32, 0xF, 2, 0, 20, 16),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();
        let mut rb = [0u8; 16];
        heap.read_heap_bytes(vid, 0, &mut rb);
        let lanes = bytes16_to_lanes(&rb);
        assert_eq!(f32::from_bits(lanes[0] as u32), 6.5);
        assert_eq!(f32::from_bits(lanes[1] as u32), -4.0);
        assert_eq!(f32::from_bits(lanes[2] as u32), 11.75);
        assert_eq!(f32::from_bits(lanes[3] as u32), 15.5);

        // Verify 64-bit tagged stack pointer (`VM_PTR_STACK_TAG_BITS`) resolves before heap `hi > 0`.
        let tagged_stack = VM_PTR_STACK_TAG_BITS | (20u64 * 4);
        stack[2] = (tagged_stack & 0xFFFF_FFFF) as u32 as i32;
        stack[3] = (tagged_stack >> 32) as u32 as i32;
        exec_simd_op_with_heap(
            sop(MirSimdKind::Load4I32, 0xF, 24, 2, 0, 16),
            &mut regs,
            &mut fp,
            &mut stack,
            &[],
            Some(&mut heap),
        )
        .unwrap();
        assert_eq!(&stack[24..28], &stack[20..24]);
    }

    #[test]
    fn test_mir_vm_end_to_end_simd_program() {
        let mf = MirFunction {
            name_sym: SymbolId(0),
            symbol_name: "entry".to_string(),
            agg_slots: 20,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: vec![2.5f32.to_bits() as u64],
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            insts: vec![
                MirInst::LoadImm { dst: 0, imm: 5 },
                MirInst::SimdOp(sop(MirSimdKind::Splat4I32, 0xF, 0, 0, 0, 0)),
                MirInst::LoadImm { dst: 1, imm: 3 },
                MirInst::SimdOp(sop(MirSimdKind::Splat4I32, 0xF, 4, 1, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Dot4I32, 0, 8, 0, 4, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Dot4I32, 1, 8, 0, 4, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4I32, 0xF, 2, 8, 0, 0)),
                MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                    ptr_slot: 12,
                    base_slot: 8,
                    index_reg: 0,
                    has_index: false,
                }),
                MirInst::LoadImm { dst: 3, imm: 0 },
                MirInst::SimdOp(sop(MirSimdKind::Load4I32, 0xF, 14, 12, 3, 4)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4I32, 0xF, 4, 14, 0, 0)),
                MirInst::FloatOp(MirFloatOp::LoadConst {
                    dst: 5,
                    pool_idx: 0,
                    is_f64: false,
                }),
                MirInst::SimdOp(sop(MirSimdKind::Splat4F32, 0xF, 0, 5, 0, 0)),
                MirInst::SimdOp(sop(MirSimdKind::Sum4F32, 0xF, 6, 0, 0, 0)),
                MirInst::FloatOp(MirFloatOp::Cvt {
                    kind: FloatCvtKind::F32ToI32,
                    dst: 7,
                    src: 6,
                }),
                MirInst::BinOp {
                    op: crate::core::BinaryOp::Add,
                    dst: 0,
                    lhs: 2,
                    rhs: 7,
                },
                MirInst::BinOp {
                    op: crate::core::BinaryOp::Add,
                    dst: 0,
                    lhs: 0,
                    rhs: 4,
                },
                MirInst::Ret { src: 0 },
            ], debug_meta: None,
        };
        let module = crate::mir::MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: std::collections::HashMap::new(),
            name_to_fn: std::collections::HashMap::new(),
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(), source_files: None,
        };
        let (ret, _, audit) = MirVm::execute_audited(&module, &[]).unwrap();
        // (5*3*2)*4 = 120, plus 120 from Load4I32, plus 2.5*4 = 10 -> 250.
        assert_eq!(ret, 250);
        assert_eq!(audit.double_frees, 0);
        assert_eq!(audit.use_after_frees, 0);
    }
}
