//! Byte-exact stack/pointer execution helpers for [`super::MirVm`].

use super::float_vm::VmRegFile;
use super::{VmHeapState, VM_STACK_PTR_TAG};
use crate::mir::{MirPtrOffsetSpec, MirPtrOp};

pub(super) const VM_PTR_STACK_TAG_MASK: u64 = 0xFFFF_0000_0000_0000;
pub(super) const VM_PTR_STACK_TAG_BITS: u64 = 0x4000_0000_0000_0000;
pub(super) const VM_PTR_HEAP_TAG_BIT: u64 = 0x8000_0000_0000_0000;

#[inline]
pub(super) fn is_stack_ptr_tag(hi: i32) -> bool {
    (-4..=-1).contains(&hi)
}

#[inline]
pub(super) fn stack_ptr_abs_bytes(lo: i32, hi: i32) -> isize {
    (lo as isize) * 4 + ((-hi - 1) as isize)
}

#[inline]
pub(super) fn encode_stack_byte_ptr(abs_bytes: isize) -> (i32, i32) {
    let slot = abs_bytes.div_euclid(4) as i32;
    let sub = abs_bytes.rem_euclid(4) as i32;
    (slot, -1 - sub)
}

#[inline]
pub(super) fn stack_read_byte(vm_stack: &[i32], abs_byte: isize) -> u8 {
    if abs_byte < 0 {
        return 0;
    }
    let idx = abs_byte as usize;
    vm_stack
        .get(idx / 4)
        .map(|w| w.to_le_bytes()[idx % 4])
        .unwrap_or(0)
}

#[inline]
pub(super) fn stack_write_byte(vm_stack: &mut [i32], abs_byte: isize, val: u8) {
    if abs_byte < 0 {
        return;
    }
    let idx = abs_byte as usize;
    if let Some(w) = vm_stack.get_mut(idx / 4) {
        let mut bytes = w.to_le_bytes();
        bytes[idx % 4] = val;
        *w = i32::from_le_bytes(bytes);
    }
}

#[inline]
pub(super) fn decode_bytes_i64(buf: &[u8; 8], width_bytes: u8, signed: bool) -> i64 {
    match width_bytes {
        1 => {
            if signed {
                buf[0] as i8 as i64
            } else {
                buf[0] as u64 as i64
            }
        }
        2 => {
            let v = u16::from_le_bytes([buf[0], buf[1]]);
            if signed {
                v as i16 as i64
            } else {
                v as u64 as i64
            }
        }
        4 => {
            let v = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            if signed {
                v as i32 as i64
            } else {
                v as u64 as i64
            }
        }
        8 => i64::from_le_bytes(*buf),
        _ => 0,
    }
}

pub(super) fn read_ptr_bytes(
    vm_stack: &[i32],
    heap: &mut VmHeapState,
    lo: i32,
    hi: i32,
    byte_offset: u32,
    buf: &mut [u8],
) {
    if is_stack_ptr_tag(hi) {
        let abs = stack_ptr_abs_bytes(lo, hi) + byte_offset as isize;
        for (k, b) in buf.iter_mut().enumerate() {
            *b = stack_read_byte(vm_stack, abs + k as isize);
        }
    } else if hi > 0 {
        let off = (lo as isize + byte_offset as isize).max(0) as usize;
        heap.read_heap_bytes(hi, off, buf);
    } else {
        heap.record_null_deref();
        buf.fill(0);
    }
}

pub(super) fn write_ptr_bytes(
    vm_stack: &mut [i32],
    heap: &mut VmHeapState,
    lo: i32,
    hi: i32,
    byte_offset: u32,
    src: &[u8],
) {
    if is_stack_ptr_tag(hi) {
        let abs = stack_ptr_abs_bytes(lo, hi) + byte_offset as isize;
        for (k, &b) in src.iter().enumerate() {
            stack_write_byte(vm_stack, abs + k as isize, b);
        }
    } else if hi > 0 {
        let off = (lo as isize + byte_offset as isize).max(0) as usize;
        heap.write_heap_bytes(hi, off, src);
    } else {
        heap.record_null_deref();
    }
}

pub(super) fn exec_byte_ptr_op(
    pop: MirPtrOp,
    ptr_offsets: &[MirPtrOffsetSpec],
    rf: &mut VmRegFile,
    vm_stack: &mut [i32],
    heap: &mut VmHeapState,
    frame_base: usize,
    stack_cap: usize,
) {
    let read_pair = |stack: &[i32], slot: u16| -> (i32, i32) {
        let ps = frame_base + (slot as usize).min(stack_cap.saturating_sub(2));
        (stack[ps], stack[ps + 1])
    };
    let write_pair = |stack: &mut [i32], slot: u16, lo: i32, hi: i32| {
        let ps = frame_base + (slot as usize).min(stack_cap.saturating_sub(2));
        stack[ps] = lo;
        stack[ps + 1] = hi;
    };

    match pop {
        MirPtrOp::OffsetBytes {
            spec_idx,
            index_reg,
            has_index,
        } => {
            let Some(&MirPtrOffsetSpec {
                dst_ptr_slot,
                src_ptr_slot,
                static_bytes,
                elem_bytes,
            }) = ptr_offsets.get(spec_idx as usize)
            else {
                return;
            };
            let (lo, hi) = read_pair(vm_stack, src_ptr_slot);
            let idx = if has_index {
                rf.read_i64(index_reg)
            } else {
                0
            };
            let delta = (static_bytes as i64).saturating_add(idx.saturating_mul(elem_bytes as i64));
            if is_stack_ptr_tag(hi) {
                let abs = stack_ptr_abs_bytes(lo, hi).saturating_add(delta as isize);
                let (nlo, nhi) = encode_stack_byte_ptr(abs);
                write_pair(vm_stack, dst_ptr_slot, nlo, nhi);
            } else if hi > 0 {
                write_pair(vm_stack, dst_ptr_slot, (lo as i64).saturating_add(delta) as i32, hi);
            } else {
                let raw = (((hi as u32 as u64) << 32) | (lo as u32 as u64))
                    .wrapping_add(delta as u64);
                write_pair(
                    vm_stack,
                    dst_ptr_slot,
                    (raw & 0xFFFF_FFFF) as u32 as i32,
                    (raw >> 32) as u32 as i32,
                );
            }
        }
        MirPtrOp::LoadFromPtrBytes {
            dst,
            ptr_slot,
            byte_offset,
            width_bytes,
            signed,
        } => {
            let (lo, hi) = read_pair(vm_stack, ptr_slot);
            let w = (width_bytes as usize).min(8);
            let mut buf = [0u8; 8];
            read_ptr_bytes(vm_stack, heap, lo, hi, byte_offset, &mut buf[..w]);
            let val = decode_bytes_i64(&buf, width_bytes, signed);
            if width_bytes == 8 {
                rf.set_gp64(dst, val);
            } else {
                rf.set_gp32(dst, val as i32);
            }
        }
        MirPtrOp::StoreToPtrBytes {
            ptr_slot,
            byte_offset,
            src,
            width_bytes,
        } => {
            let (lo, hi) = read_pair(vm_stack, ptr_slot);
            let w = (width_bytes as usize).min(8);
            let raw = rf.read_i64(src).to_le_bytes();
            write_ptr_bytes(vm_stack, heap, lo, hi, byte_offset, &raw[..w]);
        }
        MirPtrOp::LoadFloatFromPtr {
            dst,
            ptr_slot,
            byte_offset,
            is_f64,
        } => {
            let (lo, hi) = read_pair(vm_stack, ptr_slot);
            let w = if is_f64 { 8 } else { 4 };
            let mut buf = [0u8; 8];
            read_ptr_bytes(vm_stack, heap, lo, hi, byte_offset, &mut buf[..w]);
            let bits = if is_f64 {
                u64::from_le_bytes(buf)
            } else {
                u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64
            };
            rf.set_fp(dst, bits);
        }
        MirPtrOp::StoreFloatToPtr {
            ptr_slot,
            byte_offset,
            src,
            is_f64,
        } => {
            let (lo, hi) = read_pair(vm_stack, ptr_slot);
            let w = if is_f64 { 8 } else { 4 };
            let bits = rf.fp_regs[src as usize].to_le_bytes();
            write_ptr_bytes(vm_stack, heap, lo, hi, byte_offset, &bits[..w]);
        }
        MirPtrOp::StackLoadBytes {
            dst,
            base_slot,
            byte_offset,
            width_bytes,
            signed,
        } => {
            let abs = ((frame_base + base_slot as usize) as isize) * 4 + byte_offset as isize;
            let w = (width_bytes as usize).min(8);
            let mut buf = [0u8; 8];
            for (k, b) in buf[..w].iter_mut().enumerate() {
                *b = stack_read_byte(vm_stack, abs + k as isize);
            }
            let val = decode_bytes_i64(&buf, width_bytes, signed);
            if width_bytes == 8 {
                rf.set_gp64(dst, val);
            } else {
                rf.set_gp32(dst, val as i32);
            }
        }
        MirPtrOp::StackStoreBytes {
            base_slot,
            byte_offset,
            src,
            width_bytes,
        } => {
            let abs = ((frame_base + base_slot as usize) as isize) * 4 + byte_offset as isize;
            let w = (width_bytes as usize).min(8);
            let raw = rf.read_i64(src).to_le_bytes();
            for (k, &b) in raw[..w].iter().enumerate() {
                stack_write_byte(vm_stack, abs + k as isize, b);
            }
        }
        MirPtrOp::PtrFromInt {
            dst_ptr_slot,
            addr_reg,
        } => {
            let raw = rf.read_u64(addr_reg);
            if (raw & VM_PTR_STACK_TAG_MASK) == VM_PTR_STACK_TAG_BITS {
                let abs = (raw & !VM_PTR_STACK_TAG_MASK) as isize;
                let (nlo, nhi) = encode_stack_byte_ptr(abs);
                write_pair(vm_stack, dst_ptr_slot, nlo, nhi);
            } else if (raw & VM_PTR_HEAP_TAG_BIT) != 0 && ((raw >> 32) & 0x7FFF_FFFF) > 0 {
                write_pair(
                    vm_stack,
                    dst_ptr_slot,
                    (raw & 0xFFFF_FFFF) as u32 as i32,
                    ((raw >> 32) & 0x7FFF_FFFF) as i32,
                );
            } else {
                write_pair(
                    vm_stack,
                    dst_ptr_slot,
                    (raw & 0xFFFF_FFFF) as u32 as i32,
                    (raw >> 32) as u32 as i32,
                );
            }
        }
        MirPtrOp::PtrToInt { dst, ptr_slot } => {
            let (lo, hi) = read_pair(vm_stack, ptr_slot);
            let val = if is_stack_ptr_tag(hi) {
                let abs = stack_ptr_abs_bytes(lo, hi).max(0) as u64;
                VM_PTR_STACK_TAG_BITS | (abs & !VM_PTR_STACK_TAG_MASK)
            } else if hi > 0 {
                VM_PTR_HEAP_TAG_BIT
                    | (((hi as u32 as u64) & 0x7FFF_FFFF) << 32)
                    | (lo as u32 as u64)
            } else {
                ((hi as u32 as u64) << 32) | (lo as u32 as u64)
            };
            rf.set_gp64(dst, val as i64);
        }
        MirPtrOp::CopyPtrSlot {
            dst_ptr_slot,
            src_ptr_slot,
        } => {
            let (lo, hi) = read_pair(vm_stack, src_ptr_slot);
            write_pair(vm_stack, dst_ptr_slot, lo, hi);
        }
        MirPtrOp::LoadParamPtr { .. }
        | MirPtrOp::CopyFromPtr { .. }
        | MirPtrOp::CopyToPtr { .. }
        | MirPtrOp::AddrOfSlot { .. }
        | MirPtrOp::OffsetPtr { .. }
        | MirPtrOp::AddrOfVecElem { .. } => {
            let _ = VM_STACK_PTR_TAG;
        }
    }
}
