//! Reference MIR VM execution for Wave C2 `MirInst::StdRt` operations
//! (`Alloc`, `AllocZeroed`, `Realloc`, `Dealloc`, `TlsGet`, `PanicAbort`,
//! `CatchUnwind`, `UnwindPush`, `UnwindPop`, `UnwindRaise`).

use super::float_vm::VmRegFile;
use super::ptr_vm::{
    encode_stack_byte_ptr, read_ptr_bytes, write_ptr_bytes, VM_PTR_HEAP_TAG_BIT,
    VM_PTR_STACK_TAG_BITS, VM_PTR_STACK_TAG_MASK,
};
use super::sys_heap::VmHeapState;
use super::VM_FN_PTR_TAG;
use crate::mir::{MirModule, StdRtOp};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub(super) struct VmDropNode {
    pub(super) token: usize,
    pub(super) drop_fn_idx: usize,
    pub(super) obj_ptr: u64,
}

/// Thread-local VM runtime state for Wave C2 TLS slots and shadow unwind frames.
pub(super) struct VmStdRtState {
    tls_slots: HashMap<u64, u64>,
    tls_init_fn_keys: HashMap<usize, u64>,
    next_tls_key: u64,
    unwind_frames: Vec<Vec<VmDropNode>>,
    next_drop_token: usize,
    unwinding_payload: Option<u64>,
}

impl Default for VmStdRtState {
    fn default() -> Self {
        Self {
            tls_slots: HashMap::new(),
            tls_init_fn_keys: HashMap::new(),
            next_tls_key: 1,
            unwind_frames: Vec::new(),
            next_drop_token: 1,
            unwinding_payload: None,
        }
    }
}

impl VmStdRtState {
    #[inline]
    fn alloc_tls_key(&mut self) -> u64 {
        let k = self.next_tls_key.max(1);
        self.next_tls_key = k + 1;
        k
    }

    #[inline]
    fn alloc_drop_token(&mut self) -> usize {
        let t = self.next_drop_token.max(1);
        self.next_drop_token = t + 1;
        t
    }

    #[inline]
    pub(super) fn is_unwinding(&self) -> bool {
        self.unwinding_payload.is_some()
    }

    fn key_for_tls_init_fn(&mut self, init_fn_idx: usize) -> u64 {
        if let Some(&k) = self.tls_init_fn_keys.get(&init_fn_idx) {
            k
        } else {
            let k = self.alloc_tls_key();
            self.tls_init_fn_keys.insert(init_fn_idx, k);
            k
        }
    }

    #[inline]
    fn get_tls_val(&self, key: u64) -> Option<u64> {
        self.tls_slots.get(&key).copied().filter(|&v| v != 0)
    }

    #[inline]
    fn set_tls_val(&mut self, key: u64, val: u64) {
        self.tls_slots.insert(key, val);
    }

    #[inline]
    fn push_unwind_frame(&mut self) {
        self.unwind_frames.push(Vec::new());
    }

    #[inline]
    fn pop_unwind_frame(&mut self) {
        let _ = self.unwind_frames.pop();
    }

    #[inline]
    fn has_active_unwind_frame(&self) -> bool {
        !self.unwind_frames.is_empty()
    }

    fn push_drop_node(&mut self, drop_fn_idx: usize, obj_ptr: u64) -> usize {
        if self.unwind_frames.is_empty() {
            return 0;
        }
        let token = self.alloc_drop_token();
        if let Some(top) = self.unwind_frames.last_mut() {
            top.push(VmDropNode {
                token,
                drop_fn_idx,
                obj_ptr,
            });
        }
        token
    }

    fn remove_drop_token(&mut self, tok: usize) {
        if tok == 0 {
            return;
        }
        for frame in self.unwind_frames.iter_mut().rev() {
            if let Some(pos) = frame.iter().rposition(|n| n.token == tok) {
                frame.remove(pos);
                break;
            }
        }
    }

    #[inline]
    fn pop_top_drop_node(&mut self) -> Option<VmDropNode> {
        self.unwind_frames.last_mut().and_then(|f| f.pop())
    }

    #[inline]
    fn take_unwind_payload(&mut self) -> u64 {
        self.unwinding_payload.take().unwrap_or(0)
    }

    fn raise_unwind(
        &mut self,
        payload: u64,
        fn_len: usize,
        mut run_drop: impl FnMut(&mut Self, usize, u64),
    ) -> bool {
        if self.unwind_frames.is_empty() {
            return false;
        }
        while let Some(node) = self.pop_top_drop_node() {
            if node.drop_fn_idx < fn_len {
                run_drop(self, node.drop_fn_idx, node.obj_ptr);
            }
        }
        self.unwinding_payload = Some(payload);
        true
    }
}

#[inline]
fn decode_vm_ptr_u64_to_lo_hi(raw: u64) -> (i32, i32) {
    if (raw & VM_PTR_STACK_TAG_MASK) == VM_PTR_STACK_TAG_BITS {
        let abs = (raw & !VM_PTR_STACK_TAG_MASK) as isize;
        encode_stack_byte_ptr(abs)
    } else if (raw & VM_PTR_HEAP_TAG_BIT) != 0 && ((raw >> 32) & 0x7FFF_FFFF) > 0 {
        (
            (raw & 0xFFFF_FFFF) as u32 as i32,
            ((raw >> 32) & 0x7FFF_FFFF) as i32,
        )
    } else {
        (
            (raw & 0xFFFF_FFFF) as u32 as i32,
            (raw >> 32) as u32 as i32,
        )
    }
}

#[inline]
fn decode_vm_ptr_u64_to_param_i64(raw: u64) -> i64 {
    if (raw & VM_PTR_STACK_TAG_MASK) == VM_PTR_STACK_TAG_BITS
        || ((raw & VM_PTR_HEAP_TAG_BIT) != 0 && ((raw >> 32) & 0x7FFF_FFFF) > 0)
    {
        let (lo, hi) = decode_vm_ptr_u64_to_lo_hi(raw);
        (((hi as u32 as u64) << 32) | (lo as u32 as u64)) as i64
    } else {
        raw as i64
    }
}

#[inline]
fn decode_fn_idx(module: &MirModule, raw: u64) -> Option<usize> {
    if (raw >> 32) as i32 == VM_FN_PTR_TAG {
        let idx = (raw & 0xFFFF_FFFF) as usize;
        if idx < module.functions.len() {
            return Some(idx);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn exec_std_rt_op(
    module: &MirModule,
    op: StdRtOp,
    dst: u16,
    a: u16,
    b: u16,
    c: u16,
    rf: &mut VmRegFile,
    vm_stack: &mut Vec<i32>,
    rodata: &[u8],
    heap: &mut VmHeapState,
    rt: &mut VmStdRtState,
    stdout: &mut String,
    call_fn: &mut dyn FnMut(
        usize,
        &[i64],
        &mut VmHeapState,
        &mut Vec<i32>,
        &mut VmStdRtState,
        &mut String,
    ) -> u64,
) {
    match op {
        StdRtOp::Alloc | StdRtOp::AllocZeroed => {
            let sz = (rf.read_u64(a) as usize).max(1).min(64 * 1024 * 1024);
            let vid = heap.alloc_zero(sz);
            let ptr_raw = VM_PTR_HEAP_TAG_BIT | ((vid as u64) << 32);
            if let Some(d) = op.dst_vreg(dst) {
                rf.set_gp64(d, ptr_raw as i64);
            }
        }
        StdRtOp::Realloc => {
            let old_raw = rf.read_u64(a);
            let new_sz = (rf.read_u64(b) as usize).min(64 * 1024 * 1024);
            let res_raw = if old_raw == 0 {
                if new_sz == 0 {
                    0
                } else {
                    let vid = heap.alloc_zero(new_sz);
                    VM_PTR_HEAP_TAG_BIT | ((vid as u64) << 32)
                }
            } else if new_sz == 0 {
                if (old_raw & VM_PTR_HEAP_TAG_BIT) != 0 {
                    let old_vid = ((old_raw >> 32) & 0x7FFF_FFFF) as i32;
                    heap.free(old_vid);
                }
                0
            } else if (old_raw & VM_PTR_HEAP_TAG_BIT) != 0 {
                let old_vid = ((old_raw >> 32) & 0x7FFF_FFFF) as i32;
                let old_bytes = heap.read_vec_bytes(old_vid, new_sz).unwrap_or_default();
                let new_vid = heap.alloc_zero(new_sz);
                if !old_bytes.is_empty() {
                    heap.write_heap_bytes(new_vid, 0, &old_bytes);
                }
                heap.free(old_vid);
                VM_PTR_HEAP_TAG_BIT | ((new_vid as u64) << 32)
            } else {
                let vid = heap.alloc_zero(new_sz);
                VM_PTR_HEAP_TAG_BIT | ((vid as u64) << 32)
            };
            if let Some(d) = op.dst_vreg(dst) {
                rf.set_gp64(d, res_raw as i64);
            }
        }
        StdRtOp::Dealloc => {
            let ptr_raw = rf.read_u64(a);
            if ptr_raw != 0 && (ptr_raw & VM_PTR_HEAP_TAG_BIT) != 0 {
                let vid = ((ptr_raw >> 32) & 0x7FFF_FFFF) as i32;
                heap.free(vid);
            }
        }
        StdRtOp::TlsGet => {
            let key_slot_raw = rf.read_u64(a);
            let init_fn_raw = rf.read_u64(b);
            let init_idx = decode_fn_idx(module, init_fn_raw);
            let mut key = if key_slot_raw != 0 {
                let (k_lo, k_hi) = decode_vm_ptr_u64_to_lo_hi(key_slot_raw);
                let mut buf = [0u8; 8];
                read_ptr_bytes(vm_stack, heap, k_lo, k_hi, 0, &mut buf);
                u64::from_le_bytes(buf)
            } else {
                0
            };
            if key == 0 {
                if let Some(fidx) = init_idx {
                    if module.functions[fidx]
                        .symbol_name
                        .starts_with("__rux_tls_init_box_")
                    {
                        key = rt.key_for_tls_init_fn(fidx);
                    }
                }
                if key == 0 {
                    key = rt.alloc_tls_key();
                }
                if key_slot_raw != 0 {
                    let (k_lo, k_hi) = decode_vm_ptr_u64_to_lo_hi(key_slot_raw);
                    write_ptr_bytes(vm_stack, heap, k_lo, k_hi, 0, &key.to_le_bytes());
                }
            }
            let val_ptr = if let Some(existing) = rt.get_tls_val(key) {
                existing
            } else if let Some(fidx) = init_idx {
                let v = call_fn(fidx, &[], heap, vm_stack, rt, stdout);
                rt.set_tls_val(key, v);
                v
            } else {
                0
            };
            if let Some(d) = op.dst_vreg(dst) {
                rf.set_gp64(d, val_ptr as i64);
            }
        }
        StdRtOp::PanicAbort => {
            let msg_ptr = rf.read_u64(a);
            let msg_len = (rf.read_u64(b) as usize).min(4096);
            if msg_ptr != 0 && msg_len > 0 {
                let (lo, hi) = decode_vm_ptr_u64_to_lo_hi(msg_ptr);
                if hi == 0 && lo < 0 {
                    let off = (-lo - 1) as usize;
                    if let Some(bytes) = rodata.get(off..off.saturating_add(msg_len)) {
                        stdout.push_str(&String::from_utf8_lossy(bytes));
                    }
                } else {
                    let mut buf = vec![0u8; msg_len];
                    read_ptr_bytes(vm_stack, heap, lo, hi, 0, &mut buf);
                    stdout.push_str(&String::from_utf8_lossy(&buf));
                }
            }
            heap.record_assertion_failed(0);
        }
        StdRtOp::CatchUnwind => {
            let fn_raw = rf.read_u64(a);
            let env_raw = rf.read_u64(b);
            let payload = if let Some(target_idx) = decode_fn_idx(module, fn_raw) {
                rt.push_unwind_frame();
                let env_arg = decode_vm_ptr_u64_to_param_i64(env_raw);
                let _ = call_fn(target_idx, &[env_arg], heap, vm_stack, rt, stdout);
                rt.pop_unwind_frame();
                rt.take_unwind_payload()
            } else {
                0
            };
            if let Some(d) = op.dst_vreg(dst) {
                rf.set_gp64(d, payload as i64);
            }
        }
        StdRtOp::UnwindPush => {
            let tok = if rt.has_active_unwind_frame() {
                let df_raw = rf.read_u64(a);
                let obj_raw = rf.read_u64(b);
                let drop_fn_idx = decode_fn_idx(module, df_raw).unwrap_or(usize::MAX);
                rt.push_drop_node(drop_fn_idx, obj_raw)
            } else {
                0
            };
            if let Some(d) = op.dst_vreg(dst) {
                rf.set_gp64(d, tok as i64);
            }
        }
        StdRtOp::UnwindPop => {
            let tok = rf.read_u64(a) as usize;
            rt.remove_drop_token(tok);
        }
        StdRtOp::UnwindRaise => {
            let raw_p = rf.read_u64(a);
            let payload = if raw_p == 0 { 1 } else { raw_p };
            let caught = rt.raise_unwind(payload, module.functions.len(), |rt_ref, tidx, obj_ptr| {
                let arg = decode_vm_ptr_u64_to_param_i64(obj_ptr);
                let _ = call_fn(tidx, &[arg], heap, vm_stack, rt_ref, stdout);
            });
            if !caught {
                heap.record_assertion_failed(0);
            }
        }
    }
    let _ = c;
}
