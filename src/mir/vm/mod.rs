//! # DP4 `mir::vm` — Authoritative Reference MIR Virtual Machine
//!
//! Executes platform-independent three-address MIR with deterministic two's-complement 32-bit
//! arithmetic, packed 32-bit byte slices, and zero-libc OS intrinsics.

mod a3_vm;
mod float_vm;
mod ptr_vm;

use crate::core::BinaryOp;
use crate::mir::{
    MirAtomicOp, MirFunction, MirInst, MirModule, MirPtrOp, MirVecOp, SysIntrinsic,
};
use float_vm::{float_max_vreg, VmRegFile};
use ptr_vm::{
    exec_byte_ptr_op, is_stack_ptr_tag, stack_ptr_abs_bytes, stack_read_byte, stack_write_byte,
};
use std::collections::HashMap;
use std::fs;

/// Heap allocation and reclamation audit report produced by [`MirVm::execute_audited`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HeapAudit {
    pub total_allocs: usize,
    pub total_frees: usize,
    pub live_allocs: usize,
    pub live_bytes: usize,
    pub double_frees: usize,
    pub use_after_frees: usize,
    pub assertion_failed: Option<u32>,
}

const VM_STACK_PTR_TAG: i32 = -1;

#[derive(Default)]
struct VmHeapState {
    vecs: Vec<Vec<u8>>,
    live_slot_bytes: HashMap<i32, usize>,
    total_allocs: usize,
    total_frees: usize,
    live_bytes: usize,
    double_frees: usize,
    use_after_frees: usize,
    null_derefs: usize,
    assertion_failed: Option<u32>,
}

impl VmHeapState {
    fn alloc(&mut self, cap_bytes: usize) -> i32 {
        self.vecs.push(Vec::with_capacity(cap_bytes));
        let vid = self.vecs.len() as i32;
        self.total_allocs += 1;
        self.live_bytes += cap_bytes;
        self.live_slot_bytes.insert(vid, cap_bytes);
        vid
    }

    fn alloc_zero(&mut self, bytes: usize) -> i32 {
        self.vecs.push(vec![0u8; bytes]);
        let vid = self.vecs.len() as i32;
        self.total_allocs += 1;
        self.live_bytes += bytes;
        self.live_slot_bytes.insert(vid, bytes);
        vid
    }

    fn record_grow(&mut self, vid: i32, new_cap_bytes: usize) {
        if let Some(old_bytes) = self.live_slot_bytes.insert(vid, new_cap_bytes) {
            self.total_frees += 1;
            self.total_allocs += 1;
            self.live_bytes = self.live_bytes.saturating_sub(old_bytes) + new_cap_bytes;
        }
    }

    fn free(&mut self, vid: i32) {
        if vid > 0 {
            if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                hv.clear();
                hv.shrink_to_fit();
            }
            if let Some(bytes) = self.live_slot_bytes.remove(&vid) {
                self.total_frees += 1;
                self.live_bytes = self.live_bytes.saturating_sub(bytes);
            } else {
                self.double_frees += 1;
            }
        }
    }

    fn check_live(&mut self, vid: i32) -> bool {
        if vid > 0 && !self.live_slot_bytes.contains_key(&vid) {
            self.use_after_frees += 1;
            false
        } else {
            vid > 0
        }
    }

    fn copy_from_heap_ptr(&mut self, hi: i32, byte_off: usize, dst: &mut [i32]) {
        if !self.check_live(hi) {
            return;
        }
        if let Some(hv) = self.vecs.get((hi - 1) as usize) {
            for (k, slot) in dst.iter_mut().enumerate() {
                let off = byte_off + k * 4;
                *slot = hv
                    .get(off..off + 4)
                    .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                    .unwrap_or(0);
            }
        }
    }

    fn copy_to_heap_ptr(&mut self, hi: i32, byte_off: usize, src: &[i32]) {
        if !self.check_live(hi) {
            return;
        }
        if let Some(hv) = self.vecs.get_mut((hi - 1) as usize) {
            let need = byte_off + src.len() * 4;
            if hv.len() < need {
                hv.resize(need, 0);
            }
            for (k, &val) in src.iter().enumerate() {
                let off = byte_off + k * 4;
                hv[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }

    pub(super) fn read_heap_bytes(&mut self, hi: i32, byte_off: usize, dst: &mut [u8]) {
        if !self.check_live(hi) {
            dst.fill(0);
            return;
        }
        if let Some(hv) = self.vecs.get((hi - 1) as usize) {
            for (k, b) in dst.iter_mut().enumerate() {
                *b = hv.get(byte_off + k).copied().unwrap_or(0);
            }
        } else {
            dst.fill(0);
        }
    }

    pub(super) fn write_heap_bytes(&mut self, hi: i32, byte_off: usize, src: &[u8]) {
        if !self.check_live(hi) {
            return;
        }
        if let Some(hv) = self.vecs.get_mut((hi - 1) as usize) {
            let need = byte_off + src.len();
            if hv.len() < need {
                hv.resize(need, 0);
            }
            hv[byte_off..need].copy_from_slice(src);
        }
    }

    pub(super) fn record_null_deref(&mut self) {
        self.null_derefs += 1;
    }

    fn record_assertion_failed(&mut self, line: u32) {
        if self.assertion_failed.is_none() {
            self.assertion_failed = Some(line);
        }
    }

    fn alloc_bytes(&mut self, bytes: Vec<u8>, cap: usize) -> (i32, usize) {
        let len = bytes.len();
        let vid = self.alloc(cap);
        if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
            *hv = bytes;
        }
        (vid, len)
    }

    fn read_vec_bytes(&mut self, vid: i32, len: usize) -> Option<Vec<u8>> {
        if !self.check_live(vid) {
            return None;
        }
        self.vecs
            .get((vid - 1) as usize)
            .map(|hv| hv[..len.min(hv.len())].to_vec())
    }

    fn null_deref_count(&self) -> usize {
        self.null_derefs
    }

    fn into_audit(&self) -> HeapAudit {
        HeapAudit {
            total_allocs: self.total_allocs,
            total_frees: self.total_frees,
            live_allocs: self.live_slot_bytes.len(),
            live_bytes: self.live_bytes,
            double_frees: self.double_frees,
            use_after_frees: self.use_after_frees,
            assertion_failed: self.assertion_failed,
        }
    }

    fn exec_vec_op(
        &mut self,
        vop: MirVecOp,
        regs: &mut [i32],
        stack: &mut [i32],
        rodata: &[u8],
        str_spans: &[(usize, usize)],
        stdout: &mut String,
    ) {
        match vop {
            MirVecOp::Init { base_slot } => {
                let b = base_slot as usize;
                stack[b] = 0;
                stack[b + 1] = 0;
                stack[b + 2] = 0;
                stack[b + 3] = 0;
            }
            MirVecOp::InitStaticStr { base_slot, str_idx } => {
                let (off, len) = str_spans.get(str_idx as usize).copied().unwrap_or((0, 0));
                let b = base_slot as usize;
                stack[b] = -((off as i32) + 1);
                stack[b + 1] = 0;
                stack[b + 2] = len as i32;
                stack[b + 3] = 0;
            }
            MirVecOp::Push { base_slot, val_reg } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let mut vid = stack[b];
                if vid <= 0 {
                    vid = self.alloc(4096);
                    stack[b] = vid;
                    stack[b + 3] = 1024;
                } else if !self.check_live(vid) {
                    return;
                }
                if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                    let need_bytes = cur_len * 4;
                    if hv.len() != need_bytes {
                        hv.resize(need_bytes, 0);
                    }
                    hv.extend_from_slice(&regs[val_reg as usize].to_le_bytes());
                    let new_len = (cur_len + 1) as i32;
                    stack[b + 2] = new_len;
                    if new_len > stack[b + 3] {
                        let new_cap = (stack[b + 3].max(512)).saturating_mul(2);
                        stack[b + 3] = new_cap;
                        self.record_grow(vid, (new_cap as usize) * 4);
                    }
                }
            }
            MirVecOp::PopOption {
                base_slot,
                dst_opt_slot,
            } => {
                let b = base_slot as usize;
                let opt = dst_opt_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let vid = stack[b];
                if cur_len == 0 || vid <= 0 {
                    stack[opt] = 0;
                    stack[opt + 1] = 0;
                } else if !self.check_live(vid) {
                    stack[opt] = 0;
                    stack[opt + 1] = 0;
                } else {
                    let new_len = cur_len - 1;
                    stack[b + 2] = new_len as i32;
                    let val = self
                        .vecs
                        .get_mut((vid - 1) as usize)
                        .map(|hv| {
                            let off = new_len * 4;
                            let v = if off + 4 <= hv.len() {
                                i32::from_le_bytes([hv[off], hv[off + 1], hv[off + 2], hv[off + 3]])
                            } else {
                                0
                            };
                            hv.truncate(off);
                            v
                        })
                        .unwrap_or(0);
                    stack[opt] = 1;
                    stack[opt + 1] = val;
                }
            }
            MirVecOp::Get {
                dst,
                base_slot,
                index_reg,
            }
            | MirVecOp::GetUnchecked {
                dst,
                base_slot,
                index_reg,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx < 0 || (idx as usize) >= cur_len || vid <= 0 {
                    regs[dst as usize] = 0;
                } else if !self.check_live(vid) {
                    regs[dst as usize] = 0;
                } else {
                    let off = (idx as usize) * 4;
                    regs[dst as usize] = self
                        .vecs
                        .get((vid - 1) as usize)
                        .and_then(|hv| hv.get(off..off + 4))
                        .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                        .unwrap_or(0);
                }
            }
            MirVecOp::Set {
                base_slot,
                index_reg,
                val_reg,
            }
            | MirVecOp::SetUnchecked {
                base_slot,
                index_reg,
                val_reg,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx >= 0 && (idx as usize) < cur_len && self.check_live(vid) {
                    let off = (idx as usize) * 4;
                    if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                        if let Some(dst_slice) = hv.get_mut(off..off + 4) {
                            dst_slice.copy_from_slice(&regs[val_reg as usize].to_le_bytes());
                        }
                    }
                }
            }
            MirVecOp::PushSlots {
                base_slot,
                src_slot,
                stride_slots,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let stride = stride_slots.max(1) as usize;
                let mut vid = stack[b];
                if vid <= 0 {
                    vid = self.alloc(1024 * stride * 4);
                    stack[b] = vid;
                    stack[b + 3] = 1024;
                } else if !self.check_live(vid) {
                    return;
                }
                if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                    let need_bytes = cur_len * stride * 4;
                    if hv.len() != need_bytes {
                        hv.resize(need_bytes, 0);
                    }
                    for k in 0..stride {
                        hv.extend_from_slice(&stack[src_slot as usize + k].to_le_bytes());
                    }
                    let new_len = (cur_len + 1) as i32;
                    stack[b + 2] = new_len;
                    if new_len > stack[b + 3] {
                        let new_cap = (stack[b + 3].max(512)).saturating_mul(2);
                        stack[b + 3] = new_cap;
                        self.record_grow(vid, (new_cap as usize) * stride * 4);
                    }
                }
            }
            MirVecOp::GetSlots {
                dst_slot,
                base_slot,
                index_reg,
                stride_slots,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let stride = stride_slots.max(1) as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx < 0 || (idx as usize) >= cur_len || vid <= 0 || !self.check_live(vid) {
                    for k in 0..stride {
                        stack[dst_slot as usize + k] = 0;
                    }
                } else {
                    let off = (idx as usize) * stride * 4;
                    for k in 0..stride {
                        let bo = off + k * 4;
                        stack[dst_slot as usize + k] = self
                            .vecs
                            .get((vid - 1) as usize)
                            .and_then(|hv| hv.get(bo..bo + 4))
                            .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                            .unwrap_or(0);
                    }
                }
            }
            MirVecOp::SetSlots {
                base_slot,
                index_reg,
                src_slot,
                stride_slots,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let stride = stride_slots.max(1) as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx >= 0 && (idx as usize) < cur_len && self.check_live(vid) {
                    let off = (idx as usize) * stride * 4;
                    if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                        for k in 0..stride {
                            let bo = off + k * 4;
                            if let Some(dst_slice) = hv.get_mut(bo..bo + 4) {
                                dst_slice.copy_from_slice(&stack[src_slot as usize + k].to_le_bytes());
                            }
                        }
                    }
                }
            }
            MirVecOp::GetSlotField {
                dst,
                base_slot,
                index_reg,
                stride_slots,
                field_offset_slots,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let stride = stride_slots.max(1) as usize;
                let field_off = field_offset_slots as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx < 0
                    || (idx as usize) >= cur_len
                    || field_off >= stride
                    || vid <= 0
                    || !self.check_live(vid)
                {
                    regs[dst as usize] = 0;
                } else {
                    let bo = ((idx as usize) * stride + field_off) * 4;
                    regs[dst as usize] = self
                        .vecs
                        .get((vid - 1) as usize)
                        .and_then(|hv| hv.get(bo..bo + 4))
                        .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                        .unwrap_or(0);
                }
            }
            MirVecOp::SetSlotField {
                base_slot,
                index_reg,
                src,
                stride_slots,
                field_offset_slots,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let stride = stride_slots.max(1) as usize;
                let field_off = field_offset_slots as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx >= 0
                    && (idx as usize) < cur_len
                    && field_off < stride
                    && self.check_live(vid)
                {
                    let bo = ((idx as usize) * stride + field_off) * 4;
                    if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                        if let Some(dst_slice) = hv.get_mut(bo..bo + 4) {
                            dst_slice.copy_from_slice(&regs[src as usize].to_le_bytes());
                        }
                    }
                }
            }
            MirVecOp::PushByte {
                base_slot,
                byte_reg,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let mut vid = stack[b];
                if vid <= 0 {
                    vid = self.alloc(1024);
                    stack[b] = vid;
                    stack[b + 3] = 1024;
                } else if !self.check_live(vid) {
                    return;
                }
                if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
                    if hv.len() != cur_len {
                        hv.resize(cur_len, 0);
                    }
                    hv.push((regs[byte_reg as usize] & 0xFF) as u8);
                    let new_len = (cur_len + 1) as i32;
                    stack[b + 2] = new_len;
                    if new_len > stack[b + 3] {
                        let new_cap = (stack[b + 3].max(512)).saturating_mul(2);
                        stack[b + 3] = new_cap;
                        self.record_grow(vid, new_cap as usize);
                    }
                }
            }
            MirVecOp::GetByte {
                dst,
                base_slot,
                index_reg,
            } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let idx = regs[index_reg as usize];
                let vid = stack[b];
                if idx < 0 || (idx as usize) >= cur_len {
                    regs[dst as usize] = 0;
                } else if vid < 0 && stack[b + 3] == 0 {
                    let ro_off = ((-vid - 1) as usize).saturating_add(idx as usize);
                    regs[dst as usize] = rodata.get(ro_off).copied().unwrap_or(0) as i32;
                } else if vid <= 0 || !self.check_live(vid) {
                    regs[dst as usize] = 0;
                } else {
                    regs[dst as usize] = self
                        .vecs
                        .get((vid - 1) as usize)
                        .and_then(|hv| hv.get(idx as usize))
                        .copied()
                        .unwrap_or(0) as i32;
                }
            }
            MirVecOp::PrintDynStr { base_slot } => {
                let b = base_slot as usize;
                let cur_len = stack[b + 2].max(0) as usize;
                let vid = stack[b];
                if cur_len > 0 {
                    if vid < 0 && stack[b + 3] == 0 {
                        let ro_off = (-vid - 1) as usize;
                        let end = ro_off.saturating_add(cur_len).min(rodata.len());
                        if ro_off < end {
                            stdout.push_str(&String::from_utf8_lossy(&rodata[ro_off..end]));
                        }
                    } else if self.check_live(vid) {
                        if let Some(hv) = self.vecs.get((vid - 1) as usize) {
                            let slice = &hv[..cur_len.min(hv.len())];
                            stdout.push_str(&String::from_utf8_lossy(slice));
                        }
                    }
                }
            }
            MirVecOp::AllocZero {
                base_slot,
                stride_slots,
            } => {
                let b = base_slot as usize;
                let stride = stride_slots.max(1) as usize;
                let prev_cap = stack[b + 3].max(0) as usize;
                let new_cap = if prev_cap < 1024 { 1024 } else { prev_cap * 2 };
                stack[b] = self.alloc_zero(new_cap * stride * 4);
                stack[b + 1] = 0;
                stack[b + 2] = new_cap as i32;
                stack[b + 3] = new_cap as i32;
            }
            MirVecOp::Free { base_slot, .. } => {
                let b = base_slot as usize;
                let vid = stack[b];
                if vid > 0 {
                    self.free(vid);
                }
                stack[b] = 0;
                stack[b + 1] = 0;
                stack[b + 2] = 0;
                stack[b + 3] = 0;
            }
        }
    }
}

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

    fn eval_sys_intrinsic(
        mf: &MirFunction,
        op: SysIntrinsic,
        regs: &mut [i32],
        stack: &mut [i32],
        rodata: &[u8],
        heap: &mut VmHeapState,
        cli_args: &[String],
    ) -> i32 {
        match op {
            SysIntrinsic::FsWrite {
                path_str,
                content_str,
            } => {
                let Some(path) = mf.strings.get(path_str as usize) else {
                    return -1;
                };
                let Some(content) = mf.strings.get(content_str as usize) else {
                    return -1;
                };
                match fs::write(path, content.as_bytes()) {
                    Ok(()) => content.len() as i32,
                    Err(_) => -1,
                }
            }
            SysIntrinsic::FsSize { path_str } => {
                let Some(path) = mf.strings.get(path_str as usize) else {
                    return -1;
                };
                fs::metadata(path).map(|m| m.len() as i32).unwrap_or(-1)
            }
            SysIntrinsic::FsReadByte {
                path_str,
                index_reg,
            } => {
                let idx = regs[index_reg as usize];
                if idx < 0 {
                    return -1;
                }
                let Some(path) = mf.strings.get(path_str as usize) else {
                    return -1;
                };
                match fs::read(path) {
                    Ok(bytes) => bytes.get(idx as usize).map(|&b| b as i32).unwrap_or(-1),
                    Err(_) => -1,
                }
            }
            SysIntrinsic::OsAllocPage { size_reg } => {
                let req = regs[size_reg as usize];
                if req <= 0 {
                    -1
                } else {
                    ((req as usize + 4095) & !4095) as i32
                }
            }
            SysIntrinsic::FsReadAll {
                path_slot,
                dst_vec_slot,
                is_string,
            } => {
                let pb = path_slot as usize;
                let db = dst_vec_slot as usize;
                if pb + 4 > stack.len() || db + 4 > stack.len() {
                    return -1;
                }
                let vid = stack[pb];
                let len = stack[pb + 2].max(0) as usize;
                let cap = stack[pb + 3];
                let path_bytes: Option<Vec<u8>> = if len == 0 {
                    Some(Vec::new())
                } else if vid < 0 && cap == 0 {
                    let ro_off = (-vid - 1) as usize;
                    let end = ro_off.saturating_add(len).min(rodata.len());
                    (ro_off < end).then(|| rodata[ro_off..end].to_vec())
                } else if vid > 0 {
                    heap.read_vec_bytes(vid, len)
                } else {
                    None
                };
                let Some(pbytes) = path_bytes else {
                    stack[db..db + 4].fill(0);
                    return -1;
                };
                let Ok(path_str) = std::str::from_utf8(&pbytes) else {
                    stack[db..db + 4].fill(0);
                    return -1;
                };
                match fs::read(path_str) {
                    Ok(bytes) => {
                        if is_string && std::str::from_utf8(&bytes).is_err() {
                            stack[db..db + 4].fill(0);
                            return -1;
                        }
                        let alloc_cap = bytes.len().max(1);
                        let (out_vid, out_len) = heap.alloc_bytes(bytes, alloc_cap);
                        stack[db] = out_vid;
                        stack[db + 1] = 0;
                        stack[db + 2] = out_len as i32;
                        stack[db + 3] = alloc_cap as i32;
                        0
                    }
                    Err(_) => {
                        stack[db..db + 4].fill(0);
                        -1
                    }
                }
            }
            SysIntrinsic::CliArgCount { dst } => {
                let cnt = cli_args.len() as i32;
                if (dst as usize) < regs.len() {
                    regs[dst as usize] = cnt;
                }
                cnt
            }
            SysIntrinsic::CliArgAt {
                idx_reg,
                dst_str_slot,
            } => {
                let db = dst_str_slot as usize;
                if db + 4 > stack.len() {
                    return -1;
                }
                let idx = regs[idx_reg as usize];
                if idx < 0 || (idx as usize) >= cli_args.len() {
                    stack[db..db + 4].fill(0);
                    return -1;
                }
                let bytes = cli_args[idx as usize].as_bytes();
                if bytes.is_empty() {
                    stack[db..db + 4].fill(0);
                } else {
                    let alloc_cap = bytes.len();
                    let (out_vid, out_len) = heap.alloc_bytes(bytes.to_vec(), alloc_cap);
                    stack[db] = out_vid;
                    stack[db + 1] = 0;
                    stack[db + 2] = out_len as i32;
                    stack[db + 3] = alloc_cap as i32;
                }
                0
            }
            SysIntrinsic::AssertFail { line } => {
                heap.record_assertion_failed(line);
                101
            }
        }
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
                } => {
                    let mut x = m.max(dst as usize);
                    for entry in mf.call_args(arg_start, arg_count) {
                        if !entry.is_ptr() {
                            x = x.max(entry.reg_or_slot as usize);
                        }
                    }
                    x
                }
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
                    let entries = mf.call_args(arg_start, arg_count);
                    let mut sub = Vec::with_capacity(entries.len());
                    for entry in entries {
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
                            vm_stack,
                            stdout,
                            depth + 1,
                        );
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
                    if rf.regs[cond_reg as usize] == 0 {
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
                MirInst::LoadImm64 { .. }
                | MirInst::BinOp64 { .. }
                | MirInst::IntCvt { .. }
                | MirInst::LoadParam64 { .. }
                | MirInst::StackLoad64 { .. }
                | MirInst::StackStore64 { .. }
                | MirInst::PrintInt64 { .. }
                | MirInst::AtomicOp(_)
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
