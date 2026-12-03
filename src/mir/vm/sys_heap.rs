//! Reference MIR VM heap audit state, Vec runtime ops, and OS syscall intrinsics.

use super::MirVm;
use crate::mir::{MirFunction, MirVecOp, SysIntrinsic};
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

pub(super) const VM_STACK_PTR_TAG: i32 = -1;

#[derive(Default)]
pub(super) struct VmHeapState {
    pub(super) vecs: Vec<Vec<u8>>,
    pub(super) live_slot_bytes: HashMap<i32, usize>,
    pub(super) total_allocs: usize,
    pub(super) total_frees: usize,
    pub(super) live_bytes: usize,
    pub(super) double_frees: usize,
    pub(super) use_after_frees: usize,
    pub(super) null_derefs: usize,
    pub(super) assertion_failed: Option<u32>,
}

impl VmHeapState {
    pub(super) fn alloc(&mut self, cap_bytes: usize) -> i32 {
        self.vecs.push(Vec::with_capacity(cap_bytes));
        let vid = self.vecs.len() as i32;
        self.total_allocs += 1;
        self.live_bytes += cap_bytes;
        self.live_slot_bytes.insert(vid, cap_bytes);
        vid
    }

    pub(super) fn alloc_zero(&mut self, bytes: usize) -> i32 {
        self.vecs.push(vec![0u8; bytes]);
        let vid = self.vecs.len() as i32;
        self.total_allocs += 1;
        self.live_bytes += bytes;
        self.live_slot_bytes.insert(vid, bytes);
        vid
    }

    pub(super) fn record_grow(&mut self, vid: i32, new_cap_bytes: usize) {
        if let Some(old_bytes) = self.live_slot_bytes.insert(vid, new_cap_bytes) {
            self.total_frees += 1;
            self.total_allocs += 1;
            self.live_bytes = self.live_bytes.saturating_sub(old_bytes) + new_cap_bytes;
        }
    }

    pub(super) fn free(&mut self, vid: i32) {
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

    pub(super) fn check_live(&mut self, vid: i32) -> bool {
        if vid > 0 && !self.live_slot_bytes.contains_key(&vid) {
            self.use_after_frees += 1;
            false
        } else {
            vid > 0
        }
    }

    pub(super) fn copy_from_heap_ptr(&mut self, hi: i32, byte_off: usize, dst: &mut [i32]) {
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

    pub(super) fn copy_to_heap_ptr(&mut self, hi: i32, byte_off: usize, src: &[i32]) {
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

    pub(super) fn record_assertion_failed(&mut self, line: u32) {
        if self.assertion_failed.is_none() {
            self.assertion_failed = Some(line);
        }
    }

    pub(super) fn has_assertion_failed(&self) -> bool {
        self.assertion_failed.is_some()
    }

    pub(super) fn alloc_bytes(&mut self, bytes: Vec<u8>, cap: usize) -> (i32, usize) {
        let len = bytes.len();
        let vid = self.alloc(cap);
        if let Some(hv) = self.vecs.get_mut((vid - 1) as usize) {
            *hv = bytes;
        }
        (vid, len)
    }

    pub(super) fn read_vec_bytes(&mut self, vid: i32, len: usize) -> Option<Vec<u8>> {
        if !self.check_live(vid) {
            return None;
        }
        self.vecs
            .get((vid - 1) as usize)
            .map(|hv| hv[..len.min(hv.len())].to_vec())
    }

    pub(super) fn null_deref_count(&self) -> usize {
        self.null_derefs
    }

    pub(super) fn into_audit(&self) -> HeapAudit {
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

    pub(super) fn exec_vec_op(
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


impl MirVm {
    pub(super) fn eval_sys_intrinsic(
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

}
