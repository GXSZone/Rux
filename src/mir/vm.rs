//! # DP4 `mir::vm` — Authoritative Reference MIR Virtual Machine
//!
//! Executes platform-independent three-address MIR with deterministic two's-complement 32-bit
//! arithmetic, packed 32-bit byte slices, and zero-libc OS intrinsics.

use crate::core::BinaryOp;
use crate::mir::{MirFunction, MirInst, MirModule, MirPtrOp, MirVecOp, SysIntrinsic, MAX_CALL_ARGS};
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

    fn record_null_deref(&mut self) {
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
        let ret = Self::eval_fn(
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
    ) -> i32 {
        if depth > 512 {
            return 0;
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
                MirInst::Call { dst, args, arg_count, ptr_arg_mask, .. } => {
                    let mut x = m.max(dst as usize);
                    for (idx, &a) in args
                        .iter()
                        .take((arg_count as usize).min(MAX_CALL_ARGS))
                        .enumerate()
                    {
                        if (ptr_arg_mask & (1u16 << idx)) == 0 {
                            x = x.max(a as usize);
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
                    | MirPtrOp::AddrOfVecElem { index_reg, .. } => m.max(index_reg as usize),
                    _ => m,
                },
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Push { val_reg, .. } | MirVecOp::PushByte { byte_reg: val_reg, .. } => {
                        m.max(val_reg as usize)
                    }
                    MirVecOp::Get { dst, index_reg, .. }
                    | MirVecOp::GetByte { dst, index_reg, .. } => {
                        m.max(dst as usize).max(index_reg as usize)
                    }
                    MirVecOp::Set { index_reg, val_reg, .. } => {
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
            });
        let stack_cap = mf.agg_slots.max(512) + 8;
        let frame_base = vm_stack.len();
        vm_stack.resize(frame_base + stack_cap, 0);
        let mut regs = vec![0i32; max_vreg + 1];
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
                MirInst::LoadImm { dst, imm } => regs[dst as usize] = imm,
                MirInst::LoadParam { dst, param_idx } => {
                    regs[dst as usize] = args.get(param_idx as usize).copied().unwrap_or(0) as i32;
                }
                MirInst::LoadByteSlice { dst, str_idx } => {
                    regs[dst as usize] = fn_slice_handles[fn_idx]
                        .get(str_idx as usize)
                        .copied()
                        .unwrap_or(0);
                }
                MirInst::SliceLen { dst, src } => {
                    regs[dst as usize] = ((regs[src as usize] as u32) & 0xFFFF) as i32;
                }
                MirInst::SliceLoadByte { dst, slice, index } => {
                    let packed = regs[slice as usize] as u32;
                    let len = packed & 0xFFFF;
                    let idx = regs[index as usize];
                    if idx < 0 || (idx as u32) >= len {
                        regs[dst as usize] = 0;
                    } else {
                        let off = ((packed >> 16) as usize) + (idx as usize);
                        regs[dst as usize] = rodata.get(off).copied().unwrap_or(0) as i32;
                    }
                }
                MirInst::MoveReg { dst, src } => regs[dst as usize] = regs[src as usize],
                MirInst::BinOp { op, dst, lhs, rhs } => {
                    regs[dst as usize] =
                        Self::eval_binop(op, regs[lhs as usize], regs[rhs as usize]);
                }
                MirInst::StackLoad {
                    dst,
                    base_slot,
                    index_reg,
                    has_index,
                } => {
                    let off = if has_index {
                        regs[index_reg as usize].max(0) as usize
                    } else {
                        0
                    };
                    let slot = (base_slot as usize + off).min(stack_cap - 1);
                    regs[dst as usize] = vm_stack[frame_base + slot];
                }
                MirInst::StackStore {
                    base_slot,
                    index_reg,
                    has_index,
                    src,
                } => {
                    let off = if has_index {
                        regs[index_reg as usize].max(0) as usize
                    } else {
                        0
                    };
                    let slot = (base_slot as usize + off).min(stack_cap - 1);
                    vm_stack[frame_base + slot] = regs[src as usize];
                }
                MirInst::Call {
                    dst,
                    callee_idx,
                    args: cargs,
                    arg_count,
                    ptr_arg_mask,
                    deref_arg_mask,
                } => {
                    let cnt = (arg_count as usize).min(MAX_CALL_ARGS);
                    let mut sub = [0i64; MAX_CALL_ARGS];
                    for i in 0..cnt {
                        if (ptr_arg_mask & (1u16 << i)) != 0 {
                            let slot = (cargs[i] as usize).min(stack_cap - 1);
                            if (deref_arg_mask & (1u16 << i)) != 0 {
                                let ps = frame_base + slot.min(stack_cap - 2);
                                let lo = vm_stack[ps] as u32 as u64;
                                let hi = vm_stack[ps + 1] as u32 as u64;
                                sub[i] = (lo | (hi << 32)) as i64;
                            } else {
                                let lo = (frame_base + slot) as u32 as u64;
                                let hi = (VM_STACK_PTR_TAG as u32 as u64) << 32;
                                sub[i] = (lo | hi) as i64;
                            }
                        } else {
                            sub[i] = regs[cargs[i] as usize] as i64;
                        }
                    }
                    let cname = mf
                        .callees
                        .get(callee_idx as usize)
                        .map(|s| s.as_str())
                        .unwrap_or("");
                    if let Some(target_fn_idx) = Self::resolve_callee_index(module, cname) {
                        regs[dst as usize] = Self::eval_fn(
                            module,
                            target_fn_idx,
                            &sub[..cnt],
                            cli_args,
                            rodata,
                            fn_slice_handles,
                            fn_str_spans,
                            heap,
                            vm_stack,
                            stdout,
                            depth + 1,
                        );
                    } else {
                        regs[dst as usize] = sub[..cnt].iter().map(|&x| x as i32).sum();
                    }
                }
                MirInst::SysCall { dst, op } => {
                    regs[dst as usize] = Self::eval_sys_intrinsic(
                        mf,
                        op,
                        &mut regs,
                        &mut vm_stack[frame_base..frame_base + stack_cap],
                        rodata,
                        heap,
                        cli_args,
                    );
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
                            regs[index_reg as usize].max(0) as usize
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
                            regs[index_reg as usize].max(0) as i32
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
                        let idx = regs[index_reg as usize];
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
                },
                MirInst::VecOp(vop) => {
                    let frame_slice = &mut vm_stack[frame_base..frame_base + stack_cap];
                    let str_spans = fn_str_spans
                        .get(fn_idx)
                        .map(|v| v.as_slice())
                        .unwrap_or(&[]);
                    heap.exec_vec_op(vop, &mut regs, frame_slice, rodata, str_spans, stdout);
                }
                MirInst::PrintInt { src, newline } => {
                    stdout.push_str(&regs[src as usize].to_string());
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
                    if regs[cond_reg as usize] == 0 {
                        if let Some(&t) = labels.get(&target_label) {
                            pc = t;
                            continue;
                        }
                    }
                }
                MirInst::Ret { src } => {
                    let ret = regs[src as usize];
                    vm_stack.truncate(frame_base);
                    return ret;
                }
            }
            pc += 1;
        }
        let ret = regs[0];
        vm_stack.truncate(frame_base);
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SymbolId;
    use crate::mir::MirOptStats;

    fn wrap_main(insts: Vec<MirInst>) -> MirModule {
        let mf = MirFunction {
            name_sym: SymbolId(1),
            symbol_name: "main".to_string(),
            agg_slots: 16,
            strings: Vec::new(),
            callees: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
        };
        let mut name_to_fn = HashMap::new();
        name_to_fn.insert("main".to_string(), 0);
        MirModule {
            functions: vec![mf],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn,
        }
    }

    #[test]
    fn test_mir_vm_heap_audit_reports_zero_leak_for_raii_vec_and_growth() {
        // Push 1025 elements to force initial allocation (1024) + growth (2048), then Free.
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::LoadImm { dst: 1, imm: 1025 },
            MirInst::LoadImm { dst: 2, imm: 1 },
            MirInst::Label(0),
            MirInst::BinOp {
                op: BinaryOp::Lt,
                dst: 3,
                lhs: 0,
                rhs: 1,
            },
            MirInst::JumpIfZero {
                cond_reg: 3,
                target_label: 1,
            },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::BinOp {
                op: BinaryOp::Add,
                dst: 0,
                lhs: 0,
                rhs: 2,
            },
            MirInst::Jump(0),
            MirInst::Label(1),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 4,
            }),
            MirInst::LoadImm { dst: 4, imm: 42 },
            MirInst::Ret { src: 4 },
        ];
        let (ret, _, audit) = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap();
        assert_eq!(ret, 42);
        assert_eq!(audit.total_allocs, 2);
        assert_eq!(audit.total_frees, 2);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }

    #[test]
    fn test_mir_vm_heap_audit_detects_missing_free_as_live_leak() {
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 7 },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::Ret { src: 0 },
        ];
        let (ret, _, audit) = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap();
        assert_eq!(ret, 7);
        assert_eq!(audit.total_allocs, 1);
        assert_eq!(audit.total_frees, 0);
        assert_eq!(audit.live_allocs, 1);
        assert_eq!(audit.live_bytes, 4096);
    }

    #[test]
    fn test_mir_vm_heap_audit_tracks_alloc_zero_and_free() {
        let insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::VecOp(MirVecOp::AllocZero {
                base_slot: 0,
                stride_slots: 6,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 24,
            }),
            MirInst::Ret { src: 0 },
        ];
        let (ret, _, audit) = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap();
        assert_eq!(ret, 0);
        assert_eq!(audit.total_allocs, 1);
        assert_eq!(audit.total_frees, 1);
        assert_eq!(audit.live_allocs, 0);
        assert_eq!(audit.live_bytes, 0);
    }

    #[test]
    fn test_mir_vm_heap_audit_detects_double_free() {
        // Copy descriptor from slot 0..4 to slot 4..8, then free both without zeroing.
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            MirInst::StackLoad {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 4,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 4,
                elem_bytes: 4,
            }),
            MirInst::Ret { src: 0 },
        ];
        let err = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap_err();
        assert!(err.contains("1 double-free(s)"), "unexpected error: {}", err);
    }

    #[test]
    fn test_mir_vm_heap_audit_detects_use_after_free() {
        let insts = vec![
            MirInst::VecOp(MirVecOp::Init { base_slot: 0 }),
            MirInst::LoadImm { dst: 0, imm: 99 },
            MirInst::VecOp(MirVecOp::Push {
                base_slot: 0,
                val_reg: 0,
            }),
            // Copy descriptor to slot 4..8 (including ptr and len), then free slot 0..4.
            MirInst::StackLoad {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 4,
                index_reg: 0,
                has_index: false,
                src: 1,
            },
            MirInst::StackLoad {
                dst: 2,
                base_slot: 2,
                index_reg: 0,
                has_index: false,
            },
            MirInst::StackStore {
                base_slot: 6,
                index_reg: 0,
                has_index: false,
                src: 2,
            },
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 4,
            }),
            MirInst::LoadImm { dst: 3, imm: 0 },
            MirInst::VecOp(MirVecOp::Get {
                dst: 4,
                base_slot: 4,
                index_reg: 3,
            }),
            MirInst::Ret { src: 4 },
        ];
        let err = MirVm::execute_audited(&wrap_main(insts), &[]).unwrap_err();
        assert!(err.contains("1 use-after-free(s)"), "unexpected error: {}", err);
    }

    #[test]
    fn test_mir_vm_init_static_str_print_get_byte_free_cap0_and_over_64kb() {
        use crate::mir::opt::MirOptimizer;

        let big_prefix = "P".repeat(70_000);
        let insts = vec![
            // Keep string 0 (`big_prefix`) live in the module, then load string 1 beyond 64KB.
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 1,
                base_slot: 0,
                index_reg: 0,
            }),
            MirInst::VecOp(MirVecOp::Free {
                base_slot: 0,
                elem_bytes: 1,
            }),
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 1,
            }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 0 }),
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 2,
                base_slot: 0,
                index_reg: 0,
            }),
            MirInst::LoadImm { dst: 3, imm: 9 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 4,
                base_slot: 0,
                index_reg: 3,
            }),
            MirInst::LoadImm { dst: 5, imm: 10 },
            MirInst::VecOp(MirVecOp::GetByte {
                dst: 6,
                base_slot: 0,
                index_reg: 5,
            }),
            // Copy static descriptor to slot 4..8 and free both (cap == 0 must not double-free).
            MirInst::StackLoad { dst: 7, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 4, index_reg: 0, has_index: false, src: 7 },
            MirInst::StackLoad { dst: 8, base_slot: 1, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 8 },
            MirInst::StackLoad { dst: 9, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 6, index_reg: 0, has_index: false, src: 9 },
            MirInst::StackLoad { dst: 10, base_slot: 3, index_reg: 0, has_index: false },
            MirInst::StackStore { base_slot: 7, index_reg: 0, has_index: false, src: 10 },
            MirInst::VecOp(MirVecOp::Free { base_slot: 0, elem_bytes: 1 }),
            MirInst::VecOp(MirVecOp::Free { base_slot: 4, elem_bytes: 1 }),
            // Mix with heap-allocated DynString to confirm real heap alloc/free audit stays exact.
            MirInst::VecOp(MirVecOp::Init { base_slot: 8 }),
            MirInst::LoadImm { dst: 11, imm: b'X' as i32 },
            MirInst::VecOp(MirVecOp::PushByte { base_slot: 8, byte_reg: 11 }),
            MirInst::VecOp(MirVecOp::PrintDynStr { base_slot: 8 }),
            MirInst::VecOp(MirVecOp::Free { base_slot: 8, elem_bytes: 1 }),
            MirInst::BinOp { op: BinaryOp::Add, dst: 12, lhs: 1, rhs: 2 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 13, lhs: 12, rhs: 4 },
            MirInst::BinOp { op: BinaryOp::Add, dst: 14, lhs: 13, rhs: 6 },
            MirInst::Ret { src: 14 },
        ];

        for use_opt in [false, true] {
            let final_insts = if use_opt {
                MirOptimizer::optimize(&insts).0
            } else {
                insts.clone()
            };
            let mut mf = wrap_main(final_insts);
            mf.functions[0].strings = vec![big_prefix.clone(), "RuxStatic!".to_string()];
            let (ret, stdout, audit) = MirVm::execute_audited(&mf, &[]).unwrap();
            // 'P'(80) + 'R'(82) + '!'(33) + oob(0) = 195
            assert_eq!(ret, 195, "use_opt={}", use_opt);
            assert_eq!(stdout, "RuxStatic!X", "use_opt={}", use_opt);
            assert_eq!(audit.total_allocs, 1);
            assert_eq!(audit.total_frees, 1);
            assert_eq!(audit.live_allocs, 0);
            assert_eq!(audit.live_bytes, 0);
            assert_eq!(audit.double_frees, 0);
            assert_eq!(audit.use_after_frees, 0);
        }
    }

    #[test]
    fn test_mir_opt_init_static_str_invalidates_slot_cache() {
        use crate::mir::opt::MirOptimizer;

        let raw = vec![
            MirInst::LoadImm { dst: 0, imm: 999 },
            MirInst::StackStore {
                base_slot: 3,
                index_reg: 0,
                has_index: false,
                src: 0,
            },
            MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 0,
                str_idx: 0,
            }),
            MirInst::StackLoad {
                dst: 1,
                base_slot: 3,
                index_reg: 0,
                has_index: false,
            },
            MirInst::Ret { src: 1 },
        ];
        let (opt, _) = MirOptimizer::optimize(&raw);
        let mut mf = wrap_main(opt);
        mf.functions[0].strings = vec!["abc".to_string()];
        let (ret, _, _) = MirVm::execute_audited(&mf, &[]).unwrap();
        assert_eq!(ret, 0);
    }

    #[test]
    fn test_r21_vm_null_ptr_guard_vs_main_slot_zero() {
        let null_insts = vec![
            MirInst::LoadImm { dst: 0, imm: 0 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
            MirInst::StackStore { base_slot: 1, index_reg: 0, has_index: false, src: 0 },
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 1,
            }),
            MirInst::StackLoad { dst: 1, base_slot: 2, index_reg: 0, has_index: false },
            MirInst::Ret { src: 1 },
        ];
        let mf_null = wrap_main(null_insts);
        let err = MirVm::execute_audited(&mf_null, &[]).unwrap_err();
        assert!(
            err.contains("null pointer dereference"),
            "expected null pointer guard error, got: {err}"
        );

        // Main frame slot 0 gets VM_STACK_PTR_TAG (-1) and must copy legitimately.
        let valid_insts = vec![
            MirInst::LoadImm { dst: 0, imm: 42 },
            MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 0 },
            MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot: 2,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 4,
                ptr_slot: 2,
                slot_count: 1,
            }),
            MirInst::LoadImm { dst: 1, imm: 77 },
            MirInst::StackStore { base_slot: 5, index_reg: 0, has_index: false, src: 1 },
            MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 2,
                src_slot: 5,
                slot_count: 1,
            }),
            MirInst::StackLoad { dst: 2, base_slot: 4, index_reg: 0, has_index: false },
            MirInst::StackLoad { dst: 3, base_slot: 0, index_reg: 0, has_index: false },
            MirInst::BinOp { op: BinaryOp::Add, dst: 4, lhs: 2, rhs: 3 },
            MirInst::Ret { src: 4 },
        ];
        let mf_ok = wrap_main(valid_insts);
        let (ret, _, _) = MirVm::execute_audited(&mf_ok, &[]).unwrap();
        assert_eq!(ret, 119);
    }
}
