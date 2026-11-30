//! # DP4 `mir::vm` — Authoritative Reference MIR Virtual Machine
//!
//! Executes platform-independent three-address MIR with deterministic two's-complement 32-bit
//! arithmetic, packed 32-bit byte slices, and zero-libc OS intrinsics.

use crate::core::BinaryOp;
use crate::mir::{MirFunction, MirInst, MirModule, MirVecOp, SysIntrinsic};
use std::collections::HashMap;
use std::fs;

/// Authoritative multi-function MIR reference interpreter.
pub struct MirVm;

impl MirVm {
    pub fn execute(module: &MirModule, args: &[i32]) -> (i32, String) {
        if module.functions.is_empty() {
            return (0, String::new());
        }
        let mut rodata = Vec::new();
        let mut fn_slice_handles: Vec<Vec<i32>> = Vec::with_capacity(module.functions.len());
        let mut pool_dedup: HashMap<Vec<u8>, usize> = HashMap::new();

        for mf in &module.functions {
            let mut handles = Vec::with_capacity(mf.strings.len());
            for s in &mf.strings {
                let bytes = s.as_bytes().to_vec();
                let off = *pool_dedup.entry(bytes.clone()).or_insert_with(|| {
                    let pos = rodata.len();
                    rodata.extend_from_slice(&bytes);
                    rodata.push(0);
                    pos
                });
                let len = bytes.len().min(0xFFFF);
                handles.push((((off & 0xFFFF) << 16) | len) as i32);
            }
            fn_slice_handles.push(handles);
        }

        let mut stdout = String::new();
        let mut heap_vecs: Vec<Vec<u8>> = Vec::new();
        let ret = Self::eval_fn(
            module,
            module.entry_index,
            args,
            &rodata,
            &fn_slice_handles,
            &mut heap_vecs,
            &mut stdout,
            0,
        );
        (ret, stdout)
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
        }
    }

    fn eval_sys_intrinsic(mf: &MirFunction, op: SysIntrinsic, regs: &[i32]) -> i32 {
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
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_fn(
        module: &MirModule,
        fn_idx: usize,
        args: &[i32],
        rodata: &[u8],
        fn_slice_handles: &[Vec<i32>],
        heap_vecs: &mut Vec<Vec<u8>>,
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
                MirInst::Call { dst, args, arg_count, .. } => {
                    let mut x = m.max(dst as usize);
                    for &a in args.iter().take(arg_count.min(8) as usize) {
                        x = x.max(a as usize);
                    }
                    x
                }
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
        let mut regs = vec![0i32; max_vreg + 1];
        let mut stack = vec![0i32; stack_cap];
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
                    regs[dst as usize] = args.get(param_idx as usize).copied().unwrap_or(0);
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
                    regs[dst as usize] = stack[(base_slot as usize + off).min(stack_cap - 1)];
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
                    stack[(base_slot as usize + off).min(stack_cap - 1)] = regs[src as usize];
                }
                MirInst::Call {
                    dst,
                    callee_idx,
                    args: cargs,
                    arg_count,
                } => {
                    let cnt = arg_count.min(8) as usize;
                    let mut sub = [0i32; 8];
                    for i in 0..cnt {
                        sub[i] = regs[cargs[i] as usize];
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
                            rodata,
                            fn_slice_handles,
                            heap_vecs,
                            stdout,
                            depth + 1,
                        );
                    } else {
                        regs[dst as usize] = sub[..cnt].iter().sum();
                    }
                }
                MirInst::SysCall { dst, op } => {
                    regs[dst as usize] = Self::eval_sys_intrinsic(mf, op, &regs);
                }
                MirInst::VecOp(vop) => match vop {
                    MirVecOp::Init { base_slot } => {
                        let b = base_slot as usize;
                        stack[b] = 0;
                        stack[b + 1] = 0;
                        stack[b + 2] = 0;
                        stack[b + 3] = 0;
                    }
                    MirVecOp::Push { base_slot, val_reg } => {
                        let b = base_slot as usize;
                        let cur_len = stack[b + 2].max(0) as usize;
                        let mut vid = stack[b];
                        if vid <= 0 {
                            heap_vecs.push(Vec::with_capacity(4096));
                            vid = heap_vecs.len() as i32;
                            stack[b] = vid;
                            stack[b + 3] = 1024;
                        }
                        if let Some(hv) = heap_vecs.get_mut((vid - 1) as usize) {
                            let need_bytes = cur_len * 4;
                            if hv.len() != need_bytes {
                                hv.resize(need_bytes, 0);
                            }
                            hv.extend_from_slice(&regs[val_reg as usize].to_le_bytes());
                            let new_len = (cur_len + 1) as i32;
                            stack[b + 2] = new_len;
                            if new_len > stack[b + 3] {
                                stack[b + 3] = (stack[b + 3].max(512)).saturating_mul(2);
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
                        } else {
                            let new_len = cur_len - 1;
                            stack[b + 2] = new_len as i32;
                            let val = heap_vecs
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
                        } else {
                            let off = (idx as usize) * 4;
                            regs[dst as usize] = heap_vecs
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
                        if idx >= 0 && (idx as usize) < cur_len && vid > 0 {
                            let off = (idx as usize) * 4;
                            if let Some(hv) = heap_vecs.get_mut((vid - 1) as usize) {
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
                            heap_vecs.push(Vec::with_capacity(1024 * stride * 4));
                            vid = heap_vecs.len() as i32;
                            stack[b] = vid;
                            stack[b + 3] = 1024;
                        }
                        if let Some(hv) = heap_vecs.get_mut((vid - 1) as usize) {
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
                                stack[b + 3] = (stack[b + 3].max(512)).saturating_mul(2);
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
                        if idx < 0 || (idx as usize) >= cur_len || vid <= 0 {
                            for k in 0..stride {
                                stack[dst_slot as usize + k] = 0;
                            }
                        } else {
                            let off = (idx as usize) * stride * 4;
                            for k in 0..stride {
                                let bo = off + k * 4;
                                stack[dst_slot as usize + k] = heap_vecs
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
                        if idx >= 0 && (idx as usize) < cur_len && vid > 0 {
                            let off = (idx as usize) * stride * 4;
                            if let Some(hv) = heap_vecs.get_mut((vid - 1) as usize) {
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
                            heap_vecs.push(Vec::with_capacity(1024));
                            vid = heap_vecs.len() as i32;
                            stack[b] = vid;
                            stack[b + 3] = 1024;
                        }
                        if let Some(hv) = heap_vecs.get_mut((vid - 1) as usize) {
                            if hv.len() != cur_len {
                                hv.resize(cur_len, 0);
                            }
                            hv.push((regs[byte_reg as usize] & 0xFF) as u8);
                            let new_len = (cur_len + 1) as i32;
                            stack[b + 2] = new_len;
                            if new_len > stack[b + 3] {
                                stack[b + 3] = (stack[b + 3].max(512)).saturating_mul(2);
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
                        if idx < 0 || (idx as usize) >= cur_len || vid <= 0 {
                            regs[dst as usize] = 0;
                        } else {
                            regs[dst as usize] = heap_vecs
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
                        if cur_len > 0 && vid > 0 {
                            if let Some(hv) = heap_vecs.get((vid - 1) as usize) {
                                let slice = &hv[..cur_len.min(hv.len())];
                                stdout.push_str(&String::from_utf8_lossy(slice));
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
                        heap_vecs.push(vec![0u8; new_cap * stride * 4]);
                        stack[b] = heap_vecs.len() as i32;
                        stack[b + 1] = 0;
                        stack[b + 2] = new_cap as i32;
                        stack[b + 3] = new_cap as i32;
                    }
                    MirVecOp::Free { base_slot, .. } => {
                        let b = base_slot as usize;
                        let vid = stack[b];
                        if vid > 0 {
                            if let Some(hv) = heap_vecs.get_mut((vid - 1) as usize) {
                                hv.clear();
                                hv.shrink_to_fit();
                            }
                        }
                        stack[b] = 0;
                        stack[b + 1] = 0;
                        stack[b + 2] = 0;
                        stack[b + 3] = 0;
                    }
                },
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
                MirInst::Ret { src } => return regs[src as usize],
            }
            pc += 1;
        }
        regs[0]
    }
}
