//! Native x86-TSO hardware atomic instruction encoding for `isa::x86_64`.

use super::super::enc::{
    emit_pop64, emit_push64, emit_rbp_disp, load_vreg_wide, store_vreg_wide, PhysReg, EAX, ECX,
    EDI, EDX,
};
use super::super::fp::FrameLayout;
use crate::mir::regalloc::RegAllocPlan;
use crate::mir::{AtomicOrdering, AtomicRmwOp, MirAtomicOp};

#[inline]
fn emit_load_atomic_ptr_rdi(code: &mut Vec<u8>, layout: &FrameLayout, ptr_slot: u16) {
    let disp = layout.agg_slot_disp(ptr_slot);
    code.extend_from_slice(&[0x48, 0x8B]); // mov rdi, [rbp + disp]
    emit_rbp_disp(code, EDI.hw, disp);
}

fn emit_cmpxchg_rdi_dl_edx_rdx(code: &mut Vec<u8>, width_bytes: u8) {
    match width_bytes {
        1 => code.extend_from_slice(&[0xF0, 0x0F, 0xB0, 0x17]), // lock cmpxchg byte ptr [rdi], dl
        4 => code.extend_from_slice(&[0xF0, 0x0F, 0xB1, 0x17]), // lock cmpxchg dword ptr [rdi], edx
        8 => code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xB1, 0x17]), // lock cmpxchg qword ptr [rdi], rdx
        _ => unreachable!("unsupported atomic width_bytes: {}", width_bytes),
    }
}

/// Emits x86-64 native atomic instructions for `MirAtomicOp` (`width_bytes` in `{1, 4, 8}`).
pub(in crate::isa::x86_64) fn emit_atomic_op(
    code: &mut Vec<u8>,
    plan: &RegAllocPlan,
    pool: &[PhysReg],
    layout: &FrameLayout,
    aop: MirAtomicOp,
) {
    let preserve_rdi = !plan.has_calls
        && plan.used_pool_indices.contains(&8)
        && !matches!(aop, MirAtomicOp::Fence { .. });
    if preserve_rdi {
        emit_push64(code, EDI);
    }
    match aop {
        MirAtomicOp::Load {
            dst,
            ptr_slot,
            width_bytes,
            ordering: _,
        } => {
            emit_load_atomic_ptr_rdi(code, layout, ptr_slot);
            match width_bytes {
                1 => code.extend_from_slice(&[0x0F, 0xB6, 0x07]), // movzx eax, byte ptr [rdi]
                4 => code.extend_from_slice(&[0x8B, 0x07]),       // mov eax, [rdi]
                8 => code.extend_from_slice(&[0x48, 0x8B, 0x07]), // mov rax, [rdi]
                _ => unreachable!("unsupported atomic load width: {}", width_bytes),
            }
            if preserve_rdi {
                emit_pop64(code, EDI);
            }
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }

        MirAtomicOp::Store {
            ptr_slot,
            val_reg,
            width_bytes,
            ordering,
        } => {
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, val_reg);
            emit_load_atomic_ptr_rdi(code, layout, ptr_slot);
            if ordering == AtomicOrdering::SeqCst {
                match width_bytes {
                    1 => code.extend_from_slice(&[0x86, 0x07]),
                    4 => code.extend_from_slice(&[0x87, 0x07]),
                    8 => code.extend_from_slice(&[0x48, 0x87, 0x07]),
                    _ => unreachable!("unsupported atomic store width: {}", width_bytes),
                }
            } else {
                match width_bytes {
                    1 => code.extend_from_slice(&[0x88, 0x07]),
                    4 => code.extend_from_slice(&[0x89, 0x07]),
                    8 => code.extend_from_slice(&[0x48, 0x89, 0x07]),
                    _ => unreachable!("unsupported atomic store width: {}", width_bytes),
                }
            }
            if preserve_rdi {
                emit_pop64(code, EDI);
            }
        }

        MirAtomicOp::Swap {
            dst,
            ptr_slot,
            val_reg,
            width_bytes,
            ordering: _,
        } => {
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, val_reg);
            emit_load_atomic_ptr_rdi(code, layout, ptr_slot);
            match width_bytes {
                1 => code.extend_from_slice(&[0x86, 0x07, 0x0F, 0xB6, 0xC0]),
                4 => code.extend_from_slice(&[0x87, 0x07]),
                8 => code.extend_from_slice(&[0x48, 0x87, 0x07]),
                _ => unreachable!("unsupported atomic swap width: {}", width_bytes),
            }
            if preserve_rdi {
                emit_pop64(code, EDI);
            }
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst, EAX);
        }

        MirAtomicOp::Rmw {
            op,
            dst_old,
            ptr_slot,
            val_reg,
            width_bytes,
            ordering: _,
        } => {
            match op {
                AtomicRmwOp::Add | AtomicRmwOp::Sub => {
                    load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, val_reg);
                    emit_load_atomic_ptr_rdi(code, layout, ptr_slot);
                    if op == AtomicRmwOp::Sub {
                        match width_bytes {
                            1 => code.extend_from_slice(&[0xF6, 0xD8]),
                            4 => code.extend_from_slice(&[0xF7, 0xD8]),
                            8 => code.extend_from_slice(&[0x48, 0xF7, 0xD8]),
                            _ => unreachable!("unsupported atomic rmw width: {}", width_bytes),
                        }
                    }
                    match width_bytes {
                        1 => code.extend_from_slice(&[0xF0, 0x0F, 0xC0, 0x07, 0x0F, 0xB6, 0xC0]),
                        4 => code.extend_from_slice(&[0xF0, 0x0F, 0xC1, 0x07]),
                        8 => code.extend_from_slice(&[0xF0, 0x48, 0x0F, 0xC1, 0x07]),
                        _ => unreachable!("unsupported atomic rmw width: {}", width_bytes),
                    }
                    if preserve_rdi {
                        emit_pop64(code, EDI);
                    }
                    store_vreg_wide(code, plan, pool, layout.cs_bytes, dst_old, EAX);
                }
                AtomicRmwOp::And | AtomicRmwOp::Or | AtomicRmwOp::Xor => {
                    load_vreg_wide(code, plan, pool, layout.cs_bytes, ECX, val_reg);
                    emit_load_atomic_ptr_rdi(code, layout, ptr_slot);
                    match width_bytes {
                        1 => code.extend_from_slice(&[0x0F, 0xB6, 0x07]),
                        4 => code.extend_from_slice(&[0x8B, 0x07]),
                        8 => code.extend_from_slice(&[0x48, 0x8B, 0x07]),
                        _ => unreachable!("unsupported atomic rmw width: {}", width_bytes),
                    }
                    let loop_start = code.len();
                    if width_bytes == 8 {
                        code.extend_from_slice(&[0x48, 0x89, 0xC2]);
                        let alu_op = match op {
                            AtomicRmwOp::And => 0x21,
                            AtomicRmwOp::Or => 0x09,
                            AtomicRmwOp::Xor => 0x31,
                            _ => unreachable!(),
                        };
                        code.extend_from_slice(&[0x48, alu_op, 0xCA]);
                    } else {
                        code.extend_from_slice(&[0x89, 0xC2]);
                        let alu_op = match op {
                            AtomicRmwOp::And => 0x21,
                            AtomicRmwOp::Or => 0x09,
                            AtomicRmwOp::Xor => 0x31,
                            _ => unreachable!(),
                        };
                        code.extend_from_slice(&[alu_op, 0xCA]);
                    }
                    emit_cmpxchg_rdi_dl_edx_rdx(code, width_bytes);
                    let rel = (loop_start as isize - (code.len() as isize + 2)) as i8;
                    code.extend_from_slice(&[0x75, rel as u8]);
                    if width_bytes == 1 {
                        code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
                    }
                    if preserve_rdi {
                        emit_pop64(code, EDI);
                    }
                    store_vreg_wide(code, plan, pool, layout.cs_bytes, dst_old, EAX);
                }
            }
        }

        MirAtomicOp::Cas {
            dst_old,
            dst_ok,
            ptr_slot,
            expected_reg,
            new_reg,
            width_bytes,
            ..
        } => {
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EAX, expected_reg);
            load_vreg_wide(code, plan, pool, layout.cs_bytes, EDX, new_reg);
            emit_load_atomic_ptr_rdi(code, layout, ptr_slot);
            emit_cmpxchg_rdi_dl_edx_rdx(code, width_bytes);
            code.extend_from_slice(&[0x0F, 0x94, 0xC1, 0x0F, 0xB6, 0xC9]); // sete cl; movzx ecx, cl
            if width_bytes == 1 {
                code.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
            }
            if preserve_rdi {
                emit_pop64(code, EDI);
            }
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst_old, EAX);
            store_vreg_wide(code, plan, pool, layout.cs_bytes, dst_ok, ECX);
        }

        MirAtomicOp::Fence {
            ordering,
            compiler_only,
        } => {
            if !compiler_only && ordering == AtomicOrdering::SeqCst {
                code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
            }
        }
    }
}
