//! Per-function lowering state (`FnLowerer`) and AST resolution / MIR support helpers.
//!
//! Boundary invariant: acyclic DAG layer below `lower` and above `{agg_help, rt, ir}`.

pub(in crate::mir) mod a3_meta;
mod infer;
mod infer_agg;
mod infer_b2;
mod infer_enum;
pub(in crate::mir) use infer::{
    is_char_from_u32_name, is_char_replacement_name, is_reverse_new_name,
    parse_from_str_radix_spec, radix_result_enum_name,
};
pub(in crate::mir) use infer_b2::AsyncLowerState;
pub(in crate::mir) use infer_enum::fn_self_prefix;

use crate::core::cold_meta::UnionDef;
use crate::core::pod_ast::{AstTable, EnumDef, ExprView, FunctionDef, StmtView, StructDef};
use crate::core::{BinaryOp, BorrowKind, ExprId, StmtId, SymbolId, TypeId, TypeKind};
use super::agg_help::{
    agg_type_slots as help_agg_type_slots, elem_stride as help_elem_stride,
    is_option_enum_name, is_result_enum_name, is_str_like_ty, map_callee_agg_type,
    resolve_ast_callee_with_self, resolve_composite_field_layout, resolve_mir_type,
    resolve_nested_agg_slot, resolve_struct_field_layout, resolve_struct_field_slot,
    resolve_type_layout_mir, resolve_vec_slot_and_elem as help_resolve_vec_slot,
    ty_byte_width_and_signed, ty_is_agg as help_ty_is_agg,
};
use super::b2_meta::resolve_enum_discriminant as help_resolve_enum_disc;
use super::sret_scan::{fn_effective_return_ty, fn_uses_str_sret};
use super::drop_lower::{DropResource, DropScopeTracker};
use super::ir::{CallArgEntry, MirAsmSpec, MirFloatOp, MirInst, MirPtrOffsetSpec, MirPtrOp};

#[inline]
pub(in crate::mir) fn strip_ptr_callee_prefix(cname: &str) -> Option<&str> {
    cname
        .strip_prefix("core::ptr::")
        .or_else(|| cname.strip_prefix("std::ptr::"))
        .or_else(|| cname.strip_prefix("ptr::"))
}

use super::rt::{
    resolve_map_layout as help_resolve_map_layout, HashMapBuilder, MapEmitOp, MapLayout,
    MirEmitView, RtEmitOp,
};
use std::collections::{HashMap, HashSet};

pub(in crate::mir) struct SavedSymBinding {
    var_reg: Option<u16>,
    var_ty: Option<TypeId>,
    agg_var: Option<(u16, TypeId)>,
    agg_var_slots: Option<u16>,
    enum_payload_ty: Option<TypeId>,
    is_ref_agg: bool,
    borrowed_fields: Vec<(u16, TypeId)>,
    elem_borrow_origin: Option<ElemBorrowOrigin>,
    mut_ptr_var: Option<(u16, TypeId)>,
    scalar_addr_slot: Option<u16>,
    is_slice_var: bool,
    is_dyn_slice: bool,
    ptr_origin: Option<PtrOrigin>,
    var_scope_depth: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) enum PtrOrigin {
    VReg(u16),
    AggSlot(u16),
}

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) struct InlineRetTarget {
    pub(in crate::mir) ret_reg: u16,
    pub(in crate::mir) exit_label: u16,
    pub(in crate::mir) dest_agg: Option<(u16, TypeId)>,
    pub(in crate::mir) float_ret: Option<(u16, bool)>,
    pub(in crate::mir) fn_ptr: usize,
}

pub(in crate::mir) enum InlineBoundParam {
    Agg(u16, TypeId, bool, Option<(TypeId, u16)>, Vec<(u16, TypeId)>),
    Scalar(u16, Option<PtrOrigin>),
    MutPtr(u16, TypeId),
}

#[derive(Debug, Clone, Copy)]
pub(in crate::mir) struct ElemBorrowHop {
    pub(in crate::mir) vec_base_slot: u16,
    pub(in crate::mir) index_reg: u16,
    pub(in crate::mir) elem_stride: u16,
    pub(in crate::mir) elem_shadow_slot: u16,
    pub(in crate::mir) field_offset: u16,
    pub(in crate::mir) is_stack_array: bool,
}

#[derive(Debug, Clone)]
pub(in crate::mir) struct ElemBorrowOrigin {
    pub(in crate::mir) hops: Vec<ElemBorrowHop>,
    pub(in crate::mir) target_slot: u16,
    pub(in crate::mir) target_ty: TypeId,
    pub(in crate::mir) is_mutable: bool,
    pub(in crate::mir) host_writeback: Option<(SymbolId, u16)>,
}

/// Cohesive per-function MIR builder (eliminating split procedural lowering state).
pub(in crate::mir) struct FnLowerer<'a> {
    pub(in crate::mir) table: &'a AstTable,
    pub(in crate::mir) all_modules: &'a [(String, AstTable)],
    pub(in crate::mir) module_prefix: Option<&'a str>,
    pub(in crate::mir) self_prefix: Option<String>,
    pub(in crate::mir) is_main_fn: bool,
    pub(in crate::mir) import_aliases: HashMap<String, String>,
    pub(in crate::mir) var_regs: HashMap<SymbolId, u16>,
    pub(in crate::mir) var_tys: HashMap<SymbolId, TypeId>,
    pub(in crate::mir) agg_vars: HashMap<SymbolId, (u16, TypeId)>,
    pub(in crate::mir) agg_var_slots: HashMap<SymbolId, u16>,
    pub(in crate::mir) enum_payload_tys: HashMap<SymbolId, TypeId>,
    pub(in crate::mir) ref_agg_vars: HashSet<SymbolId>,
    pub(in crate::mir) mut_ptr_vars: HashMap<SymbolId, (u16, TypeId)>,
    pub(in crate::mir) addr_taken_scalars: HashSet<SymbolId>,
    pub(in crate::mir) scalar_addr_slots: HashMap<SymbolId, u16>,
    pub(in crate::mir) escaping_mut_params: HashSet<SymbolId>,
    pub(in crate::mir) reassigned_vars: HashSet<SymbolId>,
    pub(in crate::mir) borrowed_struct_fields: HashSet<(SymbolId, u16, TypeId)>,
    pub(in crate::mir) elem_borrow_depth: u16,
    pub(in crate::mir) elem_borrow_origins: HashMap<SymbolId, ElemBorrowOrigin>,
    pub(in crate::mir) slice_vars: HashSet<SymbolId>,
    pub(in crate::mir) pure_lit_slice_vars: HashSet<SymbolId>,
    pub(in crate::mir) static_only_slice_vars: HashSet<SymbolId>,
    pub(in crate::mir) dyn_slice_vars: HashSet<SymbolId>,
    pub(in crate::mir) promoted_dyn_str_vars: HashSet<SymbolId>,
    pub(in crate::mir) allow_byte_slice_handle: bool,
    pub(in crate::mir) own_agg_dest: bool,
    pub(in crate::mir) sret_target: Option<(u16, TypeId, u16)>,
    pub(in crate::mir) ptr_origins: HashMap<SymbolId, PtrOrigin>,
    pub(in crate::mir) mut_ref_param_writebacks: Vec<(u16, u16, u16)>,
    pub(in crate::mir) shadowed_regs: Vec<u16>,
    pub(in crate::mir) strings: Vec<String>,
    pub(in crate::mir) callees: Vec<String>,
    pub(in crate::mir) float_consts: Vec<u64>,
    pub(in crate::mir) inline_asms: Vec<MirAsmSpec>,
    pub(in crate::mir) call_args_pool: Vec<CallArgEntry>,
    pub(in crate::mir) ptr_offsets: Vec<MirPtrOffsetSpec>,
    pub(in crate::mir) loop_stack: Vec<(u16, u16, usize)>,
    pub(in crate::mir) drop_tracker: DropScopeTracker,
    pub(in crate::mir) var_scope_depths: HashMap<SymbolId, usize>,
    pub(in crate::mir) var_drop_flags: HashMap<(SymbolId, u16, u16), u16>,
    pub(in crate::mir) active_drop_slots: HashSet<(u16, usize)>,
    pub(in crate::mir) active_drop_structs: HashSet<usize>,
    pub(in crate::mir) stmt_temp_drop_frames: Vec<Vec<(u16, DropResource)>>,
    pub(in crate::mir) inline_ret_stack: Vec<InlineRetTarget>,
    pub(in crate::mir) root_fn_ptr: usize,
    pub(in crate::mir) recursive_inline_count: u16,
    pub(in crate::mir) async_ctx: Option<infer_b2::AsyncLowerState>,
    pub(in crate::mir) catch_unwind_reachable: bool,
    pub(in crate::mir) tls_key_slots: HashMap<String, u16>,
    pub(in crate::mir) extra_fns: Vec<crate::mir::MirFunction>,
    pub(in crate::mir) vtable_base_offset: u32,
    pub(in crate::mir) c_abi_target: crate::core::TargetTriple,
    pub(in crate::mir) c_abi_imports: Option<&'a mut Vec<crate::mir::ir::MirExternImport>>,
    pub(in crate::mir) c_abi_sigs: Option<&'a mut Vec<crate::core::c_abi::CAbiSignature>>,
    pub(in crate::mir) local_c_fns: &'a [(String, u32)],
    pub(in crate::mir) c_call_metas: Vec<crate::core::c_abi::CAbiArgClass>,
    pub(in crate::mir) next_reg: u16,
    pub(in crate::mir) reg_floor: u16,
    pub(in crate::mir) next_agg: u16,
    pub(in crate::mir) peak_agg: usize,
    pub(in crate::mir) next_lbl: u16,
    pub(in crate::mir) insts: Vec<MirInst>,
    pub(in crate::mir) eval_expr_cb: fn(&mut FnLowerer<'a>, ExprId) -> u16,
    pub(in crate::mir) eval_agg_cb: fn(&mut FnLowerer<'a>, ExprId, u16, TypeId) -> u16,
    pub(in crate::mir) eval_stmts_cb: fn(&mut FnLowerer<'a>, usize, usize, bool) -> u16,
    pub(in crate::mir) eval_stmts_tracked_cb:
        fn(&mut FnLowerer<'a>, usize, usize, Option<&mut HashMap<SymbolId, SavedSymBinding>>) -> u16,
    pub(in crate::mir) store_mut_ptr_cb: fn(&mut FnLowerer<'a>, ExprId, u16),
    pub(in crate::mir) emit_drop_cb: fn(&mut FnLowerer<'a>, DropResource, usize),
    pub(in crate::mir) inline_drop_cb: fn(
        &mut FnLowerer<'a>,
        &'a AstTable,
        Option<&'a str>,
        &'a FunctionDef,
        Vec<InlineBoundParam>,
        Option<(u16, TypeId)>,
    ) -> u16,
}

impl<'a> FnLowerer<'a> {
    #[inline(always)]
    pub(in crate::mir) fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    #[inline]
    pub(in crate::mir) fn emit_offset_bytes(
        &mut self,
        dst_ptr_slot: u16,
        src_ptr_slot: u16,
        static_bytes: i32,
        index_reg: u16,
        elem_bytes: u32,
        has_index: bool,
    ) {
        let spec_idx = self.ptr_offsets.len() as u32;
        self.ptr_offsets.push(MirPtrOffsetSpec {
            dst_ptr_slot,
            src_ptr_slot,
            static_bytes,
            elem_bytes,
        });
        self.insts.push(MirInst::PtrOp(MirPtrOp::OffsetBytes {
            spec_idx,
            index_reg,
            has_index,
        }));
    }

    #[inline]
    pub(in crate::mir) fn emit_call_with_entries(
        &mut self,
        dst: u16,
        callee_idx: u16,
        entries: &[CallArgEntry],
        ret_flags: u8,
    ) {
        let arg_start = self.call_args_pool.len() as u32;
        self.call_args_pool.extend_from_slice(entries);
        self.insts.push(MirInst::Call {
            dst,
            callee_idx,
            arg_start,
            arg_count: entries.len() as u16,
            ret_flags,
        });
    }

    #[inline(always)]
    pub(in crate::mir) fn intern_float_bits(&mut self, bits: u64) -> u32 {
        if let Some(pos) = self.float_consts.iter().position(|&b| b == bits) {
            return pos as u32;
        }
        let idx = self.float_consts.len() as u32;
        self.float_consts.push(bits);
        idx
    }

    #[inline(always)]
    pub(in crate::mir) fn scalar_slot_count(&self, ty: TypeId) -> u16 {
        let bare = ty.strip_ref();
        if bare == TypeId::F64 || bare.is_64bit_int() {
            2
        } else {
            1
        }
    }

    #[inline]
    pub(in crate::mir) fn emit_scalar_stack_load(
        &mut self,
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
        ty: TypeId,
    ) -> u16 {
        let dst = self.alloc_reg();
        let bare = ty.strip_ref();
        if bare.is_float() {
            self.insts.push(MirInst::FloatOp(MirFloatOp::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
                is_f64: bare == TypeId::F64,
            }));
        } else if bare.is_64bit_int() {
            self.insts.push(MirInst::StackLoad64 {
                dst,
                base_slot,
                index_reg,
                has_index,
            });
        } else {
            self.insts.push(MirInst::StackLoad {
                dst,
                base_slot,
                index_reg,
                has_index,
            });
        }
        dst
    }

    #[inline]
    pub(in crate::mir) fn emit_scalar_stack_store(
        &mut self,
        base_slot: u16,
        index_reg: u16,
        has_index: bool,
        src: u16,
        ty: TypeId,
    ) {
        let bare = ty.strip_ref();
        if bare.is_float() {
            self.insts.push(MirInst::FloatOp(MirFloatOp::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
                is_f64: bare == TypeId::F64,
            }));
        } else if bare.is_64bit_int() {
            self.insts.push(MirInst::StackStore64 {
                base_slot,
                index_reg,
                has_index,
                src,
            });
        } else {
            self.insts.push(MirInst::StackStore {
                base_slot,
                index_reg,
                has_index,
                src,
            });
        }
    }

    pub(in crate::mir) fn emit_stack_load_bytes_exact(
        &mut self,
        base_slot: u16,
        offset_bytes: u32,
        ty: TypeId,
        force_bytes: bool,
    ) -> u16 {
        let bare = ty.strip_ref();
        if bare.is_float() {
            if !force_bytes && offset_bytes.is_multiple_of(4) {
                return self.emit_scalar_stack_load(
                    base_slot + (offset_bytes / 4) as u16,
                    0,
                    false,
                    bare,
                );
            }
            let ptr_slot = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot,
                base_slot,
                index_reg: 0,
                has_index: false,
            }));
            let dst = self.alloc_reg();
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
                dst,
                ptr_slot,
                byte_offset: offset_bytes,
                is_f64: bare == TypeId::F64,
            }));
            return dst;
        }
        if let Some((width_bytes, signed)) = ty_byte_width_and_signed(bare) {
            if width_bytes < 4 || !offset_bytes.is_multiple_of(4) || force_bytes {
                let dst = self.alloc_reg();
                self.insts.push(MirInst::PtrOp(MirPtrOp::StackLoadBytes {
                    dst,
                    base_slot,
                    byte_offset: offset_bytes,
                    width_bytes,
                    signed,
                }));
                return dst;
            }
        }
        self.emit_scalar_stack_load(base_slot + (offset_bytes / 4) as u16, 0, false, bare)
    }

    pub(in crate::mir) fn emit_stack_store_bytes_exact(
        &mut self,
        base_slot: u16,
        offset_bytes: u32,
        src: u16,
        ty: TypeId,
        force_bytes: bool,
    ) {
        let bare = ty.strip_ref();
        if bare.is_float() {
            if !force_bytes && offset_bytes.is_multiple_of(4) {
                self.emit_scalar_stack_store(
                    base_slot + (offset_bytes / 4) as u16,
                    0,
                    false,
                    src,
                    bare,
                );
                return;
            }
            let ptr_slot = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::AddrOfSlot {
                ptr_slot,
                base_slot,
                index_reg: 0,
                has_index: false,
            }));
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot,
                byte_offset: offset_bytes,
                src,
                is_f64: bare == TypeId::F64,
            }));
            return;
        }
        if let Some((width_bytes, _)) = ty_byte_width_and_signed(bare) {
            if width_bytes < 4 || !offset_bytes.is_multiple_of(4) || force_bytes {
                self.insts.push(MirInst::PtrOp(MirPtrOp::StackStoreBytes {
                    base_slot,
                    byte_offset: offset_bytes,
                    src,
                    width_bytes,
                }));
                return;
            }
        }
        self.emit_scalar_stack_store(base_slot + (offset_bytes / 4) as u16, 0, false, src, bare);
    }

    pub(in crate::mir) fn emit_ptr_load_bytes_exact(
        &mut self,
        ptr_slot: u16,
        byte_offset: u32,
        ty: TypeId,
    ) -> u16 {
        let bare = ty.strip_ref();
        let dst = self.alloc_reg();
        if bare.is_float() {
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFloatFromPtr {
                dst,
                ptr_slot,
                byte_offset,
                is_f64: bare == TypeId::F64,
            }));
        } else {
            let (width_bytes, signed) = ty_byte_width_and_signed(bare).unwrap_or((4, true));
            self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
                dst,
                ptr_slot,
                byte_offset,
                width_bytes,
                signed,
            }));
        }
        dst
    }

    pub(in crate::mir) fn emit_ptr_store_bytes_exact(
        &mut self,
        ptr_slot: u16,
        byte_offset: u32,
        src: u16,
        ty: TypeId,
    ) {
        let bare = ty.strip_ref();
        if bare.is_float() {
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                ptr_slot,
                byte_offset,
                src,
                is_f64: bare == TypeId::F64,
            }));
        } else {
            let (width_bytes, _) = ty_byte_width_and_signed(bare).unwrap_or((4, true));
            self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot,
                byte_offset,
                src,
                width_bytes,
            }));
        }
    }

    pub(in crate::mir) fn emit_ptr_is_null_64(&mut self, ptr_slot: u16) -> u16 {
        let lo = self.alloc_reg();
        let hi = self.alloc_reg();
        self.insts.push(MirInst::StackLoad {
            dst: lo,
            base_slot: ptr_slot,
            index_reg: 0,
            has_index: false,
        });
        self.insts.push(MirInst::StackLoad {
            dst: hi,
            base_slot: ptr_slot + 1,
            index_reg: 0,
            has_index: false,
        });
        let combined = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::BitOr,
            dst: combined,
            lhs: lo,
            rhs: hi,
        });
        let zero = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: zero, imm: 0 });
        let res = self.alloc_reg();
        self.insts.push(MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: res,
            lhs: combined,
            rhs: zero,
        });
        res
    }

    #[inline(always)]
    pub(in crate::mir) fn alloc_agg(&mut self, slots: u16) -> u16 {
        let b = self.next_agg;
        self.next_agg = self.next_agg.saturating_add(slots.max(1));
        self.peak_agg = self.peak_agg.max(self.next_agg as usize);
        b
    }

    pub(in crate::mir) fn recycle_dead_temp_regs(&mut self, keep_last: u16) {
        if self.next_reg < 48000 {
            return;
        }
        let mut floor = self.reg_floor.max(keep_last.saturating_add(1));
        for &r in self.var_regs.values() {
            floor = floor.max(r.saturating_add(1));
        }
        for &r in &self.shadowed_regs {
            floor = floor.max(r.saturating_add(1));
        }
        for po in self.ptr_origins.values() {
            if let PtrOrigin::VReg(r) = *po {
                floor = floor.max(r.saturating_add(1));
            }
        }
        for it in &self.inline_ret_stack {
            floor = floor.max(it.ret_reg.saturating_add(1));
        }
        for orig in self.elem_borrow_origins.values() {
            for hop in &orig.hops {
                floor = floor.max(hop.index_reg.saturating_add(1));
            }
        }
        // Keep GP and FP virtual register IDs strictly disjoint across the function.
        for &inst in &self.insts {
            match inst {
                MirInst::FloatOp(fop) => match fop {
                    MirFloatOp::LoadConst { dst, .. }
                    | MirFloatOp::LoadParam { dst, .. }
                    | MirFloatOp::StackLoad { dst, .. } => {
                        floor = floor.max(dst.saturating_add(1));
                    }
                    MirFloatOp::Neg { dst, src, .. } => {
                        floor = floor.max(dst.saturating_add(1)).max(src.saturating_add(1));
                    }
                    MirFloatOp::Bin { dst, lhs, rhs, .. } => {
                        floor = floor
                            .max(dst.saturating_add(1))
                            .max(lhs.saturating_add(1))
                            .max(rhs.saturating_add(1));
                    }
                    MirFloatOp::Cmp { lhs, rhs, .. } => {
                        floor = floor.max(lhs.saturating_add(1)).max(rhs.saturating_add(1));
                    }
                    MirFloatOp::StackStore { src, .. } | MirFloatOp::Print { src, .. } => {
                        floor = floor.max(src.saturating_add(1));
                    }
                    MirFloatOp::Cvt { dst, src, .. } => {
                        floor = floor.max(dst.saturating_add(1)).max(src.saturating_add(1));
                    }
                },
                MirInst::PtrOp(
                    MirPtrOp::LoadFloatFromPtr { dst: r, .. }
                    | MirPtrOp::StoreFloatToPtr { src: r, .. },
                ) => {
                    floor = floor.max(r.saturating_add(1));
                }
                _ => {}
            }
        }
        if floor < self.next_reg {
            self.next_reg = floor;
        }
    }

    #[inline(always)]
    pub(in crate::mir) fn get_or_alloc_var(&mut self, sym: SymbolId) -> u16 {
        if let Some(&r) = self.var_regs.get(&sym) {
            r
        } else {
            let r = self.alloc_reg();
            self.var_regs.insert(sym, r);
            r
        }
    }

    #[inline(always)]
    pub(in crate::mir) fn alloc_label(&mut self) -> u16 {
        let l = self.next_lbl;
        self.next_lbl += 1;
        l
    }

    pub(in crate::mir) fn intern_str(&mut self, s: &str) -> u16 {
        if let Some(i) = self.strings.iter().position(|x| x == s) {
            return i as u16;
        }
        let id = self.strings.len() as u16;
        self.strings.push(s.to_string());
        id
    }

    pub(in crate::mir) fn intern_callee(&mut self, raw_callee: &str) -> u16 {
        let resolved = if raw_callee.contains("::") {
            raw_callee.to_string()
        } else if let Some(aliased) = self.import_aliases.get(raw_callee) {
            aliased.clone()
        } else if let Some(pfx) = self.module_prefix {
            if !pfx.is_empty()
                && self
                    .table
                    .functions
                    .iter()
                    .any(|f| self.table.symbols.resolve(f.name) == raw_callee)
            {
                format!("{}::{}", pfx, raw_callee)
            } else {
                raw_callee.to_string()
            }
        } else {
            raw_callee.to_string()
        };

        if let Some(i) = self.callees.iter().position(|x| x == &resolved) {
            return i as u16;
        }
        let id = self.callees.len() as u16;
        self.callees.push(resolved);
        id
    }

    pub(in crate::mir) fn find_struct_by_name(&self, name: SymbolId) -> Option<(usize, &'a StructDef)> {
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    pub(in crate::mir) fn find_enum_by_name(&self, name: SymbolId) -> Option<(usize, &'a EnumDef)> {
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    pub(in crate::mir) fn find_union_by_name(&self, name: SymbolId) -> Option<(usize, &'a UnionDef)> {
        if let Some(idx) = self.table.cold.pools().unions.iter().position(|u| u.name == name) {
            if let Some(d) = self.table.cold.union_def(idx) {
                return Some((idx, d));
            }
        }
        let nstr = self.table.symbols.resolve(name);
        let mut uidx = 0usize;
        while let Some(d) = self.table.cold.union_def(uidx) {
            if d.name == name || self.table.symbols.resolve(d.name) == nstr {
                return Some((uidx, d));
            }
            uidx += 1;
        }
        None
    }

    #[inline]
    pub(in crate::mir) fn resolve_type_layout(&self, ty: TypeId) -> (u32, u32) {
        resolve_type_layout_mir(self.table, self.all_modules, ty)
    }

    pub(in crate::mir) fn resolve_field_slot(&self, sty: TypeId, field: SymbolId) -> u16 {
        resolve_struct_field_slot(self.table, self.all_modules, sty, field)
    }

    pub(in crate::mir) fn resolve_ast_callee(
        &self,
        callee_sym: SymbolId,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        resolve_ast_callee_with_self(
            self.table,
            self.module_prefix,
            self.all_modules,
            &self.import_aliases,
            callee_sym,
            self.self_prefix.as_deref(),
        )
    }

    #[inline(always)]
    pub(in crate::mir) fn resolve_mir_ty(&self, ty: TypeId) -> TypeId {
        resolve_mir_type(self.table, ty)
    }

    pub(in crate::mir) fn map_callee_agg_type(&self, ctable: &AstTable, cty: TypeId) -> Option<(TypeId, u16)> {
        map_callee_agg_type(self.table, ctable, cty)
    }

    pub(in crate::mir) fn resolve_vec_slot_and_elem(&self, expr_id: ExprId) -> (u16, TypeId) {
        help_resolve_vec_slot(self.table, self.all_modules, &self.agg_vars, expr_id)
    }

    pub(in crate::mir) fn resolve_vec_slot(&self, expr_id: ExprId) -> u16 {
        self.resolve_vec_slot_and_elem(expr_id).0
    }

    pub(in crate::mir) fn vec_elem_stride(&self, elem_ty: TypeId) -> u16 {
        help_elem_stride(self.table, elem_ty)
    }

    pub(in crate::mir) fn vec_elem_stride_for_expr(&self, expr_id: ExprId) -> u16 {
        let (_, elem_ty) = self.resolve_vec_slot_and_elem(expr_id);
        self.vec_elem_stride(elem_ty)
    }

    pub(in crate::mir) fn resolve_map_layout(&self, expr_id: ExprId) -> Option<MapLayout> {
        help_resolve_map_layout(self.table, self.all_modules, &self.agg_vars, expr_id)
    }

    #[inline]
    pub(in crate::mir) fn emit_rt(&mut self, op: RtEmitOp) -> u16 {
        MirEmitView::new(&mut self.insts, &mut self.next_reg, &mut self.next_lbl).emit(op)
    }

    #[inline]
    pub(in crate::mir) fn emit_map(&mut self, op: MapEmitOp) -> u16 {
        HashMapBuilder::new(
            &mut self.insts,
            &mut self.next_reg,
            &mut self.next_lbl,
            &mut self.next_agg,
            &mut self.peak_agg,
        )
        .emit(op)
    }

    pub(in crate::mir) fn agg_type_slots(&self, ty: TypeId) -> u16 {
        help_agg_type_slots(self.table, ty)
    }

    pub(in crate::mir) fn resolve_enum_discriminant(&self, enum_name: SymbolId, variant: SymbolId) -> i32 {
        help_resolve_enum_disc(self.table, enum_name, variant)
    }

    pub(in crate::mir) fn resolve_drop_fn_for_struct(
        &self,
        struct_idx: usize,
    ) -> Option<(&'a AstTable, Option<&'a str>, &'a FunctionDef)> {
        let sdef = self.table.structs.get(struct_idx)?;
        let sname = self.table.symbols.resolve(sdef.name);
        let drop_name = format!("{}::drop", sname);
        if let Some(f) = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == drop_name)
        {
            return Some((self.table, self.module_prefix, f));
        }
        for (mname, mtable) in self.all_modules {
            if let Some(f) = mtable
                .functions
                .iter()
                .find(|f| mtable.symbols.resolve(f.name) == drop_name)
            {
                let pfx = if mname == "__entry__" {
                    None
                } else {
                    Some(mname.as_str())
                };
                return Some((mtable, pfx, f));
            }
        }
        None
    }

    pub(in crate::mir) fn struct_has_direct_drop(&self, sidx: usize) -> bool {
        let Some(sdef) = self.table.structs.get(sidx) else {
            return false;
        };
        self.table.struct_has_drop(sidx)
            || self.table.trait_impls.iter().any(|imp| {
                imp.struct_name == sdef.name && self.table.symbols.resolve(imp.trait_name) == "Drop"
            })
    }

    pub(in crate::mir) fn is_agg_ty(&self, ty: TypeId) -> bool {
        help_ty_is_agg(self.table, ty)
    }

    pub(in crate::mir) fn is_dyn_subslice_expr(&self, expr_id: ExprId) -> bool {
        let Some((ExprView::SubSlice { base, .. }, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        if !self.allow_byte_slice_handle {
            return true;
        }
        if let Some((_, bty)) =
            resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, base)
        {
            if is_str_like_ty(bty) {
                return true;
            }
        }
        matches!(self.infer_expr_agg_info(base), Some((bty, _)) if is_str_like_ty(bty))
    }

    pub(in crate::mir) fn lower_owned_agg_into_slots(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> u16 {
        let prev = self.own_agg_dest;
        self.own_agg_dest = true;
        let r = (self.eval_agg_cb)(self, expr_id, dest_base, dest_ty);
        self.own_agg_dest = prev;
        r
    }

    pub(in crate::mir) fn lower_temp_agg_with_ownership(
        &mut self,
        expr_id: ExprId,
        dest_base: u16,
        dest_ty: TypeId,
        owned: bool,
    ) -> u16 {
        let prev = self.own_agg_dest;
        self.own_agg_dest = owned;
        let r = (self.eval_agg_cb)(self, expr_id, dest_base, dest_ty);
        self.own_agg_dest = prev;
        r
    }

    pub(in crate::mir) fn is_promoted_dyn_str_let(
        &self,
        name: SymbolId,
        ty: TypeId,
        init: ExprId,
    ) -> bool {
        if !self.promoted_dyn_str_vars.contains(&name) {
            return false;
        }
        matches!(ty, TypeId::STR | TypeId::BYTES)
            || (ty == TypeId::UNKNOWN
                && (self.is_slice_handle_expr(init)
                    || self.is_dyn_slice_source_expr(init)
                    || (matches!(self.infer_expr_agg_info(init), Some((t, _)) if is_str_like_ty(t))
                        && self.infer_expr_is_borrowed_agg(init))))
    }

    pub(in crate::mir) fn is_dyn_slice_source_expr(&self, expr_id: ExprId) -> bool {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return false;
        };
        match view {
            ExprView::Var(s) if self.dyn_slice_vars.contains(&s) => true,
            ExprView::SubSlice { .. } => self.is_dyn_subslice_expr(expr_id),
            ExprView::Var(sym) | ExprView::Borrow { target: sym, .. } => {
                self.dyn_slice_vars.contains(&sym)
            }
            ExprView::Deref(inner) => self.is_dyn_slice_source_expr(inner),
            ExprView::If {
                then_expr,
                else_expr,
                has_else,
                ..
            } => {
                self.is_dyn_slice_source_expr(then_expr)
                    || (has_else
                        && else_expr != ExprId::NONE
                        && self.is_dyn_slice_source_expr(else_expr))
            }
            ExprView::Match {
                arm_start,
                arm_count,
                ..
            } => {
                let arms = self.table.pod.match_arms(arm_start, arm_count);
                arms.iter().any(|arm| self.is_dyn_slice_source_expr(arm.body))
            }
            ExprView::Block {
                stmt_start,
                stmt_len,
                tail,
            } => {
                if tail == ExprId::NONE {
                    return false;
                }
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(tail) {
                    if let Some((_, linit)) = self.find_block_let_init(stmt_start, stmt_len, sym)
                    {
                        return self.is_dyn_slice_source_expr(linit);
                    }
                }
                self.is_dyn_slice_source_expr(tail)
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let cname = self.table.symbols.resolve(callee);
                if cname == "__rux_str_trim" {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .map(|&a| {
                            matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                        })
                        .unwrap_or(false);
                }
                if matches!(cname, "String::as_str" | "String::as_bytes") {
                    let exprs = self.table.pod.expr_list(list_start, arg_count);
                    return exprs
                        .first()
                        .map(|&a| {
                            matches!(self.infer_expr_agg_info(a), Some((t, _)) if is_str_like_ty(t))
                                || self.is_dyn_slice_source_expr(a)
                        })
                        .unwrap_or(false);
                }
                if let Some((ctable, _, f)) = self.resolve_ast_callee(callee) {
                    if fn_uses_str_sret(ctable, self.all_modules, f) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    pub(in crate::mir) fn record_shadowed_sym(
        &mut self,
        name: SymbolId,
        shadowed_syms: &mut HashMap<SymbolId, SavedSymBinding>,
    ) {
        if let std::collections::hash_map::Entry::Vacant(e) = shadowed_syms.entry(name) {
            let borrowed_fields: Vec<(u16, TypeId)> = self
                .borrowed_struct_fields
                .iter()
                .filter_map(|&(s, off, ty)| if s == name { Some((off, ty)) } else { None })
                .collect();
            let prev = SavedSymBinding {
                var_reg: self.var_regs.get(&name).copied(),
                var_ty: self.var_tys.get(&name).copied(),
                agg_var: self.agg_vars.get(&name).copied(),
                agg_var_slots: self.agg_var_slots.get(&name).copied(),
                enum_payload_ty: self.enum_payload_tys.get(&name).copied(),
                is_ref_agg: self.ref_agg_vars.contains(&name),
                borrowed_fields,
                elem_borrow_origin: self.elem_borrow_origins.get(&name).cloned(),
                mut_ptr_var: self.mut_ptr_vars.get(&name).copied(),
                scalar_addr_slot: self.scalar_addr_slots.get(&name).copied(),
                is_slice_var: self.slice_vars.contains(&name),
                is_dyn_slice: self.dyn_slice_vars.contains(&name),
                ptr_origin: self.ptr_origins.get(&name).copied(),
                var_scope_depth: self.var_scope_depths.get(&name).copied(),
            };
            if let Some(r) = prev.var_reg {
                self.shadowed_regs.push(r);
            }
            if let Some(ref orig) = prev.elem_borrow_origin {
                for hop in &orig.hops {
                    self.shadowed_regs.push(hop.index_reg);
                }
            }
            e.insert(prev);
        }
    }

    pub(in crate::mir) fn restore_shadowed_syms(
        &mut self,
        shadowed_syms: HashMap<SymbolId, SavedSymBinding>,
        saved_shadowed_regs_len: usize,
    ) {
        for (sym, saved) in shadowed_syms {
            if let Some(r) = saved.var_reg {
                self.var_regs.insert(sym, r);
            } else {
                self.var_regs.remove(&sym);
            }
            if let Some(vt) = saved.var_ty {
                self.var_tys.insert(sym, vt);
            } else {
                self.var_tys.remove(&sym);
            }
            if let Some(agg) = saved.agg_var {
                self.agg_vars.insert(sym, agg);
            } else {
                self.agg_vars.remove(&sym);
            }
            if let Some(slots) = saved.agg_var_slots {
                self.agg_var_slots.insert(sym, slots);
            } else {
                self.agg_var_slots.remove(&sym);
            }
            if let Some(pty) = saved.enum_payload_ty {
                self.enum_payload_tys.insert(sym, pty);
            } else {
                self.enum_payload_tys.remove(&sym);
            }
            if saved.is_ref_agg {
                self.ref_agg_vars.insert(sym);
            } else {
                self.ref_agg_vars.remove(&sym);
            }
            self.borrowed_struct_fields.retain(|&(s, _, _)| s != sym);
            for (off, ty) in saved.borrowed_fields {
                self.borrowed_struct_fields.insert((sym, off, ty));
            }
            if let Some(orig) = saved.elem_borrow_origin {
                self.elem_borrow_origins.insert(sym, orig);
            } else {
                self.elem_borrow_origins.remove(&sym);
            }
            if let Some(mp) = saved.mut_ptr_var {
                self.mut_ptr_vars.insert(sym, mp);
            } else {
                self.mut_ptr_vars.remove(&sym);
            }
            if let Some(ss) = saved.scalar_addr_slot {
                self.scalar_addr_slots.insert(sym, ss);
            } else {
                self.scalar_addr_slots.remove(&sym);
            }
            if saved.is_slice_var {
                self.slice_vars.insert(sym);
            } else {
                self.slice_vars.remove(&sym);
            }
            if saved.is_dyn_slice {
                self.dyn_slice_vars.insert(sym);
            } else {
                self.dyn_slice_vars.remove(&sym);
            }
            if let Some(po) = saved.ptr_origin {
                self.ptr_origins.insert(sym, po);
            } else {
                self.ptr_origins.remove(&sym);
            }
            if let Some(sd) = saved.var_scope_depth {
                self.var_scope_depths.insert(sym, sd);
            } else {
                self.var_scope_depths.remove(&sym);
            }
        }
        self.shadowed_regs.truncate(saved_shadowed_regs_len);
    }

    pub(in crate::mir) fn coerce_reg_for_64(&mut self, eid: ExprId, target_ty: TypeId) -> u16 {
        if let Some((ExprView::IntLit(v), _)) = self.table.pod.expr_node(eid) {
            let bits = v as i64 as u64;
            let dst = self.alloc_reg();
            self.insts.push(MirInst::LoadImm64 {
                dst,
                lo: bits as u32,
                hi: (bits >> 32) as u32,
            });
            return dst;
        }
        let raw_ty = self
            .infer_expr_scalar_ty(eid, 0)
            .map(|t| t.strip_ref())
            .unwrap_or(TypeId::I32);
        let reg = (self.eval_expr_cb)(self, eid);
        if raw_ty.is_64bit_int() {
            return reg;
        }
        let (src_bits, signed) = if raw_ty == TypeId::BOOL {
            (1, false)
        } else if let Some((w, s)) = ty_byte_width_and_signed(raw_ty) {
            (w * 8, s)
        } else {
            (32, !target_ty.is_unsigned())
        };
        let dst = self.alloc_reg();
        self.insts.push(MirInst::IntCvt {
            dst,
            src: reg,
            src_bits,
            dst_bits: 64,
            signed,
        });
        dst
    }
}
