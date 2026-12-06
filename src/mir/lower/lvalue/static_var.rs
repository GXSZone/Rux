//! Lowering helpers for module-level non-extern `static` items (`__rux_local_static::`).

use crate::core::{BinaryOp, SymbolId, TypeId};
use crate::mir::agg_help::resolve_mir_type;
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    AtomicOrdering, CallArgEntry, MirAtomicOp, MirFunction, MirInst, MirOptStats, MirPtrOp,
    StdRtOp,
};
use crate::mir::sret_scan::{compute_scalar_ret_flags, fn_uses_agg_sret};

fn qualify_d5_sym(prefix: Option<&str>, name: &str) -> String {
    match prefix {
        Some(p) if !p.is_empty() => format!("{p}::{name}"),
        _ => name.to_string(),
    }
}

#[derive(Clone)]
pub(in crate::mir::lower) struct LocalStaticInfo {
    pub qual_name: String,
    pub ty: TypeId,
    pub init_fn_name: Option<String>,
    pub init_uses_agg_sret: bool,
    pub init_uses_str_slice: bool,
}

#[inline]
fn align_up_u32(val: u32, align: u32) -> u32 {
    let a = align.max(1);
    let rem = val % a;
    if rem == 0 {
        val
    } else {
        val.saturating_add(a - rem)
    }
}

impl<'a> FnLowerer<'a> {
    fn find_static_init_fn(
        &self,
        qual_name: &str,
    ) -> (Option<String>, bool, bool) {
        let target_init = format!("__rux_static_init::{qual_name}");
        if let Some(f) = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == target_init)
        {
            let q = qualify_d5_sym(self.module_prefix, self.table.symbols.resolve(f.name));
            let agg_sret = fn_uses_agg_sret(self.table, self.all_modules, f).is_some();
            let ret_ty = resolve_mir_type(self.table, f.return_ty);
            let str_slice = !agg_sret && matches!(ret_ty, TypeId::STR | TypeId::BYTES);
            return (Some(q), agg_sret, str_slice);
        }
        for (mprefix, mtable) in self.all_modules {
            if let Some(f) = mtable
                .functions
                .iter()
                .find(|f| mtable.symbols.resolve(f.name) == target_init)
            {
                let pfx = (!mprefix.is_empty()).then_some(mprefix.as_str());
                let q = qualify_d5_sym(pfx, mtable.symbols.resolve(f.name));
                let agg_sret = fn_uses_agg_sret(mtable, self.all_modules, f).is_some();
                let ret_ty = resolve_mir_type(mtable, f.return_ty);
                let str_slice = !agg_sret && matches!(ret_ty, TypeId::STR | TypeId::BYTES);
                return (Some(q), agg_sret, str_slice);
            }
        }
        (None, false, false)
    }

    pub(in crate::mir::lower) fn resolve_local_static_info(
        &self,
        sym: SymbolId,
    ) -> Option<LocalStaticInfo> {
        if sym == SymbolId::NONE || self.is_sym_locally_bound(sym) {
            return None;
        }
        let sname = self.table.symbols.resolve(sym);
        for d in self.table.cold.pools().ext.view().extern_statics {
            if let Some(qual) = d.link_name.strip_prefix("__rux_local_static::") {
                if d.local_name == sym
                    || self.table.symbols.resolve(d.local_name) == sname
                    || qual == sname
                {
                    let ty = self.resolve_mir_ty(d.ty);
                    let (init_fn_name, init_uses_agg_sret, init_uses_str_slice) =
                        self.find_static_init_fn(qual);
                    return Some(LocalStaticInfo {
                        qual_name: qual.to_string(),
                        ty,
                        init_fn_name,
                        init_uses_agg_sret,
                        init_uses_str_slice,
                    });
                }
            }
        }
        for (mprefix, mtable) in self.all_modules {
            for d in mtable.cold.pools().ext.view().extern_statics {
                if let Some(qual) = d.link_name.strip_prefix("__rux_local_static::") {
                    let decl_local = mtable.symbols.resolve(d.local_name);
                    let qualified_local = if mprefix.is_empty() {
                        decl_local.to_string()
                    } else {
                        format!("{mprefix}::{decl_local}")
                    };
                    if qual == sname || qualified_local == sname {
                        let ty = resolve_mir_type(mtable, d.ty);
                        let (init_fn_name, init_uses_agg_sret, init_uses_str_slice) =
                            self.find_static_init_fn(qual);
                        return Some(LocalStaticInfo {
                            qual_name: qual.to_string(),
                            ty,
                            init_fn_name,
                            init_uses_agg_sret,
                            init_uses_str_slice,
                        });
                    }
                }
            }
        }
        None
    }

    fn emit_static_init_call_into_ptr(
        &self,
        info: &LocalStaticInfo,
        dst_ptr_slot: u16,
        scratch_slot_start: u16,
        eff_sz: u32,
        insts: &mut Vec<MirInst>,
        callees: &mut Vec<String>,
        call_args_pool: &mut Vec<CallArgEntry>,
    ) {
        let Some(ref init_fn) = info.init_fn_name else {
            return;
        };
        let callee_idx = callees.len() as u16;
        callees.push(init_fn.clone());
        if info.init_uses_agg_sret {
            let vslots = self.agg_type_slots(info.ty).max(1);
            let arg_start = call_args_pool.len() as u16;
            call_args_pool.push(CallArgEntry::new(
                scratch_slot_start,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
            insts.push(MirInst::Call {
                dst: 10,
                callee_idx,
                arg_start: arg_start as u32,
                arg_count: 1,
                ret_flags: 0,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: dst_ptr_slot,
                src_slot: scratch_slot_start,
                slot_count: vslots,
            }));
        } else if info.init_uses_str_slice {
            let rflags = compute_scalar_ret_flags(TypeId::STR);
            insts.push(MirInst::Call {
                dst: 10,
                callee_idx,
                arg_start: 0,
                arg_count: 0,
                ret_flags: rflags,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: dst_ptr_slot,
                byte_offset: 0,
                src: 10,
                width_bytes: 4,
            }));
        } else {
            let rflags = compute_scalar_ret_flags(info.ty);
            insts.push(MirInst::Call {
                dst: 10,
                callee_idx,
                arg_start: 0,
                arg_count: 0,
                ret_flags: rflags,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: dst_ptr_slot,
                byte_offset: 0,
                src: 10,
                width_bytes: eff_sz.clamp(1, 8) as u8,
            }));
        }
    }

    fn make_empty_mir_fn(
        symbol_name: String,
        agg_slots: usize,
        callees: Vec<String>,
        call_args_pool: Vec<CallArgEntry>,
        insts: Vec<MirInst>,
    ) -> MirFunction {
        MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name,
            agg_slots,
            strings: Vec::new(),
            callees,
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool,
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            debug_meta: None,
        }
    }

    pub(in crate::mir::lower) fn ensure_local_static_fns(&mut self, info: &LocalStaticInfo) -> String {
        let get_name = format!("__rux_static_get::{}", info.qual_name);
        if self
            .extra_fns
            .iter()
            .any(|f| f.symbol_name == get_name)
        {
            return get_name;
        }
        let (sz, al) = self.resolve_type_layout(info.ty);
        let eff_sz = sz.max(if self.is_agg_ty(info.ty) {
            self.agg_type_slots(info.ty) as u32 * 4
        } else {
            4
        });
        let eff_al = al.max(8);
        let val_off = align_up_u32(8, eff_al);
        let total_bytes = val_off.saturating_add(eff_sz).max(16);
        let data_name = format!(
            "__rux_static_data::{}::{}::{}",
            total_bytes, eff_al, info.qual_name
        );
        let box_name = format!("__rux_static_box_init::{}", info.qual_name);
        let vslots = self.agg_type_slots(info.ty).max(1);

        // 1. Dummy anchor symbol for Standalone `.bss` placement.
        self.extra_fns.push(Self::make_empty_mir_fn(
            data_name.clone(),
            0,
            Vec::new(),
            Vec::new(),
            vec![MirInst::LoadImm { dst: 0, imm: 0 }, MirInst::Ret { src: 0 }],
        ));

        // 2. HostJit TLS box-initializer (`fn() -> *mut u8`).
        {
            let mut insts = vec![
                MirInst::LoadImm64 {
                    dst: 0,
                    lo: eff_sz,
                    hi: 0,
                },
                MirInst::LoadImm64 {
                    dst: 1,
                    lo: eff_al,
                    hi: 0,
                },
                MirInst::StdRt {
                    op: StdRtOp::AllocZeroed,
                    dst: 2,
                    a: 0,
                    b: 1,
                    c: u16::MAX,
                },
                MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: 0,
                    addr_reg: 2,
                }),
            ];
            let mut callees = Vec::new();
            let mut pool = Vec::new();
            self.emit_static_init_call_into_ptr(
                info,
                0,
                2,
                eff_sz,
                &mut insts,
                &mut callees,
                &mut pool,
            );
            insts.push(MirInst::Ret { src: 2 });
            let agg_slots = 2 + if info.init_uses_agg_sret {
                vslots as usize
            } else {
                0
            };
            self.extra_fns.push(Self::make_empty_mir_fn(
                box_name,
                agg_slots,
                callees,
                pool,
                insts,
            ));
        }

        // 3. Standalone getter (`fn() -> *mut u8`) with lazy atomic init in `.bss`.
        {
            let mut callees = vec![data_name];
            let mut pool = Vec::new();
            let mut insts = vec![
                MirInst::FnAddr {
                    dst_slot: 0,
                    fn_idx: 0,
                },
                MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst: 0,
                    ptr_slot: 0,
                }),
                MirInst::LoadImm64 {
                    dst: 1,
                    lo: val_off,
                    hi: 0,
                },
                MirInst::BinOp64 {
                    op: BinaryOp::Add,
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: 2,
                    addr_reg: 2,
                }),
            ];
            if info.init_fn_name.is_some() {
                // Lazy once-init state in base[0..8]: 0 = uninit, 1 = init, 2 = ready.
                insts.extend([
                    MirInst::LoadImm64 {
                        dst: 3,
                        lo: 0,
                        hi: 0,
                    },
                    MirInst::LoadImm64 {
                        dst: 4,
                        lo: 1,
                        hi: 0,
                    },
                    MirInst::LoadImm64 {
                        dst: 5,
                        lo: 2,
                        hi: 0,
                    },
                    MirInst::AtomicOp(MirAtomicOp::Cas {
                        dst_old: 6,
                        dst_ok: 7,
                        ptr_slot: 0,
                        expected_reg: 3,
                        new_reg: 4,
                        width_bytes: 8,
                        ord_pair: MirAtomicOp::pack_cas_ord(
                            AtomicOrdering::AcqRel,
                            AtomicOrdering::Acquire,
                        ),
                    }),
                    MirInst::JumpIfZero {
                        cond_reg: 7,
                        target_label: 0,
                    },
                ]);
                self.emit_static_init_call_into_ptr(
                    info,
                    2,
                    4,
                    eff_sz,
                    &mut insts,
                    &mut callees,
                    &mut pool,
                );
                insts.extend([
                    MirInst::AtomicOp(MirAtomicOp::Store {
                        ptr_slot: 0,
                        val_reg: 5,
                        width_bytes: 8,
                        ordering: AtomicOrdering::Release,
                    }),
                    MirInst::Jump(2),
                    MirInst::Label(0),
                    MirInst::Label(1),
                    MirInst::AtomicOp(MirAtomicOp::Load {
                        dst: 8,
                        ptr_slot: 0,
                        width_bytes: 8,
                        ordering: AtomicOrdering::Acquire,
                    }),
                    MirInst::BinOp64 {
                        op: BinaryOp::Eq,
                        dst: 9,
                        lhs: 8,
                        rhs: 5,
                    },
                    MirInst::JumpIfZero {
                        cond_reg: 9,
                        target_label: 1,
                    },
                    MirInst::Label(2),
                ]);
            }
            insts.push(MirInst::Ret { src: 2 });
            let agg_slots = 4 + if info.init_uses_agg_sret {
                vslots as usize
            } else {
                0
            };
            self.extra_fns.push(Self::make_empty_mir_fn(
                get_name.clone(),
                agg_slots,
                callees,
                pool,
                insts,
            ));
        }

        get_name
    }

    pub(in crate::mir::lower) fn emit_local_static_ptr_slot(
        &mut self,
        info: &LocalStaticInfo,
    ) -> u16 {
        let get_fn = self.ensure_local_static_fns(info);
        let callee_idx = self.intern_callee(&get_fn);
        let addr_reg = self.alloc_reg();
        self.insts.push(MirInst::Call {
            dst: addr_reg,
            callee_idx,
            arg_start: 0,
            arg_count: 0,
            ret_flags: compute_scalar_ret_flags(TypeId::U64),
        });
        let ptr_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: ptr_slot,
            addr_reg,
        }));
        ptr_slot
    }

    pub(in crate::mir::lower) fn resolve_local_static_ptr_slot_and_ty(
        &mut self,
        sym: SymbolId,
    ) -> Option<(u16, TypeId)> {
        let info = self.resolve_local_static_info(sym)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        Some((ptr_slot, info.ty))
    }

    pub(in crate::mir::lower) fn try_lower_local_static_scalar_read(
        &mut self,
        sym: SymbolId,
    ) -> Option<u16> {
        let info = self.resolve_local_static_info(sym)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        Some(self.emit_ptr_load_bytes_exact(ptr_slot, 0, info.ty))
    }

    pub(in crate::mir::lower) fn try_lower_local_static_agg_read(
        &mut self,
        sym: SymbolId,
        dest_base: u16,
        dest_ty: TypeId,
    ) -> Option<u16> {
        let info = self.resolve_local_static_info(sym)?;
        let ptr_slot = self.emit_local_static_ptr_slot(&info);
        let slots = self
            .agg_type_slots(info.ty)
            .max(self.agg_type_slots(dest_ty))
            .max(1);
        self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
            dst_slot: dest_base,
            ptr_slot,
            slot_count: slots,
        }));
        Some(0)
    }
}
