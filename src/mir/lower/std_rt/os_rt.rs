//! Wave C2 TLS (`thread_local!`), panic, and `catch_unwind` MIR lowering into `MirInst::StdRt`.

use super::strip_std_path;
use crate::core::pod_ast::ExprView;
use crate::core::{BinaryOp, ExprId, SymbolId, TypeId};
use crate::mir::agg_help::{is_str_like_ty, resolve_nested_agg_slot};
use crate::mir::b2_meta::{closure_has_captures, find_closure_meta, resolve_closure_env_struct};
use crate::mir::fn_ctx::FnLowerer;
use crate::mir::ir::{
    CallArgEntry, MirFunction, MirInst, MirOptStats, MirPtrOp, MirVecOp, StdRtOp,
};
use crate::mir::lower::sret::compute_scalar_ret_flags;

impl<'a> FnLowerer<'a> {
    pub(super) fn try_lower_std_os_call(
        &mut self,
        raw_callee: &str,
        short: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        let canon = strip_std_path(short);
        match canon {
            "__rux_rt_tls_get" | "__rux_tls_get" if args.len() >= 2 => {
                let key_r = self.lower_ptr_or_usize_vreg(args[0]);
                let init_r = self.resolve_tls_init_fn_reg(args[1]);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::TlsGet,
                    dst,
                    a: key_r,
                    b: init_r,
                    c: u16::MAX,
                });
                if let Some(db) = dest_base {
                    self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                        dst_ptr_slot: db,
                        addr_reg: dst,
                    }));
                }
                Some(dst)
            }
            "__rux_rt_panic_abort" if args.len() >= 2 => {
                let ptr_r = self.lower_ptr_or_usize_vreg(args[0]);
                let len_r = (self.eval_expr_cb)(self, args[1]);
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::PanicAbort,
                    dst: u16::MAX,
                    a: ptr_r,
                    b: len_r,
                    c: u16::MAX,
                });
                Some(0)
            }
            "process::abort" => {
                let z = self.emit_imm64(0);
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::PanicAbort,
                    dst: u16::MAX,
                    a: z,
                    b: z,
                    c: u16::MAX,
                });
                Some(0)
            }
            "thread::spawn" | "spawn" if args.len() == 1 => {
                Some(self.lower_thread_spawn_callable(args[0], dest_base))
            }
            "__rux_panic_msg" | "panic::panic_any" | "panic_any" => {
                Some(self.lower_panic_msg(args.first().copied()))
            }
            "__rux_rt_catch_unwind" if args.len() >= 2 => {
                let fn_r = self.lower_ptr_or_usize_vreg(args[0]);
                let env_r = self.lower_ptr_or_usize_vreg(args[1]);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::CatchUnwind,
                    dst,
                    a: fn_r,
                    b: env_r,
                    c: u16::MAX,
                });
                Some(dst)
            }
            "panic::catch_unwind" | "catch_unwind" if !args.is_empty() => {
                if args.len() >= 2 {
                    Some(self.lower_catch_unwind_raw(args[0], args[1], dest_base))
                } else {
                    Some(self.lower_catch_unwind_callable(args[0], dest_base))
                }
            }
            "__rux_rt_unwind_push" if args.len() >= 2 => {
                let df_r = self.lower_ptr_or_usize_vreg(args[0]);
                let obj_r = self.lower_ptr_or_usize_vreg(args[1]);
                let dst = self.alloc_reg();
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::UnwindPush,
                    dst,
                    a: df_r,
                    b: obj_r,
                    c: u16::MAX,
                });
                Some(dst)
            }
            "__rux_rt_unwind_pop" if !args.is_empty() => {
                let tok_r = (self.eval_expr_cb)(self, args[0]);
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::UnwindPop,
                    dst: u16::MAX,
                    a: tok_r,
                    b: u16::MAX,
                    c: u16::MAX,
                });
                Some(0)
            }
            "__rux_rt_unwind_raise" | "panic::resume_unwind" | "resume_unwind" if !args.is_empty() => {
                let pay_r = self.lower_ptr_or_usize_vreg(args[0]);
                self.insts.push(MirInst::StdRt {
                    op: StdRtOp::UnwindRaise,
                    dst: u16::MAX,
                    a: pay_r,
                    b: u16::MAX,
                    c: u16::MAX,
                });
                Some(0)
            }
            "mem::drop" | "drop" if !args.is_empty() => {
                if let Some((slot, ty)) =
                    resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, args[0])
                {
                    if let Some(sym) = self.root_var_sym(args[0]) {
                        self.mark_sym_moved_and_zero(sym, slot, ty);
                    }
                    if let Some(res) = self.drop_resource_for_ty(slot, ty) {
                        (self.emit_drop_cb)(self, res, 0);
                    }
                } else {
                    let _ = (self.eval_expr_cb)(self, args[0]);
                }
                Some(0)
            }
            _ => self.try_lower_thread_local_call(raw_callee, args, dest_base),
        }
    }

    fn resolve_tls_init_fn_reg(&mut self, eid: ExprId) -> u16 {
        if let Some((ExprView::Cast { expr: inner, .. }, _)) = self.table.pod.expr_node(eid) {
            if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(inner) {
                let name = self.table.symbols.resolve(sym);
                if name.ends_with("::__rux_tls_init") {
                    if let Some(box_fn_name) = self.ensure_tls_box_init_fn(name) {
                        let fn_idx = self.intern_callee(&box_fn_name) as u32;
                        let slot = self.alloc_agg(2);
                        self.insts.push(MirInst::FnAddr {
                            dst_slot: slot,
                            fn_idx,
                        });
                        let dst = self.alloc_reg();
                        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                            dst,
                            ptr_slot: slot,
                        }));
                        return dst;
                    }
                }
            }
        }
        self.lower_ptr_or_usize_vreg(eid)
    }

    fn ensure_tls_box_init_fn(&mut self, init_fn_name: &str) -> Option<String> {
        let box_name = format!(
            "__rux_tls_init_box_{}",
            init_fn_name.replace("::", "_")
        );
        if self.extra_fns.iter().any(|f| f.symbol_name == box_name) {
            return Some(box_name);
        }
        let init_sym = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == init_fn_name)
            .map(|f| (f.name, f.return_ty));
        let (init_sym_id, val_ty) = init_sym?;
        let ret_ty = self.resolve_mir_ty(val_ty);
        let (raw_sz, raw_al) = self.resolve_type_layout(ret_ty);
        let eff_sz = raw_sz.max(1);
        let eff_al = raw_al.max(1);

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
                op: StdRtOp::Alloc,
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
        let mut call_args_pool = Vec::new();
        let mut agg_slots = 2usize;
        if self.is_agg_ty(ret_ty) {
            let vslots = self.agg_type_slots(ret_ty).max(1);
            agg_slots = 2 + vslots as usize;
            call_args_pool.push(CallArgEntry::new(
                2,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
            insts.push(MirInst::Call {
                dst: 3,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 1,
                ret_flags: 0,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 0,
                src_slot: 2,
                slot_count: vslots,
            }));
        } else {
            let rflags = compute_scalar_ret_flags(ret_ty);
            insts.push(MirInst::Call {
                dst: 3,
                callee_idx: 0,
                arg_start: 0,
                arg_count: 0,
                ret_flags: rflags,
            });
            insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                ptr_slot: 0,
                byte_offset: 0,
                src: 3,
                width_bytes: eff_sz.clamp(1, 8) as u8,
            }));
        }
        insts.push(MirInst::Ret { src: 2 });

        let q_init = self.table.symbols.resolve(init_sym_id).to_string();
        self.extra_fns.push(MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name: box_name.clone(),
            agg_slots,
            strings: Vec::new(),
            callees: vec![q_init],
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
            c_call_metas: Vec::new(), debug_meta: None,
        });
        Some(box_name)
    }

    fn try_lower_thread_local_call(
        &mut self,
        raw_callee: &str,
        args: &[ExprId],
        dest_base: Option<u16>,
    ) -> Option<u16> {
        let (struct_part, method) = raw_callee.rsplit_once("::")?;
        if !matches!(method, "get_ptr" | "get") {
            return None;
        }
        let init_fn_name = format!("{struct_part}::__rux_tls_init");
        let init_ty = self
            .table
            .functions
            .iter()
            .find(|f| self.table.symbols.resolve(f.name) == init_fn_name)
            .map(|f| self.resolve_mir_ty(f.return_ty))?;
        let box_fn_name = self.ensure_tls_box_init_fn(&init_fn_name)?;

        let key_slot = if let Some(&existing) = self.tls_key_slots.get(struct_part) {
            existing
        } else {
            let s = self.alloc_agg(2);
            self.tls_key_slots.insert(struct_part.to_string(), s);
            s
        };
        let key_ptr_slot = self.alloc_agg(2);
        self.emit_addr_of_slot(key_ptr_slot, key_slot);
        let key_ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: key_ptr_reg,
            ptr_slot: key_ptr_slot,
        }));

        let fn_idx = self.intern_callee(&box_fn_name) as u32;
        let fn_slot = self.alloc_agg(2);
        self.insts.push(MirInst::FnAddr {
            dst_slot: fn_slot,
            fn_idx,
        });
        let init_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: init_reg,
            ptr_slot: fn_slot,
        }));

        let _ = args;
        let ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::TlsGet,
            dst: ptr_reg,
            a: key_ptr_reg,
            b: init_reg,
            c: u16::MAX,
        });

        if method == "get_ptr" {
            if let Some(db) = dest_base {
                self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                    dst_ptr_slot: db,
                    addr_reg: ptr_reg,
                }));
            }
            return Some(ptr_reg);
        }

        let ptr_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: ptr_slot,
            addr_reg: ptr_reg,
        }));
        if let Some(db) = dest_base {
            let slots = self.agg_type_slots(init_ty).max(1);
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: db,
                ptr_slot,
                slot_count: slots,
            }));
            return Some(0);
        }
        let w = self.resolve_type_layout(init_ty).0.clamp(1, 8) as u8;
        let out_r = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::LoadFromPtrBytes {
            dst: out_r,
            ptr_slot,
            byte_offset: 0,
            width_bytes: w,
            signed: !init_ty.is_unsigned(),
        }));
        Some(out_r)
    }

    fn lower_panic_msg(&mut self, msg_arg: Option<ExprId>) -> u16 {
        let (ptr_reg, len_reg) = if let Some(eid) = msg_arg {
            match self.table.pod.expr_node(eid).map(|(v, _)| v) {
                Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                    let sidx = self.intern_str(self.table.symbols.resolve(sym));
                    let tmp = self.alloc_agg(4);
                    self.insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                        base_slot: tmp,
                        str_idx: sidx,
                    }));
                    let pr = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad64 {
                        dst: pr,
                        base_slot: tmp,
                        index_reg: 0,
                        has_index: false,
                    });
                    let lr = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: lr,
                        base_slot: tmp + 2,
                        index_reg: 0,
                        has_index: false,
                    });
                    (pr, lr)
                }
                _ => {
                    if let Some((slot, ty)) =
                        resolve_nested_agg_slot(self.table, self.all_modules, &self.agg_vars, eid)
                    {
                        if is_str_like_ty(ty.strip_ref()) {
                            let pr = self.alloc_reg();
                            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
                                dst: pr,
                                ptr_slot: slot,
                            }));
                            let lr = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: lr,
                                base_slot: slot + 2,
                                index_reg: 0,
                                has_index: false,
                            });
                            (pr, lr)
                        } else {
                            (self.emit_imm64(0), self.emit_imm64(0))
                        }
                    } else {
                        let _ = (self.eval_expr_cb)(self, eid);
                        (self.emit_imm64(0), self.emit_imm64(0))
                    }
                }
            }
        } else {
            (self.emit_imm64(0), self.emit_imm64(0))
        };

        if self.catch_unwind_reachable {
            let pay = self.emit_imm64(1);
            self.insts.push(MirInst::StdRt {
                op: StdRtOp::UnwindRaise,
                dst: u16::MAX,
                a: pay,
                b: u16::MAX,
                c: u16::MAX,
            });
        } else {
            self.insts.push(MirInst::StdRt {
                op: StdRtOp::PanicAbort,
                dst: u16::MAX,
                a: ptr_reg,
                b: len_reg,
                c: u16::MAX,
            });
        }
        0
    }

    fn lower_catch_unwind_raw(
        &mut self,
        fn_arg: ExprId,
        env_arg: ExprId,
        dest_base: Option<u16>,
    ) -> u16 {
        let fn_r = self.lower_ptr_or_usize_vreg(fn_arg);
        let env_r = self.lower_ptr_or_usize_vreg(env_arg);
        let pay_r = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::CatchUnwind,
            dst: pay_r,
            a: fn_r,
            b: env_r,
            c: u16::MAX,
        });
        self.store_catch_unwind_result(pay_r, None, TypeId::I32, dest_base)
    }

    fn extract_callable_target(
        &mut self,
        arg: ExprId,
    ) -> Option<(String, Option<(u16, u16)>, TypeId)> {
        let (view, _) = self.table.pod.expr_node(arg)?;
        match view {
            ExprView::Closure {
                closure_idx,
                env_init,
                ..
            } => {
                let (ct, meta) = find_closure_meta(self.table, self.all_modules, closure_idx)?;
                let ret_ty = self.resolve_mir_ty(meta.return_ty);
                let has_caps = closure_has_captures(ct, closure_idx);
                let env_info = if has_caps {
                    let (eslot, s) =
                        resolve_closure_env_struct(self.table, self.all_modules, closure_idx)
                            .map(|(_, sidx, sdef)| {
                                let s = (sdef.total_slots as u16).max(1);
                                let slot = self.alloc_agg(s);
                                if env_init != ExprId::NONE {
                                    let _ = (self.eval_agg_cb)(
                                        self,
                                        env_init,
                                        slot,
                                        TypeId::struct_type(sidx as u32),
                                    );
                                }
                                (slot, s)
                            })
                            .unwrap_or_else(|| (self.alloc_agg(2), 2));
                    Some((eslot, s))
                } else {
                    None
                };
                let sym = if !has_caps && meta.fn_ptr_adapter_name != SymbolId::NONE {
                    meta.fn_ptr_adapter_name
                } else if meta.call_once_fn_name != SymbolId::NONE {
                    meta.call_once_fn_name
                } else if meta.call_mut_fn_name != SymbolId::NONE {
                    meta.call_mut_fn_name
                } else {
                    meta.call_fn_name
                };
                (sym != SymbolId::NONE).then(|| {
                    (ct.symbols.resolve(sym).to_string(), env_info, ret_ty)
                })
            }
            ExprView::Var(sym) => {
                let (ct, cprefix, f) = self.resolve_ast_callee(sym)?;
                let ret_ty = self.resolve_mir_ty(f.return_ty);
                let raw = ct.symbols.resolve(f.name);
                let q = match cprefix {
                    Some(p) if !p.is_empty() && !raw.contains("::") => format!("{p}::{raw}"),
                    _ => raw.to_string(),
                };
                Some((q, None, ret_ty))
            }
            _ => None,
        }
    }

    fn lower_catch_unwind_callable(&mut self, arg: ExprId, dest_base: Option<u16>) -> u16 {
        let Some((callee_name, env_info, ret_ty)) = self.extract_callable_target(arg) else {
            return self.lower_catch_unwind_raw(arg, ExprId::NONE, dest_base);
        };

        // Allocate wrapper buffer: `[slot 0..2: inner_env_ptr, slot 2..2+ret_slots: ret_val]`
        let ret_slots = if ret_ty == TypeId::UNIT || ret_ty == TypeId::NEVER {
            1u16
        } else if self.is_agg_ty(ret_ty) {
            self.agg_type_slots(ret_ty).max(1)
        } else {
            self.scalar_slot_count(ret_ty).max(1)
        };
        let wrap_buf = self.alloc_agg(2 + ret_slots);
        if let Some((eslot, _)) = env_info {
            self.emit_addr_of_slot(wrap_buf, eslot);
        } else {
            let zr = self.emit_imm64(0);
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                dst_ptr_slot: wrap_buf,
                addr_reg: zr,
            }));
        }

        let wrap_fn_name =
            self.synthesize_catch_wrap_fn(&callee_name, env_info.is_some(), ret_ty, ret_slots);
        let fn_idx = self.intern_callee(&wrap_fn_name) as u32;
        let fn_slot = self.alloc_agg(2);
        self.insts.push(MirInst::FnAddr {
            dst_slot: fn_slot,
            fn_idx,
        });
        let fn_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: fn_reg,
            ptr_slot: fn_slot,
        }));

        let env_ptr_slot = self.alloc_agg(2);
        self.emit_addr_of_slot(env_ptr_slot, wrap_buf);
        let env_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: env_reg,
            ptr_slot: env_ptr_slot,
        }));

        let pay_r = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::CatchUnwind,
            dst: pay_r,
            a: fn_reg,
            b: env_reg,
            c: u16::MAX,
        });
        self.store_catch_unwind_result(pay_r, Some(wrap_buf + 2), ret_ty, dest_base)
    }

    fn lower_thread_spawn_callable(&mut self, arg: ExprId, dest_base: Option<u16>) -> u16 {
        let Some((callee_name, env_info, ret_ty)) = self.extract_callable_target(arg) else {
            return 0;
        };
        let (ret_sz, ret_al) = self.resolve_type_layout(ret_ty);
        let eff_sz = (ret_sz.max(1)) as u64;
        let eff_al = (ret_al.max(1)) as u64;
        let res_sz_r = self.emit_imm64(eff_sz);
        let res_al_r = self.emit_imm64(eff_al);
        let res_ptr_reg = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::AllocZeroed,
            dst: res_ptr_reg,
            a: res_sz_r,
            b: res_al_r,
            c: u16::MAX,
        });

        let (env_heap_reg, env_bytes) = if let Some((eslot, eslots)) = env_info {
            let ebytes = ((eslots as u64) * 4).max(8);
            let esz_r = self.emit_imm64(ebytes);
            let eal_r = self.emit_imm64(8);
            let e_reg = self.alloc_reg();
            self.insts.push(MirInst::StdRt {
                op: StdRtOp::Alloc,
                dst: e_reg,
                a: esz_r,
                b: eal_r,
                c: u16::MAX,
            });
            let e_slot = self.alloc_agg(2);
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                dst_ptr_slot: e_slot,
                addr_reg: e_reg,
            }));
            self.insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: e_slot,
                src_slot: eslot,
                slot_count: eslots,
            }));
            (e_reg, ebytes)
        } else {
            (self.emit_imm64(0), 0)
        };

        let pkt_sz_r = self.emit_imm64(16);
        let pkt_al_r = self.emit_imm64(8);
        let pkt_reg = self.alloc_reg();
        self.insts.push(MirInst::StdRt {
            op: StdRtOp::Alloc,
            dst: pkt_reg,
            a: pkt_sz_r,
            b: pkt_al_r,
            c: u16::MAX,
        });
        let pkt_slot = self.alloc_agg(2);
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
            dst_ptr_slot: pkt_slot,
            addr_reg: pkt_reg,
        }));
        self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot: pkt_slot,
            byte_offset: 0,
            src: env_heap_reg,
            width_bytes: 8,
        }));
        self.insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
            ptr_slot: pkt_slot,
            byte_offset: 8,
            src: res_ptr_reg,
            width_bytes: 8,
        }));

        let ret_slots = if ret_ty == TypeId::UNIT || ret_ty == TypeId::NEVER {
            1u16
        } else if self.is_agg_ty(ret_ty) {
            self.agg_type_slots(ret_ty).max(1)
        } else {
            self.scalar_slot_count(ret_ty).max(1)
        };
        let wrap_fn_name =
            self.synthesize_thread_wrap_fn(&callee_name, env_bytes, ret_ty, ret_slots);
        let fn_idx = self.intern_callee(&wrap_fn_name) as u32;
        let fn_slot = self.alloc_agg(2);
        self.insts.push(MirInst::FnAddr {
            dst_slot: fn_slot,
            fn_idx,
        });
        let fn_reg = self.alloc_reg();
        self.insts.push(MirInst::PtrOp(MirPtrOp::PtrToInt {
            dst: fn_reg,
            ptr_slot: fn_slot,
        }));

        let spawn_idx = self.intern_callee("std::thread::spawn_raw");
        let handle_reg = self.alloc_reg();
        self.emit_call_with_entries(
            handle_reg,
            spawn_idx,
            &[
                CallArgEntry::new(fn_reg, CallArgEntry::IS_WIDE64, CallArgEntry::KIND_GP64),
                CallArgEntry::new(
                    pkt_slot,
                    CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                    CallArgEntry::KIND_PTR,
                ),
            ],
            CallArgEntry::IS_WIDE64,
        );

        if let Some(db) = dest_base {
            self.insts.push(MirInst::StackStore64 {
                base_slot: db,
                index_reg: 0,
                has_index: false,
                src: handle_reg,
            });
            self.insts.push(MirInst::PtrOp(MirPtrOp::PtrFromInt {
                dst_ptr_slot: db + 2,
                addr_reg: res_ptr_reg,
            }));
            let zr = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: zr, imm: 0 });
            self.insts.push(MirInst::StackStore {
                base_slot: db + 4,
                index_reg: 0,
                has_index: false,
                src: zr,
            });
        }
        0
    }

    fn synthesize_thread_wrap_fn(
        &mut self,
        target_name: &str,
        env_bytes: u64,
        ret_ty: TypeId,
        ret_slots: u16,
    ) -> String {
        let idx = self.extra_fns.len();
        let wrap_name = format!("__rux_thread_wrap_{idx}");
        let mut call_args_pool = Vec::new();
        if env_bytes > 0 {
            call_args_pool.push(CallArgEntry::new(
                2,
                CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                CallArgEntry::KIND_PTR,
            ));
        }
        let rflags = compute_scalar_ret_flags(ret_ty);
        if self.is_agg_ty(ret_ty) {
            call_args_pool.push(CallArgEntry::new(
                8,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
        }
        let mut insts = vec![
            MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                ptr_slot: 0,
                param_idx: 0,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 2,
                ptr_slot: 0,
                slot_count: 2,
            }),
            MirInst::PtrOp(MirPtrOp::OffsetBytes {
                spec_idx: 0,
                index_reg: 0,
                has_index: false,
            }),
            MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                dst_slot: 4,
                ptr_slot: 6,
                slot_count: 2,
            }),
            MirInst::Call {
                dst: 0,
                callee_idx: 0,
                arg_start: 0,
                arg_count: call_args_pool.len() as u16,
                ret_flags: rflags,
            },
        ];
        if self.is_agg_ty(ret_ty) {
            insts.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                ptr_slot: 4,
                src_slot: 8,
                slot_count: ret_slots,
            }));
        } else if ret_ty != TypeId::UNIT && ret_ty != TypeId::NEVER {
            if ret_ty.is_float() {
                insts.push(MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                    ptr_slot: 4,
                    byte_offset: 0,
                    src: 0,
                    is_f64: ret_ty == TypeId::F64,
                }));
            } else {
                let w = self.resolve_type_layout(ret_ty).0.clamp(1, 8) as u8;
                insts.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                    ptr_slot: 4,
                    byte_offset: 0,
                    src: 0,
                    width_bytes: w,
                }));
            }
        }
        insts.extend([
            MirInst::PtrOp(MirPtrOp::PtrToInt {
                dst: 1,
                ptr_slot: 0,
            }),
            MirInst::LoadImm64 {
                dst: 2,
                lo: 16,
                hi: 0,
            },
            MirInst::LoadImm64 {
                dst: 3,
                lo: 8,
                hi: 0,
            },
            MirInst::StdRt {
                op: StdRtOp::Dealloc,
                dst: u16::MAX,
                a: 1,
                b: 2,
                c: 3,
            },
        ]);
        if env_bytes > 0 {
            insts.extend([
                MirInst::PtrOp(MirPtrOp::PtrToInt {
                    dst: 4,
                    ptr_slot: 2,
                }),
                MirInst::LoadImm64 {
                    dst: 5,
                    lo: env_bytes as u32,
                    hi: (env_bytes >> 32) as u32,
                },
                MirInst::StdRt {
                    op: StdRtOp::Dealloc,
                    dst: u16::MAX,
                    a: 4,
                    b: 5,
                    c: 3,
                },
            ]);
        }
        insts.extend([
            MirInst::LoadImm { dst: 6, imm: 0 },
            MirInst::Ret { src: 6 },
        ]);
        let ptr_offsets = vec![crate::mir::ir::MirPtrOffsetSpec {
            dst_ptr_slot: 6,
            src_ptr_slot: 0,
            static_bytes: 8,
            elem_bytes: 1,
        }];
        self.extra_fns.push(MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name: wrap_name.clone(),
            agg_slots: 8 + ret_slots as usize,
            strings: Vec::new(),
            callees: vec![target_name.to_string()],
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool,
            ptr_offsets,
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(), debug_meta: None,
        });
        wrap_name
    }

    fn synthesize_catch_wrap_fn(
        &mut self,
        target_name: &str,
        has_env: bool,
        ret_ty: TypeId,
        ret_slots: u16,
    ) -> String {
        let idx = self.extra_fns.len();
        let wrap_name = format!("__rux_catch_wrap_{idx}");
        let mut call_args_pool = Vec::new();
        if has_env {
            call_args_pool.push(CallArgEntry::new(
                2,
                CallArgEntry::IS_PTR | CallArgEntry::IS_DEREF,
                CallArgEntry::KIND_PTR,
            ));
        }
        let rflags = compute_scalar_ret_flags(ret_ty);
        if self.is_agg_ty(ret_ty) {
            call_args_pool.push(CallArgEntry::new(
                4,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
        }
        let insts = {
            let mut v = vec![
                MirInst::PtrOp(MirPtrOp::LoadParamPtr {
                    ptr_slot: 0,
                    param_idx: 0,
                }),
                MirInst::PtrOp(MirPtrOp::CopyFromPtr {
                    dst_slot: 2,
                    ptr_slot: 0,
                    slot_count: 2,
                }),
                MirInst::Call {
                    dst: 0,
                    callee_idx: 0,
                    arg_start: 0,
                    arg_count: call_args_pool.len() as u16,
                    ret_flags: rflags,
                },
                MirInst::PtrOp(MirPtrOp::OffsetBytes {
                    spec_idx: 0,
                    index_reg: 0,
                    has_index: false,
                }),
            ];
            if self.is_agg_ty(ret_ty) {
                v.push(MirInst::PtrOp(MirPtrOp::CopyToPtr {
                    ptr_slot: 4,
                    src_slot: 4,
                    slot_count: ret_slots,
                }));
            } else if ret_ty != TypeId::UNIT && ret_ty != TypeId::NEVER {
                if ret_ty.is_float() {
                    v.push(MirInst::PtrOp(MirPtrOp::StoreFloatToPtr {
                        ptr_slot: 4,
                        byte_offset: 0,
                        src: 0,
                        is_f64: ret_ty == TypeId::F64,
                    }));
                } else {
                    let w = self.resolve_type_layout(ret_ty).0.clamp(1, 8) as u8;
                    v.push(MirInst::PtrOp(MirPtrOp::StoreToPtrBytes {
                        ptr_slot: 4,
                        byte_offset: 0,
                        src: 0,
                        width_bytes: w,
                    }));
                }
            }
            v.push(MirInst::LoadImm { dst: 1, imm: 0 });
            v.push(MirInst::Ret { src: 1 });
            v
        };
        let ptr_offsets = vec![crate::mir::ir::MirPtrOffsetSpec {
            dst_ptr_slot: 4,
            src_ptr_slot: 0,
            static_bytes: 8,
            elem_bytes: 1,
        }];

        self.extra_fns.push(MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name: wrap_name.clone(),
            agg_slots: 6 + ret_slots as usize,
            strings: Vec::new(),
            callees: vec![target_name.to_string()],
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool,
            ptr_offsets,
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: Default::default(),
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(), debug_meta: None,
        });
        wrap_name
    }

    fn store_catch_unwind_result(
        &mut self,
        pay_r: u16,
        ok_val_slot: Option<u16>,
        ret_ty: TypeId,
        dest_base: Option<u16>,
    ) -> u16 {
        let zero64 = self.emit_imm64(0);
        let is_ok = self.alloc_reg();
        self.insts.push(MirInst::BinOp64 {
            op: BinaryOp::Eq,
            dst: is_ok,
            lhs: pay_r,
            rhs: zero64,
        });

        let Some(db) = dest_base else {
            return is_ok;
        };

        let l_err = self.alloc_label();
        let l_done = self.alloc_label();
        self.insts.push(MirInst::JumpIfZero {
            cond_reg: is_ok,
            target_label: l_err,
        });
        let one = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: one, imm: 1 });
        self.insts.push(MirInst::StackStore {
            base_slot: db,
            index_reg: 0,
            has_index: false,
            src: one,
        });
        if let Some(vslot) = ok_val_slot {
            let slots = if ret_ty == TypeId::UNIT || ret_ty == TypeId::NEVER {
                1u16
            } else if self.is_agg_ty(ret_ty) {
                self.agg_type_slots(ret_ty).max(1)
            } else {
                self.scalar_slot_count(ret_ty).max(1)
            };
            let _ = self.copy_agg_slots(vslot, db + 1, slots);
        } else {
            let z = self.alloc_reg();
            self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
            self.insts.push(MirInst::StackStore {
                base_slot: db + 1,
                index_reg: 0,
                has_index: false,
                src: z,
            });
        }
        self.insts.push(MirInst::Jump(l_done));

        self.insts.push(MirInst::Label(l_err));
        let z = self.alloc_reg();
        self.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
        self.insts.push(MirInst::StackStore {
            base_slot: db,
            index_reg: 0,
            has_index: false,
            src: z,
        });
        self.insts.push(MirInst::StackStore64 {
            base_slot: db + 1,
            index_reg: 0,
            has_index: false,
            src: pay_r,
        });
        self.insts.push(MirInst::Label(l_done));
        is_ok
    }
}
