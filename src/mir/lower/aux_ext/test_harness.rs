//! Native `libtest` MIR harness synthesis (`__rux_test_dispatch`, `AssertFail` stderr
//! reporting, and `MirModule` merging for `--test` executables).

use crate::core::pod_ast::AstTable;
use crate::core::{BinaryOp, SymbolId};
use crate::mir::ir::{
    call_args_slice_mut, CallArgEntry, MirFunction, MirInst, MirModule, MirOptStats, MirPtrOp,
    MirVecOp, StdRtOp, SysIntrinsic,
};
use std::collections::HashMap;

/// Metadata descriptor for a single discovered `#[test]` function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCaseSpec {
    pub name: String,
    pub symbol_name: String,
    pub is_ignore: bool,
    pub ignore_reason: Option<String>,
    pub should_panic: bool,
    pub expected_panic: Option<String>,
}

/// Collects all concrete `#[test]` functions across parsed module tables.
pub fn collect_test_cases(modules: &[(Option<&str>, &AstTable)]) -> Vec<TestCaseSpec> {
    let mut out = Vec::new();
    for &(prefix, table) in modules {
        for (fn_idx, func) in table.functions.iter().enumerate() {
            if func.is_generic {
                continue;
            }
            let flags = table.fn_attrs(fn_idx);
            let cold_meta = table.cold.fn_test_attr(fn_idx);
            let is_test = flags.is_test || cold_meta.is_some_and(|m| m.is_test);
            if !is_test {
                continue;
            }
            let raw = table.symbols.resolve(func.name);
            let qualified = match prefix {
                Some(p) if !p.is_empty() && !raw.contains("::") => format!("{p}::{raw}"),
                _ => raw.to_string(),
            };
            out.push(TestCaseSpec {
                name: qualified.clone(),
                symbol_name: qualified,
                is_ignore: cold_meta.is_some_and(|m| m.is_ignore),
                ignore_reason: cold_meta.and_then(|m| m.ignore_reason.clone()),
                should_panic: cold_meta.is_some_and(|m| m.should_panic),
                expected_panic: cold_meta.and_then(|m| m.expected_panic.clone()),
            });
        }
    }
    out
}

fn max_vreg_in_insts(insts: &[MirInst]) -> u16 {
    let mut max_r = 0u16;
    for inst in insts {
        match *inst {
            MirInst::LoadImm { dst, .. }
            | MirInst::LoadParam { dst, .. }
            | MirInst::LoadByteSlice { dst, .. }
            | MirInst::LoadParam64 { dst, .. }
            | MirInst::StackLoad { dst, .. }
            | MirInst::StackLoad64 { dst, .. }
            | MirInst::Call { dst, .. }
            | MirInst::CallIndirect { dst, .. }
            | MirInst::CallExtern { dst, .. } => max_r = max_r.max(dst),
            MirInst::SliceLen { dst, src }
            | MirInst::MoveReg { dst, src }
            | MirInst::IntCvt { dst, src, .. } => max_r = max_r.max(dst).max(src),
            MirInst::SliceLoadByte { dst, slice, index } => {
                max_r = max_r.max(dst).max(slice).max(index);
            }
            MirInst::Select {
                dst,
                cond_reg,
                true_val,
                false_val,
            } => max_r = max_r.max(dst).max(cond_reg).max(true_val).max(false_val),
            MirInst::BinOp { dst, lhs, rhs, .. } | MirInst::BinOp64 { dst, lhs, rhs, .. } => {
                max_r = max_r.max(dst).max(lhs).max(rhs);
            }
            MirInst::StackStore {
                index_reg,
                has_index,
                src,
                ..
            }
            | MirInst::StackStore64 {
                index_reg,
                has_index,
                src,
                ..
            } => {
                max_r = max_r.max(src);
                if has_index {
                    max_r = max_r.max(index_reg);
                }
            }
            MirInst::StdRt { op, dst, a, b, c } => {
                max_r = max_r.max(op.max_vreg(dst, a, b, c));
            }
            MirInst::SysCall { dst, op } => {
                max_r = max_r.max(dst);
                if let SysIntrinsic::CliArgAt { idx_reg, .. } = op {
                    max_r = max_r.max(idx_reg);
                }
            }
            MirInst::JumpIfZero { cond_reg, .. } | MirInst::Ret { src: cond_reg } => {
                max_r = max_r.max(cond_reg);
            }
            _ => {}
        }
    }
    max_r
}

fn has_user_catch_unwind(user_mir: &MirModule) -> bool {
    user_mir.functions.iter().any(|mf| {
        if matches!(
            mf.symbol_name.as_str(),
            "std::panic::catch_unwind" | "std::panic::resume_unwind" | "__rux_rt_catch_unwind"
        ) {
            return false;
        }
        mf.insts.iter().any(|i| {
            matches!(
                i,
                MirInst::StdRt {
                    op: StdRtOp::CatchUnwind,
                    ..
                }
            )
        }) || mf.callees.iter().any(|c| {
            matches!(
                c.as_str(),
                "std::panic::catch_unwind" | "panic::catch_unwind" | "catch_unwind" | "__rux_rt_catch_unwind"
            )
        })
    })
}

fn rewrite_panic_unwind_window(insts: &[MirInst], i: usize) -> Option<(u16, u16)> {
    if i < 3 {
        return None;
    }
    let MirInst::StdRt {
        op: StdRtOp::UnwindRaise,
        a: r_pay,
        ..
    } = insts[i]
    else {
        return None;
    };
    let MirInst::LoadImm64 {
        dst: d_pay,
        lo: 1,
        hi: 0,
    } = insts[i - 1]
    else {
        return None;
    };
    if d_pay != r_pay {
        return None;
    }
    let MirInst::StackLoad { dst: r_len, .. } = insts[i - 2] else {
        return None;
    };
    let r_ptr = match insts[i - 3] {
        MirInst::StackLoad64 { dst, .. } => dst,
        MirInst::PtrOp(MirPtrOp::PtrToInt { dst, .. }) => dst,
        _ => return None,
    };
    Some((r_ptr, r_len))
}

/// Rewrites `SysIntrinsic::AssertFail { line }` (and un-caught `UnwindRaise` panic sites
/// when no user `catch_unwind` exists) into `StdRtOp::PanicAbort` so test child processes
/// emit panic messages to stderr before exiting with code 101.
#[cfg(test)]
pub fn rewrite_assert_fail_to_panic_abort(mf: &mut MirFunction) {
    rewrite_test_panic_and_assert(mf, false);
}

fn rewrite_test_panic_and_assert(mf: &mut MirFunction, allow_unwind_to_abort: bool) {
    let has_assert_fail = mf.insts.iter().any(|i| {
        matches!(
            i,
            MirInst::SysCall {
                op: SysIntrinsic::AssertFail { .. },
                ..
            }
        )
    });
    let has_unwind_raise = allow_unwind_to_abort
        && !matches!(
            mf.symbol_name.as_str(),
            "std::panic::catch_unwind" | "std::panic::resume_unwind"
        )
        && mf.insts.iter().any(|i| {
            matches!(
                i,
                MirInst::StdRt {
                    op: StdRtOp::UnwindRaise,
                    ..
                }
            )
        });
    if !has_assert_fail && !has_unwind_raise {
        return;
    }

    let mut base_vreg = max_vreg_in_insts(&mf.insts).saturating_add(1);
    let tmp_slot = if has_assert_fail {
        let s = mf.agg_slots as u16;
        mf.agg_slots = mf.agg_slots.saturating_add(4);
        s
    } else {
        0
    };

    let orig = std::mem::take(&mut mf.insts);
    let mut rewritten = Vec::with_capacity(orig.len() + 16);
    let mut i = 0usize;
    while i < orig.len() {
        if allow_unwind_to_abort {
            if let Some((r_ptr, r_len)) = rewrite_panic_unwind_window(&orig, i) {
                // Pop the preceding LoadImm64(1) emitted right before UnwindRaise.
                if matches!(rewritten.last(), Some(MirInst::LoadImm64 { lo: 1, hi: 0, .. })) {
                    rewritten.pop();
                }
                rewritten.push(MirInst::StdRt {
                    op: StdRtOp::PanicAbort,
                    dst: u16::MAX,
                    a: r_ptr,
                    b: r_len,
                    c: u16::MAX,
                });
                i += 1;
                continue;
            }
        }
        if let MirInst::SysCall {
            op: SysIntrinsic::AssertFail { line },
            ..
        } = orig[i]
        {
            let r_ptr = base_vreg;
            let r_len = base_vreg.saturating_add(1);
            base_vreg = base_vreg.saturating_add(2);
            let msg = format!("assertion failed at line {}\n", line);
            let str_idx = match mf.strings.iter().position(|s| s == &msg) {
                Some(idx) => idx as u16,
                None => {
                    let idx = mf.strings.len() as u16;
                    mf.strings.push(msg);
                    idx
                }
            };
            rewritten.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: tmp_slot,
                str_idx,
            }));
            rewritten.push(MirInst::StackLoad64 {
                dst: r_ptr,
                base_slot: tmp_slot,
                index_reg: 0,
                has_index: false,
            });
            rewritten.push(MirInst::StackLoad {
                dst: r_len,
                base_slot: tmp_slot + 2,
                index_reg: 0,
                has_index: false,
            });
            rewritten.push(MirInst::StdRt {
                op: StdRtOp::PanicAbort,
                dst: u16::MAX,
                a: r_ptr,
                b: r_len,
                c: u16::MAX,
            });
        } else {
            rewritten.push(orig[i]);
        }
        i += 1;
    }
    mf.insts = rewritten;
    if mf.debug_meta.is_some() {
        super::debug_map::clamp_locs_to_inst_len(mf);
    }
}

fn fn_uses_sret_param0(mf: &MirFunction) -> bool {
    mf.insts.iter().any(|inst| {
        matches!(
            inst,
            MirInst::PtrOp(MirPtrOp::LoadParamPtr { param_idx: 0, .. })
        )
    })
}

/// Synthesizes `__rux_test_dispatch(idx: i32) -> i32`, dispatching `idx` to `test_symbols[idx]`.
pub fn synthesize_test_dispatch_fn(
    test_symbols: &[String],
    user_fns: &[MirFunction],
    name_to_fn: &HashMap<String, usize>,
) -> MirFunction {
    let mut insts = Vec::with_capacity(test_symbols.len() * 8 + 4);
    let mut callees = Vec::with_capacity(test_symbols.len());
    let mut call_args_pool = Vec::new();
    let mut strings = Vec::new();

    // Virtual registers: r0 = idx, r1 = imm_i, r2 = cmp_eq, r3 = call_ret, r4 = ret_val
    insts.push(MirInst::LoadParam {
        dst: 0,
        param_idx: 0,
    });
    let mut next_lbl = 0u16;
    let needs_sret_buf = test_symbols.iter().any(|sym| {
        name_to_fn
            .get(sym)
            .and_then(|&idx| user_fns.get(idx))
            .is_some_and(fn_uses_sret_param0)
    });

    for (i, sym) in test_symbols.iter().enumerate() {
        let callee_idx = callees.len() as u16;
        callees.push(sym.clone());
        let l_next = next_lbl;
        next_lbl = next_lbl.saturating_add(1);

        insts.push(MirInst::LoadImm {
            dst: 1,
            imm: i as i32,
        });
        insts.push(MirInst::BinOp {
            op: BinaryOp::Eq,
            dst: 2,
            lhs: 0,
            rhs: 1,
        });
        insts.push(MirInst::JumpIfZero {
            cond_reg: 2,
            target_label: l_next,
        });

        let uses_sret = name_to_fn
            .get(sym)
            .and_then(|&idx| user_fns.get(idx))
            .is_some_and(fn_uses_sret_param0);
        if uses_sret {
            let arg_start = call_args_pool.len() as u32;
            call_args_pool.push(CallArgEntry::new(
                0,
                CallArgEntry::IS_PTR,
                CallArgEntry::KIND_PTR,
            ));
            insts.push(MirInst::Call {
                dst: 3,
                callee_idx,
                arg_start,
                arg_count: 1,
                ret_flags: 0,
            });
            // Result discriminant invariant: Err = 0, Ok = 1.
            let l_err = next_lbl;
            next_lbl = next_lbl.saturating_add(1);
            insts.push(MirInst::StackLoad {
                dst: 5,
                base_slot: 0,
                index_reg: 0,
                has_index: false,
            });
            insts.push(MirInst::JumpIfZero {
                cond_reg: 5,
                target_label: l_err,
            });
            insts.push(MirInst::LoadImm { dst: 4, imm: 0 });
            insts.push(MirInst::Ret { src: 4 });

            insts.push(MirInst::Label(l_err));
            let err_str_idx = strings.len() as u16;
            strings.push("test returned Err\n".to_string());
            insts.push(MirInst::VecOp(MirVecOp::InitStaticStr {
                base_slot: 8,
                str_idx: err_str_idx,
            }));
            insts.push(MirInst::StackLoad64 {
                dst: 6,
                base_slot: 8,
                index_reg: 0,
                has_index: false,
            });
            insts.push(MirInst::StackLoad {
                dst: 7,
                base_slot: 10,
                index_reg: 0,
                has_index: false,
            });
            insts.push(MirInst::StdRt {
                op: StdRtOp::PanicAbort,
                dst: u16::MAX,
                a: 6,
                b: 7,
                c: u16::MAX,
            });
        } else {
            insts.push(MirInst::Call {
                dst: 3,
                callee_idx,
                arg_start: 0,
                arg_count: 0,
                ret_flags: 0,
            });
            insts.push(MirInst::LoadImm { dst: 4, imm: 0 });
            insts.push(MirInst::Ret { src: 4 });
        }
        insts.push(MirInst::Label(l_next));
    }

    insts.push(MirInst::LoadImm { dst: 4, imm: 1 });
    insts.push(MirInst::Ret { src: 4 });

    MirFunction {
        name_sym: SymbolId::NONE,
        symbol_name: "__rux_test_dispatch".to_string(),
        agg_slots: if needs_sret_buf { 12 } else { 0 },
        strings,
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

fn remap_c_abi_sig_packed(entry: &mut CallArgEntry, sig_offset: u32) {
    if entry.kind == CallArgEntry::KIND_C_ABI_SIG && sig_offset > 0 {
        let old = (entry.reg_or_slot as u32) | ((entry.flags as u32) << 16);
        let new_idx = old.saturating_add(sig_offset);
        entry.reg_or_slot = (new_idx & 0xFFFF) as u16;
        entry.flags = ((new_idx >> 16) & 0xFF) as u8;
    }
}

fn remap_harness_fn(
    mut mf: MirFunction,
    sig_offset: u32,
    vtable_offset: u32,
    ext_idx_map: &[u16],
) -> MirFunction {
    if let Some(ref mut s) = mf.c_abi_sig_idx {
        *s = s.saturating_add(sig_offset);
    }
    if sig_offset > 0 {
        for inst in &mf.insts {
            if let MirInst::Call {
                arg_start,
                arg_count,
                ..
            }
            | MirInst::CallIndirect {
                arg_start,
                arg_count,
                ..
            }
            | MirInst::CallExtern {
                arg_start,
                arg_count,
                ..
            } = *inst
            {
                let args = call_args_slice_mut(&mut mf.call_args_pool, arg_start, arg_count);
                for a in args {
                    remap_c_abi_sig_packed(a, sig_offset);
                }
            }
        }
        for a in &mut mf.call_args_pool {
            remap_c_abi_sig_packed(a, sig_offset);
        }
    }
    for inst in &mut mf.insts {
        match inst {
            MirInst::CallExtern { ext_idx, .. } => {
                if let Some(&mapped) = ext_idx_map.get(*ext_idx as usize) {
                    *ext_idx = mapped;
                }
            }
            MirInst::VTableAddr { vtable_idx, .. } => {
                *vtable_idx = vtable_idx.saturating_add(vtable_offset);
            }
            _ => {}
        }
    }
    mf
}

/// Rewrites `AssertFail` in user functions, replaces `__rux_test_dispatch`, merges
/// `harness_mir` into `user_mir`, and sets `entry_index` to `__rux_test_main`.
pub fn synthesize_test_harness(
    user_mir: &mut MirModule,
    mut harness_mir: MirModule,
    test_symbols: &[String],
) -> Result<(), String> {
    let allow_unwind_to_abort = !has_user_catch_unwind(user_mir);
    for mf in &mut user_mir.functions {
        rewrite_test_panic_and_assert(mf, allow_unwind_to_abort);
    }

    let dispatch_fn =
        synthesize_test_dispatch_fn(test_symbols, &user_mir.functions, &user_mir.name_to_fn);

    let sig_offset = user_mir.c_abi_sigs.len() as u32;
    user_mir.c_abi_sigs.append(&mut harness_mir.c_abi_sigs);

    let mut ext_idx_map = Vec::with_capacity(harness_mir.extern_imports.len());
    for mut imp in harness_mir.extern_imports {
        if imp.c_abi_sig_idx != u32::MAX {
            imp.c_abi_sig_idx = imp.c_abi_sig_idx.saturating_add(sig_offset);
        }
        if let Some(pos) = user_mir
            .extern_imports
            .iter()
            .position(|e| e.link_name == imp.link_name && e.lib_name == imp.lib_name)
        {
            ext_idx_map.push(pos as u16);
        } else {
            let pos = user_mir.extern_imports.len() as u16;
            user_mir.extern_imports.push(imp);
            ext_idx_map.push(pos);
        }
    }

    let vtable_offset = user_mir.vtables.len() as u32;
    user_mir.vtables.append(&mut harness_mir.vtables);

    for mf in harness_mir.functions {
        if mf.symbol_name == "__rux_test_dispatch" {
            let idx = user_mir.functions.len();
            user_mir
                .name_to_fn
                .insert(dispatch_fn.symbol_name.clone(), idx);
            user_mir.functions.push(dispatch_fn.clone());
            continue;
        }
        if user_mir.name_to_fn.contains_key(&mf.symbol_name) {
            continue;
        }
        let remapped = remap_harness_fn(mf, sig_offset, vtable_offset, &ext_idx_map);
        let idx = user_mir.functions.len();
        user_mir
            .name_to_fn
            .insert(remapped.symbol_name.clone(), idx);
        user_mir.functions.push(remapped);
    }

    if !user_mir.name_to_fn.contains_key("__rux_test_dispatch") {
        let idx = user_mir.functions.len();
        user_mir
            .name_to_fn
            .insert(dispatch_fn.symbol_name.clone(), idx);
        user_mir.functions.push(dispatch_fn);
    }

    let main_idx = user_mir
        .name_to_fn
        .get("__rux_test_main")
        .copied()
        .ok_or_else(|| "Synthesized test harness missing `__rux_test_main`".to_string())?;
    user_mir.entry_index = main_idx;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cold_meta::TestAttrMeta;
    use crate::core::pod_ast::{FnAttrFlags, FunctionDef};
    use crate::core::{Span, TypeId};

    fn empty_fn(symbol_name: &str, insts: Vec<MirInst>) -> MirFunction {
        MirFunction {
            name_sym: SymbolId::NONE,
            symbol_name: symbol_name.to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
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

    #[test]
    fn collect_test_cases_preserves_cold_ignore_and_should_panic_metadata() {
        let mut table = AstTable::default();
        let sp = Span::new(0, 10);
        let f0 = table.symbols.intern("helper");
        let f1 = table.symbols.intern("tests::panics_ok");
        let f2 = table.symbols.intern("slow_skip");

        for sym in [f0, f1, f2] {
            table.functions.push(FunctionDef {
                name: sym,
                name_span: sp,
                params: Vec::new(),
                return_ty: TypeId::UNIT,
                is_generic: false,
                receiver_struct: None,
                receiver_borrow: None,
                self_read_mask: 0,
                self_write_mask: 0,
                stmt_start: 0,
                stmt_len: 0,
                span: sp,
            });
        }
        table.set_fn_attrs(
            1,
            FnAttrFlags {
                is_test: true,
                is_cfg_test: true,
            },
        );
        table.cold.set_fn_test_attr(
            1,
            TestAttrMeta {
                is_test: true,
                is_ignore: false,
                ignore_reason: None,
                should_panic: true,
                expected_panic: Some("divide by zero".to_string()),
            },
        );
        table.set_fn_attrs(
            2,
            FnAttrFlags {
                is_test: true,
                is_cfg_test: false,
            },
        );
        table.cold.set_fn_test_attr(
            2,
            TestAttrMeta {
                is_test: true,
                is_ignore: true,
                ignore_reason: Some("expensive".to_string()),
                should_panic: false,
                expected_panic: None,
            },
        );

        let collected = collect_test_cases(&[(None, &table)]);
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].name, "tests::panics_ok");
        assert!(collected[0].should_panic);
        assert_eq!(
            collected[0].expected_panic.as_deref(),
            Some("divide by zero")
        );
        assert_eq!(collected[1].name, "slow_skip");
        assert!(collected[1].is_ignore);
        assert_eq!(collected[1].ignore_reason.as_deref(), Some("expensive"));
    }

    #[test]
    fn rewrite_assert_fail_replaces_syscall_with_panic_abort_message() {
        let mut mf = empty_fn(
            "t_fail",
            vec![
                MirInst::SysCall {
                    dst: 0,
                    op: SysIntrinsic::AssertFail { line: 42 },
                },
                MirInst::LoadImm { dst: 1, imm: 0 },
                MirInst::Ret { src: 1 },
            ],
        );
        rewrite_assert_fail_to_panic_abort(&mut mf);
        assert!(mf
            .strings
            .iter()
            .any(|s| s.contains("assertion failed at line 42")));
        assert!(mf.insts.iter().any(|i| matches!(
            i,
            MirInst::StdRt {
                op: StdRtOp::PanicAbort,
                ..
            }
        )));
        assert!(!mf.insts.iter().any(|i| matches!(
            i,
            MirInst::SysCall {
                op: SysIntrinsic::AssertFail { .. },
                ..
            }
        )));
    }

    #[test]
    fn synthesize_test_harness_merges_modules_and_sets_entry_to_test_main() {
        let user_t0 = empty_fn(
            "t_one",
            vec![
                MirInst::LoadImm { dst: 0, imm: 0 },
                MirInst::Ret { src: 0 },
            ],
        );
        let mut user_mir = MirModule {
            functions: vec![user_t0],
            entry_index: 0,
            sym_to_fn: HashMap::new(),
            name_to_fn: HashMap::from([("t_one".to_string(), 0)]),
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(),
            source_files: None,
        };

        let harness_dispatch_stub = empty_fn(
            "__rux_test_dispatch",
            vec![
                MirInst::LoadImm { dst: 0, imm: 99 },
                MirInst::Ret { src: 0 },
            ],
        );
        let harness_main = empty_fn(
            "__rux_test_main",
            vec![
                MirInst::LoadImm { dst: 0, imm: 0 },
                MirInst::Ret { src: 0 },
            ],
        );
        let harness_mir = MirModule {
            functions: vec![harness_dispatch_stub, harness_main],
            entry_index: 1,
            sym_to_fn: HashMap::new(),
            name_to_fn: HashMap::from([
                ("__rux_test_dispatch".to_string(), 0),
                ("__rux_test_main".to_string(), 1),
            ]),
            vtables: Vec::new(),
            extern_imports: Vec::new(),
            c_abi_sigs: Vec::new(),
            source_files: None,
        };

        synthesize_test_harness(&mut user_mir, harness_mir, &["t_one".to_string()])
            .expect("synthesize harness");
        assert_eq!(
            user_mir.functions[user_mir.entry_index].symbol_name,
            "__rux_test_main"
        );
        let disp_idx = user_mir.name_to_fn["__rux_test_dispatch"];
        assert_eq!(user_mir.functions[disp_idx].callees, vec!["t_one"]);
    }
}
