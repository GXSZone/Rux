//! Wave C2 native OS `std` runtime synthesis (`alloc`, `tls`, `panic`, `unwind`).
//!
//! Emits **0 bytes** and **0 dynamic imports** whenever `MirInst::StdRt` is unused
//! (`std_rt_mask == 0`), preserving zero-bloat `#![no_std]` executables.

mod alloc;
mod tls_panic;
mod unwind;

#[cfg(test)]
mod tests;

use crate::core::{IsaKind, TargetTriple};
use crate::isa::{ObjectCode, RelocTarget};
use crate::link::runtime::{align_buf, emit_jit_direct_bridge, require_jit_fn, RuntimeKind};
use crate::link::runtime::aarch64::A64Stub;
use crate::link::runtime::x86_64::X64Stub;
use crate::link::{DynImportGroup, DynImportPatch, DynImportPatchKind, StdHostCallbacks};
use std::collections::HashMap;

pub(in crate::link) const STD_RT_ALLOC: u8 = 1 << 0;
pub(in crate::link) const STD_RT_TLS: u8 = 1 << 1;
pub(in crate::link) const STD_RT_PANIC: u8 = 1 << 2;
pub(in crate::link) const STD_RT_UNWIND: u8 = 1 << 3;

pub(in crate::link) const SYM_ALLOC: &str = "__rux_rt_alloc";
pub(in crate::link) const SYM_ALLOC_ZEROED: &str = "__rux_rt_alloc_zeroed";
pub(in crate::link) const SYM_REALLOC: &str = "__rux_rt_realloc";
pub(in crate::link) const SYM_DEALLOC: &str = "__rux_rt_dealloc";
pub(in crate::link) const SYM_TLS_GET: &str = "__rux_rt_tls_get";
pub(in crate::link) const SYM_PANIC_ABORT: &str = "__rux_rt_panic_abort";
pub(in crate::link) const SYM_CATCH_UNWIND: &str = "__rux_rt_catch_unwind";
pub(in crate::link) const SYM_UNWIND_PUSH: &str = "__rux_rt_unwind_push";
pub(in crate::link) const SYM_UNWIND_POP: &str = "__rux_rt_unwind_pop";
pub(in crate::link) const SYM_UNWIND_RAISE: &str = "__rux_rt_unwind_raise";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::link) struct StdRtNeeds {
    pub(in crate::link) alloc: bool,
    pub(in crate::link) alloc_zeroed: bool,
    pub(in crate::link) realloc: bool,
    pub(in crate::link) dealloc: bool,
    pub(in crate::link) tls_get: bool,
    pub(in crate::link) panic_abort: bool,
    pub(in crate::link) catch_unwind: bool,
    pub(in crate::link) unwind_push: bool,
    pub(in crate::link) unwind_pop: bool,
    pub(in crate::link) unwind_raise: bool,
}

impl StdRtNeeds {
    #[inline]
    pub(in crate::link) const fn empty() -> Self {
        Self {
            alloc: false,
            alloc_zeroed: false,
            realloc: false,
            dealloc: false,
            tls_get: false,
            panic_abort: false,
            catch_unwind: false,
            unwind_push: false,
            unwind_pop: false,
            unwind_raise: false,
        }
    }

    /// Records `name` if it is one of the 10 Wave C2 `__rux_rt_*` symbols.
    #[inline]
    pub(in crate::link) fn record_symbol(&mut self, name: &str) -> bool {
        match name {
            SYM_ALLOC => self.alloc = true,
            SYM_ALLOC_ZEROED => self.alloc_zeroed = true,
            SYM_REALLOC => self.realloc = true,
            SYM_DEALLOC => self.dealloc = true,
            SYM_TLS_GET => self.tls_get = true,
            SYM_PANIC_ABORT => self.panic_abort = true,
            SYM_CATCH_UNWIND => self.catch_unwind = true,
            SYM_UNWIND_PUSH => self.unwind_push = true,
            SYM_UNWIND_POP => self.unwind_pop = true,
            SYM_UNWIND_RAISE => self.unwind_raise = true,
            _ => return false,
        }
        true
    }

    #[inline]
    pub(in crate::link) const fn std_rt_mask(self) -> u8 {
        let mut m = 0u8;
        if self.alloc || self.alloc_zeroed || self.realloc || self.dealloc {
            m |= STD_RT_ALLOC;
        }
        if self.tls_get {
            m |= STD_RT_TLS;
        }
        if self.panic_abort {
            m |= STD_RT_PANIC;
        }
        if self.catch_unwind || self.unwind_push || self.unwind_pop || self.unwind_raise {
            m |= STD_RT_UNWIND;
        }
        m
    }

    #[inline]
    pub(in crate::link) const fn is_empty(self) -> bool {
        self.std_rt_mask() == 0
    }
}

/// Scans active (non-folded) objects to collect Wave C2 `__rux_rt_*` runtime needs.
pub(in crate::link) fn scan_std_rt_needs(
    objects: &[ObjectCode],
    emitted_offsets: &[Option<usize>],
) -> StdRtNeeds {
    let mut needs = StdRtNeeds::empty();
    for (idx, obj) in objects.iter().enumerate() {
        if emitted_offsets[idx].is_none() {
            continue;
        }
        for reloc in &obj.relocs {
            if let RelocTarget::UserFn(name) = &reloc.target {
                needs.record_symbol(name);
            }
        }
    }
    needs
}

/// Returns `true` when `name` is synthesized by Wave C2 `rt_std`.
#[inline]
pub(in crate::link) fn is_std_rt_symbol(name: &str) -> bool {
    matches!(
        name,
        SYM_ALLOC
            | SYM_ALLOC_ZEROED
            | SYM_REALLOC
            | SYM_DEALLOC
            | SYM_TLS_GET
            | SYM_PANIC_ABORT
            | SYM_CATCH_UNWIND
            | SYM_UNWIND_PUSH
            | SYM_UNWIND_POP
            | SYM_UNWIND_RAISE
    )
}

#[inline]
pub(super) const fn std_os_lib_name(target: TargetTriple) -> &'static str {
    match target {
        TargetTriple::X86_64Windows => "KERNEL32.dll",
        TargetTriple::X86_64Linux | TargetTriple::AArch64Linux => "libc.so.6",
        TargetTriple::AArch64MacOS => "libSystem.B.dylib",
    }
}

/// Collects OS dynamic library patches (`KERNEL32.dll`, `libc.so.6`, `libSystem.B.dylib`).
pub(super) struct DynImportCollector {
    pub(super) groups: Vec<DynImportGroup>,
}

impl DynImportCollector {
    pub(super) fn new() -> Self {
        Self { groups: Vec::new() }
    }

    pub(super) fn record(&mut self, target: TargetTriple, sym: &str, patch_off: usize, kind: DynImportPatchKind) {
        let lib_name = std_os_lib_name(target);
        let grp_idx = match self.groups.iter().position(|g| g.lib_name == lib_name) {
            Some(i) => i,
            None => {
                let i = self.groups.len();
                self.groups.push(DynImportGroup {
                    lib_name: lib_name.to_string(),
                    symbols: Vec::new(),
                    patches: Vec::new(),
                });
                i
            }
        };
        let sym_idx = match self.groups[grp_idx].symbols.iter().position(|s| s == sym) {
            Some(i) => i,
            None => {
                let i = self.groups[grp_idx].symbols.len();
                self.groups[grp_idx].symbols.push(sym.to_string());
                i
            }
        };
        self.groups[grp_idx].patches.push(DynImportPatch {
            patch_offset_in_code: patch_off,
            import_group_idx: grp_idx as u16,
            sym_idx: sym_idx as u16,
            kind,
        });
    }
}

/// Thin wrapper around `X64Stub` adding OS dynamic import calls (`FF 15` / `E8`) and local calls.
pub(super) struct X64RtStub {
    inner: X64Stub,
    dyn_calls: Vec<(usize, &'static str, DynImportPatchKind)>,
    local_calls: Vec<(usize, usize)>,
}

impl X64RtStub {
    pub(super) fn new() -> Self {
        Self {
            inner: X64Stub::new(),
            dyn_calls: Vec::new(),
            local_calls: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn emit(&mut self, bytes: &[u8]) {
        self.inner.emit(bytes);
    }

    #[inline]
    pub(super) fn bind(&mut self, label: u8) {
        self.inner.bind(label);
    }

    #[inline]
    pub(super) fn jcc8(&mut self, opcode: u8, label: u8) {
        self.inner.jcc8(opcode, label);
    }

    #[inline]
    pub(super) fn buf_len(&self) -> usize {
        self.inner.buf_len()
    }

    #[inline]
    pub(super) fn patch_rel32(&mut self, disp_pos: usize, target: usize) {
        self.inner.patch_rel32(disp_pos, target);
    }

    /// Emits an OS dynamic import call (`FF 15` for Win64, `E8` for SysV64 PLT).
    pub(super) fn call_os(&mut self, is_win64: bool, sym: &'static str) {
        let pos = self.inner.buf_len();
        if is_win64 {
            self.inner.emit(&[0xFF, 0x15, 0, 0, 0, 0]);
            self.dyn_calls.push((pos, sym, DynImportPatchKind::X64RipDisp32));
        } else {
            self.inner.emit(&[0xE8, 0, 0, 0, 0]);
            self.dyn_calls.push((pos, sym, DynImportPatchKind::X64Rel32Plt));
        }
    }

    /// Emits a `call rel32` to a previously emitted routine at `target_off` in `code`.
    pub(super) fn call_local(&mut self, target_off: usize) {
        let pos = self.inner.buf_len();
        self.inner.emit(&[0xE8, 0, 0, 0, 0]);
        self.local_calls.push((pos, target_off));
    }

    /// Emits a `jmp rel32` to a previously emitted routine at `target_off` in `code`.
    pub(super) fn jmp_local(&mut self, target_off: usize) {
        let pos = self.inner.buf_len();
        self.inner.emit(&[0xE9, 0, 0, 0, 0]);
        self.local_calls.push((pos, target_off));
    }

    pub(super) fn append_to(
        self,
        code: &mut Vec<u8>,
        target: TargetTriple,
        collector: &mut DynImportCollector,
    ) -> usize {
        let mut dummy_iat = Vec::new();
        let base = self.inner.append_to(code, &mut dummy_iat);
        for (rel_pos, sym, kind) in self.dyn_calls {
            collector.record(target, sym, base + rel_pos, kind);
        }
        for (rel_pos, target_off) in self.local_calls {
            let abs_pos = base + rel_pos;
            let next_ip = (abs_pos + 5) as i64;
            let rel32 = (target_off as i64 - next_ip) as i32;
            code[abs_pos + 1..abs_pos + 5].copy_from_slice(&rel32.to_le_bytes());
        }
        base
    }
}

/// Thin wrapper around `A64Stub` adding OS dynamic import `BL` calls and local `BL`/`B` calls.
pub(super) struct A64RtStub {
    inner: A64Stub,
    dyn_calls: Vec<(usize, &'static str)>,
    local_calls: Vec<(usize, usize, bool)>,
}

impl A64RtStub {
    pub(super) fn new() -> Self {
        Self {
            inner: A64Stub::new(),
            dyn_calls: Vec::new(),
            local_calls: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn emit(&mut self, inst: u32) {
        self.inner.emit(inst);
    }

    #[inline]
    pub(super) fn bind(&mut self, label: u8) {
        self.inner.bind(label);
    }

    #[inline]
    pub(super) fn b(&mut self, label: u8) {
        self.inner.b(label);
    }

    #[inline]
    pub(super) fn b_cond(&mut self, cond: u8, label: u8) {
        self.inner.b_cond(cond, label);
    }

    #[inline]
    pub(super) fn cbz_x(&mut self, rt: u32, label: u8) {
        self.inner.cbz_x(rt, label);
    }

    #[inline]
    pub(super) fn cbnz_x(&mut self, rt: u32, label: u8) {
        self.inner.cbnz_x(rt, label);
    }

    #[inline]
    pub(super) fn buf_len(&self) -> usize {
        self.inner.buf_len()
    }

    #[inline]
    pub(super) fn inner_patch_inst(&mut self, pos: usize, inst: u32) {
        self.inner.patch_inst(pos, inst);
    }

    pub(super) fn call_os(&mut self, sym: &'static str) {
        let pos = self.inner.buf_len();
        self.inner.emit(0x9400_0000); // bl #0
        self.dyn_calls.push((pos, sym));
    }

    pub(super) fn call_local(&mut self, target_off: usize) {
        let pos = self.inner.buf_len();
        self.inner.emit(0x9400_0000); // bl #0
        self.local_calls.push((pos, target_off, true));
    }

    pub(super) fn jmp_local(&mut self, target_off: usize) {
        let pos = self.inner.buf_len();
        self.inner.emit(0x1400_0000); // b #0
        self.local_calls.push((pos, target_off, false));
    }

    pub(super) fn append_to(
        self,
        code: &mut Vec<u8>,
        target: TargetTriple,
        collector: &mut DynImportCollector,
    ) -> usize {
        let base = self.inner.append_to(code);
        for (rel_pos, sym) in self.dyn_calls {
            collector.record(target, sym, base + rel_pos, DynImportPatchKind::AArch64Bl26);
        }
        for (rel_pos, target_off, is_bl) in self.local_calls {
            let abs_pos = base + rel_pos;
            let delta_words = ((target_off as i64) - (abs_pos as i64)) >> 2;
            let op = if is_bl { 0x9400_0000 } else { 0x1400_0000 };
            let inst = op | ((delta_words as u32) & 0x03FF_FFFF);
            code[abs_pos..abs_pos + 4].copy_from_slice(&inst.to_le_bytes());
        }
        base
    }
}

/// Synthesizes Wave C2 `std` runtime stubs (or HostJit bridges) when `needs` is non-empty.
pub(in crate::link) fn synthesize_std_rt(
    code: &mut Vec<u8>,
    target: TargetTriple,
    kind: RuntimeKind,
    needs: StdRtNeeds,
    symbol_offsets: &mut HashMap<String, usize>,
) -> Result<Vec<DynImportGroup>, String> {
    if needs.is_empty() {
        return Ok(Vec::new());
    }

    let fn_align = match target.isa() {
        IsaKind::X86_64 => 1,
        IsaKind::AArch64 => 4,
    };
    align_buf(code, fn_align);

    match kind {
        RuntimeKind::HostJit(cb) => {
            synthesize_jit_std_bridges(code, target, needs, cb.std_cb, symbol_offsets)?;
            Ok(Vec::new())
        }
        RuntimeKind::Standalone => {
            let mut collector = DynImportCollector::new();
            let eff_alloc = needs.alloc || needs.realloc || needs.unwind_push;
            let eff_dealloc = needs.dealloc || needs.realloc || needs.unwind_pop || needs.unwind_raise;
            let eff_panic = needs.panic_abort || needs.unwind_raise;

            let alloc_off = if eff_alloc {
                let off = alloc::emit_alloc(code, target, false, &mut collector);
                if needs.alloc {
                    symbol_offsets.insert(SYM_ALLOC.to_string(), off);
                }
                Some(off)
            } else {
                None
            };

            if needs.alloc_zeroed {
                let off = alloc::emit_alloc(code, target, true, &mut collector);
                symbol_offsets.insert(SYM_ALLOC_ZEROED.to_string(), off);
            }

            let dealloc_off = if eff_dealloc {
                let off = alloc::emit_dealloc(code, target, &mut collector);
                if needs.dealloc {
                    symbol_offsets.insert(SYM_DEALLOC.to_string(), off);
                }
                Some(off)
            } else {
                None
            };

            if needs.realloc {
                let off = alloc::emit_realloc(
                    code,
                    target,
                    alloc_off.expect("realloc requires alloc"),
                    dealloc_off.expect("realloc requires dealloc"),
                    &mut collector,
                );
                symbol_offsets.insert(SYM_REALLOC.to_string(), off);
            }

            if needs.tls_get {
                let off = tls_panic::emit_tls_get(code, target, &mut collector);
                symbol_offsets.insert(SYM_TLS_GET.to_string(), off);
            }

            let panic_off = if eff_panic {
                let off = tls_panic::emit_panic_abort(code, target, &mut collector);
                if needs.panic_abort {
                    symbol_offsets.insert(SYM_PANIC_ABORT.to_string(), off);
                }
                Some(off)
            } else {
                None
            };

            if needs.catch_unwind || needs.unwind_push || needs.unwind_pop || needs.unwind_raise {
                unwind::emit_unwind_suite(
                    code,
                    target,
                    needs,
                    alloc_off,
                    dealloc_off,
                    panic_off,
                    &mut collector,
                    symbol_offsets,
                );
            }

            Ok(collector.groups)
        }
    }
}

fn synthesize_jit_std_bridges(
    code: &mut Vec<u8>,
    target: TargetTriple,
    needs: StdRtNeeds,
    std_cb: StdHostCallbacks,
    symbol_offsets: &mut HashMap<String, usize>,
) -> Result<(), String> {
    let entries: [(bool, &str, usize, &str); 10] = [
        (needs.alloc, SYM_ALLOC, std_cb.heap_alloc_fn, "std_cb.heap_alloc_fn"),
        (needs.alloc_zeroed, SYM_ALLOC_ZEROED, std_cb.heap_alloc_zeroed_fn, "std_cb.heap_alloc_zeroed_fn"),
        (needs.realloc, SYM_REALLOC, std_cb.heap_realloc_fn, "std_cb.heap_realloc_fn"),
        (needs.dealloc, SYM_DEALLOC, std_cb.heap_dealloc_fn, "std_cb.heap_dealloc_fn"),
        (needs.tls_get, SYM_TLS_GET, std_cb.tls_get_fn, "std_cb.tls_get_fn"),
        (needs.panic_abort, SYM_PANIC_ABORT, std_cb.panic_abort_fn, "std_cb.panic_abort_fn"),
        (needs.catch_unwind, SYM_CATCH_UNWIND, std_cb.catch_unwind_fn, "std_cb.catch_unwind_fn"),
        (needs.unwind_push, SYM_UNWIND_PUSH, std_cb.unwind_push_fn, "std_cb.unwind_push_fn"),
        (needs.unwind_pop, SYM_UNWIND_POP, std_cb.unwind_pop_fn, "std_cb.unwind_pop_fn"),
        (needs.unwind_raise, SYM_UNWIND_RAISE, std_cb.unwind_raise_fn, "std_cb.unwind_raise_fn"),
    ];
    let fn_align = match target.isa() {
        IsaKind::X86_64 => 1,
        IsaKind::AArch64 => 4,
    };
    for (needed, sym, fn_ptr, err_name) in entries {
        if needed {
            require_jit_fn(fn_ptr, err_name)?;
            align_buf(code, fn_align);
            let off = emit_jit_direct_bridge(code, target, fn_ptr as u64);
            symbol_offsets.insert(sym.to_string(), off);
        }
    }
    Ok(())
}

/// Merges `extra_groups` produced by `rt_std` into an existing `dyn_groups` vector.
pub(in crate::link) fn merge_dyn_import_groups(
    dst_groups: &mut Vec<DynImportGroup>,
    extra_groups: Vec<DynImportGroup>,
) {
    for eg in extra_groups {
        let g_idx = match dst_groups
            .iter()
            .position(|g| g.lib_name.eq_ignore_ascii_case(&eg.lib_name))
        {
            Some(i) => i,
            None => {
                let i = dst_groups.len();
                dst_groups.push(DynImportGroup {
                    lib_name: eg.lib_name,
                    symbols: Vec::new(),
                    patches: Vec::new(),
                });
                i
            }
        };
        let mut sym_remap = Vec::with_capacity(eg.symbols.len());
        for sym in eg.symbols {
            let s_idx = match dst_groups[g_idx].symbols.iter().position(|s| s == &sym) {
                Some(i) => i,
                None => {
                    let i = dst_groups[g_idx].symbols.len();
                    dst_groups[g_idx].symbols.push(sym);
                    i
                }
            };
            sym_remap.push(s_idx as u16);
        }
        for mut p in eg.patches {
            p.import_group_idx = g_idx as u16;
            p.sym_idx = sym_remap[p.sym_idx as usize];
            dst_groups[g_idx].patches.push(p);
        }
    }
}

#[inline]
pub(super) const fn a64_stp_pre(rt1: u32, rt2: u32, rn: u32, imm7_signed: i32) -> u32 {
    let imm7 = ((imm7_signed / 8) as u32) & 0x7F;
    0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
}

#[inline]
pub(super) const fn a64_ldp_post(rt1: u32, rt2: u32, rn: u32, imm7_signed: i32) -> u32 {
    let imm7 = ((imm7_signed / 8) as u32) & 0x7F;
    0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
}
