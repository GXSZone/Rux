//! Wave D2 debug line-table and prologue frame-unwind tracker for `isa::aarch64`.

use crate::core::debug_info::{
    IsaDebugLine, IsaFrameUnwind, IsaUnwindOp, MirFnDebugMeta, SourceFileTable,
};

/// Compact prologue unwind event emitted by the AArch64 frame builder.
#[derive(Debug, Clone, Copy)]
pub(in crate::isa::aarch64) enum A64UnwindEvent {
    SubSp { code_len: usize, bytes: usize },
    SaveReg { code_len: usize, reg: u8 },
    FinishPrologue { code_len: usize },
}

/// Zero-overhead-when-absent debug line and unwind collector for AArch64 codegen.
pub(in crate::isa::aarch64) struct A64DebugTracker<'a> {
    meta: &'a MirFnDebugMeta,
    source_files: &'a SourceFileTable,
    lines: Vec<IsaDebugLine>,
    unwind: IsaFrameUnwind,
}

impl<'a> A64DebugTracker<'a> {
    /// Creates a tracker only when both `debug_meta` and `source_files` are present.
    #[inline]
    pub(in crate::isa::aarch64) fn new(
        meta: Option<&'a MirFnDebugMeta>,
        source_files: Option<&'a SourceFileTable>,
    ) -> Option<Self> {
        let meta = meta?;
        let source_files = source_files?;
        Some(Self {
            meta,
            source_files,
            lines: Vec::with_capacity(meta.locs.len().max(4)),
            unwind: IsaFrameUnwind::default(),
        })
    }

    /// Applies a prologue unwind lifecycle event.
    #[inline]
    pub(in crate::isa::aarch64) fn on_unwind(&mut self, ev: A64UnwindEvent) {
        match ev {
            A64UnwindEvent::SubSp { code_len, bytes } if bytes > 0 => {
                let alloc = bytes.min(u32::MAX as usize) as u32;
                self.unwind.stack_alloc = alloc;
                self.unwind.ops.push(IsaUnwindOp::SubSp {
                    code_offset: clamp_u8(code_len),
                    bytes: alloc,
                });
            }
            A64UnwindEvent::SubSp { .. } => {}
            A64UnwindEvent::SaveReg { code_len, reg } => {
                self.unwind.saved_regs.push(reg);
                self.unwind.ops.push(IsaUnwindOp::PushReg {
                    code_offset: clamp_u8(code_len),
                    reg,
                });
            }
            A64UnwindEvent::FinishPrologue { code_len } => {
                self.unwind.prologue_size = clamp_u8(code_len);
            }
        }
    }

    /// Records an `IsaDebugLine` entry if `mir_pc` emitted machine-code bytes and changed location.
    pub(in crate::isa::aarch64) fn record_inst_line(
        &mut self,
        mir_pc: usize,
        start_offset: usize,
        end_offset: usize,
    ) {
        if end_offset <= start_offset {
            return;
        }
        let Some(span) = self.resolve_active_span(mir_pc) else {
            return;
        };
        let lc = self.source_files.resolve_span(span);
        let code_offset = start_offset.min(u32::MAX as usize) as u32;
        self.push_dedup_line(code_offset, span.file_id, lc.line, lc.col);
    }

    fn resolve_active_span(&self, mir_pc: usize) -> Option<crate::core::debug_info::DebugSpanRef> {
        match self.meta.lookup_loc(mir_pc as u32) {
            Some(sp) => Some(sp),
            None if self.meta.decl_span.end > self.meta.decl_span.start => Some(self.meta.decl_span),
            None => None,
        }
    }

    fn push_dedup_line(&mut self, code_offset: u32, file_id: u16, line: u32, col: u32) {
        if let Some(last) = self.lines.last_mut() {
            if last.file_id == file_id && last.line == line && last.col == col {
                return;
            }
            if last.code_offset == code_offset {
                last.file_id = file_id;
                last.line = line;
                last.col = col;
                return;
            }
        }
        self.lines.push(IsaDebugLine {
            code_offset,
            file_id,
            line,
            col,
        });
    }

    #[inline]
    pub(in crate::isa::aarch64) fn finish(
        tracker: Option<Self>,
    ) -> (Vec<IsaDebugLine>, Option<IsaFrameUnwind>) {
        match tracker {
            Some(t) => (t.lines, Some(t.unwind)),
            None => (Vec::new(), None),
        }
    }
}

#[inline]
fn clamp_u8(val: usize) -> u8 {
    val.min(u8::MAX as usize) as u8
}

#[cfg(test)]
mod tests {
    use crate::core::cold_meta::InlineHint;
    use crate::core::debug_info::{DebugSpanRef, IsaUnwindOp, MirFnDebugMeta, SourceFileTable};
    use crate::core::{BinaryOp, SymbolId, TargetTriple};
    use crate::isa::aarch64::compile_mir_to_a64;
    use crate::mir::{MirFunction, MirInst, MirOptStats};

    fn sample_mir_fn(name: &str, insts: Vec<MirInst>, debug_meta: Option<Box<MirFnDebugMeta>>) -> MirFunction {
        MirFunction {
            name_sym: SymbolId(0),
            symbol_name: name.to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: vec!["helper".to_string()],
            float_consts: Vec::new(),
            inline_asms: Vec::new(),
            call_args_pool: Vec::new(),
            ptr_offsets: Vec::new(),
            insts,
            opt_stats: MirOptStats::default(),
            inline_hint: InlineHint::None,
            is_cold: false,
            c_abi_sig_idx: None,
            export_symbol: None,
            c_call_metas: Vec::new(),
            debug_meta,
        }
    }

    #[test]
    fn non_debug_a64_emits_zero_debug_lines_and_no_unwind() {
        let mf = sample_mir_fn(
            "main",
            vec![
                MirInst::LoadImm { dst: 0, imm: 10 },
                MirInst::LoadImm { dst: 1, imm: 5 },
                MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 0, rhs: 1 },
                MirInst::Ret { src: 2 },
            ],
            None,
        );
        let obj = compile_mir_to_a64(&mf, TargetTriple::AArch64Linux, true, None);
        assert!(obj.debug_lines.is_empty());
        assert!(obj.frame_unwind.is_none());
    }

    #[test]
    fn emits_exact_a64_line_offsets_and_frame_unwind() {
        let src = "fn main() -> i32 {\n    let a: i32 = helper();\n    a + 1\n}\n";
        let mut sf = SourceFileTable::new();
        let f0 = sf.register_file("src/test.rs", src);
        let line2 = src.find("let a").unwrap() as u32;
        let line3 = src.find("a + 1").unwrap() as u32;

        let mut meta = MirFnDebugMeta {
            file_id: f0,
            decl_span: DebugSpanRef::new(f0, 0, src.len() as u32),
            locs: Vec::new(),
            locals: Vec::new(),
        };
        meta.record_loc(0, DebugSpanRef::new(f0, line2, line2 + 12));
        meta.record_loc(1, DebugSpanRef::new(f0, line3, line3 + 5));

        let mut mf = sample_mir_fn(
            "main",
            vec![
                MirInst::Call { dst: 0, callee_idx: 0, arg_start: 0, arg_count: 0, ret_flags: 0 },
                MirInst::LoadImm { dst: 1, imm: 1 },
                MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 0, rhs: 1 },
                MirInst::Ret { src: 2 },
            ],
            Some(Box::new(meta)),
        );
        mf.agg_slots = 1;

        let obj = compile_mir_to_a64(&mf, TargetTriple::AArch64MacOS, false, Some(&sf));
        assert!(!obj.debug_lines.is_empty());
        assert!(obj.debug_lines.windows(2).all(|w| w[0].code_offset < w[1].code_offset));
        assert!(obj.debug_lines.iter().all(|l| l.code_offset % 4 == 0));
        assert!(obj.debug_lines.iter().any(|l| l.line == 2));
        assert!(obj.debug_lines.iter().any(|l| l.line == 3));

        let unwind = obj.frame_unwind.as_ref().expect("frame_unwind");
        assert!(unwind.prologue_size > 0);
        assert!(unwind.stack_alloc > 0);
        assert!(unwind.saved_regs.contains(&30));
        assert!(unwind.ops.iter().any(|op| matches!(op, IsaUnwindOp::SubSp { .. })));
    }
}
