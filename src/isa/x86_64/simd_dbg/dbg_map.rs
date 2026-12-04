//! Wave D2 debug line-table and prologue frame-unwind tracker for `isa::x86_64`.

use crate::core::debug_info::{
    IsaDebugLine, IsaFrameUnwind, IsaUnwindOp, MirFnDebugMeta, SourceFileTable,
};

/// Compact prologue unwind event emitted by the x86-64 frame builder.
#[derive(Debug, Clone, Copy)]
pub(in crate::isa::x86_64) enum X64UnwindEvent {
    ResetPass,
    PushReg { code_len: usize, hw: u8, ext: bool },
    SetFp { code_len: usize, fp_reg: u8, fp_offset: u8 },
    SubSp { code_len: usize, bytes: usize },
    FinishPrologue { code_len: usize },
}

/// Zero-overhead-when-absent debug line and unwind collector for x86-64 codegen.
pub(in crate::isa::x86_64) struct X64DebugTracker<'a> {
    meta: &'a MirFnDebugMeta,
    source_files: &'a SourceFileTable,
    lines: Vec<IsaDebugLine>,
    unwind: IsaFrameUnwind,
}

impl<'a> X64DebugTracker<'a> {
    /// Creates a tracker only when both `debug_meta` and `source_files` are present.
    #[inline]
    pub(in crate::isa::x86_64) fn new(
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

    fn reset_pass_inner(&mut self) {
        self.lines.clear();
        self.unwind.prologue_size = 0;
        self.unwind.stack_alloc = 0;
        self.unwind.saved_regs.clear();
        self.unwind.ops.clear();
    }

    fn push_reg_inner(&mut self, code_len: usize, hw: u8, ext: bool) {
        let reg = hw | if ext { 8 } else { 0 };
        self.unwind.saved_regs.push(reg);
        self.unwind.ops.push(IsaUnwindOp::PushReg {
            code_offset: clamp_u8(code_len),
            reg,
        });
    }

    fn set_fp_inner(&mut self, code_len: usize, fp_reg: u8, fp_offset: u8) {
        self.unwind.ops.push(IsaUnwindOp::SetFp {
            code_offset: clamp_u8(code_len),
            fp_reg,
            fp_offset,
        });
    }

    fn sub_sp_inner(&mut self, code_len: usize, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let alloc = bytes.min(u32::MAX as usize) as u32;
        self.unwind.stack_alloc = alloc;
        self.unwind.ops.push(IsaUnwindOp::SubSp {
            code_offset: clamp_u8(code_len),
            bytes: alloc,
        });
    }

    /// Applies a prologue unwind lifecycle event during a codegen pass.
    #[inline]
    pub(in crate::isa::x86_64) fn on_unwind(&mut self, ev: X64UnwindEvent) {
        match ev {
            X64UnwindEvent::ResetPass => self.reset_pass_inner(),
            X64UnwindEvent::PushReg { code_len, hw, ext } => self.push_reg_inner(code_len, hw, ext),
            X64UnwindEvent::SetFp { code_len, fp_reg, fp_offset } => {
                self.set_fp_inner(code_len, fp_reg, fp_offset)
            }
            X64UnwindEvent::SubSp { code_len, bytes } => self.sub_sp_inner(code_len, bytes),
            X64UnwindEvent::FinishPrologue { code_len } => {
                self.unwind.prologue_size = clamp_u8(code_len);
            }
        }
    }

    /// Records an `IsaDebugLine` entry if `mir_pc` emitted machine-code bytes and changed location.
    pub(in crate::isa::x86_64) fn record_inst_line(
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
    pub(in crate::isa::x86_64) fn finish(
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
    use crate::core::debug_info::{
        DebugSpanRef, IsaUnwindOp, MirDebugLoc, MirFnDebugMeta, SourceFileTable,
    };
    use crate::core::{AbiKind, BinaryOp, SymbolId};
    use crate::isa::x86_64::compile_mir_to_x64;
    use crate::mir::{MirFunction, MirInst, MirOptStats};
    use std::collections::HashMap;

    fn sample_mir_fn(name: &str, insts: Vec<MirInst>, debug_meta: Option<Box<MirFnDebugMeta>>) -> MirFunction {
        MirFunction {
            name_sym: SymbolId(0),
            symbol_name: name.to_string(),
            agg_slots: 0,
            strings: Vec::new(),
            callees: Vec::new(),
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
    fn non_debug_mir_emits_zero_debug_lines_and_no_unwind() {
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
        let obj = compile_mir_to_x64(&mf, AbiKind::Win64, true, None);
        assert!(obj.debug_lines.is_empty());
        assert!(obj.frame_unwind.is_none());
    }

    #[test]
    fn emits_exact_x64_line_offsets_and_frame_unwind() {
        let src = "fn main() -> i32 {\n    let a: i32 = 10;\n    let b: i32 = a + 32;\n    b\n}\n";
        let mut sf = SourceFileTable::new();
        let f0 = sf.register_file("src/test.rs", src);
        let line2 = src.find("let a").unwrap() as u32;
        let line3 = src.find("let b").unwrap() as u32;
        let line4 = src.rfind('b').unwrap() as u32;

        let mut meta = MirFnDebugMeta {
            file_id: f0,
            decl_span: DebugSpanRef::new(f0, 0, src.len() as u32),
            locs: Vec::new(),
            locals: Vec::new(),
        };
        meta.record_loc(0, DebugSpanRef::new(f0, line2, line2 + 10));
        meta.record_loc(1, DebugSpanRef::new(f0, line3, line3 + 10));
        meta.record_loc(3, DebugSpanRef::new(f0, line4, line4 + 1));

        let mut mf = sample_mir_fn(
            "main",
            vec![
                MirInst::LoadImm { dst: 0, imm: 10 },
                MirInst::LoadImm { dst: 1, imm: 32 },
                MirInst::BinOp { op: BinaryOp::Add, dst: 2, lhs: 0, rhs: 1 },
                MirInst::StackStore { base_slot: 0, index_reg: 0, has_index: false, src: 2 },
                MirInst::Ret { src: 2 },
            ],
            Some(Box::new(meta)),
        );
        mf.agg_slots = 1;
        let _unused = HashMap::<u32, u32>::new();
        let _loc = MirDebugLoc { inst_idx: 0, span: DebugSpanRef::new(f0, 0, 1) };

        let obj = compile_mir_to_x64(&mf, AbiKind::Win64, false, Some(&sf));
        assert!(!obj.debug_lines.is_empty());
        assert!(obj.debug_lines.windows(2).all(|w| w[0].code_offset < w[1].code_offset));
        assert!(obj.debug_lines.iter().all(|l| (l.code_offset as usize) < obj.code.len()));
        assert!(obj.debug_lines.iter().any(|l| l.line == 2));
        assert!(obj.debug_lines.iter().any(|l| l.line == 3));

        let unwind = obj.frame_unwind.as_ref().expect("frame_unwind");
        assert!(unwind.prologue_size > 0);
        assert!(unwind.ops.iter().any(|op| matches!(op, IsaUnwindOp::PushReg { reg: 5, .. })));
        assert!(unwind.ops.iter().any(|op| matches!(op, IsaUnwindOp::SetFp { fp_reg: 5, .. })));
    }
}
