//! # DP4 `mir` — Platform-Independent Three-Address MIR, AST Lowering, and Reference VM
//!
//! Boundary invariant: depends solely on `crate::core` (orthogonal to `syntax`, `sema`, `isa`, and `emit`).
//! `FnLowerer` encapsulates per-function virtual registers, aggregate slots, enum/match lowering,
//! packed 32-bit byte-slice handles, and zero-libc OS system intrinsics.

mod ctfe_inline;
pub mod opt;
pub mod regalloc;
pub mod vm;

pub use vm::MirVm;

use crate::core::pod_ast::{AstTable, EnumDef, ExprView, FunctionDef, MatchArm, StmtView, StructDef};
use crate::core::{BinaryOp, ExprId, OptLevel, StmtId, SymbolId, TypeId, TypeKind};
use opt::{MirOptStats, MirOptimizer};
use std::collections::HashMap;

/// Built-in zero-libc operating system intrinsics lowered directly to native syscalls / Win64 IAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysIntrinsic {
    /// `fs_write(path, content) -> i32` (returns bytes written, or `-1` on failure)
    FsWrite { path_str: u16, content_str: u16 },
    /// `fs_size(path) -> i32` (returns file length in bytes, or `-1` on failure)
    FsSize { path_str: u16 },
    /// `fs_read_byte(path, index) -> i32` (returns byte `0..=255` at offset, or `-1` on EOF/error)
    FsReadByte { path_str: u16, index_reg: u8 },
    /// `os_alloc_page(bytes) -> i32` (allocates, probes, and releases anonymous OS pages; returns aligned size or `-1`)
    OsAllocPage { size_reg: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirInst {
    LoadImm {
        dst: u8,
        imm: i32,
    },
    LoadParam {
        dst: u8,
        param_idx: u8,
    },
    /// Loads a packed 32-bit `(rodata_offset_u16 << 16) | len_u16` byte-slice handle.
    LoadByteSlice {
        dst: u8,
        str_idx: u16,
    },
    /// Extracts `dst = src & 0xFFFF` from a packed 32-bit byte-slice handle.
    SliceLen {
        dst: u8,
        src: u8,
    },
    /// Bounds-checked unsigned byte load from read-only image pool: `rodata[(slice >> 16) + index]`.
    SliceLoadByte {
        dst: u8,
        slice: u8,
        index: u8,
    },
    MoveReg {
        dst: u8,
        src: u8,
    },
    BinOp {
        op: BinaryOp,
        dst: u8,
        lhs: u8,
        rhs: u8,
    },
    StackLoad {
        dst: u8,
        base_slot: u8,
        index_reg: u8,
        has_index: bool,
    },
    StackStore {
        base_slot: u8,
        index_reg: u8,
        has_index: bool,
        src: u8,
    },
    Call {
        dst: u8,
        callee_idx: u16,
        args: [u8; 4],
        arg_count: u8,
    },
    SysCall {
        dst: u8,
        op: SysIntrinsic,
    },
    PrintInt {
        src: u8,
        newline: bool,
    },
    PrintStr {
        str_idx: u16,
        newline: bool,
    },
    Label(u16),
    Jump(u16),
    JumpIfZero {
        cond_reg: u8,
        target_label: u16,
    },
    Ret {
        src: u8,
    },
}

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub name_sym: SymbolId,
    pub symbol_name: String,
    pub agg_slots: usize,
    pub strings: Vec<String>,
    pub callees: Vec<String>,
    pub insts: Vec<MirInst>,
    pub opt_stats: MirOptStats,
}

#[derive(Debug, Clone)]
pub struct MirModule {
    pub functions: Vec<MirFunction>,
    pub entry_index: usize,
    pub sym_to_fn: HashMap<SymbolId, usize>,
    pub name_to_fn: HashMap<String, usize>,
}

#[derive(Debug, Clone, Copy)]
enum PtrOrigin {
    VReg(u8),
    AggSlot(u8),
}

#[derive(Debug, Clone, Copy)]
struct InlineRetTarget {
    ret_reg: u8,
    exit_label: u16,
    dest_struct: Option<(u8, usize)>,
}

/// Cohesive per-function MIR builder (eliminating split procedural lowering state).
struct FnLowerer<'a> {
    table: &'a AstTable,
    module_prefix: Option<&'a str>,
    import_aliases: HashMap<String, String>,
    var_regs: HashMap<SymbolId, u8>,
    agg_vars: HashMap<SymbolId, (u8, TypeId)>,
    ptr_origins: HashMap<SymbolId, PtrOrigin>,
    strings: Vec<String>,
    callees: Vec<String>,
    loop_stack: Vec<(u16, u16)>,
    inline_ret_stack: Vec<InlineRetTarget>,
    next_reg: u8,
    next_agg: u8,
    next_lbl: u16,
    insts: Vec<MirInst>,
}

impl<'a> FnLowerer<'a> {
    fn compile(
        table: &'a AstTable,
        module_prefix: Option<&'a str>,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
    ) -> MirFunction {
        let base_name = table.symbols.resolve(func.name);
        let prefixed = match module_prefix {
            Some(pfx) if !pfx.is_empty() => format!("{}::{}", pfx, base_name),
            _ => base_name.to_string(),
        };
        let mono_suffix = match concrete_ty.classify() {
            TypeKind::Primitive(lbl) => lbl,
            TypeKind::Struct(_) => "struct",
            TypeKind::Enum(_) => "enum",
            TypeKind::ArrayI32(_) => "array",
        };
        let symbol_name = if func.is_generic {
            format!("{}$mono_{}", prefixed, mono_suffix)
        } else {
            prefixed
        };

        let mut import_aliases = HashMap::new();
        for imp in &table.imports {
            if let Some(item_sym) = imp.item_name {
                let mod_str = table.symbols.resolve(imp.module_name);
                let item_str = table.symbols.resolve(item_sym);
                import_aliases.insert(item_str.to_string(), format!("{}::{}", mod_str, item_str));
            }
        }

        let mut low = Self {
            table,
            module_prefix,
            import_aliases,
            var_regs: HashMap::new(),
            agg_vars: HashMap::new(),
            ptr_origins: HashMap::new(),
            strings: Vec::new(),
            callees: Vec::new(),
            loop_stack: Vec::new(),
            inline_ret_stack: Vec::new(),
            next_reg: 0,
            next_agg: 0,
            next_lbl: 0,
            insts: Vec::with_capacity(func.stmt_len as usize * 4 + 8),
        };

        for (i, &(psym, pty)) in func.params.iter().enumerate() {
            if i == 0 {
                if let Some(sidx) = func.receiver_struct {
                    let slots = table
                        .structs
                        .get(sidx)
                        .map(|s| s.total_slots as u8)
                        .unwrap_or(1);
                    let base = low.alloc_agg(slots);
                    low.agg_vars
                        .insert(psym, (base, TypeId::struct_type(sidx as u32)));
                    continue;
                }
                match pty.classify() {
                    TypeKind::Struct(sidx) => {
                        let slots = table
                            .structs
                            .get(sidx)
                            .map(|s| s.total_slots as u8)
                            .unwrap_or(1);
                        let base = low.alloc_agg(slots);
                        low.agg_vars.insert(psym, (base, pty));
                        continue;
                    }
                    TypeKind::Enum(eidx)
                        if table
                            .enums
                            .get(eidx)
                            .map(|e| e.max_payload_slots > 0)
                            .unwrap_or(false) =>
                    {
                        let slots = table.enums[eidx].total_slots as u8;
                        let base = low.alloc_agg(slots);
                        low.agg_vars.insert(psym, (base, pty));
                        continue;
                    }
                    _ => {}
                }
            }
            let r = low.alloc_reg();
            low.var_regs.insert(psym, r);
            low.insts.push(MirInst::LoadParam {
                dst: r,
                param_idx: i as u8,
            });
        }

        let ret_reg = low.lower_stmts(func.stmt_start as usize, func.stmt_len as usize);
        if !matches!(low.insts.last(), Some(MirInst::Ret { .. })) {
            if func.return_ty == TypeId::UNIT {
                let z = low.alloc_reg();
                low.insts.push(MirInst::LoadImm { dst: z, imm: 0 });
                low.insts.push(MirInst::Ret { src: z });
            } else {
                low.insts.push(MirInst::Ret { src: ret_reg });
            }
        }

        let raw_len = low.insts.len();
        let (insts, opt_stats) = match opt {
            OptLevel::O0 => (
                low.insts,
                MirOptStats {
                    raw_inst_count: raw_len,
                    opt_inst_count: raw_len,
                    ..Default::default()
                },
            ),
            OptLevel::O2 => MirOptimizer::optimize(&low.insts),
        };

        MirFunction {
            name_sym: func.name,
            symbol_name,
            agg_slots: low.next_agg as usize,
            strings: low.strings,
            callees: low.callees,
            insts,
            opt_stats,
        }
    }

    #[inline(always)]
    fn alloc_reg(&mut self) -> u8 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    #[inline(always)]
    fn get_or_alloc_var(&mut self, sym: SymbolId) -> u8 {
        if let Some(&r) = self.var_regs.get(&sym) {
            r
        } else {
            let r = self.alloc_reg();
            self.var_regs.insert(sym, r);
            r
        }
    }

    #[inline(always)]
    fn alloc_agg(&mut self, slots: u8) -> u8 {
        let b = self.next_agg;
        self.next_agg = self.next_agg.saturating_add(slots.max(1));
        b
    }

    #[inline(always)]
    fn alloc_label(&mut self) -> u16 {
        let l = self.next_lbl;
        self.next_lbl += 1;
        l
    }

    fn intern_str(&mut self, s: &str) -> u16 {
        if let Some(i) = self.strings.iter().position(|x| x == s) {
            return i as u16;
        }
        let id = self.strings.len() as u16;
        self.strings.push(s.to_string());
        id
    }

    fn intern_callee(&mut self, raw_callee: &str) -> u16 {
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

    fn find_struct_by_name(&self, name: SymbolId) -> Option<(usize, &'a StructDef)> {
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    fn find_enum_by_name(&self, name: SymbolId) -> Option<(usize, &'a EnumDef)> {
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == name)
    }

    fn resolve_field_slot(&self, sty: TypeId, field: SymbolId) -> u8 {
        match sty.classify() {
            TypeKind::Struct(i) => self
                .table
                .structs
                .get(i)
                .and_then(|d| d.fields.iter().find(|f| f.name == field))
                .map(|f| f.slot_index as u8)
                .unwrap_or(0),
            _ => 0,
        }
    }

    fn extract_str_arg(&mut self, expr_id: ExprId) -> Option<u16> {
        match self.table.pod.expr_node(expr_id).map(|(v, _)| v) {
            Some(ExprView::StrLit(sym) | ExprView::ByteStrLit(sym)) => {
                Some(self.intern_str(self.table.symbols.resolve(sym)))
            }
            _ => None,
        }
    }

    fn try_lower_sys_intrinsic(&mut self, callee_name: &str, args: &[ExprId]) -> Option<u8> {
        let op = match callee_name {
            "fs_write" if args.len() >= 2 => {
                let path_str = self.extract_str_arg(args[0])?;
                let content_str = self.extract_str_arg(args[1])?;
                SysIntrinsic::FsWrite {
                    path_str,
                    content_str,
                }
            }
            "fs_size" if !args.is_empty() => {
                let path_str = self.extract_str_arg(args[0])?;
                SysIntrinsic::FsSize { path_str }
            }
            "fs_read_byte" if args.len() >= 2 => {
                let path_str = self.extract_str_arg(args[0])?;
                let index_reg = self.lower_expr(args[1]);
                SysIntrinsic::FsReadByte {
                    path_str,
                    index_reg,
                }
            }
            "os_alloc_page" if !args.is_empty() => {
                let size_reg = self.lower_expr(args[0]);
                SysIntrinsic::OsAllocPage { size_reg }
            }
            _ => return None,
        };
        let dst = self.alloc_reg();
        self.insts.push(MirInst::SysCall { dst, op });
        Some(dst)
    }

    fn lower_enum_let(&mut self, var_name: SymbolId, enum_name: SymbolId, variant: SymbolId, list_start: u32, payload_len: u8) -> u8 {
        if let Some((eidx, edef)) = self.find_enum_by_name(enum_name) {
            let discr = edef
                .variants
                .iter()
                .find(|v| v.name == variant)
                .map(|v| v.discriminant)
                .unwrap_or(0);

            if edef.max_payload_slots == 0 {
                let dr = self.get_or_alloc_var(var_name);
                self.insts.push(MirInst::LoadImm { dst: dr, imm: discr });
                self.agg_vars.remove(&var_name);
                return dr;
            }

            let base = self.alloc_agg(edef.total_slots as u8);
            self.agg_vars
                .insert(var_name, (base, TypeId::enum_type(eidx as u32)));

            let tag_reg = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: tag_reg,
                imm: discr,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: base,
                index_reg: 0,
                has_index: false,
                src: tag_reg,
            });

            let items = self.table.pod.expr_list(list_start, payload_len as u16).to_vec();
            for (pi, eid) in items.into_iter().enumerate() {
                let vr = self.lower_expr(eid);
                self.insts.push(MirInst::StackStore {
                    base_slot: base + 1 + (pi as u8),
                    index_reg: 0,
                    has_index: false,
                    src: vr,
                });
            }
            tag_reg
        } else {
            0
        }
    }

    fn resolve_arm_discriminant(&self, enum_idx: Option<usize>, arm: &MatchArm) -> i32 {
        if arm.enum_name != SymbolId::NONE {
            if let Some((_, edef)) = self.find_enum_by_name(arm.enum_name) {
                if let Some(v) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                    return v.discriminant;
                }
            }
        }
        if let Some(eidx) = enum_idx {
            if let Some(edef) = self.table.enums.get(eidx) {
                if let Some(v) = edef.variants.iter().find(|v| v.name == arm.variant_name) {
                    return v.discriminant;
                }
            }
        }
        self.table
            .symbols
            .resolve(arm.variant_name)
            .parse::<i32>()
            .unwrap_or(0)
    }

    fn lower_match(&mut self, scrutinee: ExprId, arm_start: u32, arm_count: u16) -> u8 {
        let arms = self.table.pod.match_arms(arm_start, arm_count).to_vec();
        let result_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: result_reg,
            imm: 0,
        });
        if arms.is_empty() {
            return result_reg;
        }

        // Determine whether scrutinee refers to a stack-allocated payload enum or a scalar discriminant.
        let mut agg_enum: Option<(u8, usize)> = None;
        let mut inline_enum_expr: Option<(usize, i32, Vec<ExprId>)> = None;

        match self.table.pod.expr_node(scrutinee).map(|(v, _)| v) {
            Some(ExprView::Var(sym)) => {
                if let Some(&(bslot, ty)) = self.agg_vars.get(&sym) {
                    if let TypeKind::Enum(eidx) = ty.classify() {
                        agg_enum = Some((bslot, eidx));
                    }
                }
            }
            Some(ExprView::EnumInit {
                enum_name,
                variant,
                list_start,
                payload_len,
            }) => {
                if let Some((eidx, edef)) = self.find_enum_by_name(enum_name) {
                    let discr = edef
                        .variants
                        .iter()
                        .find(|v| v.name == variant)
                        .map(|v| v.discriminant)
                        .unwrap_or(0);
                    let payloads = self
                        .table
                        .pod
                        .expr_list(list_start, payload_len as u16)
                        .to_vec();
                    inline_enum_expr = Some((eidx, discr, payloads));
                }
            }
            _ => {}
        }

        let (tag_reg, payload_base, enum_idx) = if let Some((bslot, eidx)) = agg_enum {
            let tr = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: tr,
                base_slot: bslot,
                index_reg: 0,
                has_index: false,
            });
            (tr, Some(bslot), Some(eidx))
        } else if let Some((eidx, discr, payloads)) = inline_enum_expr {
            if payloads.is_empty() {
                let tr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: tr,
                    imm: discr,
                });
                (tr, None, Some(eidx))
            } else {
                let total_slots = self.table.enums[eidx].total_slots as u8;
                let bslot = self.alloc_agg(total_slots);
                let tr = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: tr,
                    imm: discr,
                });
                self.insts.push(MirInst::StackStore {
                    base_slot: bslot,
                    index_reg: 0,
                    has_index: false,
                    src: tr,
                });
                for (pi, eid) in payloads.into_iter().enumerate() {
                    let pr = self.lower_expr(eid);
                    self.insts.push(MirInst::StackStore {
                        base_slot: bslot + 1 + (pi as u8),
                        index_reg: 0,
                        has_index: false,
                        src: pr,
                    });
                }
                (tr, Some(bslot), Some(eidx))
            }
        } else {
            let tr = self.lower_expr(scrutinee);
            (tr, None, None)
        };

        let done_lbl = self.alloc_label();
        for arm in &arms {
            if arm.is_wildcard {
                let body_r = self.lower_expr(arm.body);
                self.insts.push(MirInst::MoveReg {
                    dst: result_reg,
                    src: body_r,
                });
                self.insts.push(MirInst::Jump(done_lbl));
                break;
            }

            let next_arm_lbl = self.alloc_label();
            let expected = self.resolve_arm_discriminant(enum_idx, arm);
            let exp_r = self.alloc_reg();
            self.insts.push(MirInst::LoadImm {
                dst: exp_r,
                imm: expected,
            });
            let cmp_r = self.alloc_reg();
            self.insts.push(MirInst::BinOp {
                op: BinaryOp::Eq,
                dst: cmp_r,
                lhs: tag_reg,
                rhs: exp_r,
            });
            self.insts.push(MirInst::JumpIfZero {
                cond_reg: cmp_r,
                target_label: next_arm_lbl,
            });

            // Bind variant payload variables inside the arm scope (restoring shadowed locals afterward).
            let mut shadowed: Vec<(SymbolId, Option<u8>)> = Vec::new();
            if let Some(bslot) = payload_base {
                for bi in 0..(arm.binding_count as usize).min(2) {
                    let bsym = arm.bindings[bi];
                    if bsym != SymbolId::NONE {
                        let prev = self.var_regs.get(&bsym).copied();
                        let pr = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: pr,
                            base_slot: bslot + 1 + (bi as u8),
                            index_reg: 0,
                            has_index: false,
                        });
                        self.var_regs.insert(bsym, pr);
                        shadowed.push((bsym, prev));
                    }
                }
            }

            let body_r = self.lower_expr(arm.body);
            self.insts.push(MirInst::MoveReg {
                dst: result_reg,
                src: body_r,
            });

            for (bsym, prev) in shadowed {
                if let Some(old_r) = prev {
                    self.var_regs.insert(bsym, old_r);
                } else {
                    self.var_regs.remove(&bsym);
                }
            }

            self.insts.push(MirInst::Jump(done_lbl));
            self.insts.push(MirInst::Label(next_arm_lbl));
        }

        self.insts.push(MirInst::Label(done_lbl));
        result_reg
    }

    fn agg_type_slots(&self, ty: TypeId) -> u8 {
        match ty.classify() {
            TypeKind::Struct(sidx) => self
                .table
                .structs
                .get(sidx)
                .map(|s| s.total_slots as u8)
                .unwrap_or(1),
            TypeKind::Enum(eidx) => self
                .table
                .enums
                .get(eidx)
                .map(|e| e.total_slots as u8)
                .unwrap_or(1),
            TypeKind::ArrayI32(n) => n.max(1) as u8,
            _ => 1,
        }
    }

    fn copy_agg_slots(&mut self, src_base: u8, dst_base: u8, count: u8) -> u8 {
        let mut tmp = 0u8;
        for off in 0..count {
            let r = self.alloc_reg();
            self.insts.push(MirInst::StackLoad {
                dst: r,
                base_slot: src_base + off,
                index_reg: 0,
                has_index: false,
            });
            self.insts.push(MirInst::StackStore {
                base_slot: dst_base + off,
                index_reg: 0,
                has_index: false,
                src: r,
            });
            tmp = r;
        }
        tmp
    }

    fn lower_struct_into_slots(&mut self, expr_id: ExprId, dest_base: u8, sidx: usize) -> u8 {
        let Some((view, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        match view {
            ExprView::StructInit {
                list_start,
                list_len,
                ..
            } => {
                let sdef = &self.table.structs[sidx];
                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                let mut last_r = 0u8;
                for (fi, eid) in items.into_iter().enumerate() {
                    let vr = self.lower_expr(eid);
                    let off = sdef
                        .fields
                        .get(fi)
                        .map(|f| f.slot_index as u8)
                        .unwrap_or(fi as u8);
                    self.insts.push(MirInst::StackStore {
                        base_slot: dest_base + off,
                        index_reg: 0,
                        has_index: false,
                        src: vr,
                    });
                    last_r = vr;
                }
                last_r
            }
            ExprView::Var(sym) => {
                if let Some(&(src_base, sty)) = self.agg_vars.get(&sym) {
                    let slots = self.agg_type_slots(sty);
                    self.copy_agg_slots(src_base, dest_base, slots)
                } else {
                    0
                }
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                if let Some(f) = self.table.functions.iter().find(|f| f.name == callee) {
                    if self.inline_ret_stack.len() < 8 {
                        if f.receiver_struct.is_some() && !exprs.is_empty() {
                            if let Some((ExprView::Var(bsym), _)) =
                                self.table.pod.expr_node(exprs[0])
                            {
                                if let Some(&(bslot, bty)) = self.agg_vars.get(&bsym) {
                                    return self.lower_inline_fn_call(
                                        f,
                                        Some((bslot, bty)),
                                        &exprs[1..],
                                        Some((dest_base, sidx)),
                                    );
                                }
                            }
                        } else {
                            return self.lower_inline_fn_call(
                                f,
                                None,
                                &exprs,
                                Some((dest_base, sidx)),
                            );
                        }
                    }
                }
                0
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let le = self.alloc_label();
                let ld = self.alloc_label();
                let cr = self.lower_expr(cond);
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let last_r = self.lower_struct_into_slots(then_expr, dest_base, sidx);
                if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    self.lower_struct_into_slots(else_expr, dest_base, sidx);
                }
                self.insts.push(MirInst::Label(ld));
                last_r
            }
            _ => self.lower_expr(expr_id),
        }
    }

    fn lower_inline_fn_call(
        &mut self,
        func: &'a FunctionDef,
        receiver: Option<(u8, TypeId)>,
        scalar_args: &[ExprId],
        dest_struct: Option<(u8, usize)>,
    ) -> u8 {
        let mut arg_regs = Vec::with_capacity(scalar_args.len());
        for &eid in scalar_args {
            arg_regs.push(self.lower_expr(eid));
        }

        let saved_vars = std::mem::take(&mut self.var_regs);
        let saved_aggs = std::mem::take(&mut self.agg_vars);
        let saved_ptrs = std::mem::take(&mut self.ptr_origins);
        let saved_loops = std::mem::take(&mut self.loop_stack);

        let param_offset = if let Some((bslot, bty)) = receiver {
            if let Some(&(self_sym, _)) = func.params.first() {
                self.agg_vars.insert(self_sym, (bslot, bty));
            }
            1usize
        } else {
            0usize
        };

        for (i, &areg) in arg_regs.iter().enumerate() {
            if let Some(&(psym, _)) = func.params.get(param_offset + i) {
                let pr = self.alloc_reg();
                self.insts.push(MirInst::MoveReg { dst: pr, src: areg });
                self.var_regs.insert(psym, pr);
            }
        }

        let ret_reg = self.alloc_reg();
        self.insts.push(MirInst::LoadImm {
            dst: ret_reg,
            imm: 0,
        });
        let exit_label = self.alloc_label();
        self.inline_ret_stack.push(InlineRetTarget {
            ret_reg,
            exit_label,
            dest_struct,
        });

        let tail_r = self.lower_stmts(func.stmt_start as usize, func.stmt_len as usize);
        if dest_struct.is_none()
            && func.return_ty != TypeId::UNIT
            && !matches!(self.insts.last(), Some(MirInst::Jump(lbl)) if *lbl == exit_label)
        {
            self.insts.push(MirInst::MoveReg {
                dst: ret_reg,
                src: tail_r,
            });
        }

        self.inline_ret_stack.pop();
        self.insts.push(MirInst::Label(exit_label));

        self.var_regs = saved_vars;
        self.agg_vars = saved_aggs;
        self.ptr_origins = saved_ptrs;
        self.loop_stack = saved_loops;

        ret_reg
    }

    fn lower_stmts(&mut self, start: usize, len: usize) -> u8 {
        let mut last = 0u8;
        for idx in start..(start + len) {
            let Some((stmt, _)) = self.table.pod.stmt_node(StmtId(idx as u32)) else {
                break;
            };
            match stmt {
                StmtView::Let {
                    name, ty, init, ..
                } => {
                    let init_view = self
                        .table
                        .pod
                        .expr_node(init)
                        .map(|(v, _)| v)
                        .unwrap_or(ExprView::Tombstone);
                    match init_view {
                        ExprView::StructInit {
                            struct_name,
                            list_start,
                            list_len,
                        } => {
                            if let Some((sidx, sdef)) = self.find_struct_by_name(struct_name) {
                                let base = self.alloc_agg(sdef.total_slots as u8);
                                self.agg_vars
                                    .insert(name, (base, TypeId::struct_type(sidx as u32)));
                                let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                                for (fi, eid) in items.into_iter().enumerate() {
                                    let vr = self.lower_expr(eid);
                                    let off = sdef
                                        .fields
                                        .get(fi)
                                        .map(|f| f.slot_index as u8)
                                        .unwrap_or(fi as u8);
                                    self.insts.push(MirInst::StackStore {
                                        base_slot: base + off,
                                        index_reg: 0,
                                        has_index: false,
                                        src: vr,
                                    });
                                }
                            }
                        }
                        ExprView::EnumInit {
                            enum_name,
                            variant,
                            list_start,
                            payload_len,
                        } => {
                            last = self.lower_enum_let(
                                name,
                                enum_name,
                                variant,
                                list_start,
                                payload_len,
                            );
                        }
                        ExprView::ArrayLit {
                            list_start,
                            list_len,
                        } => {
                            let declared_len = match ty.classify() {
                                TypeKind::ArrayI32(n) => n,
                                _ => list_len as usize,
                            };
                            let count = declared_len.max(list_len as usize);
                            let base = self.alloc_agg(count as u8);
                            self.agg_vars
                                .insert(name, (base, TypeId::array_i32(count as u32)));
                            let items = self.table.pod.expr_list(list_start, list_len).to_vec();
                            for (i, eid) in items.into_iter().enumerate() {
                                let vr = self.lower_expr(eid);
                                self.insts.push(MirInst::StackStore {
                                    base_slot: base + i as u8,
                                    index_reg: 0,
                                    has_index: false,
                                    src: vr,
                                });
                            }
                        }
                        ExprView::Borrow { target, .. } => {
                            let tr = self.var_regs.get(&target).copied().unwrap_or(0);
                            self.ptr_origins.insert(name, PtrOrigin::VReg(tr));
                            self.var_regs.insert(name, tr);
                            last = tr;
                        }
                        ExprView::BorrowField { base, field, .. } => {
                            if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                                let fslot = self.resolve_field_slot(sty, field);
                                self.ptr_origins
                                    .insert(name, PtrOrigin::AggSlot(bslot + fslot));
                            }
                        }
                        ExprView::Var(src_sym) if self.agg_vars.contains_key(&src_sym) => {
                            if let Some(&(src_base, sty)) = self.agg_vars.get(&src_sym) {
                                let slots = self.agg_type_slots(sty);
                                let dst_base = self.alloc_agg(slots);
                                last = self.copy_agg_slots(src_base, dst_base, slots);
                                self.agg_vars.insert(name, (dst_base, sty));
                            }
                        }
                        ExprView::Call { callee, .. } => {
                            if let Some(f) = self.table.functions.iter().find(|f| f.name == callee)
                            {
                                if let TypeKind::Struct(sidx) = f.return_ty.classify() {
                                    let slots = self
                                        .table
                                        .structs
                                        .get(sidx)
                                        .map(|s| s.total_slots as u8)
                                        .unwrap_or(1);
                                    let base = self.alloc_agg(slots);
                                    self.agg_vars
                                        .insert(name, (base, TypeId::struct_type(sidx as u32)));
                                    last = self.lower_struct_into_slots(init, base, sidx);
                                    continue;
                                }
                            }
                            let ir = self.lower_expr(init);
                            let vr = self.get_or_alloc_var(name);
                            if vr != ir {
                                self.insts.push(MirInst::MoveReg { dst: vr, src: ir });
                            }
                            last = vr;
                        }
                        _ => {
                            let ir = self.lower_expr(init);
                            let vr = self.get_or_alloc_var(name);
                            if vr != ir {
                                self.insts.push(MirInst::MoveReg { dst: vr, src: ir });
                            }
                            last = vr;
                        }
                    }
                }
                StmtView::Assign { target, value } => {
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&target) {
                        if let TypeKind::Struct(sidx) = sty.classify() {
                            last = self.lower_struct_into_slots(value, bslot, sidx);
                            continue;
                        }
                    }
                    if let Some((
                        ExprView::EnumInit {
                            enum_name,
                            variant,
                            list_start,
                            payload_len,
                        },
                        _,
                    )) = self.table.pod.expr_node(value)
                    {
                        if let Some(&(bslot, _)) = self.agg_vars.get(&target) {
                            if let Some((_, edef)) = self.find_enum_by_name(enum_name) {
                                let discr = edef
                                    .variants
                                    .iter()
                                    .find(|v| v.name == variant)
                                    .map(|v| v.discriminant)
                                    .unwrap_or(0);
                                let tr = self.alloc_reg();
                                self.insts.push(MirInst::LoadImm {
                                    dst: tr,
                                    imm: discr,
                                });
                                self.insts.push(MirInst::StackStore {
                                    base_slot: bslot,
                                    index_reg: 0,
                                    has_index: false,
                                    src: tr,
                                });
                                let items = self
                                    .table
                                    .pod
                                    .expr_list(list_start, payload_len as u16)
                                    .to_vec();
                                for (pi, eid) in items.into_iter().enumerate() {
                                    let pr = self.lower_expr(eid);
                                    self.insts.push(MirInst::StackStore {
                                        base_slot: bslot + 1 + (pi as u8),
                                        index_reg: 0,
                                        has_index: false,
                                        src: pr,
                                    });
                                }
                                last = tr;
                                continue;
                            }
                        }
                    }
                    let vr = self.lower_expr(value);
                    let dr = self.get_or_alloc_var(target);
                    if dr != vr {
                        self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                    }
                    last = dr;
                }
                StmtView::FieldAssign { base, field, value } => {
                    let vr = self.lower_expr(value);
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                        let fslot = self.resolve_field_slot(sty, field);
                        self.insts.push(MirInst::StackStore {
                            base_slot: bslot + fslot,
                            index_reg: 0,
                            has_index: false,
                            src: vr,
                        });
                    }
                    last = vr;
                }
                StmtView::IndexAssign { base, index, value } => {
                    let ir = self.lower_expr(index);
                    let vr = self.lower_expr(value);
                    if let Some(&(bslot, _)) = self.agg_vars.get(&base) {
                        self.insts.push(MirInst::StackStore {
                            base_slot: bslot,
                            index_reg: ir,
                            has_index: true,
                            src: vr,
                        });
                    }
                    last = vr;
                }
                StmtView::Move { source, dest } => {
                    if let Some(&(src_base, sty)) = self.agg_vars.get(&source) {
                        let slots = self.agg_type_slots(sty);
                        let dst_base = self.alloc_agg(slots);
                        last = self.copy_agg_slots(src_base, dst_base, slots);
                        self.agg_vars.insert(dest, (dst_base, sty));
                    } else {
                        let sr = self.var_regs.get(&source).copied().unwrap_or(0);
                        let dr = self.alloc_reg();
                        self.insts.push(MirInst::MoveReg { dst: dr, src: sr });
                        self.var_regs.insert(dest, dr);
                        last = dr;
                    }
                }
                StmtView::DerefAssign { target, value } => {
                    let vr = self.lower_expr(value);
                    match self.ptr_origins.get(&target).copied() {
                        Some(PtrOrigin::AggSlot(slot)) => {
                            self.insts.push(MirInst::StackStore {
                                base_slot: slot,
                                index_reg: 0,
                                has_index: false,
                                src: vr,
                            });
                        }
                        Some(PtrOrigin::VReg(dr)) => {
                            self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                        }
                        None => {
                            if let Some(&dr) = self.var_regs.get(&target) {
                                self.insts.push(MirInst::MoveReg { dst: dr, src: vr });
                            }
                        }
                    }
                }
                StmtView::Print { value, newline } => {
                    if let Some((ExprView::StrLit(sym), _)) = self.table.pod.expr_node(value) {
                        let sidx = self.intern_str(self.table.symbols.resolve(sym));
                        self.insts.push(MirInst::PrintStr {
                            str_idx: sidx,
                            newline,
                        });
                    } else {
                        let vr = self.lower_expr(value);
                        self.insts.push(MirInst::PrintInt { src: vr, newline });
                        last = vr;
                    }
                }
                StmtView::While {
                    cond,
                    body_start,
                    body_len,
                } => {
                    let lh = self.alloc_label();
                    let lx = self.alloc_label();
                    self.insts.push(MirInst::Label(lh));
                    let cr = self.lower_expr(cond);
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: lx,
                    });
                    self.loop_stack.push((lh, lx));
                    last = self.lower_stmts(body_start as usize, body_len as usize);
                    self.loop_stack.pop();
                    self.insts.push(MirInst::Jump(lh));
                    self.insts.push(MirInst::Label(lx));
                }
                StmtView::Break => {
                    if let Some(&(_, lx)) = self.loop_stack.last() {
                        self.insts.push(MirInst::Jump(lx));
                    }
                }
                StmtView::Continue => {
                    if let Some(&(lh, _)) = self.loop_stack.last() {
                        self.insts.push(MirInst::Jump(lh));
                    }
                }
                StmtView::IfStmt {
                    cond,
                    then_start,
                    then_len,
                    else_len,
                } => {
                    let le = self.alloc_label();
                    let ld = self.alloc_label();
                    let cr = self.lower_expr(cond);
                    self.insts.push(MirInst::JumpIfZero {
                        cond_reg: cr,
                        target_label: if else_len > 0 { le } else { ld },
                    });
                    last = self.lower_stmts(then_start as usize, then_len as usize);
                    if else_len > 0 {
                        self.insts.push(MirInst::Jump(ld));
                        self.insts.push(MirInst::Label(le));
                        last = self.lower_stmts(
                            then_start as usize + then_len as usize,
                            else_len as usize,
                        );
                    }
                    self.insts.push(MirInst::Label(ld));
                }
                StmtView::Return(e) => {
                    if let Some(&inline_target) = self.inline_ret_stack.last() {
                        if let Some((dest_base, sidx)) = inline_target.dest_struct {
                            last = self.lower_struct_into_slots(e, dest_base, sidx);
                        } else {
                            let r = self.lower_expr(e);
                            self.insts.push(MirInst::MoveReg {
                                dst: inline_target.ret_reg,
                                src: r,
                            });
                            last = inline_target.ret_reg;
                        }
                        self.insts.push(MirInst::Jump(inline_target.exit_label));
                    } else {
                        let r = self.lower_expr(e);
                        self.insts.push(MirInst::Ret { src: r });
                        last = r;
                    }
                }
                StmtView::Expr(e) => {
                    last = self.lower_expr(e);
                }
            }
        }
        last
    }

    fn lower_expr(&mut self, expr_id: ExprId) -> u8 {
        let Some((expr, _)) = self.table.pod.expr_node(expr_id) else {
            return 0;
        };
        match expr {
            ExprView::IntLit(v) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm { dst: d, imm: v });
                d
            }
            ExprView::BoolLit(b) => {
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: i32::from(b),
                });
                d
            }
            ExprView::StrLit(sym) | ExprView::ByteStrLit(sym) => {
                let sidx = self.intern_str(self.table.symbols.resolve(sym));
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadByteSlice {
                    dst: d,
                    str_idx: sidx,
                });
                d
            }
            ExprView::SliceLen(inner) => {
                let s = self.lower_expr(inner);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLen { dst: d, src: s });
                d
            }
            ExprView::SliceIndex { base, index } => {
                let sr = self.lower_expr(base);
                let ir = self.lower_expr(index);
                let d = self.alloc_reg();
                self.insts.push(MirInst::SliceLoadByte {
                    dst: d,
                    slice: sr,
                    index: ir,
                });
                d
            }
            ExprView::EnumInit {
                enum_name, variant, ..
            } => {
                let discr = self
                    .find_enum_by_name(enum_name)
                    .and_then(|(_, edef)| edef.variants.iter().find(|v| v.name == variant))
                    .map(|v| v.discriminant)
                    .unwrap_or(0);
                let d = self.alloc_reg();
                self.insts.push(MirInst::LoadImm {
                    dst: d,
                    imm: discr,
                });
                d
            }
            ExprView::Match {
                scrutinee,
                arm_start,
                arm_count,
            } => self.lower_match(scrutinee, arm_start, arm_count),
            ExprView::Var(s) | ExprView::Borrow { target: s, .. } => {
                self.var_regs.get(&s).copied().unwrap_or(0)
            }
            ExprView::BorrowField { base, field, .. } => {
                if let Some(&(bslot, sty)) = self.agg_vars.get(&base) {
                    let fslot = self.resolve_field_slot(sty, field);
                    let d = self.alloc_reg();
                    self.insts.push(MirInst::StackLoad {
                        dst: d,
                        base_slot: bslot + fslot,
                        index_reg: 0,
                        has_index: false,
                    });
                    d
                } else {
                    0
                }
            }
            ExprView::Deref(t) => {
                if let Some((ExprView::Var(sym), _)) = self.table.pod.expr_node(t) {
                    match self.ptr_origins.get(&sym).copied() {
                        Some(PtrOrigin::AggSlot(slot)) => {
                            let d = self.alloc_reg();
                            self.insts.push(MirInst::StackLoad {
                                dst: d,
                                base_slot: slot,
                                index_reg: 0,
                                has_index: false,
                            });
                            return d;
                        }
                        Some(PtrOrigin::VReg(r)) => return r,
                        None => {}
                    }
                }
                self.lower_expr(t)
            }
            ExprView::FieldAccess { base, field } => {
                if let Some((ExprView::Var(bsym), _)) = self.table.pod.expr_node(base) {
                    if let Some(&(bslot, sty)) = self.agg_vars.get(&bsym) {
                        let fslot = self.resolve_field_slot(sty, field);
                        let d = self.alloc_reg();
                        self.insts.push(MirInst::StackLoad {
                            dst: d,
                            base_slot: bslot + fslot,
                            index_reg: 0,
                            has_index: false,
                        });
                        return d;
                    }
                }
                self.lower_expr(base)
            }
            ExprView::ArrayIndex { base, index } => {
                let ir = self.lower_expr(index);
                let bslot = self.agg_vars.get(&base).map(|&(s, _)| s).unwrap_or(0);
                let d = self.alloc_reg();
                self.insts.push(MirInst::StackLoad {
                    dst: d,
                    base_slot: bslot,
                    index_reg: ir,
                    has_index: true,
                });
                d
            }
            ExprView::Binary { op, lhs, rhs } => {
                let lr = self.lower_expr(lhs);
                let rr = self.lower_expr(rhs);
                let d = self.alloc_reg();
                self.insts.push(MirInst::BinOp {
                    op,
                    dst: d,
                    lhs: lr,
                    rhs: rr,
                });
                d
            }
            ExprView::Call {
                callee,
                list_start,
                arg_count,
            } => {
                let exprs = self.table.pod.expr_list(list_start, arg_count).to_vec();
                let callee_name = self.table.symbols.resolve(callee);
                if let Some(sys_dst) = self.try_lower_sys_intrinsic(callee_name, &exprs) {
                    return sys_dst;
                }
                if let Some(f) = self.table.functions.iter().find(|f| f.name == callee) {
                    let takes_first_agg = f.receiver_struct.is_some()
                        || f.params
                            .first()
                            .map(|&(_, pty)| {
                                matches!(pty.classify(), TypeKind::Struct(_) | TypeKind::Enum(_))
                            })
                            .unwrap_or(false);
                    if takes_first_agg && !exprs.is_empty() && self.inline_ret_stack.len() < 8 {
                        if let Some((ExprView::Var(bsym), _)) = self.table.pod.expr_node(exprs[0])
                        {
                            if let Some(&(bslot, bty)) = self.agg_vars.get(&bsym) {
                                return self.lower_inline_fn_call(
                                    f,
                                    Some((bslot, bty)),
                                    &exprs[1..],
                                    None,
                                );
                            }
                        }
                    }
                }
                let cnt = exprs.len().min(4);
                let mut args = [0u8; 4];
                for i in 0..cnt {
                    args[i] = self.lower_expr(exprs[i]);
                }
                let callee_idx = self.intern_callee(callee_name);
                let d = self.alloc_reg();
                self.insts.push(MirInst::Call {
                    dst: d,
                    callee_idx,
                    args,
                    arg_count: cnt as u8,
                });
                d
            }
            ExprView::If {
                cond,
                then_expr,
                else_expr,
                has_else,
            } => {
                let d = self.alloc_reg();
                let le = self.alloc_label();
                let ld = self.alloc_label();
                let cr = self.lower_expr(cond);
                self.insts.push(MirInst::JumpIfZero {
                    cond_reg: cr,
                    target_label: if has_else { le } else { ld },
                });
                let tr = self.lower_expr(then_expr);
                self.insts.push(MirInst::MoveReg { dst: d, src: tr });
                if has_else && else_expr != ExprId::NONE {
                    self.insts.push(MirInst::Jump(ld));
                    self.insts.push(MirInst::Label(le));
                    let er = self.lower_expr(else_expr);
                    self.insts.push(MirInst::MoveReg { dst: d, src: er });
                }
                self.insts.push(MirInst::Label(ld));
                d
            }
            _ => 0,
        }
    }
}

pub struct MirLowerer;

impl MirLowerer {
    /// Lowers a single `AstTable` module at the requested `OptLevel`.
    pub fn lower_module(table: &AstTable, opt: OptLevel) -> MirModule {
        Self::lower_module_with_prefix(table, None, opt)
    }

    /// Lowers a module with an optional namespace prefix (used for separate per-module compilation in DAG builds).
    pub fn lower_module_with_prefix(
        table: &AstTable,
        module_prefix: Option<&str>,
        opt: OptLevel,
    ) -> MirModule {
        let mut functions = Vec::with_capacity(table.functions.len());
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (idx, func) in table.functions.iter().enumerate() {
            let raw_name = table.symbols.resolve(func.name);
            if raw_name == "main" {
                entry_index = idx;
            }
            let mf = FnLowerer::compile(table, module_prefix, func, TypeId::I32, opt);
            sym_to_fn.insert(func.name, idx);
            name_to_fn.insert(mf.symbol_name.clone(), idx);
            functions.push(mf);
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
        };
        if opt == OptLevel::O2 {
            ctfe_inline::optimize_mir_module(&mut module);
        }
        module
    }

    /// Lowers a multi-module DAG program into a unified `MirModule`.
    pub fn lower_program(
        entry_module: &str,
        modules: &[(String, AstTable)],
        opt: OptLevel,
    ) -> MirModule {
        let mut functions = Vec::new();
        let mut sym_to_fn = HashMap::new();
        let mut name_to_fn = HashMap::new();
        let mut entry_index = 0usize;

        for (mod_name, table) in modules {
            let is_entry = mod_name == entry_module;
            let prefix = if is_entry {
                None
            } else {
                Some(mod_name.as_str())
            };
            for func in &table.functions {
                let raw_name = table.symbols.resolve(func.name);
                let idx = functions.len();
                if is_entry && raw_name == "main" {
                    entry_index = idx;
                }
                let mf = FnLowerer::compile(table, prefix, func, TypeId::I32, opt);
                if is_entry {
                    sym_to_fn.insert(func.name, idx);
                }
                name_to_fn.insert(mf.symbol_name.clone(), idx);
                functions.push(mf);
            }
        }

        let mut module = MirModule {
            functions,
            entry_index,
            sym_to_fn,
            name_to_fn,
        };
        if opt == OptLevel::O2 {
            ctfe_inline::optimize_mir_module(&mut module);
        }
        module
    }

    pub fn lower_function(
        table: &AstTable,
        func: &FunctionDef,
        concrete_ty: TypeId,
        opt: OptLevel,
    ) -> MirFunction {
        FnLowerer::compile(table, None, func, concrete_ty, opt)
    }
}
