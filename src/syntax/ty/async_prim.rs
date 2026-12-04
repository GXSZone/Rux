//! Zero-bloat lazy synthesis and recognition for `async`/`await` primitives:
//! `Poll<T>`, `Pin<P>`, `RawWakerVTable`, `RawWaker`, `Waker`, `Context<'a>`,
//! `noop_waker`, `trait Future`, and `block_on<F: Future>`.
//!
//! Zero-bloat invariant: nothing is emitted into `AstTable` or cold pools
//! unless the corresponding primitive or `async`/`await` syntax appears in source.

use crate::core::cold_meta::{
    AssocTypeSpec, FnColdAttr, TraitDefExt, TraitExtEntry, TraitMethodSig,
};
use crate::core::pod_ast::{
    AstTable, EnumDef, EnumVariantDef, ExprView, FnAttrFlags, FunctionDef, StmtView, TraitDef,
};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::generics::snapshot_body_tokens;
use crate::syntax::lexer::{SwarLexer, TokenKind};
use crate::syntax::state::{GenericFnTemplate, PodParser};
use crate::syntax::sugar::{ensure_builtin_enum, resolve_prelude_variant};

const PRIM_WAKER: u8 = 1 << 0;
const PRIM_CONTEXT: u8 = 1 << 1;
const PRIM_FUTURE: u8 = 1 << 2;
const PRIM_BLOCK_ON: u8 = 1 << 3;

const WAKER_PRIM_SRC: &str = r#"
struct RawWakerVTable {
    clone: fn(*const ()) -> RawWaker,
    wake: fn(*const ()),
    wake_by_ref: fn(*const ()),
    drop: fn(*const ()),
}
impl RawWakerVTable {
    fn new(
        clone: fn(*const ()) -> RawWaker,
        wake: fn(*const ()),
        wake_by_ref: fn(*const ()),
        drop: fn(*const ()),
    ) -> RawWakerVTable {
        RawWakerVTable { clone: clone, wake: wake, wake_by_ref: wake_by_ref, drop: drop }
    }
}
struct RawWaker {
    data: *const (),
    vtable: *const RawWakerVTable,
}
impl RawWaker {
    fn new(data: *const (), vtable: *const RawWakerVTable) -> RawWaker {
        RawWaker { data: data, vtable: vtable }
    }
}
struct Waker {
    data: *const (),
    vtable: *const RawWakerVTable,
}
unsafe impl Send for Waker {}
unsafe impl Sync for Waker {}
impl Waker {
    unsafe fn from_raw(waker: RawWaker) -> Waker {
        Waker { data: waker.data, vtable: waker.vtable }
    }
    fn wake(self) {
        if self.vtable != core::ptr::null::<RawWakerVTable>() {
            unsafe {
                let vt = *self.vtable;
                let f = vt.wake;
                f(self.data);
            }
        }
    }
    fn wake_by_ref(&self) {
        if self.vtable != core::ptr::null::<RawWakerVTable>() {
            unsafe {
                let vt = *self.vtable;
                let f = vt.wake_by_ref;
                f(self.data);
            }
        }
    }
    fn clone(&self) -> Waker {
        if self.vtable != core::ptr::null::<RawWakerVTable>() {
            unsafe {
                let vt = *self.vtable;
                let f = vt.clone;
                let raw = f(self.data);
                Waker::from_raw(raw)
            }
        } else {
            noop_waker()
        }
    }
}
fn noop_waker() -> Waker {
    Waker {
        data: core::ptr::null::<()>(),
        vtable: core::ptr::null::<RawWakerVTable>(),
    }
}
"#;

const CONTEXT_PRIM_SRC: &str = r#"
struct Context {
    waker: Waker,
}
unsafe impl Send for Context {}
unsafe impl Sync for Context {}
impl Context {
    fn from_waker(waker: &Waker) -> Context {
        Context {
            waker: Waker { data: waker.data, vtable: waker.vtable },
        }
    }
    fn waker(&self) -> &Waker {
        &self.waker
    }
}
"#;

const BLOCK_ON_SRC: &str = r#"
fn block_on<F: Future>(mut fut: F) -> F::Output {
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    loop {
        let pinned = unsafe { Pin::new_unchecked(&mut fut) };
        match F::poll(pinned, &mut cx) {
            Poll::Ready(val) => { return val; }
            Poll::Pending => {}
        }
    }
}
"#;

pub(in crate::syntax) fn strip_async_std_prefix(path: &str) -> &str {
    path.strip_prefix("core::task::")
        .or_else(|| path.strip_prefix("std::task::"))
        .or_else(|| path.strip_prefix("task::"))
        .or_else(|| path.strip_prefix("core::pin::"))
        .or_else(|| path.strip_prefix("std::pin::"))
        .or_else(|| path.strip_prefix("pin::"))
        .or_else(|| path.strip_prefix("core::future::"))
        .or_else(|| path.strip_prefix("std::future::"))
        .or_else(|| path.strip_prefix("future::"))
        .unwrap_or(path)
}

fn ensure_builtin_poll_enum(table: &mut AstTable) -> usize {
    let sym = table.symbols.intern("Poll");
    if let Some(idx) = table.enums.iter().position(|e| e.name == sym) {
        return idx;
    }
    let zsp = Span::new(0, 0);
    let ready_s = table.symbols.intern("Ready");
    let pending_s = table.symbols.intern("Pending");
    let idx = table.enums.len();
    table.enums.push(EnumDef {
        name: sym,
        name_span: zsp,
        variants: vec![
            EnumVariantDef {
                name: ready_s,
                name_span: zsp,
                discriminant: 0,
                payload_types: vec![TypeId::I32],
                span: zsp,
            },
            EnumVariantDef {
                name: pending_s,
                name_span: zsp,
                discriminant: 1,
                payload_types: Vec::new(),
                span: zsp,
            },
        ],
        max_payload_slots: 1,
        total_slots: 2,
        span: zsp,
    });
    idx
}

impl<'a> PodParser<'a> {
    /// Lazily registers `Poll<T>` (`Ready(T) = 0`, `Pending = 1`) on first use.
    pub(in crate::syntax) fn ensure_poll_enum(&mut self, inner_ty: TypeId) -> usize {
        if inner_ty == TypeId::I32 || inner_ty == TypeId::UNKNOWN {
            return ensure_builtin_poll_enum(&mut self.table);
        }
        let name_str = format!("__Poll_{}", self.format_type_mangle(inner_ty));
        let sym = self.table.symbols.intern(&name_str);
        if let Some(idx) = self.table.enums.iter().position(|e| e.name == sym) {
            return idx;
        }
        let zsp = Span::new(0, 0);
        let ready_s = self.table.symbols.intern("Ready");
        let pending_s = self.table.symbols.intern("Pending");
        let p_slots = self.type_slots(inner_ty).max(1);
        let idx = self.table.enums.len();
        self.table.enums.push(EnumDef {
            name: sym,
            name_span: zsp,
            variants: vec![
                EnumVariantDef {
                    name: ready_s,
                    name_span: zsp,
                    discriminant: 0,
                    payload_types: vec![inner_ty],
                    span: zsp,
                },
                EnumVariantDef {
                    name: pending_s,
                    name_span: zsp,
                    discriminant: 1,
                    payload_types: Vec::new(),
                    span: zsp,
                },
            ],
            max_payload_slots: p_slots,
            total_slots: 1 + p_slots,
            span: zsp,
        });
        idx
    }

    fn parse_prim_source_block(&mut self, src: &str) {
        let hook = self.parse_mono_items;
        let mut sub = self.spawn_sub_parser(src);
        (hook)(&mut sub);
        self.absorb_sub_parser(sub);
    }

    pub(in crate::syntax) fn ensure_waker_primitives(&mut self) {
        if (self.async_prim_mask & PRIM_WAKER) != 0 {
            return;
        }
        self.async_prim_mask |= PRIM_WAKER;
        let has_user_waker = self.lookup_struct_by_name("Waker").is_some()
            && self.lookup_struct_by_name("RawWaker").is_some()
            && self.lookup_struct_by_name("RawWakerVTable").is_some();
        if has_user_waker {
            return;
        }
        let zsp = Span::new(0, 0);
        for pre_name in ["RawWakerVTable", "RawWaker"] {
            if self.lookup_struct_by_name(pre_name).is_none() {
                let sym = self.table.symbols.intern(pre_name);
                self.table.structs.push(crate::core::pod_ast::StructDef {
                    name: sym,
                    name_span: zsp,
                    fields: Vec::new(),
                    size_bytes: 0,
                    align_bytes: 1,
                    total_slots: 0,
                    is_copy: true,
                    span: zsp,
                });
            }
        }
        self.parse_prim_source_block(WAKER_PRIM_SRC);
    }

    pub(in crate::syntax) fn ensure_context_primitive(&mut self) {
        if (self.async_prim_mask & PRIM_CONTEXT) != 0 {
            return;
        }
        self.ensure_waker_primitives();
        self.async_prim_mask |= PRIM_CONTEXT;
        if self.lookup_struct_by_name("Context").is_some() {
            return;
        }
        self.parse_prim_source_block(CONTEXT_PRIM_SRC);
    }

    pub(in crate::syntax) fn ensure_future_trait(&mut self) {
        if (self.async_prim_mask & PRIM_FUTURE) != 0 {
            return;
        }
        self.ensure_context_primitive();
        let _ = ensure_builtin_poll_enum(&mut self.table);
        self.async_prim_mask |= PRIM_FUTURE;

        let future_sym = self.table.symbols.intern("Future");
        let output_sym = self.table.symbols.intern("Output");
        self.known_assoc_type_names.insert("Output".to_string());
        if self
            .table
            .traits
            .iter()
            .any(|t| t.name == future_sym)
        {
            return;
        }

        let zsp = Span::new(0, 0);
        let poll_sym = self.table.symbols.intern("poll");
        let cx_sym = self.table.symbols.intern("cx");
        let ctx_ty = self
            .lookup_struct_by_name("Context")
            .map(|(i, _)| TypeId::struct_type(i as u32))
            .unwrap_or(TypeId::UNKNOWN);
        let mut_ctx_ty = TypeId::ref_of_elem(ctx_ty, BorrowKind::Mutable);
        let poll_idx = ensure_builtin_poll_enum(&mut self.table);
        let poll_ty = TypeId::enum_type(poll_idx as u32);
        let trait_idx = self.table.traits.len() as u32;
        self.table.traits.push(TraitDef {
            name: future_sym,
            name_span: zsp,
            required_methods: vec![poll_sym],
            span: zsp,
        });
        self.table.cold.register_trait_ext(TraitExtEntry::Trait(TraitDefExt {
            trait_idx,
            name: future_sym,
            generic_params: Vec::new(),
            super_traits: Vec::new(),
            where_clauses: Vec::new(),
            assoc_types: vec![AssocTypeSpec {
                name: output_sym,
                generic_params: Vec::new(),
                bounds: Vec::new(),
                where_clauses: Vec::new(),
                default_ty: None,
                assigned_ty: None,
                span: zsp,
            }],
            methods: vec![TraitMethodSig {
                name: poll_sym,
                generic_params: Vec::new(),
                param_names: vec![cx_sym],
                param_types: vec![mut_ctx_ty],
                return_ty: poll_ty,
                where_clauses: Vec::new(),
                receiver_borrow: Some(BorrowKind::Mutable),
                takes_self_value: false,
                is_unsafe: false,
                default_body_tokens: None,
                span: zsp,
            }],
            is_unsafe: false,
            is_auto: false,
            span: zsp,
        }));
    }

    pub(in crate::syntax) fn ensure_async_primitives(&mut self) {
        self.ensure_future_trait();
    }

    pub(in crate::syntax) fn ensure_block_on_template(&mut self) {
        if (self.async_prim_mask & PRIM_BLOCK_ON) != 0 {
            return;
        }
        self.ensure_async_primitives();
        self.async_prim_mask |= PRIM_BLOCK_ON;
        if self.generic_fn_templates.contains_key("block_on")
            || self
                .table
                .functions
                .iter()
                .any(|f| self.table.symbols.resolve(f.name) == "block_on")
        {
            return;
        }
        let tokens = SwarLexer::tokenize(BLOCK_ON_SRC);
        let end_idx = tokens.len().saturating_sub(2);
        let fn_tokens = snapshot_body_tokens(BLOCK_ON_SRC, &tokens, None, 0, end_idx);
        self.generic_fn_templates.insert(
            "block_on".to_string(),
            GenericFnTemplate {
                name: "block_on".to_string(),
                mod_prefix: None,
                impl_struct: None,
                is_cfg_test: false,
                is_async: false,
                is_unsafe: false,
                inline_hint: crate::core::cold_meta::InlineHint::None,
                is_cold: false,
                is_intrinsic: false,
                type_params: vec!["F".to_string()],
                param_type_tokens: vec![vec![(true, "F".to_string())]],
                fn_tokens,
            },
        );
    }

    pub(in crate::syntax) fn ensure_async_prim_for_path(&mut self, joined: &str) {
        let short = strip_async_std_prefix(joined);
        let head = short.split("::").next().unwrap_or(short);
        match head {
            "Poll" => {
                let _ = ensure_builtin_poll_enum(&mut self.table);
            }
            "RawWakerVTable" | "RawWaker" | "Waker" | "noop_waker" => {
                self.ensure_waker_primitives();
            }
            "Context" => {
                self.ensure_context_primitive();
            }
            "Future" => {
                self.ensure_future_trait();
            }
            "block_on" => {
                self.ensure_block_on_template();
            }
            _ => {}
        }
    }

    /// Resolves lazily registered async primitive structs (`Context`, `Waker`, `RawWaker`,
    /// `RawWakerVTable`) or concrete `__AsyncState_N` types by name.
    pub(in crate::syntax) fn resolve_async_struct_or_machine(
        &mut self,
        raw_ty: &str,
    ) -> Option<(TypeId, Option<BorrowKind>)> {
        let short = strip_async_std_prefix(raw_ty);
        if short == "Context" {
            self.ensure_context_primitive();
            return self
                .lookup_struct_by_name("Context")
                .map(|(i, _)| (TypeId::struct_type(i as u32), None));
        }
        if matches!(short, "Waker" | "RawWaker" | "RawWakerVTable") {
            self.ensure_waker_primitives();
            return self
                .lookup_struct_by_name(short)
                .map(|(i, _)| (TypeId::struct_type(i as u32), None));
        }
        if let Some(&midx) = self.async_machine_by_name.get(raw_ty) {
            return Some((TypeId::future_sm(midx), None));
        }
        None
    }

    pub(in crate::syntax) fn ensure_pin_new_unchecked_fn(
        &mut self,
        ptr_ty: TypeId,
        sp: Span,
    ) -> SymbolId {
        let fn_name = format!("__pin_new_unchecked_{}", self.format_type_mangle(ptr_ty));
        let fn_sym = self.table.symbols.intern(&fn_name);
        if self.table.functions.iter().any(|f| f.name == fn_sym) {
            return fn_sym;
        }
        let ptr_sym = self.table.symbols.intern("pointer");
        let pin_ty = TypeId::pin_ty(ptr_ty);
        let ptr_var = self.table.pod.push_expr(ExprView::Var(ptr_sym), sp);
        let trans = self.table.pod.push_expr(
            ExprView::Transmute {
                expr: ptr_var,
                target_ty: pin_ty,
            },
            sp,
        );
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&[(StmtView::Return(trans), sp)]);
        let fn_idx = self.table.functions.len();
        self.table.functions.push(FunctionDef {
            name: fn_sym,
            name_span: sp,
            params: vec![(ptr_sym, ptr_ty)],
            return_ty: pin_ty,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: sp,
        });
        self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
        self.table.set_fn_attrs(fn_idx, FnAttrFlags::default());
        self.table.set_fn_param_borrows(fn_idx, vec![ptr_ty.borrow_kind()]);
        self.table.set_fn_param_muts(
            fn_idx,
            vec![ptr_ty.borrow_kind() == Some(BorrowKind::Mutable)],
        );
        self.table.set_fn_ret_borrow(fn_idx, None);
        fn_sym
    }

    pub(in crate::syntax) fn ensure_pin_get_unchecked_mut_fn(
        &mut self,
        pin_ty: TypeId,
        sp: Span,
    ) -> SymbolId {
        let inner_ptr_ty = pin_ty.pin_inner_ty().unwrap_or(TypeId::MUT_REF_I32);
        let fn_name = format!("__pin_get_unchecked_mut_{}", self.format_type_mangle(inner_ptr_ty));
        let fn_sym = self.table.symbols.intern(&fn_name);
        if self.table.functions.iter().any(|f| f.name == fn_sym) {
            return fn_sym;
        }
        let self_sym = self.table.symbols.intern("self");
        let self_var = self.table.pod.push_expr(ExprView::Var(self_sym), sp);
        let trans = self.table.pod.push_expr(
            ExprView::Transmute {
                expr: self_var,
                target_ty: inner_ptr_ty,
            },
            sp,
        );
        let (stmt_start, stmt_len) = self.table.pod.push_stmts(&[(StmtView::Return(trans), sp)]);
        let ret_borrow = inner_ptr_ty.borrow_kind();
        let ret_ty = if ret_borrow.is_some()
            && inner_ptr_ty.is_explicit_ref()
            && !inner_ptr_ty.is_dyn_fat_ptr()
            && !matches!(inner_ptr_ty, TypeId::REF_I32 | TypeId::MUT_REF_I32)
        {
            inner_ptr_ty.strip_one_ref()
        } else {
            inner_ptr_ty
        };
        let fn_idx = self.table.functions.len();
        self.table.functions.push(FunctionDef {
            name: fn_sym,
            name_span: sp,
            params: vec![(self_sym, pin_ty)],
            return_ty: ret_ty,
            is_generic: false,
            receiver_struct: None,
            receiver_borrow: None,
            self_read_mask: 0,
            self_write_mask: 0,
            stmt_start,
            stmt_len,
            span: sp,
        });
        self.table.cold.set_fn_attr(fn_idx, FnColdAttr::Unsafe(true));
        self.table.set_fn_attrs(fn_idx, FnAttrFlags::default());
        self.table.set_fn_param_borrows(fn_idx, vec![None]);
        self.table.set_fn_param_muts(fn_idx, vec![false]);
        self.table.set_fn_ret_borrow(fn_idx, ret_borrow);
        fn_sym
    }

    fn normalize_raw_waker_vtable_arg(&mut self, eid: ExprId, sp: Span) -> ExprId {
        match self.table.pod.expr_node(eid).map(|(v, _)| v) {
            Some(ExprView::UnsafeBlock(inner)) => {
                let norm = self.normalize_raw_waker_vtable_arg(inner, sp);
                if norm != inner {
                    return self.table.pod.push_expr(ExprView::UnsafeBlock(norm), sp);
                }
            }
            Some(ExprView::Block {
                stmt_start,
                stmt_len: 0,
                tail,
            }) if tail != ExprId::NONE => {
                let norm = self.normalize_raw_waker_vtable_arg(tail, sp);
                if norm != tail {
                    return self.table.pod.push_expr(
                        ExprView::Block {
                            stmt_start,
                            stmt_len: 0,
                            tail: norm,
                        },
                        sp,
                    );
                }
            }
            Some(ExprView::Deref(ptr_expr)) => {
                let inner_ty = self
                    .resolve_expr_type(eid)
                    .unwrap_or(TypeId::UNKNOWN);
                if inner_ty != TypeId::UNKNOWN {
                    return self.table.pod.push_expr(
                        ExprView::Cast {
                            expr: ptr_expr,
                            ty: TypeId::raw_ptr_of(inner_ty, false),
                        },
                        sp,
                    );
                }
                return ptr_expr;
            }
            _ => {}
        }
        if let Some(vt_ty) = self.resolve_elem_expr_type_preserving_borrow(eid) {
            if vt_ty.borrow_kind().is_some() {
                let ptr_ty = TypeId::raw_ptr_of(vt_ty.strip_one_ref(), false);
                return self.table.pod.push_expr(
                    ExprView::Cast {
                        expr: eid,
                        ty: ptr_ty,
                    },
                    sp,
                );
            }
        }
        eid
    }

    pub(in crate::syntax) fn try_lower_async_primitive_path_call(
        &mut self,
        joined: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        let short = strip_async_std_prefix(joined);
        if short == "RawWaker::new" && args.len() == 2 {
            let arg1 = self.normalize_raw_waker_vtable_arg(args[1], sp);
            let callee = self.table.symbols.intern("RawWaker::new");
            let (list_start, arg_count) = self.table.pod.push_expr_list(&[args[0], arg1]);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                sp,
            ));
        }
        if short == "Future::poll" && !args.is_empty() {
            if let Some(pin_ty) = self.resolve_elem_expr_type_preserving_borrow(args[0]) {
                if let Some(call) = self.lower_pin_poll_call(args[0], pin_ty, &args[1..], sp) {
                    return Some(call);
                }
            }
        }
        if joined != short
            && matches!(
                short,
                "RawWakerVTable::new"
                    | "Waker::from_raw"
                    | "Context::from_waker"
                    | "Pin::new"
            )
        {
            let callee = self.table.symbols.intern(short);
            let (list_start, arg_count) = self.table.pod.push_expr_list(args);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                sp,
            ));
        }
        if short == "Pin::new_unchecked" && args.len() == 1 {
            let ptr_ty = self
                .resolve_elem_expr_type_preserving_borrow(args[0])
                .unwrap_or(TypeId::MUT_REF_I32);
            let callee = self.ensure_pin_new_unchecked_fn(ptr_ty, sp);
            let (list_start, arg_count) = self.table.pod.push_expr_list(args);
            return Some(self.table.pod.push_expr(
                ExprView::Call {
                    callee,
                    list_start,
                    arg_count,
                },
                sp,
            ));
        }
        None
    }

    fn lower_pin_poll_call(
        &mut self,
        pin_expr: ExprId,
        pin_ty: TypeId,
        rest_args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if !pin_ty.is_pin() {
            return None;
        }
        let inner_ptr_ty = pin_ty.pin_inner_ty().unwrap_or(TypeId::UNKNOWN);
        let target_ty = inner_ptr_ty.strip_ref();
        if let Some(midx) = target_ty.future_sm_idx() {
            if let Some(poll_sym) = self
                .table
                .cold
                .async_machine_meta(midx)
                .map(|m| m.poll_fn_name)
            {
                let mut full = Vec::with_capacity(1 + rest_args.len());
                full.push(pin_expr);
                full.extend_from_slice(rest_args);
                let (list_start, arg_count) = self.table.pod.push_expr_list(&full);
                return Some(self.table.pod.push_expr(
                    ExprView::Call {
                        callee: poll_sym,
                        list_start,
                        arg_count,
                    },
                    sp,
                ));
            }
        }
        if let crate::core::TypeKind::Struct(sidx) = target_ty.classify() {
            if let Some(sd) = self.table.structs.get(sidx) {
                let poll_name = format!("{}::poll", self.table.symbols.resolve(sd.name));
                return Some(self.push_recv_call(&poll_name, pin_expr, rest_args, sp));
            }
        }
        None
    }

    pub(in crate::syntax) fn try_lower_async_primitive_method_call(
        &mut self,
        expr: ExprId,
        recv_ty: TypeId,
        mname: &str,
        args: &[ExprId],
        sp: Span,
    ) -> Option<ExprId> {
        if recv_ty.is_pin() {
            if mname == "get_unchecked_mut" && args.is_empty() {
                let callee = self.ensure_pin_get_unchecked_mut_fn(recv_ty, sp);
                let (list_start, arg_count) = self.table.pod.push_expr_list(&[expr]);
                return Some(self.table.pod.push_expr(
                    ExprView::Call {
                        callee,
                        list_start,
                        arg_count,
                    },
                    sp,
                ));
            }
            if mname == "poll" {
                if let Some(call) = self.lower_pin_poll_call(expr, recv_ty, args, sp) {
                    return Some(call);
                }
            }
        }
        let base = recv_ty.strip_ref();
        if let crate::core::TypeKind::Enum(eidx) = base.classify() {
            if let Some(ed) = self.table.enums.get(eidx) {
                let ename = self.table.symbols.resolve(ed.name).to_string();
                if (ename == "Poll" || ename.starts_with("__Poll_"))
                    && matches!(mname, "is_ready" | "is_pending")
                    && args.is_empty()
                {
                    let ready_s = self.table.symbols.intern("Ready");
                    let pending_s = self.table.symbols.intern("Pending");
                    let enum_s = ed.name;
                    let dummy_b = self.fresh_synth_sym("poll_v");
                    let mut ready_b = [SymbolId::NONE; 8];
                    ready_b[0] = dummy_b;
                    let (r_val, p_val) = if mname == "is_ready" {
                        (true, false)
                    } else {
                        (false, true)
                    };
                    let arms = [
                        crate::core::pod_ast::MatchArm {
                            enum_name: enum_s,
                            variant_name: ready_s,
                            is_wildcard: false,
                            bindings: ready_b,
                            binding_count: 1,
                            body: self.table.pod.push_expr(ExprView::BoolLit(r_val), sp),
                            span: sp,
                        },
                        crate::core::pod_ast::MatchArm {
                            enum_name: enum_s,
                            variant_name: pending_s,
                            is_wildcard: false,
                            bindings: [SymbolId::NONE; 8],
                            binding_count: 0,
                            body: self.table.pod.push_expr(ExprView::BoolLit(p_val), sp),
                            span: sp,
                        },
                    ];
                    let (arm_start, arm_count) = self.table.pod.push_match_arms(&arms);
                    return Some(self.table.pod.push_expr(
                        ExprView::Match {
                            scrutinee: expr,
                            arm_start,
                            arm_count,
                        },
                        sp,
                    ));
                }
            }
        }
        None
    }

    pub(in crate::syntax) fn parse_enum_pattern(
        &mut self,
    ) -> (SymbolId, SymbolId, [SymbolId; 8], u8, u8, u8) {
        let mut enum_name = SymbolId::NONE;
        let variant_name;
        let mut bindings = [SymbolId::NONE; 8];
        let mut binding_count = 0u8;
        let mut mut_mask = 0u8;
        let mut ref_mask = 0u8;

        let (_, p_idx) = self.advance_idx();
        let raw_first = self.lex_at(p_idx).to_string();
        if self.peek().kind == TokenKind::ColonColon {
            let mut segs = vec![raw_first.clone()];
            while self.peek().kind == TokenKind::ColonColon {
                self.advance();
                let (_, v_idx) = self.expect_idx(TokenKind::Ident, "enum variant");
                segs.push(self.lex_at(v_idx).to_string());
            }
            let last_var = segs.pop().unwrap();
            let base_path = segs.join("::");
            let short_base = strip_async_std_prefix(&base_path);
            if short_base == "Option" || short_base == "Result" {
                let _ = ensure_builtin_enum(&mut self.table, short_base);
                enum_name = self.table.symbols.intern(short_base);
            } else if short_base == "Poll" {
                let _ = self.ensure_poll_enum(TypeId::I32);
                enum_name = self.table.symbols.intern("Poll");
            } else {
                enum_name = self.table.symbols.intern(&base_path);
            }
            variant_name = self.table.symbols.intern(&last_var);
        } else if let Some((e_str, v_str, _)) = resolve_prelude_variant(&raw_first) {
            let _ = ensure_builtin_enum(&mut self.table, e_str);
            enum_name = self.table.symbols.intern(e_str);
            variant_name = self.table.symbols.intern(v_str);
        } else {
            variant_name = self.table.symbols.intern(&raw_first);
        }

        if self.peek().kind == TokenKind::LParen {
            self.advance();
            while !self.is_eof() && self.peek().kind != TokenKind::RParen {
                let mut is_mut_bind = false;
                let mut is_ref_bind = false;
                loop {
                    if matches!(self.peek().kind, TokenKind::KwMut | TokenKind::Amp) {
                        if self.peek().kind == TokenKind::KwMut {
                            is_mut_bind = true;
                        }
                        self.advance();
                    } else if self.peek().kind == TokenKind::Ident && self.peek_lex() == "ref" {
                        is_ref_bind = true;
                        self.advance();
                    } else {
                        break;
                    }
                }
                let (_, b_idx) = self.expect_idx(TokenKind::Ident, "pattern binding");
                if (binding_count as usize) < bindings.len() {
                    if self.lex_at(b_idx) == "_" {
                        bindings[binding_count as usize] = SymbolId::NONE;
                    } else {
                        bindings[binding_count as usize] = self.intern_at(b_idx);
                        if is_mut_bind {
                            mut_mask |= 1u8 << binding_count;
                        }
                        if is_ref_bind {
                            ref_mask |= 1u8 << binding_count;
                        }
                    }
                    binding_count += 1;
                }
                if self.peek().kind == TokenKind::Comma {
                    self.advance();
                }
            }
            self.expect(TokenKind::RParen, "`)`");
        }
        (enum_name, variant_name, bindings, binding_count, mut_mask, ref_mask)
    }
}
