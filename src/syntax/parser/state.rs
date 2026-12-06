//! Shared parser cursor state, error list, and zero-cycle AST builder context for `rux::syntax`.

use crate::core::cold_meta::{ClosureFnKind, InlineHint, LangItem, ProcMacroKind, UnionDef};
use crate::core::ext_meta::{CfgEnv, ExtConfigOp, ExternAbi, ExternLinkLib};
use crate::core::layout::ReprSpec;
use crate::core::pod_ast::{AstTable, EnumDef, StmtView, StructDef};
use crate::core::{BorrowKind, ExprId, Span, SymbolId, TypeId};
use crate::syntax::lexer::{SwarLexer, Token, TokenKind};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub(in crate::syntax) struct ImplTargetContext {
    pub(in crate::syntax) struct_idx: Option<usize>,
    pub(in crate::syntax) target_ty: TypeId,
    pub(in crate::syntax) target_name: String,
    pub(in crate::syntax) trait_name: Option<String>,
    pub(in crate::syntax) trait_args: Vec<TypeId>,
    pub(in crate::syntax) assoc_type_srcs: HashMap<String, String>,
    pub(in crate::syntax) assoc_type_params: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct TraitDefaultMethodTemplate {
    pub(in crate::syntax) trait_type_params: Vec<String>,
    pub(in crate::syntax) method_type_params: Vec<String>,
    pub(in crate::syntax) is_unsafe: bool,
    pub(in crate::syntax) fn_tokens: Vec<(bool, String)>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct TraitTemplateEntry {
    pub(in crate::syntax) assoc_default_srcs: HashMap<String, String>,
    pub(in crate::syntax) default_methods: HashMap<String, TraitDefaultMethodTemplate>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct TraitImplDefaultCandidate {
    pub(in crate::syntax) trait_name: String,
    pub(in crate::syntax) target_src: String,
    pub(in crate::syntax) target_prefix: String,
    pub(in crate::syntax) target_ty: TypeId,
    pub(in crate::syntax) trait_type_args: Vec<String>,
    pub(in crate::syntax) assoc_type_srcs: HashMap<String, String>,
    pub(in crate::syntax) overridden_methods: HashSet<String>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct GenericFnTemplate {
    pub(in crate::syntax) name: String,
    pub(in crate::syntax) mod_prefix: Option<String>,
    pub(in crate::syntax) impl_struct: Option<(Option<usize>, TypeId, String)>,
    pub(in crate::syntax) is_cfg_test: bool,
    pub(in crate::syntax) is_async: bool,
    pub(in crate::syntax) is_unsafe: bool,
    pub(in crate::syntax) inline_hint: InlineHint,
    pub(in crate::syntax) is_cold: bool,
    pub(in crate::syntax) is_intrinsic: bool,
    pub(in crate::syntax) type_params: Vec<String>,
    pub(in crate::syntax) param_type_tokens: Vec<Vec<(bool, String)>>,
    pub(in crate::syntax) fn_tokens: Vec<(bool, String)>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct GenericImplTemplate {
    pub(in crate::syntax) trait_prefix: Option<String>,
    pub(in crate::syntax) impl_type_params: Vec<String>,
    pub(in crate::syntax) body_tokens: Vec<(bool, String)>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct GenericTemplate {
    pub(in crate::syntax) name: String,
    pub(in crate::syntax) is_copy: bool,
    pub(in crate::syntax) is_enum: bool,
    pub(in crate::syntax) type_params: Vec<String>,
    pub(in crate::syntax) body_tokens: Vec<(bool, String)>,
    pub(in crate::syntax) impl_blocks: Vec<GenericImplTemplate>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct ClosureBinding {
    pub(in crate::syntax) fn_name: String,
    pub(in crate::syntax) env_struct_idx: Option<usize>,
    pub(in crate::syntax) closure_idx: u32,
    pub(in crate::syntax) fn_ptr_adapter: Option<String>,
}

#[derive(Debug, Clone)]
pub(in crate::syntax) struct PendingForIterChain {
    pub(in crate::syntax) coll_expr: ExprId,
    pub(in crate::syntax) elem_ty: TypeId,
    pub(in crate::syntax) enum_idx_sym: Option<SymbolId>,
    pub(in crate::syntax) stages_raw: Vec<(u8, SymbolId, ExprId, TypeId)>,
    pub(in crate::syntax) is_slice: bool,
    pub(in crate::syntax) array_len: Option<u32>,
    pub(in crate::syntax) chunks_size: Option<ExprId>,
    pub(in crate::syntax) zip_rhs: Option<ExprId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(in crate::syntax) struct ParsedAttrFlags {
    pub(in crate::syntax) derive_copy: bool,
    pub(in crate::syntax) is_test: bool,
    pub(in crate::syntax) is_cfg_test: bool,
    pub(in crate::syntax) cfg_disabled: bool,
    pub(in crate::syntax) is_cold: bool,
    pub(in crate::syntax) is_intrinsic: bool,
    pub(in crate::syntax) inline_hint: InlineHint,
    pub(in crate::syntax) lang_item: Option<LangItem>,
    pub(in crate::syntax) repr: Option<ReprSpec>,
    pub(in crate::syntax) proc_macro_kind: Option<ProcMacroKind>,
    pub(in crate::syntax) proc_macro_derive_name: Option<String>,
    pub(in crate::syntax) proc_macro_helper_attrs: Vec<String>,
    pub(in crate::syntax) no_mangle: bool,
    pub(in crate::syntax) export_name: Option<String>,
    pub(in crate::syntax) link_name: Option<String>,
    pub(in crate::syntax) link_section: Option<String>,
    pub(in crate::syntax) link_libs: Vec<ExternLinkLib>,
    pub(in crate::syntax) mod_path: Option<String>,
}

impl ParsedAttrFlags {
    pub(in crate::syntax) fn merge_from(&mut self, other: Self, errors: &mut Vec<ParseError>, span: Span) {
        self.derive_copy |= other.derive_copy;
        self.is_test |= other.is_test;
        self.is_cfg_test |= other.is_cfg_test;
        self.cfg_disabled |= other.cfg_disabled;
        self.is_cold |= other.is_cold;
        self.is_intrinsic |= other.is_intrinsic;
        self.no_mangle |= other.no_mangle;
        if other.inline_hint != InlineHint::None {
            self.inline_hint = other.inline_hint;
        }
        if other.lang_item.is_some() {
            self.lang_item = other.lang_item;
        }
        if other.proc_macro_kind.is_some() {
            self.proc_macro_kind = other.proc_macro_kind;
        }
        if other.proc_macro_derive_name.is_some() {
            self.proc_macro_derive_name = other.proc_macro_derive_name;
        }
        if !other.proc_macro_helper_attrs.is_empty() {
            self.proc_macro_helper_attrs.extend(other.proc_macro_helper_attrs);
        }
        if other.export_name.is_some() {
            self.export_name = other.export_name;
        }
        if other.link_name.is_some() {
            self.link_name = other.link_name;
        }
        if other.link_section.is_some() {
            self.link_section = other.link_section;
        }
        if !other.link_libs.is_empty() {
            self.link_libs.extend(other.link_libs);
        }
        if other.mod_path.is_some() {
            self.mod_path = other.mod_path;
        }
        if let Some(repr) = other.repr {
            match self.repr {
                Some(ref mut existing) => {
                    if let Err(msg) = existing.merge(repr) {
                        errors.push(ParseError { message: msg, span });
                    }
                }
                None => self.repr = Some(repr),
            }
        }
    }
}

#[derive(Debug, Default, Clone)]
pub(in crate::syntax) struct AsyncParseCtx {
    pub(in crate::syntax) suspend_counter: u16,
    pub(in crate::syntax) await_futures: Vec<(u16, TypeId, Span)>,
}

pub struct PodParser<'a> {
    pub(in crate::syntax) source: &'a str,
    pub(in crate::syntax) tokens: Vec<Token>,
    pub(in crate::syntax) token_lexemes: Option<Vec<String>>,
    pub(in crate::syntax) cursor: usize,
    pub(in crate::syntax) table: AstTable,
    pub(in crate::syntax) errors: Vec<ParseError>,
    pub(in crate::syntax) const_values: HashMap<SymbolId, i32>,
    pub(in crate::syntax) const_int64_values: HashMap<SymbolId, (u64, TypeId)>,
    pub(in crate::syntax) const_str_values: HashMap<SymbolId, String>,
    pub(in crate::syntax) const_exprs: HashMap<SymbolId, ExprId>,
    pub(in crate::syntax) std_fn_aliases: HashMap<String, &'static str>,
    pub(in crate::syntax) use_aliases: HashMap<String, String>,
    pub(in crate::syntax) pub_reexports: HashMap<String, String>,
    pub(in crate::syntax) inline_mods: HashSet<String>,
    pub(in crate::syntax) mod_stack: Vec<String>,
    pub(in crate::syntax) in_cfg_test_mod: bool,
    pub(in crate::syntax) mod_local_fns: HashMap<String, String>,
    pub(in crate::syntax) mod_local_structs: HashMap<String, usize>,
    pub(in crate::syntax) mod_local_enums: HashMap<String, usize>,
    pub(in crate::syntax) mod_local_unions: HashMap<String, usize>,
    pub(in crate::syntax) current_impl: Option<ImplTargetContext>,
    pub(in crate::syntax) current_trait_ctx: Option<(SymbolId, String)>,
    pub(in crate::syntax) in_return_type_pos: bool,
    pub(in crate::syntax) current_return_ty: TypeId,
    pub(in crate::syntax) slice_vars: HashSet<SymbolId>,
    pub(in crate::syntax) str_vars: HashSet<SymbolId>,
    pub(in crate::syntax) array_vars: HashMap<SymbolId, u32>,
    pub(in crate::syntax) vec_vars: HashMap<SymbolId, TypeId>,
    pub(in crate::syntax) untyped_vec_vars: HashSet<SymbolId>,
    pub(in crate::syntax) untyped_set_vars: HashSet<SymbolId>,
    pub(in crate::syntax) untyped_vec_links: HashMap<SymbolId, (ExprId, Vec<SymbolId>)>,
    pub(in crate::syntax) untyped_push_links: HashMap<SymbolId, Vec<(ExprId, Vec<SymbolId>)>>,
    pub(in crate::syntax) inferred_let_vars: HashSet<SymbolId>,
    pub(in crate::syntax) map_vars: HashMap<SymbolId, (TypeId, TypeId)>,
    pub(in crate::syntax) string_vars: HashSet<SymbolId>,
    pub(in crate::syntax) bytes_alias_str: HashMap<SymbolId, SymbolId>,
    pub(in crate::syntax) result_vars: HashSet<SymbolId>,
    pub(in crate::syntax) local_structs: HashMap<SymbolId, usize>,
    pub(in crate::syntax) local_enums: HashMap<SymbolId, usize>,
    pub(in crate::syntax) local_unions: HashMap<SymbolId, usize>,
    pub(in crate::syntax) ref_params: HashSet<SymbolId>,
    pub(in crate::syntax) ref_param_kinds: HashMap<SymbolId, BorrowKind>,
    pub(in crate::syntax) generic_templates: HashMap<String, GenericTemplate>,
    pub(in crate::syntax) generic_fn_templates: HashMap<String, GenericFnTemplate>,
    pub(in crate::syntax) precollected_fn_sigs: HashMap<SymbolId, TypeId>,
    pub(in crate::syntax) precollected_fn_params: HashMap<SymbolId, Vec<TypeId>>,
    pub(in crate::syntax) precollected_struct_fields: HashMap<(usize, SymbolId), TypeId>,
    pub(in crate::syntax) type_aliases: HashMap<String, TypeId>,
    pub(in crate::syntax) monomorphized_types: HashSet<String>,
    pub(in crate::syntax) monomorphized_fns: HashSet<String>,
    pub(in crate::syntax) monomorphized_origins: HashMap<String, (String, Vec<String>)>,
    pub(in crate::syntax) trait_templates: HashMap<String, TraitTemplateEntry>,
    pub(in crate::syntax) trait_impl_candidates: Vec<TraitImplDefaultCandidate>,
    pub(in crate::syntax) monomorphized_trait_methods: HashSet<String>,
    pub(in crate::syntax) known_assoc_type_names: HashSet<String>,
    pub(in crate::syntax) active_generic_params: HashSet<String>,
    pub(in crate::syntax) current_fn_name: Option<SymbolId>,
    pub(in crate::syntax) current_fn_params: Vec<(SymbolId, TypeId)>,
    pub(in crate::syntax) expected_struct_name: Option<String>,
    pub(in crate::syntax) expected_float_ty: Option<TypeId>,
    pub(in crate::syntax) expected_int_ty: Option<TypeId>,
    pub(in crate::syntax) expected_atomic_ty: Option<TypeId>,
    pub(in crate::syntax) expected_ptr_ty: Option<TypeId>,
    pub(in crate::syntax) expected_transmute_ty: Option<TypeId>,
    pub(in crate::syntax) unsuffixed_floats: HashMap<ExprId, Span>,
    pub(in crate::syntax) unsuffixed_ints: HashSet<ExprId>,
    pub(in crate::syntax) pending_close_gt: bool,
    pub(in crate::syntax) stop_postfix_at_as: bool,
    pub(in crate::syntax) closure_vars: HashMap<SymbolId, ClosureBinding>,
    pub(in crate::syntax) last_closure_expr: Option<(ExprId, ClosureBinding)>,
    pub(in crate::syntax) scoped_scalars: HashSet<SymbolId>,
    pub(in crate::syntax) scalar_var_types: HashMap<SymbolId, TypeId>,
    pub(in crate::syntax) fn_ptr_vars: HashMap<SymbolId, TypeId>,
    pub(in crate::syntax) fn_item_ptr_types: HashMap<SymbolId, TypeId>,
    pub(in crate::syntax) tuple_lit_types: HashMap<ExprId, TypeId>,
    pub(in crate::syntax) tuple_types_by_elems: HashMap<Vec<TypeId>, TypeId>,
    pub(in crate::syntax) closure_env_by_struct: HashMap<usize, (u32, ClosureFnKind, String)>,
    pub(in crate::syntax) known_impl_assoc_srcs: HashMap<(TypeId, String), (String, Vec<String>)>,
    pub(in crate::syntax) expected_fn_sig: Option<(Vec<TypeId>, TypeId)>,
    pub(in crate::syntax) match_type_hints: HashMap<ExprId, TypeId>,
    pub(in crate::syntax) pending_stmts: Vec<(StmtView, Span)>,
    pub(in crate::syntax) in_expr_block: bool,
    pub(in crate::syntax) last_stmt_is_unsemi_expr: bool,
    pub(in crate::syntax) tail_if_meta: HashMap<(u32, u16, u16), (bool, bool)>,
    pub(in crate::syntax) allow_for_iter: bool,
    pub(in crate::syntax) pending_for_iter: Option<PendingForIterChain>,
    pub(in crate::syntax) synth_counter: u32,
    pub(in crate::syntax) synth_span_offset: u32,
    pub(in crate::syntax) used_arm_spans: HashSet<(u32, u32)>,
    pub(in crate::syntax) in_paren_args: u16,
    pub(in crate::syntax) async_prim_mask: u8,
    pub(in crate::syntax) async_machine_by_name: HashMap<String, u32>,
    pub(in crate::syntax) async_machine_by_struct: HashMap<usize, u32>,
    pub(in crate::syntax) async_scope_stack: Vec<AsyncParseCtx>,
    pub(in crate::syntax) cfg_env: CfgEnv,
    pub(in crate::syntax) has_explicit_cfg_env: bool,
    pub(in crate::syntax) disallow_unknown_struct_lit: bool,
    pub(in crate::syntax) unit_structs: HashSet<SymbolId>,
    pub(in crate::syntax) tuple_structs: HashSet<SymbolId>,
    pub(in crate::syntax) enum_variant_fields: HashMap<(SymbolId, SymbolId), Vec<SymbolId>>,
    pub(in crate::syntax) parse_mono_items: fn(&mut PodParser<'_>),
    pub(in crate::syntax) parse_stmt_block: fn(&mut PodParser<'_>) -> (Vec<(StmtView, Span)>, Span),
    pub(in crate::syntax) parse_expr_hook: fn(&mut PodParser<'_>, u8) -> ExprId,
    pub(in crate::syntax) parse_type_hook: fn(&mut PodParser<'_>) -> TypeId,
    pub(in crate::syntax) coerce_expected_hook: fn(&mut PodParser<'_>, ExprId, TypeId, Span) -> ExprId,
    pub(in crate::syntax) is_extern_block_start_hook: Option<fn(&PodParser<'_>) -> bool>,
    pub(in crate::syntax) parse_extern_block_hook: Option<fn(&mut PodParser<'_>, ParsedAttrFlags)>,
    pub(in crate::syntax) parse_optional_extern_abi_hook: Option<fn(&mut PodParser<'_>) -> ExternAbi>,
    pub(in crate::syntax) record_fn_export_meta_hook: Option<fn(&mut PodParser<'_>, usize, ExternAbi, &ParsedAttrFlags)>,
    pub(in crate::syntax) parse_stmt_vec_tail_hook: Option<fn(&mut PodParser<'_>) -> (Vec<(StmtView, Span)>, Span, bool)>,
    pub(in crate::syntax) d5_method_hook: Option<fn(&mut PodParser<'_>, ExprId, &str, &[String], &[ExprId], Span) -> Option<ExprId>>,
    pub(in crate::syntax) parse_type_with_borrow_hook: Option<fn(&mut PodParser<'_>) -> (TypeId, Option<BorrowKind>)>,
    pub(in crate::syntax) ensure_mono_hook: Option<fn(&mut PodParser<'_>, &str, &[String]) -> Option<String>>,
    pub(in crate::syntax) eval_const64_hook: Option<fn(&PodParser<'_>, ExprId) -> u64>,
}

fn default_coerce_expected_hook(
    _: &mut PodParser<'_>,
    expr: ExprId,
    _: TypeId,
    _: Span,
) -> ExprId {
    expr
}

impl<'a> PodParser<'a> {
    #[inline(always)]
    pub(in crate::syntax) const fn is_64bit_int_ty(ty: TypeId) -> bool {
        matches!(
            ty,
            TypeId::I64 | TypeId::U64 | TypeId::ISIZE | TypeId::USIZE
        )
    }

    pub(in crate::syntax) fn new(
        source: &'a str,
        tokens: Vec<Token>,
        parse_mono_items: fn(&mut PodParser<'_>),
        parse_stmt_block: fn(&mut PodParser<'_>) -> (Vec<(StmtView, Span)>, Span),
        parse_expr_hook: fn(&mut PodParser<'_>, u8) -> ExprId,
        parse_type_hook: fn(&mut PodParser<'_>) -> TypeId,
    ) -> Self {
        Self {
            source,
            tokens,
            token_lexemes: None,
            cursor: 0,
            table: AstTable::default(),
            errors: Vec::new(),
            const_values: HashMap::new(),
            const_int64_values: HashMap::new(),
            const_str_values: HashMap::new(),
            const_exprs: HashMap::new(),
            std_fn_aliases: HashMap::new(),
            use_aliases: HashMap::new(),
            pub_reexports: HashMap::new(),
            inline_mods: HashSet::new(),
            mod_stack: Vec::new(),
            in_cfg_test_mod: false,
            mod_local_fns: HashMap::new(),
            mod_local_structs: HashMap::new(),
            mod_local_enums: HashMap::new(),
            mod_local_unions: HashMap::new(),
            current_impl: None,
            current_trait_ctx: None,
            in_return_type_pos: false,
            current_return_ty: TypeId::UNIT,
            slice_vars: HashSet::new(),
            str_vars: HashSet::new(),
            array_vars: HashMap::new(),
            vec_vars: HashMap::new(),
            untyped_vec_vars: HashSet::new(),
            untyped_set_vars: HashSet::new(),
            untyped_vec_links: HashMap::new(),
            untyped_push_links: HashMap::new(),
            inferred_let_vars: HashSet::new(),
            map_vars: HashMap::new(),
            string_vars: HashSet::new(),
            bytes_alias_str: HashMap::new(),
            result_vars: HashSet::new(),
            local_structs: HashMap::new(),
            local_enums: HashMap::new(),
            local_unions: HashMap::new(),
            ref_params: HashSet::new(),
            ref_param_kinds: HashMap::new(),
            generic_templates: HashMap::new(),
            generic_fn_templates: HashMap::new(),
            precollected_fn_sigs: HashMap::new(),
            precollected_fn_params: HashMap::new(),
            precollected_struct_fields: HashMap::new(),
            type_aliases: HashMap::new(),
            monomorphized_types: HashSet::new(),
            monomorphized_fns: HashSet::new(),
            monomorphized_origins: HashMap::new(),
            trait_templates: HashMap::new(),
            trait_impl_candidates: Vec::new(),
            monomorphized_trait_methods: HashSet::new(),
            known_assoc_type_names: HashSet::new(),
            active_generic_params: HashSet::new(),
            current_fn_name: None,
            current_fn_params: Vec::new(),
            expected_struct_name: None,
            expected_float_ty: None,
            expected_int_ty: None,
            expected_atomic_ty: None,
            expected_ptr_ty: None,
            expected_transmute_ty: None,
            unsuffixed_floats: HashMap::new(),
            unsuffixed_ints: HashSet::new(),
            pending_close_gt: false,
            stop_postfix_at_as: false,
            closure_vars: HashMap::new(),
            last_closure_expr: None,
            scoped_scalars: HashSet::new(),
            scalar_var_types: HashMap::new(),
            fn_ptr_vars: HashMap::new(),
            fn_item_ptr_types: HashMap::new(),
            tuple_lit_types: HashMap::new(),
            tuple_types_by_elems: HashMap::new(),
            closure_env_by_struct: HashMap::new(),
            known_impl_assoc_srcs: HashMap::new(),
            expected_fn_sig: None,
            match_type_hints: HashMap::new(),
            pending_stmts: Vec::new(),
            in_expr_block: false,
            last_stmt_is_unsemi_expr: false,
            tail_if_meta: HashMap::new(),
            allow_for_iter: false,
            pending_for_iter: None,
            synth_counter: 0,
            synth_span_offset: 0,
            used_arm_spans: HashSet::new(),
            in_paren_args: 0,
            async_prim_mask: 0,
            async_machine_by_name: HashMap::new(),
            async_machine_by_struct: HashMap::new(),
            async_scope_stack: Vec::new(),
            cfg_env: CfgEnv::default(),
            has_explicit_cfg_env: false,
            disallow_unknown_struct_lit: false,
            unit_structs: HashSet::new(),
            tuple_structs: HashSet::new(),
            enum_variant_fields: HashMap::new(),
            parse_mono_items,
            parse_stmt_block,
            parse_expr_hook,
            parse_type_hook,
            coerce_expected_hook: default_coerce_expected_hook,
            is_extern_block_start_hook: None,
            parse_extern_block_hook: None,
            parse_optional_extern_abi_hook: None,
            record_fn_export_meta_hook: None,
            parse_stmt_vec_tail_hook: None,
            d5_method_hook: None,
            parse_type_with_borrow_hook: None,
            ensure_mono_hook: None,
            eval_const64_hook: None,
        }
    }

    pub(in crate::syntax) fn with_coerce_hook(
        mut self,
        hook: fn(&mut PodParser<'_>, ExprId, TypeId, Span) -> ExprId,
    ) -> Self {
        self.coerce_expected_hook = hook;
        self
    }

    /// Configures a target and feature `CfgEnv` for evaluating `#[cfg(...)]` and `cfg!(...)`.
    pub fn with_cfg_env(mut self, cfg_env: CfgEnv) -> Self {
        self.table
            .cold
            .pools_mut()
            .ext
            .apply_config(ExtConfigOp::SetCfgEnv(Some(cfg_env.clone())));
        self.cfg_env = cfg_env;
        self.has_explicit_cfg_env = true;
        self
    }

    pub(in crate::syntax) fn spawn_sub_parser<'s>(&mut self, sub_src: &'s str) -> PodParser<'s> {
        let tokens = SwarLexer::tokenize(sub_src);
        let hook = self.parse_mono_items;
        let stmt_hook = self.parse_stmt_block;
        let expr_hook = self.parse_expr_hook;
        let type_hook = self.parse_type_hook;
        let mut sub = PodParser::new(sub_src, tokens, hook, stmt_hook, expr_hook, type_hook);
        sub.table = std::mem::take(&mut self.table);
        sub.const_values = self.const_values.clone();
        sub.const_int64_values = self.const_int64_values.clone();
        sub.const_str_values = self.const_str_values.clone();
        sub.const_exprs = self.const_exprs.clone();
        sub.std_fn_aliases = self.std_fn_aliases.clone();
        sub.use_aliases = self.use_aliases.clone();
        sub.pub_reexports = self.pub_reexports.clone();
        sub.inline_mods = self.inline_mods.clone();
        sub.mod_stack = self.mod_stack.clone();
        sub.mod_local_fns = self.mod_local_fns.clone();
        sub.mod_local_structs = self.mod_local_structs.clone();
        sub.mod_local_enums = self.mod_local_enums.clone();
        sub.mod_local_unions = self.mod_local_unions.clone();
        sub.generic_templates = self.generic_templates.clone();
        sub.generic_fn_templates = self.generic_fn_templates.clone();
        sub.precollected_fn_sigs = self.precollected_fn_sigs.clone();
        sub.precollected_fn_params = self.precollected_fn_params.clone();
        sub.precollected_struct_fields = self.precollected_struct_fields.clone();
        sub.type_aliases = self.type_aliases.clone();
        sub.monomorphized_types = self.monomorphized_types.clone();
        sub.monomorphized_fns = self.monomorphized_fns.clone();
        sub.monomorphized_origins = self.monomorphized_origins.clone();
        sub.trait_templates = self.trait_templates.clone();
        sub.trait_impl_candidates = self.trait_impl_candidates.clone();
        sub.monomorphized_trait_methods = self.monomorphized_trait_methods.clone();
        sub.known_assoc_type_names = self.known_assoc_type_names.clone();
        sub.fn_item_ptr_types = self.fn_item_ptr_types.clone();
        sub.tuple_types_by_elems = self.tuple_types_by_elems.clone();
        sub.closure_env_by_struct = self.closure_env_by_struct.clone();
        sub.known_impl_assoc_srcs = self.known_impl_assoc_srcs.clone();
        self.synth_counter = self.synth_counter.wrapping_add(1);
        sub.synth_counter = self.synth_counter;
        sub.synth_span_offset = 0x8000_0000u32.wrapping_add(self.synth_counter.wrapping_mul(65536));
        sub.used_arm_spans = self.used_arm_spans.clone();
        sub.async_prim_mask = self.async_prim_mask;
        sub.async_machine_by_name = self.async_machine_by_name.clone();
        sub.async_machine_by_struct = self.async_machine_by_struct.clone();
        sub.cfg_env = self.cfg_env.clone();
        sub.has_explicit_cfg_env = self.has_explicit_cfg_env;
        sub.unit_structs = self.unit_structs.clone();
        sub.tuple_structs = self.tuple_structs.clone();
        sub.enum_variant_fields = self.enum_variant_fields.clone();
        sub.coerce_expected_hook = self.coerce_expected_hook;
        sub.is_extern_block_start_hook = self.is_extern_block_start_hook;
        sub.parse_extern_block_hook = self.parse_extern_block_hook;
        sub.parse_optional_extern_abi_hook = self.parse_optional_extern_abi_hook;
        sub.record_fn_export_meta_hook = self.record_fn_export_meta_hook;
        sub.parse_stmt_vec_tail_hook = self.parse_stmt_vec_tail_hook;
        sub.d5_method_hook = self.d5_method_hook;
        sub.parse_type_with_borrow_hook = self.parse_type_with_borrow_hook;
        sub.ensure_mono_hook = self.ensure_mono_hook;
        sub.eval_const64_hook = self.eval_const64_hook;
        sub
    }

    pub(in crate::syntax) fn absorb_sub_parser(&mut self, sub: PodParser<'_>) {
        self.table = sub.table;
        self.generic_templates = sub.generic_templates;
        self.generic_fn_templates = sub.generic_fn_templates;
        self.precollected_fn_sigs = sub.precollected_fn_sigs;
        self.precollected_fn_params = sub.precollected_fn_params;
        self.precollected_struct_fields = sub.precollected_struct_fields;
        self.type_aliases = sub.type_aliases;
        self.monomorphized_types = sub.monomorphized_types;
        self.monomorphized_fns = sub.monomorphized_fns;
        self.monomorphized_origins = sub.monomorphized_origins;
        self.trait_templates = sub.trait_templates;
        self.trait_impl_candidates = sub.trait_impl_candidates;
        self.monomorphized_trait_methods = sub.monomorphized_trait_methods;
        self.known_assoc_type_names = sub.known_assoc_type_names;
        self.fn_item_ptr_types = sub.fn_item_ptr_types;
        self.tuple_types_by_elems = sub.tuple_types_by_elems;
        self.closure_env_by_struct = sub.closure_env_by_struct;
        self.known_impl_assoc_srcs = sub.known_impl_assoc_srcs;
        self.synth_counter = sub.synth_counter;
        self.async_prim_mask |= sub.async_prim_mask;
        self.async_machine_by_name.extend(sub.async_machine_by_name);
        self.async_machine_by_struct.extend(sub.async_machine_by_struct);
        self.unit_structs.extend(sub.unit_structs);
        self.tuple_structs.extend(sub.tuple_structs);
        self.enum_variant_fields.extend(sub.enum_variant_fields);
        self.errors.extend(sub.errors);
    }

    pub(in crate::syntax) fn clear_fn_local_scopes(&mut self) {
        self.slice_vars.clear();
        self.str_vars.clear();
        self.array_vars.clear();
        self.vec_vars.clear();
        self.untyped_vec_vars.clear();
        self.untyped_vec_links.clear();
        self.inferred_let_vars.clear();
        self.map_vars.clear();
        self.string_vars.clear();
        self.bytes_alias_str.clear();
        self.result_vars.clear();
        self.local_structs.clear();
        self.local_enums.clear();
        self.local_unions.clear();
        self.ref_params.clear();
        self.ref_param_kinds.clear();
        self.closure_vars.clear();
        self.last_closure_expr = None;
        self.scoped_scalars.clear();
        self.scalar_var_types.clear();
        self.fn_ptr_vars.clear();
        self.tuple_lit_types.clear();
        self.expected_fn_sig = None;
        self.pending_stmts.clear();
        self.current_fn_name = None;
        self.current_fn_params.clear();
        self.expected_float_ty = None;
        self.expected_int_ty = None;
        self.expected_atomic_ty = None;
        self.expected_ptr_ty = None;
        self.expected_transmute_ty = None;
    }

    pub(in crate::syntax) fn with_token_lexemes(mut self, lexemes: Vec<String>) -> Self {
        self.token_lexemes = Some(lexemes);
        self
    }

    #[inline(always)]
    pub(in crate::syntax) fn lex_at(&self, idx: usize) -> &str {
        if let Some(ref lexs) = self.token_lexemes {
            lexs.get(idx).map(String::as_str).unwrap_or("")
        } else {
            self.tokens
                .get(idx)
                .map(|t| t.lexeme(self.source))
                .unwrap_or("")
        }
    }

    #[inline(always)]
    pub(in crate::syntax) fn peek(&self) -> Token {
        self.tokens
            .get(self.cursor)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    pub(in crate::syntax) fn peek_lex(&self) -> &str {
        self.lex_at(self.cursor)
    }

    #[inline(always)]
    pub(in crate::syntax) fn peek_n(&self, n: usize) -> Token {
        self.tokens
            .get(self.cursor + n)
            .copied()
            .unwrap_or(Token::new(TokenKind::Eof, Span::new(0, 0)))
    }

    #[inline(always)]
    pub(in crate::syntax) fn peek_n_lex(&self, n: usize) -> &str {
        self.lex_at(self.cursor + n)
    }

    #[inline(always)]
    pub(in crate::syntax) fn advance(&mut self) -> Token {
        let t = self.peek();
        if self.cursor + 1 < self.tokens.len() {
            self.cursor += 1;
        }
        t
    }

    #[inline(always)]
    pub(in crate::syntax) fn advance_idx(&mut self) -> (Token, usize) {
        let idx = self.cursor;
        let t = self.advance();
        (t, idx)
    }

    #[inline(always)]
    pub(in crate::syntax) fn parse_sub_expr(&mut self, min_prec: u8) -> ExprId {
        let hook = self.parse_expr_hook;
        hook(self, min_prec)
    }

    #[inline(always)]
    pub(in crate::syntax) fn parse_sub_type(&mut self) -> TypeId {
        let hook = self.parse_type_hook;
        hook(self)
    }

    pub(in crate::syntax) fn is_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    pub(in crate::syntax) fn expect(&mut self, expected: TokenKind, desc: &str) -> Token {
        let tok = self.peek();
        if tok.kind != expected {
            let found = self.peek_lex().to_string();
            self.errors.push(ParseError {
                message: format!("Expected {}, found `{}`", desc, found),
                span: tok.span,
            });
        }
        self.advance()
    }

    #[inline(always)]
    pub(in crate::syntax) fn is_ident_like(kind: TokenKind) -> bool {
        matches!(kind, TokenKind::Ident | TokenKind::KwUnion)
    }

    #[inline(always)]
    pub(in crate::syntax) fn expect_idx(&mut self, expected: TokenKind, desc: &str) -> (Token, usize) {
        let idx = self.cursor;
        if expected == TokenKind::Ident && Self::is_ident_like(self.peek().kind) {
            return (self.advance(), idx);
        }
        let tok = self.expect(expected, desc);
        (tok, idx)
    }

    #[inline]
    pub(in crate::syntax) fn intern_at(&mut self, idx: usize) -> SymbolId {
        if let Some(ref lexs) = self.token_lexemes {
            let s = lexs.get(idx).map(String::as_str).unwrap_or("");
            self.table.symbols.intern(s)
        } else {
            let s = self
                .tokens
                .get(idx)
                .map(|t| t.lexeme(self.source))
                .unwrap_or("");
            self.table.symbols.intern(s)
        }
    }

    pub(in crate::syntax) fn fresh_synth_sym(&mut self, prefix: &str) -> SymbolId {
        let id = self.synth_counter;
        self.synth_counter += 1;
        self.table.symbols.intern(&format!("__{}_{}", prefix, id))
    }

    #[inline(always)]
    pub(in crate::syntax) fn span_of(&self, expr: ExprId) -> Span {
        self.table
            .pod
            .expr_node(expr)
            .map(|(_, sp)| sp)
            .unwrap_or_default()
    }

    pub(in crate::syntax) fn qualify_in_mod(&self, raw: &str) -> String {
        if self.mod_stack.is_empty() {
            raw.to_string()
        } else {
            format!("{}::{}", self.mod_stack.join("::"), raw)
        }
    }

    pub(in crate::syntax) fn resolve_module_path(&self, segs: &[String]) -> Vec<String> {
        if segs.is_empty() {
            return Vec::new();
        }
        if segs[0] == "crate" {
            return segs[1..].to_vec();
        }
        if segs[0] == "self" {
            let mut out = self.mod_stack.clone();
            out.extend_from_slice(&segs[1..]);
            return out;
        }
        if segs[0] == "super" {
            let mut up = 0usize;
            while up < segs.len() && segs[up] == "super" {
                up += 1;
            }
            let keep = self.mod_stack.len().saturating_sub(up);
            let mut out = self.mod_stack[..keep].to_vec();
            out.extend_from_slice(&segs[up..]);
            return out;
        }
        if !self.mod_stack.is_empty() {
            let sub_mod = self.qualify_in_mod(&segs[0]);
            if self.inline_mods.contains(&sub_mod)
                || self.pub_reexports.contains_key(&sub_mod)
                || (segs.len() == 1
                    && (self.mod_local_structs.contains_key(&segs[0])
                        || self.mod_local_enums.contains_key(&segs[0])
                        || self.mod_local_unions.contains_key(&segs[0])
                        || self.mod_local_fns.contains_key(&segs[0])))
            {
                let mut out = self.mod_stack.clone();
                out.extend_from_slice(segs);
                return out;
            }
        }
        segs.to_vec()
    }

    pub(in crate::syntax) fn lookup_struct(&self, sym: SymbolId) -> Option<(usize, &StructDef)> {
        self.table.structs.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(in crate::syntax) fn lookup_enum(&self, sym: SymbolId) -> Option<(usize, &EnumDef)> {
        self.table.enums.iter().enumerate().find(|(_, d)| d.name == sym)
    }

    pub(in crate::syntax) fn lookup_union(&self, sym: SymbolId) -> Option<(usize, &UnionDef)> {
        let idx = self.table.cold.pools().unions.iter().position(|u| u.name == sym)?;
        self.table.cold.union_def(idx).map(|d| (idx, d))
    }

    pub(in crate::syntax) fn lookup_union_by_name(&self, name: &str) -> Option<(usize, &UnionDef)> {
        if let Some(&idx) = self.mod_local_unions.get(name) {
            return self.table.cold.union_def(idx).map(|d| (idx, d));
        }
        if let Some(aliased) = self.use_aliases.get(name) {
            if let Some(found) = (0..)
                .map_while(|i| self.table.cold.union_def(i).map(|d| (i, d)))
                .find(|(_, d)| self.table.symbols.resolve(d.name) == aliased)
            {
                return Some(found);
            }
        }
        if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(name);
            if let Some(found) = (0..)
                .map_while(|i| self.table.cold.union_def(i).map(|d| (i, d)))
                .find(|(_, d)| self.table.symbols.resolve(d.name) == qual)
            {
                return Some(found);
            }
        }
        (0..)
            .map_while(|i| self.table.cold.union_def(i).map(|d| (i, d)))
            .find(|(_, d)| self.table.symbols.resolve(d.name) == name)
    }

    pub(in crate::syntax) fn resolve_reexport_path(&self, path: &str) -> String {
        let mut cur = path.to_string();
        for _ in 0..8 {
            if let Some(target) = self.pub_reexports.get(&cur) {
                if target != &cur {
                    cur = target.clone();
                    continue;
                }
            }
            let mut replaced = false;
            let mut search_end = cur.len();
            while let Some(pos) = cur[..search_end].rfind("::") {
                let prefix = &cur[..pos];
                if let Some(target) = self.pub_reexports.get(prefix) {
                    let next = format!("{}{}", target, &cur[pos..]);
                    if next != cur {
                        cur = next;
                        replaced = true;
                        break;
                    }
                }
                search_end = pos;
            }
            if !replaced {
                break;
            }
        }
        cur
    }

    pub(in crate::syntax) fn lookup_struct_by_name(&self, name: &str) -> Option<(usize, &StructDef)> {
        if let Some(&idx) = self.mod_local_structs.get(name) {
            return self.table.structs.get(idx).map(|d| (idx, d));
        }
        if let Some(aliased) = self.use_aliases.get(name) {
            let target = self.resolve_reexport_path(aliased);
            if let Some(found) = self
                .table
                .structs
                .iter()
                .enumerate()
                .find(|(_, d)| {
                    let dn = self.table.symbols.resolve(d.name);
                    dn == aliased || dn == target
                })
            {
                return Some(found);
            }
        }
        let reexp = self.resolve_reexport_path(name);
        if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(name);
            let qual_reexp = self.resolve_reexport_path(&qual);
            if let Some(found) = self
                .table
                .structs
                .iter()
                .enumerate()
                .find(|(_, d)| {
                    let dn = self.table.symbols.resolve(d.name);
                    dn == qual || dn == qual_reexp
                })
            {
                return Some(found);
            }
        }
        self.table
            .structs
            .iter()
            .enumerate()
            .find(|(_, d)| {
                let dn = self.table.symbols.resolve(d.name);
                dn == name || dn == reexp
            })
    }

    pub(in crate::syntax) fn lookup_enum_by_name(&self, name: &str) -> Option<(usize, &EnumDef)> {
        if let Some(&idx) = self.mod_local_enums.get(name) {
            return self.table.enums.get(idx).map(|d| (idx, d));
        }
        if let Some(aliased) = self.use_aliases.get(name) {
            let target = self.resolve_reexport_path(aliased);
            if let Some(found) = self
                .table
                .enums
                .iter()
                .enumerate()
                .find(|(_, d)| {
                    let dn = self.table.symbols.resolve(d.name);
                    dn == aliased || dn == target
                })
            {
                return Some(found);
            }
        }
        let reexp = self.resolve_reexport_path(name);
        if !self.mod_stack.is_empty() {
            let qual = self.qualify_in_mod(name);
            let qual_reexp = self.resolve_reexport_path(&qual);
            if let Some(found) = self
                .table
                .enums
                .iter()
                .enumerate()
                .find(|(_, d)| {
                    let dn = self.table.symbols.resolve(d.name);
                    dn == qual || dn == qual_reexp
                })
            {
                return Some(found);
            }
        }
        self.table
            .enums
            .iter()
            .enumerate()
            .find(|(_, d)| {
                let dn = self.table.symbols.resolve(d.name);
                dn == name || dn == reexp
            })
    }


    /// Attempts to parse a lifetime token sequence (`'a`, `'static`) without consuming
    /// non-lifetime tokens.
    pub(in crate::syntax) fn try_parse_lifetime_sym(&mut self) -> Option<SymbolId> {
        let tok = self.peek();
        let lx = self.peek_lex().to_string();
        if tok.kind == TokenKind::Lifetime
            || (tok.kind == TokenKind::Ident && lx.starts_with('\'') && !lx.ends_with('\''))
        {
            self.advance();
            return Some(self.table.symbols.intern(&lx));
        }
        if matches!(tok.kind, TokenKind::IntLit(_)) && lx.starts_with('\'') && !lx.ends_with('\'') {
            let mut merged = lx;
            let mut last_end = tok.span.end;
            self.advance();
            while !self.is_eof() {
                let nxt = self.peek();
                if nxt.span.start != last_end {
                    break;
                }
                let nlx = self.peek_lex();
                if nlx.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    merged.push_str(nlx);
                    last_end = nxt.span.end;
                    self.advance();
                } else {
                    break;
                }
            }
            return Some(self.table.symbols.intern(&merged));
        }
        None
    }

    pub(in crate::syntax) fn skip_angle_args(&mut self) {
        if self.peek().kind == TokenKind::Lt {
            self.advance();
            let mut depth = 1usize;
            while !self.is_eof() && depth > 0 {
                match self.advance().kind {
                    TokenKind::Lt => depth += 1,
                    TokenKind::Gt => depth -= 1,
                    TokenKind::Shr => depth = depth.saturating_sub(2),
                    _ => {}
                }
            }
        }
    }

    pub(in crate::syntax) fn parse_type_with_borrow_by_hook(&mut self) -> (TypeId, Option<BorrowKind>) {
        if let Some(h) = self.parse_type_with_borrow_hook {
            h(self)
        } else {
            ((self.parse_type_hook)(self), None)
        }
    }

    pub(in crate::syntax) fn parse_elem_ty_by_hook(&mut self) -> TypeId {
        let (ty, bor) = self.parse_type_with_borrow_by_hook();
        if ty.is_explicit_ref() {
            return ty;
        }
        match bor {
            Some(bk) => TypeId::ref_of_elem(ty, bk),
            None => ty,
        }
    }

    pub(in crate::syntax) fn parse_type_from_str_by_hook(&mut self, type_src: &str) -> TypeId {
        let mut sub = self.spawn_sub_parser(type_src);
        sub.current_impl = self.current_impl.clone();
        sub.current_trait_ctx = self.current_trait_ctx.clone();
        sub.in_return_type_pos = self.in_return_type_pos;
        sub.active_generic_params = self.active_generic_params.clone();
        let ty = sub.parse_elem_ty_by_hook();
        self.absorb_sub_parser(sub);
        ty
    }

    pub(in crate::syntax) fn coerce_args_by_hook(&mut self, args: &mut [ExprId], expected_tys: &[TypeId]) {
        let hook = self.coerce_expected_hook;
        for (idx, &exp_ty) in expected_tys.iter().enumerate() {
            if idx >= args.len() {
                break;
            }
            if exp_ty == TypeId::UNKNOWN {
                continue;
            }
            let arg_span = self
                .table
                .pod
                .expr_node(args[idx])
                .map(|(_, s)| s)
                .unwrap_or(Span::new(0, 0));
            args[idx] = hook(self, args[idx], exp_ty, arg_span);
        }
    }
}
