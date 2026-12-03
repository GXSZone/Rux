//! Attribute parsing helpers and zero-dependency `#[derive(Serialize, Deserialize)]`
//! TokenStream synthesis bridged via `RUXTS01` for `rux::syntax::macro_exp`.

#![cfg_attr(not(test), allow(dead_code))]

use super::tt::{DelimKind, MacroError, TokenStream, TokenTree};
use crate::core::cold_meta::ProcMacroKind;
use crate::syntax::lexer::{Token, TokenKind};

#[derive(Debug, Clone)]
pub(super) struct ParsedAttrItem {
    pub(super) name: String,
    pub(super) args: Option<TokenStream>,
    pub(super) raw_attr: Vec<(TokenTree, String)>,
    pub(super) derive_names: Vec<String>,
}

pub(super) fn parse_attr_tree(stream: &TokenStream, idx: usize) -> Option<(ParsedAttrItem, usize)> {
    let Some(TokenTree::Leaf(Token { kind: TokenKind::Hash, .. }, _)) = stream.get(idx) else {
        return None;
    };
    let Some(TokenTree::Delimited {
        delim: DelimKind::Bracket,
        stream: inner,
        ..
    }) = stream.get(idx + 1)
    else {
        return None;
    };
    let mut name = String::new();
    let mut args = None;
    if let Some(TokenTree::Leaf(_, _)) = inner.get(0) {
        name = inner.lexeme_at(0).unwrap_or("").to_string();
        if let Some(TokenTree::Delimited {
            delim: DelimKind::Paren,
            stream: arg_stream,
            ..
        }) = inner.get(1)
        {
            args = Some(arg_stream.clone());
        }
    }
    let mut derive_names = Vec::new();
    if name == "derive" {
        if let Some(ref arg_stream) = args {
            for (t, lx) in arg_stream.iter_with_lexemes() {
                if let TokenTree::Leaf(tok, _) = t {
                    if tok.kind != TokenKind::Comma && !lx.is_empty() {
                        derive_names.push(lx.to_string());
                    }
                }
            }
        }
    }
    let raw_attr = vec![
        (stream.get(idx).unwrap().clone(), "#".to_string()),
        (stream.get(idx + 1).unwrap().clone(), String::new()),
    ];
    Some((
        ParsedAttrItem {
            name,
            args,
            raw_attr,
            derive_names,
        },
        idx + 2,
    ))
}

pub(super) fn parse_proc_macro_def_attr(
    attr: &ParsedAttrItem,
) -> Option<(ProcMacroKind, Option<String>, Vec<String>)> {
    match attr.name.as_str() {
        "proc_macro" => Some((ProcMacroKind::Function, None, Vec::new())),
        "proc_macro_attribute" => Some((ProcMacroKind::Attribute, None, Vec::new())),
        "proc_macro_derive" => {
            let mut derive_name = None;
            let mut helpers = Vec::new();
            if let Some(ref args) = attr.args {
                let mut i = 0usize;
                while let Some(tree) = args.get(i) {
                    let lx = args.lexeme_at(i).unwrap_or("");
                    if lx == "attributes" {
                        if let Some(TokenTree::Delimited {
                            delim: DelimKind::Paren,
                            stream: inner,
                            ..
                        }) = args.get(i + 1)
                        {
                            for (ht, hlx) in inner.iter_with_lexemes() {
                                if let TokenTree::Leaf(tok, _) = ht {
                                    if tok.kind != TokenKind::Comma && !hlx.is_empty() {
                                        helpers.push(hlx.to_string());
                                    }
                                }
                            }
                            i += 2;
                            continue;
                        }
                    } else if let TokenTree::Leaf(tok, _) = tree {
                        if tok.kind == TokenKind::Ident && derive_name.is_none() {
                            derive_name = Some(lx.to_string());
                        }
                    }
                    i += 1;
                }
            }
            Some((ProcMacroKind::Derive, derive_name, helpers))
        }
        _ => None,
    }
}

pub(super) fn find_item_end(stream: &TokenStream, start: usize) -> usize {
    let mut i = start;
    while let Some(tree) = stream.get(i) {
        match tree {
            TokenTree::Delimited {
                delim: DelimKind::Brace,
                ..
            } => return i + 1,
            TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _) => return i + 1,
            _ => i += 1,
        }
    }
    stream.len()
}

#[derive(Debug, Default, Clone)]
pub(super) struct SerdeTraitContext {
    pub(super) has_custom_serialize: bool,
    pub(super) serialize_takes_arg: bool,
    pub(super) has_custom_deserialize: bool,
    pub(super) deserialize_takes_arg: bool,
}

pub(super) fn scan_serde_traits(stream: &TokenStream, ctx: &mut SerdeTraitContext) {
    let mut i = 0usize;
    while i < stream.len() {
        if let Some(TokenTree::Delimited {
            delim: DelimKind::Brace,
            stream: inner,
            ..
        }) = stream.get(i)
        {
            scan_serde_traits(inner, ctx);
        }
        if matches!(
            stream.get(i),
            Some(TokenTree::Leaf(Token { kind: TokenKind::KwTrait, .. }, _))
        ) {
            let tname = stream.lexeme_at(i + 1).unwrap_or("");
            if tname == "Serialize" || tname == "Deserialize" {
                let end = find_item_end(stream, i);
                if let Some(TokenTree::Delimited {
                    delim: DelimKind::Brace,
                    stream: body,
                    ..
                }) = stream.get(end.saturating_sub(1))
                {
                    let takes_extra_arg = trait_first_fn_has_non_self_param(body);
                    if tname == "Serialize" {
                        ctx.has_custom_serialize = true;
                        ctx.serialize_takes_arg = takes_extra_arg;
                    } else {
                        ctx.has_custom_deserialize = true;
                        ctx.deserialize_takes_arg = takes_extra_arg;
                    }
                }
            }
        }
        i += 1;
    }
}

fn trait_first_fn_has_non_self_param(body: &TokenStream) -> bool {
    for i in 0..body.len() {
        if let Some(TokenTree::Delimited {
            delim: DelimKind::Paren,
            stream: params,
            ..
        }) = body.get(i)
        {
            let mut comma_count = 0usize;
            let mut has_self = false;
            for (pt, px) in params.iter_with_lexemes() {
                if matches!(pt, TokenTree::Leaf(Token { kind: TokenKind::Comma, .. }, _)) {
                    comma_count += 1;
                } else if px == "self" {
                    has_self = true;
                }
            }
            if has_self {
                return comma_count > 0;
            }
            return !params.is_empty();
        }
    }
    false
}

#[derive(Debug, Default, Clone)]
struct SerdeItemOpts {
    skip: bool,
    rename: Option<String>,
    rename_all: Option<String>,
}

fn extract_serde_opts(attrs: &[ParsedAttrItem]) -> SerdeItemOpts {
    let mut opts = SerdeItemOpts::default();
    for attr in attrs {
        if attr.name != "serde" {
            continue;
        }
        let Some(ref args) = attr.args else {
            continue;
        };
        let mut i = 0usize;
        while i < args.len() {
            let lx = args.lexeme_at(i).unwrap_or("");
            match lx {
                "skip" | "skip_serializing" | "skip_deserializing" => opts.skip = true,
                "rename" | "rename_all" => {
                    if matches!(
                        args.get(i + 1),
                        Some(TokenTree::Leaf(Token { kind: TokenKind::Eq, .. }, _))
                    ) {
                        if let Some(TokenTree::Leaf(
                            Token {
                                kind: TokenKind::StrLit,
                                ..
                            },
                            _,
                        )) = args.get(i + 2)
                        {
                            let raw = args.lexeme_at(i + 2).unwrap_or("");
                            let val = raw
                                .strip_prefix('"')
                                .and_then(|s| s.strip_suffix('"'))
                                .unwrap_or(raw)
                                .to_string();
                            if lx == "rename" {
                                opts.rename = Some(val);
                            } else {
                                opts.rename_all = Some(val);
                            }
                            i += 3;
                            continue;
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    opts
}

fn apply_rename_all(name: &str, rule: Option<&str>) -> String {
    match rule {
        Some("lowercase") => name.to_ascii_lowercase(),
        Some("UPPERCASE") => name.to_ascii_uppercase(),
        _ => name.to_string(),
    }
}

#[derive(Debug, Clone)]
struct DerivedField {
    ident: String,
    wire_name: String,
    ty_src: String,
    skip: bool,
}

#[derive(Debug, Clone)]
enum DerivedVariantKind {
    Unit,
    Tuple(Vec<DerivedField>),
    Struct(Vec<DerivedField>),
}

#[derive(Debug, Clone)]
struct DerivedVariant {
    ident: String,
    wire_name: String,
    skip: bool,
    kind: DerivedVariantKind,
}

#[derive(Debug, Clone)]
struct DerivedItemInfo {
    is_enum: bool,
    name: String,
    impl_generics: String,
    type_args: String,
    where_clause: String,
    struct_fields: Vec<DerivedField>,
    is_tuple_struct: bool,
    variants: Vec<DerivedVariant>,
}

fn split_top_level_commas(stream: &TokenStream) -> Vec<TokenStream> {
    let mut parts = Vec::new();
    let mut current = TokenStream::new();
    let mut angle_depth = 0usize;
    let mut prev_kind: Option<TokenKind> = None;

    for (tree, lex) in stream.iter_with_lexemes() {
        match tree {
            TokenTree::Leaf(tok, _) => {
                match tok.kind {
                    TokenKind::Lt => angle_depth += 1,
                    TokenKind::Gt => {
                        if !matches!(prev_kind, Some(TokenKind::Minus | TokenKind::Eq)) {
                            angle_depth = angle_depth.saturating_sub(1);
                        }
                    }
                    TokenKind::Shr => angle_depth = angle_depth.saturating_sub(2),
                    TokenKind::Comma if angle_depth == 0 => {
                        parts.push(current);
                        current = TokenStream::new();
                        prev_kind = Some(tok.kind);
                        continue;
                    }
                    _ => {}
                }
                prev_kind = Some(tok.kind);
            }
            _ => prev_kind = None,
        }
        current.push_tree(tree, lex);
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

fn extract_generics_and_where(
    stream: &TokenStream,
    start: usize,
) -> (String, String, String, usize) {
    let mut cur = start;
    let mut decl_params = Vec::new();
    let mut arg_params = Vec::new();

    if matches!(
        stream.get(cur),
        Some(TokenTree::Leaf(Token { kind: TokenKind::Lt, .. }, _))
    ) {
        cur += 1;
        let mut depth = 1usize;
        let mut inner = TokenStream::new();
        while let Some(tree) = stream.get(cur) {
            if let TokenTree::Leaf(tok, _) = tree {
                if tok.kind == TokenKind::Lt {
                    depth += 1;
                } else if tok.kind == TokenKind::Gt {
                    depth -= 1;
                    if depth == 0 {
                        cur += 1;
                        break;
                    }
                } else if tok.kind == TokenKind::Shr && depth <= 2 {
                    depth = depth.saturating_sub(2);
                    if depth == 0 {
                        cur += 1;
                        break;
                    }
                }
            }
            inner.push_tree(tree, stream.lexeme_at(cur).unwrap_or(""));
            cur += 1;
        }
        for part in split_top_level_commas(&inner) {
            let s = part.to_source_string();
            let trimmed = s.trim();
            if trimmed.is_empty() {
                continue;
            }
            decl_params.push(trimmed.to_string());
            let arg_idx = usize::from(part.lexeme_at(0) == Some("const"));
            if let Some(arg_name) = part.lexeme_at(arg_idx) {
                arg_params.push(arg_name.to_string());
            }
        }
    }

    let mut where_tokens = TokenStream::new();
    while let Some(tree) = stream.get(cur) {
        match tree {
            TokenTree::Delimited {
                delim: DelimKind::Brace | DelimKind::Paren,
                ..
            } => break,
            TokenTree::Leaf(Token { kind: TokenKind::Semi, .. }, _) => break,
            _ => {
                where_tokens.push_tree(tree, stream.lexeme_at(cur).unwrap_or(""));
                cur += 1;
            }
        }
    }
    let impl_generics = if decl_params.is_empty() {
        String::new()
    } else {
        format!("<{}>", decl_params.join(", "))
    };
    let type_args = if arg_params.is_empty() {
        String::new()
    } else {
        format!("<{}>", arg_params.join(", "))
    };
    (impl_generics, type_args, where_tokens.to_source_string(), cur)
}

fn parse_named_fields(body: &TokenStream, rename_all: Option<&str>) -> Vec<DerivedField> {
    let mut fields = Vec::new();
    for part in split_top_level_commas(body) {
        let mut idx = 0usize;
        let mut attrs = Vec::new();
        while let Some((a, next)) = parse_attr_tree(&part, idx) {
            attrs.push(a);
            idx = next;
        }
        let opts = extract_serde_opts(&attrs);
        if matches!(
            part.get(idx),
            Some(TokenTree::Leaf(Token { kind: TokenKind::KwPub, .. }, _))
        ) {
            idx += 1;
            if matches!(
                part.get(idx),
                Some(TokenTree::Delimited {
                    delim: DelimKind::Paren,
                    ..
                })
            ) {
                idx += 1;
            }
        }
        let ident = part.lexeme_at(idx).unwrap_or("field").to_string();
        idx += 1;
        if matches!(
            part.get(idx),
            Some(TokenTree::Leaf(Token { kind: TokenKind::Colon, .. }, _))
        ) {
            idx += 1;
        }
        let ty_src = part.slice(idx, part.len()).to_source_string();
        let wire_name = opts
            .rename
            .unwrap_or_else(|| apply_rename_all(&ident, rename_all));
        fields.push(DerivedField {
            ident,
            wire_name,
            ty_src,
            skip: opts.skip,
        });
    }
    fields
}

fn parse_tuple_fields(body: &TokenStream) -> Vec<DerivedField> {
    let mut fields = Vec::new();
    for (idx, part) in split_top_level_commas(body).into_iter().enumerate() {
        let mut cur = 0usize;
        let mut attrs = Vec::new();
        while let Some((a, next)) = parse_attr_tree(&part, cur) {
            attrs.push(a);
            cur = next;
        }
        let opts = extract_serde_opts(&attrs);
        if matches!(
            part.get(cur),
            Some(TokenTree::Leaf(Token { kind: TokenKind::KwPub, .. }, _))
        ) {
            cur += 1;
            if matches!(
                part.get(cur),
                Some(TokenTree::Delimited {
                    delim: DelimKind::Paren,
                    ..
                })
            ) {
                cur += 1;
            }
        }
        let ty_src = part.slice(cur, part.len()).to_source_string();
        fields.push(DerivedField {
            ident: format!("f{}", idx),
            wire_name: opts.rename.unwrap_or_else(|| idx.to_string()),
            ty_src,
            skip: opts.skip,
        });
    }
    fields
}

fn parse_derived_item_info(item: &TokenStream) -> Result<DerivedItemInfo, MacroError> {
    let mut cur = 0usize;
    let mut top_attrs = Vec::new();
    while let Some((a, next)) = parse_attr_tree(item, cur) {
        top_attrs.push(a);
        cur = next;
    }
    let top_opts = extract_serde_opts(&top_attrs);
    if matches!(
        item.get(cur),
        Some(TokenTree::Leaf(Token { kind: TokenKind::KwPub, .. }, _))
    ) {
        cur += 1;
        if matches!(
            item.get(cur),
            Some(TokenTree::Delimited {
                delim: DelimKind::Paren,
                ..
            })
        ) {
            cur += 1;
        }
    }
    let is_enum = match item.get(cur) {
        Some(TokenTree::Leaf(Token { kind: TokenKind::KwStruct, .. }, _)) => false,
        Some(TokenTree::Leaf(Token { kind: TokenKind::KwEnum, .. }, _)) => true,
        _ => {
            return Err(MacroError::new(
                "#[derive(...)] is only supported on `struct` and `enum` items",
                item.span(),
            ));
        }
    };
    cur += 1;
    let name = item.lexeme_at(cur).unwrap_or("Anonymous").to_string();
    cur += 1;
    let (impl_generics, type_args, where_clause, body_idx) = extract_generics_and_where(item, cur);

    let mut struct_fields = Vec::new();
    let mut is_tuple_struct = false;
    let mut variants = Vec::new();

    match item.get(body_idx) {
        Some(TokenTree::Delimited {
            delim: DelimKind::Brace,
            stream: body,
            ..
        }) if !is_enum => {
            struct_fields = parse_named_fields(body, top_opts.rename_all.as_deref());
        }
        Some(TokenTree::Delimited {
            delim: DelimKind::Paren,
            stream: body,
            ..
        }) if !is_enum => {
            is_tuple_struct = true;
            struct_fields = parse_tuple_fields(body);
        }
        Some(TokenTree::Delimited {
            delim: DelimKind::Brace,
            stream: body,
            ..
        }) if is_enum => {
            for part in split_top_level_commas(body) {
                let mut vcur = 0usize;
                let mut vattrs = Vec::new();
                while let Some((a, next)) = parse_attr_tree(&part, vcur) {
                    vattrs.push(a);
                    vcur = next;
                }
                let vopts = extract_serde_opts(&vattrs);
                let vname = part.lexeme_at(vcur).unwrap_or("Variant").to_string();
                let wire_name = vopts
                    .rename
                    .unwrap_or_else(|| apply_rename_all(&vname, top_opts.rename_all.as_deref()));
                vcur += 1;
                let kind = match part.get(vcur) {
                    Some(TokenTree::Delimited {
                        delim: DelimKind::Paren,
                        stream: inner,
                        ..
                    }) => DerivedVariantKind::Tuple(parse_tuple_fields(inner)),
                    Some(TokenTree::Delimited {
                        delim: DelimKind::Brace,
                        stream: inner,
                        ..
                    }) => DerivedVariantKind::Struct(parse_named_fields(
                        inner,
                        top_opts.rename_all.as_deref(),
                    )),
                    _ => DerivedVariantKind::Unit,
                };
                variants.push(DerivedVariant {
                    ident: vname,
                    wire_name,
                    skip: vopts.skip,
                    kind,
                });
            }
        }
        _ => {}
    }

    Ok(DerivedItemInfo {
        is_enum,
        name,
        impl_generics,
        type_args,
        where_clause,
        struct_fields,
        is_tuple_struct,
        variants,
    })
}

fn default_expr_for_type(ty_src: &str) -> &'static str {
    match ty_src.trim() {
        "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize" => "0",
        "f32" | "f64" => "0.0",
        "bool" => "false",
        "& str" | "&str" => "\"\"",
        "()" => "()",
        _ => "Default::default()",
    }
}

fn impl_generics_with_de(impl_generics: &str) -> String {
    if impl_generics.is_empty() {
        "<'de>".to_string()
    } else if impl_generics.contains("'de") {
        impl_generics.to_string()
    } else {
        let inner = impl_generics
            .strip_prefix('<')
            .and_then(|s| s.strip_suffix('>'))
            .unwrap_or(impl_generics);
        format!("<'de, {}>", inner)
    }
}

fn synthesize_serialize_impl(
    info: &DerivedItemInfo,
    trait_ctx: &SerdeTraitContext,
) -> Result<TokenStream, MacroError> {
    let mut body = String::from("let mut __ser_acc: i32 = 0;\n");
    if !info.is_enum {
        for (idx, field) in info.struct_fields.iter().enumerate() {
            if field.skip {
                continue;
            }
            if info.is_tuple_struct {
                body.push_str(&format!(
                    "let __fname = \"{}\"; let _ = __fname; let _ = &self.{}; __ser_acc = __ser_acc + 1;\n",
                    field.wire_name, idx
                ));
            } else {
                body.push_str(&format!(
                    "let __fname = \"{}\"; let _ = __fname; let _ = &self.{}; __ser_acc = __ser_acc + 1;\n",
                    field.wire_name, field.ident
                ));
            }
        }
    } else if info.variants.is_empty() {
        body.push_str("__ser_acc = 0;\n");
    } else {
        body.push_str("match self {\n");
        for var in &info.variants {
            match &var.kind {
                DerivedVariantKind::Unit => {
                    if var.skip {
                        body.push_str(&format!("    {}::{} => {{}}\n", info.name, var.ident));
                    } else {
                        body.push_str(&format!(
                            "    {}::{} => {{ let __vname = \"{}\"; let _ = __vname; __ser_acc = __ser_acc + 1; }}\n",
                            info.name, var.ident, var.wire_name
                        ));
                    }
                }
                DerivedVariantKind::Tuple(fields) => {
                    let binds: Vec<String> = if var.skip {
                        fields.iter().map(|_| "_".to_string()).collect()
                    } else {
                        (0..fields.len()).map(|i| format!("__v{}", i)).collect()
                    };
                    body.push_str(&format!(
                        "    {}::{}({}) => {{\n",
                        info.name,
                        var.ident,
                        binds.join(", ")
                    ));
                    if !var.skip {
                        body.push_str(&format!(
                            "        let __vname = \"{}\"; let _ = __vname; __ser_acc = __ser_acc + 1;\n",
                            var.wire_name
                        ));
                        for (i, f) in fields.iter().enumerate() {
                            if !f.skip {
                                body.push_str(&format!("        let _ = __v{};\n", i));
                            }
                        }
                    }
                    body.push_str("    }\n");
                }
                DerivedVariantKind::Struct(fields) => {
                    let binds: Vec<String> = fields.iter().map(|f| f.ident.clone()).collect();
                    body.push_str(&format!(
                        "    {}::{} {{ {} }} => {{\n",
                        info.name,
                        var.ident,
                        binds.join(", ")
                    ));
                    if !var.skip {
                        body.push_str(&format!(
                            "        let __vname = \"{}\"; let _ = __vname; __ser_acc = __ser_acc + 1;\n",
                            var.wire_name
                        ));
                        for f in fields {
                            if !f.skip {
                                body.push_str(&format!("        let _ = {};\n", f.ident));
                            }
                        }
                    }
                    body.push_str("    }\n");
                }
            }
        }
        body.push_str("}\n");
    }
    body.push_str("__ser_acc");
    let sig = if trait_ctx.serialize_takes_arg {
        "fn serialize(&self, __out: &mut i32) -> i32"
    } else {
        "fn serialize(&self) -> i32"
    };
    let prefix = if trait_ctx.serialize_takes_arg {
        "let _ = __out;\n"
    } else {
        ""
    };
    let src = format!(
        "impl{} Serialize for {}{} {} {{\n    {} {{\n        {}{}\n    }}\n}}",
        info.impl_generics, info.name, info.type_args, info.where_clause, sig, prefix, body
    );
    TokenStream::from_source(&src)
}

fn synthesize_deserialize_impl(
    info: &DerivedItemInfo,
    trait_ctx: &SerdeTraitContext,
) -> Result<TokenStream, MacroError> {
    let de_generics = impl_generics_with_de(&info.impl_generics);
    let mut body = String::from("let __de_tag: i32 = 0; let _ = __de_tag;\n");
    if !info.is_enum {
        if info.struct_fields.is_empty() {
            body.push_str(&info.name);
        } else if info.is_tuple_struct {
            let args: Vec<&str> = info
                .struct_fields
                .iter()
                .map(|f| default_expr_for_type(&f.ty_src))
                .collect();
            body.push_str(&format!("{}({})", info.name, args.join(", ")));
        } else {
            let inits: Vec<String> = info
                .struct_fields
                .iter()
                .map(|f| format!("{}: {}", f.ident, default_expr_for_type(&f.ty_src)))
                .collect();
            body.push_str(&format!("Self {{ {} }}", inits.join(", ")));
        }
    } else if let Some(first) = info
        .variants
        .iter()
        .find(|v| !v.skip)
        .or_else(|| info.variants.first())
    {
        match &first.kind {
            DerivedVariantKind::Unit => {
                body.push_str(&format!("{}::{}", info.name, first.ident));
            }
            DerivedVariantKind::Tuple(fields) => {
                let args: Vec<&str> = fields.iter().map(|f| default_expr_for_type(&f.ty_src)).collect();
                body.push_str(&format!("{}::{}({})", info.name, first.ident, args.join(", ")));
            }
            DerivedVariantKind::Struct(fields) => {
                let inits: Vec<String> = fields
                    .iter()
                    .map(|f| format!("{}: {}", f.ident, default_expr_for_type(&f.ty_src)))
                    .collect();
                body.push_str(&format!(
                    "{}::{} {{ {} }}",
                    info.name,
                    first.ident,
                    inits.join(", ")
                ));
            }
        }
    } else {
        body.push_str("loop {}");
    }

    let sig = if trait_ctx.deserialize_takes_arg {
        "fn deserialize(__input: i32) -> Self"
    } else {
        "fn deserialize() -> Self"
    };
    let prefix = if trait_ctx.deserialize_takes_arg {
        "let _ = __input;\n"
    } else {
        ""
    };
    let src = format!(
        "impl{} Deserialize<'de> for {}{} {} {{\n    {} {{\n        {}{}\n    }}\n}}",
        de_generics, info.name, info.type_args, info.where_clause, sig, prefix, body
    );
    TokenStream::from_source(&src)
}

pub(super) fn synthesize_builtin_derive(
    derive_name: &str,
    decoded_item: &TokenStream,
    trait_ctx: &SerdeTraitContext,
    call_site_span: crate::core::Span,
) -> Result<TokenStream, MacroError> {
    let info = parse_derived_item_info(decoded_item)?;
    match derive_name {
        "Serialize" => synthesize_serialize_impl(&info, trait_ctx),
        "Deserialize" => synthesize_deserialize_impl(&info, trait_ctx),
        other => Err(MacroError::new(
            format!("Unsupported built-in derive macro `{}`", other),
            call_site_span,
        )),
    }
}

pub(super) fn strip_consumed_attrs_with<F1, F2>(
    stream: &TokenStream,
    is_active_derive: &F1,
    is_helper_attr: &F2,
    strip_helpers: bool,
) -> TokenStream
where
    F1: Fn(&str) -> bool,
    F2: Fn(&str) -> bool,
{
    let mut out = TokenStream::new();
    let mut i = 0usize;
    while i < stream.len() {
        if let Some((attr, next)) = parse_attr_tree(stream, i) {
            if attr.name == "derive" {
                let remaining: Vec<String> = attr
                    .derive_names
                    .iter()
                    .filter(|n| !is_active_derive(n))
                    .cloned()
                    .collect();
                if !remaining.is_empty() {
                    if let Ok(rebuilt) =
                        TokenStream::from_source(&format!("#[derive({})]", remaining.join(", ")))
                    {
                        out.extend_from_stream(&rebuilt);
                    }
                }
                i = next;
                continue;
            }
            if strip_helpers && is_helper_attr(&attr.name) {
                i = next;
                continue;
            }
        }
        match stream.get(i) {
            Some(TokenTree::Delimited {
                delim,
                open_span,
                close_span,
                stream: inner,
            }) => {
                out.push_delimited(
                    *delim,
                    *open_span,
                    *close_span,
                    strip_consumed_attrs_with(inner, is_active_derive, is_helper_attr, strip_helpers),
                );
            }
            Some(tree) => out.push_tree(tree, stream.lexeme_at(i).unwrap_or("")),
            None => {}
        }
        i += 1;
    }
    out
}

pub(super) fn eval_inline_proc_macro_body(
    body: &TokenStream,
    input: &TokenStream,
    span: crate::core::Span,
) -> Result<TokenStream, MacroError> {
    if let Some(TokenTree::Delimited { stream: inner, .. }) = find_delim_after(body, "quote") {
        return Ok(inner.clone());
    }
    let flat = body.flatten_tokens();
    for (tok, _, lex) in flat.iter().rev() {
        if tok.kind == TokenKind::StrLit && lex.len() >= 2 {
            let unquoted = unescape_str_literal(&lex[1..lex.len() - 1]);
            return TokenStream::from_source(&unquoted);
        }
    }
    if flat.iter().any(|(_, _, lx)| lx == "input" || lx == "item") {
        return Ok(input.clone());
    }
    Err(MacroError::new(
        "Inline proc-macro body must return a string literal, `quote! { ... }`, or `input`",
        span,
    ))
}

fn find_delim_after<'a>(stream: &'a TokenStream, ident: &str) -> Option<&'a TokenTree> {
    let mut i = 0usize;
    while i < stream.len() {
        if i + 2 < stream.len()
            && stream.lexeme_at(i) == Some(ident)
            && matches!(
                stream.get(i + 1),
                Some(TokenTree::Leaf(Token { kind: TokenKind::Bang, .. }, _))
            )
            && matches!(stream.get(i + 2), Some(TokenTree::Delimited { .. }))
        {
            return stream.get(i + 2);
        }
        if let Some(TokenTree::Delimited { stream: inner, .. }) = stream.get(i) {
            if let Some(found) = find_delim_after(inner, ident) {
                return Some(found);
            }
        }
        i += 1;
    }
    None
}

fn unescape_str_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}
