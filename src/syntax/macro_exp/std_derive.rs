//! Built-in standard trait derive expanders (`Debug`, `Clone`, `Copy`,
//! `PartialEq`, `Eq`, `Default`, `Hash`) for `rux::syntax::macro_exp`.

#![cfg_attr(not(test), allow(dead_code))]

use super::proc_derive::{
    default_expr_for_type, parse_derived_item_info, synthesize_deserialize_impl,
    synthesize_serialize_impl, DerivedField, DerivedItemInfo, DerivedVariantKind,
    SerdeTraitContext,
};
use super::tt::{MacroError, TokenStream};

fn struct_field_access(info: &DerivedItemInfo, idx: usize, f: &DerivedField) -> String {
    if info.is_tuple_struct {
        format!("{}", idx)
    } else {
        f.ident.clone()
    }
}

fn is_scalar_hash_type(ty_src: &str) -> bool {
    matches!(
        ty_src.trim(),
        "i8" | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "bool"
            | "char"
    )
}

fn is_str_like_type(ty_src: &str) -> bool {
    matches!(ty_src.trim(), "String" | "& str" | "&str")
}

pub(super) fn synthesize_marker_impl(
    info: &DerivedItemInfo,
    trait_name: &str,
) -> Result<TokenStream, MacroError> {
    let src = format!(
        "impl{} {} for {}{} {} {{}}",
        info.impl_generics, trait_name, info.name, info.type_args, info.where_clause
    );
    TokenStream::from_source(&src)
}

fn push_clone_expr(src: &str, ty_src: &str, is_ref: bool) -> String {
    let t = ty_src.trim();
    if let Some(rest) = t.strip_prefix("Vec<").and_then(|s| s.strip_suffix('>')) {
        let la = if is_ref { src.to_string() } else { format!("&{}", src) };
        let elem_clone = push_clone_expr("__ea", rest, true);
        return format!(
            "{{ let __va = {}; let mut __out: {} = Vec::new(); let mut __i: usize = 0usize; while __i < __va.len() {{ let __ea = &__va[__i]; __out.push({}); __i += 1usize; }} __out }}",
            la, t, elem_clone
        );
    }
    if let Some(rest) = t.strip_prefix("BTreeMap<").and_then(|s| s.strip_suffix('>')) {
        if let Some(kv) = split_top_level_comma(rest) {
            if kv.len() == 2 {
                let la = if is_ref { src.to_string() } else { format!("&{}", src) };
                let kc = push_clone_expr("__k", kv[0], true);
                let vc = push_clone_expr("__v", kv[1], true);
                return format!(
                    "{{ let __ma = {}; let mut __out: {} = BTreeMap::new(); for (__k, __v) in __ma.iter() {{ __out.insert({}, {}); }} __out }}",
                    la, t, kc, vc
                );
            }
        }
    }
    if let Some(elems) = split_top_level_tuple_elems(t) {
        let items: Vec<String> = elems
            .iter()
            .enumerate()
            .map(|(i, ety)| push_clone_expr(&format!("{}.{}", src, i), ety, false))
            .collect();
        return format!("({})", items.join(", "));
    }
    format!("{}.clone()", src)
}

pub(super) fn synthesize_clone_impl(info: &DerivedItemInfo) -> Result<TokenStream, MacroError> {
    let body = if info.is_union {
        "*self".to_string()
    } else if !info.is_enum {
        if info.is_unit_struct {
            info.name.clone()
        } else if info.is_tuple_struct {
            let args: Vec<String> = info
                .struct_fields
                .iter()
                .enumerate()
                .map(|(i, f)| push_clone_expr(&format!("self.{}", i), &f.ty_src, false))
                .collect();
            format!("{}({})", info.name, args.join(", "))
        } else {
            let inits: Vec<String> = info
                .struct_fields
                .iter()
                .map(|f| format!("{}: {}", f.ident, push_clone_expr(&format!("self.{}", f.ident), &f.ty_src, false)))
                .collect();
            format!("Self {{ {} }}", inits.join(", "))
        }
    } else if info.variants.is_empty() {
        "loop {}".to_string()
    } else {
        let mut s = String::from("match self {\n");
        for var in &info.variants {
            match &var.kind {
                DerivedVariantKind::Unit => {
                    s.push_str(&format!(
                        "    {}::{} => {}::{},\n",
                        info.name, var.ident, info.name, var.ident
                    ));
                }
                DerivedVariantKind::Tuple(fields) => {
                    let binds: Vec<String> = (0..fields.len()).map(|i| format!("ref __v{}", i)).collect();
                    let clones: Vec<String> = fields
                        .iter()
                        .enumerate()
                        .map(|(i, f)| push_clone_expr(&format!("__v{}", i), &f.ty_src, true))
                        .collect();
                    s.push_str(&format!(
                        "    {}::{}({}) => {}::{}({}),\n",
                        info.name,
                        var.ident,
                        binds.join(", "),
                        info.name,
                        var.ident,
                        clones.join(", ")
                    ));
                }
                DerivedVariantKind::Struct(fields) => {
                    let binds: Vec<String> = fields.iter().map(|f| format!("{}: ref __v_{}", f.ident, f.ident)).collect();
                    let inits: Vec<String> = fields
                        .iter()
                        .map(|f| format!("{}: {}", f.ident, push_clone_expr(&format!("__v_{}", f.ident), &f.ty_src, true)))
                        .collect();
                    s.push_str(&format!(
                        "    {}::{} {{ {} }} => {}::{} {{ {} }},\n",
                        info.name,
                        var.ident,
                        binds.join(", "),
                        info.name,
                        var.ident,
                        inits.join(", ")
                    ));
                }
            }
        }
        s.push('}');
        s
    };
    let src = format!(
        "impl{} Clone for {}{} {} {{\n    fn clone(&self) -> Self {{\n        {}\n    }}\n}}",
        info.impl_generics, info.name, info.type_args, info.where_clause, body
    );
    TokenStream::from_source(&src)
}

pub(super) fn synthesize_default_impl(info: &DerivedItemInfo) -> Result<TokenStream, MacroError> {
    let body = if !info.is_enum {
        if info.is_unit_struct {
            info.name.clone()
        } else if info.is_tuple_struct {
            let args: Vec<&str> = info
                .struct_fields
                .iter()
                .map(|f| default_expr_for_type(&f.ty_src))
                .collect();
            format!("{}({})", info.name, args.join(", "))
        } else {
            let inits: Vec<String> = info
                .struct_fields
                .iter()
                .map(|f| format!("{}: {}", f.ident, default_expr_for_type(&f.ty_src)))
                .collect();
            format!("Self {{ {} }}", inits.join(", "))
        }
    } else if let Some(var) = info
        .variants
        .iter()
        .find(|v| v.is_default)
        .or_else(|| info.variants.first())
    {
        match &var.kind {
            DerivedVariantKind::Unit => format!("{}::{}", info.name, var.ident),
            DerivedVariantKind::Tuple(fields) => {
                let args: Vec<&str> = fields
                    .iter()
                    .map(|f| default_expr_for_type(&f.ty_src))
                    .collect();
                format!("{}::{}({})", info.name, var.ident, args.join(", "))
            }
            DerivedVariantKind::Struct(fields) => {
                let inits: Vec<String> = fields
                    .iter()
                    .map(|f| format!("{}: {}", f.ident, default_expr_for_type(&f.ty_src)))
                    .collect();
                format!("{}::{} {{ {} }}", info.name, var.ident, inits.join(", "))
            }
        }
    } else {
        "loop {}".to_string()
    };
    let src = format!(
        "impl{} Default for {}{} {} {{\n    fn default() -> Self {{\n        {}\n    }}\n}}",
        info.impl_generics, info.name, info.type_args, info.where_clause, body
    );
    TokenStream::from_source(&src)
}

fn split_top_level_comma(inner: &str) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let p = inner[start..idx].trim();
                if !p.is_empty() {
                    parts.push(p);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    (!parts.is_empty()).then_some(parts)
}

fn split_top_level_tuple_elems(ty_src: &str) -> Option<Vec<&str>> {
    let t = ty_src.trim();
    if !t.starts_with('(') || !t.ends_with(')') {
        return None;
    }
    split_top_level_comma(&t[1..t.len() - 1])
}

fn push_eq_cmp_expr(lhs: &str, rhs: &str, ty_src: &str, is_ref: bool) -> String {
    let t = ty_src.trim();
    if let Some(rest) = t.strip_prefix("Vec<").and_then(|s| s.strip_suffix('>')) {
        let la = if is_ref { lhs.to_string() } else { format!("&{}", lhs) };
        let lb = if is_ref { rhs.to_string() } else { format!("&{}", rhs) };
        let elem_cmp = push_eq_cmp_expr("__ea", "__eb", rest, true);
        return format!(
            "({{ let __va = {}; let __vb = {}; if __va.len() != __vb.len() {{ false }} else {{ let mut __i: usize = 0usize; let mut __ok: bool = true; while __i < __va.len() {{ let __ea = &__va[__i]; let __eb = &__vb[__i]; if !({}) {{ __ok = false; break; }} __i += 1usize; }} __ok }} }})",
            la, lb, elem_cmp
        );
    }
    if let Some(rest) = t.strip_prefix("BTreeMap<").and_then(|s| s.strip_suffix('>')) {
        if let Some(kv) = split_top_level_comma(rest) {
            if kv.len() == 2 {
                let la = if is_ref { lhs.to_string() } else { format!("&{}", lhs) };
                let lb = if is_ref { rhs.to_string() } else { format!("&{}", rhs) };
                let val_cmp = push_eq_cmp_expr("__va", "__vb", kv[1], true);
                return format!(
                    "({{ let __ma = {}; let __mb = {}; if __ma.len() != __mb.len() {{ false }} else {{ let mut __ok: bool = true; for (__k, __va) in __ma.iter() {{ match __mb.get(__k) {{ Some(__vb) => {{ if !({}) {{ __ok = false; break; }} }}, None => {{ __ok = false; break; }} }} }} __ok }} }})",
                    la, lb, val_cmp
                );
            }
        }
    }
    if let Some(elems) = split_top_level_tuple_elems(t) {
        let mut cmps = Vec::with_capacity(elems.len());
        for (i, ety) in elems.iter().enumerate() {
            cmps.push(push_eq_cmp_expr(
                &format!("{}.{}", lhs, i),
                &format!("{}.{}", rhs, i),
                ety,
                false,
            ));
        }
        return format!("({})", cmps.join(" && "));
    }
    format!("({} == {})", lhs, rhs)
}

pub(super) fn synthesize_partial_eq_impl(info: &DerivedItemInfo) -> Result<TokenStream, MacroError> {
    let body = if !info.is_enum {
        if info.struct_fields.is_empty() {
            "let _ = __other;\ntrue".to_string()
        } else {
            let cmps: Vec<String> = info
                .struct_fields
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let acc = struct_field_access(info, i, f);
                    push_eq_cmp_expr(
                        &format!("self.{}", acc),
                        &format!("__other.{}", acc),
                        &f.ty_src,
                        false,
                    )
                })
                .collect();
            cmps.join(" && ")
        }
    } else if info.variants.is_empty() {
        "let _ = __other;\ntrue".to_string()
    } else {
        let mut s = String::from("match self {\n");
        let need_fallback = info.variants.len() > 1;
        for var in &info.variants {
            let fb = if need_fallback { " _ => false," } else { "" };
            match &var.kind {
                DerivedVariantKind::Unit => {
                    s.push_str(&format!(
                        "    {}::{} => match __other {{ {}::{} => true,{} }},\n",
                        info.name, var.ident, info.name, var.ident, fb
                    ));
                }
                DerivedVariantKind::Tuple(fields) => {
                    let a_binds: Vec<String> = (0..fields.len()).map(|i| format!("ref __a{}", i)).collect();
                    let b_binds: Vec<String> = (0..fields.len()).map(|i| format!("ref __b{}", i)).collect();
                    let cmps: Vec<String> = fields
                        .iter()
                        .enumerate()
                        .map(|(i, f)| {
                            push_eq_cmp_expr(
                                &format!("__a{}", i),
                                &format!("__b{}", i),
                                &f.ty_src,
                                true,
                            )
                        })
                        .collect();
                    let cond = if cmps.is_empty() {
                        "true".to_string()
                    } else {
                        cmps.join(" && ")
                    };
                    s.push_str(&format!(
                        "    {}::{}({}) => match __other {{ {}::{}({}) => {},{} }},\n",
                        info.name,
                        var.ident,
                        a_binds.join(", "),
                        info.name,
                        var.ident,
                        b_binds.join(", "),
                        cond,
                        fb
                    ));
                }
                DerivedVariantKind::Struct(fields) => {
                    let a_binds: Vec<String> = fields
                        .iter()
                        .map(|f| format!("{}: ref __a_{}", f.ident, f.ident))
                        .collect();
                    let b_binds: Vec<String> = fields
                        .iter()
                        .map(|f| format!("{}: ref __b_{}", f.ident, f.ident))
                        .collect();
                    let cmps: Vec<String> = fields
                        .iter()
                        .map(|f| {
                            push_eq_cmp_expr(
                                &format!("__a_{}", f.ident),
                                &format!("__b_{}", f.ident),
                                &f.ty_src,
                                true,
                            )
                        })
                        .collect();
                    let cond = if cmps.is_empty() {
                        "true".to_string()
                    } else {
                        cmps.join(" && ")
                    };
                    s.push_str(&format!(
                        "    {}::{} {{ {} }} => match __other {{ {}::{} {{ {} }} => {},{} }},\n",
                        info.name,
                        var.ident,
                        a_binds.join(", "),
                        info.name,
                        var.ident,
                        b_binds.join(", "),
                        cond,
                        fb
                    ));
                }
            }
        }
        s.push('}');
        s
    };
    let src = format!(
        "impl{} PartialEq for {}{} {} {{\n    fn eq(&self, __other: &Self) -> bool {{\n        {}\n    }}\n}}",
        info.impl_generics, info.name, info.type_args, info.where_clause, body
    );
    TokenStream::from_source(&src)
}

fn push_hash_mix_expr(out: &mut String, val_expr: &str, ty_src: &str) {
    if is_scalar_hash_type(ty_src) {
        out.push_str(&format!(
            "__h = (__h ^ ({} as u64)) * 1099511628211u64;\n",
            val_expr
        ));
    } else if is_str_like_type(ty_src) {
        out.push_str(&format!(
            "__h = (__h ^ ({}.len() as u64)) * 1099511628211u64;\n",
            val_expr
        ));
    } else {
        out.push_str(&format!(
            "__h = (__h ^ {}.hash()) * 1099511628211u64;\n",
            val_expr
        ));
    }
}

pub(super) fn synthesize_hash_impl(
    info: &DerivedItemInfo,
    trait_ctx: &SerdeTraitContext,
) -> Result<TokenStream, MacroError> {
    let mut body = String::from("let mut __h: u64 = 14695981039346656037u64;\n");
    if !info.is_enum {
        for (i, f) in info.struct_fields.iter().enumerate() {
            let acc = format!("self.{}", struct_field_access(info, i, f));
            push_hash_mix_expr(&mut body, &acc, &f.ty_src);
        }
    } else if !info.variants.is_empty() {
        body.push_str("match self {\n");
        for (idx, var) in info.variants.iter().enumerate() {
            let tag_mix = format!("__h = (__h ^ {}u64) * 1099511628211u64;", idx);
            match &var.kind {
                DerivedVariantKind::Unit => {
                    body.push_str(&format!("    {}::{} => {{ {} }}\n", info.name, var.ident, tag_mix));
                }
                DerivedVariantKind::Tuple(fields) => {
                    let binds: Vec<String> = (0..fields.len()).map(|i| format!("ref __v{}", i)).collect();
                    let mut inner = tag_mix;
                    for (i, f) in fields.iter().enumerate() {
                        push_hash_mix_expr(&mut inner, &format!("__v{}", i), &f.ty_src);
                    }
                    body.push_str(&format!(
                        "    {}::{}({}) => {{ {} }}\n",
                        info.name,
                        var.ident,
                        binds.join(", "),
                        inner
                    ));
                }
                DerivedVariantKind::Struct(fields) => {
                    let binds: Vec<String> = fields.iter().map(|f| f.ident.clone()).collect();
                    let mut inner = tag_mix;
                    for f in fields {
                        push_hash_mix_expr(&mut inner, &f.ident, &f.ty_src);
                    }
                    body.push_str(&format!(
                        "    {}::{} {{ {} }} => {{ {} }}\n",
                        info.name,
                        var.ident,
                        binds.join(", "),
                        inner
                    ));
                }
            }
        }
        body.push_str("}\n");
    }
    let sig = if trait_ctx.hash_takes_state {
        body.push_str("let _ = __state; let _ = __h;");
        "fn hash(&self, __state: &mut i32)"
    } else {
        body.push_str("__h");
        "fn hash(&self) -> u64"
    };
    let src = format!(
        "impl{} Hash for {}{} {} {{\n    {} {{\n        {}\n    }}\n}}",
        info.impl_generics, info.name, info.type_args, info.where_clause, sig, body
    );
    TokenStream::from_source(&src)
}

fn push_debug_field_fmt(out: &mut String, expr: &str, label: Option<&str>, is_first: bool) {
    if !is_first {
        out.push_str("let _ = f.write_str(\", \");\n");
    }
    if let Some(lbl) = label {
        out.push_str(&format!("let _ = f.write_str(\"{}: \");\n", lbl));
    }
    out.push_str(&format!(
        "let __dbg_s = format!(\"{{:?}}\", {});\nlet _ = f.write_str(__dbg_s.as_str());\n",
        expr
    ));
}

pub(super) fn synthesize_debug_impl(
    info: &DerivedItemInfo,
    trait_ctx: &SerdeTraitContext,
) -> Result<TokenStream, MacroError> {
    let (trait_path, fmt_ty, err_ty) = if trait_ctx.has_custom_debug {
        ("Debug", "Formatter", "Error")
    } else {
        ("std::fmt::Debug", "std::fmt::Formatter", "std::fmt::Error")
    };
    let mut body = String::new();
    if !info.is_enum {
        body.push_str(&format!("let _ = f.write_str(\"{}\");\n", info.name));
        if !info.struct_fields.is_empty() {
            body.push_str(if info.is_tuple_struct {
                "let _ = f.write_str(\"(\");\n"
            } else {
                "let _ = f.write_str(\" { \");\n"
            });
            for (i, f) in info.struct_fields.iter().enumerate() {
                let raw_acc = format!("self.{}", struct_field_access(info, i, f));
                let acc = if is_scalar_hash_type(&f.ty_src)
                    || matches!(f.ty_src.trim(), "f32" | "f64")
                {
                    raw_acc
                } else {
                    format!("&{}", raw_acc)
                };
                let lbl = (!info.is_tuple_struct).then_some(f.ident.as_str());
                push_debug_field_fmt(&mut body, &acc, lbl, i == 0);
            }
            body.push_str(if info.is_tuple_struct {
                "let _ = f.write_str(\")\");\n"
            } else {
                "let _ = f.write_str(\" }\");\n"
            });
        }
    } else if !info.variants.is_empty() {
        body.push_str("match self {\n");
        for var in &info.variants {
            match &var.kind {
                DerivedVariantKind::Unit => {
                    body.push_str(&format!(
                        "    {}::{} => {{ let _ = f.write_str(\"{}\"); }}\n",
                        info.name, var.ident, var.ident
                    ));
                }
                DerivedVariantKind::Tuple(fields) => {
                    let binds: Vec<String> = (0..fields.len()).map(|i| format!("ref __v{}", i)).collect();
                    let mut inner = format!("let _ = f.write_str(\"{}(\");\n", var.ident);
                    for i in 0..fields.len() {
                        push_debug_field_fmt(&mut inner, &format!("__v{}", i), None, i == 0);
                    }
                    inner.push_str("let _ = f.write_str(\")\");\n");
                    body.push_str(&format!(
                        "    {}::{}({}) => {{ {} }}\n",
                        info.name,
                        var.ident,
                        binds.join(", "),
                        inner
                    ));
                }
                DerivedVariantKind::Struct(fields) => {
                    let binds: Vec<String> = fields
                        .iter()
                        .map(|f| format!("{}: ref __v_{}", f.ident, f.ident))
                        .collect();
                    let mut inner = format!("let _ = f.write_str(\"{} {{ \");\n", var.ident);
                    for (i, f) in fields.iter().enumerate() {
                        push_debug_field_fmt(
                            &mut inner,
                            &format!("__v_{}", f.ident),
                            Some(&f.ident),
                            i == 0,
                        );
                    }
                    inner.push_str("let _ = f.write_str(\" }\");\n");
                    body.push_str(&format!(
                        "    {}::{} {{ {} }} => {{ {} }}\n",
                        info.name,
                        var.ident,
                        binds.join(", "),
                        inner
                    ));
                }
            }
        }
        body.push_str("}\n");
    }
    body.push_str("Ok(0)");
    let src = format!(
        "impl{} {} for {}{} {} {{\n    fn fmt(&self, f: &mut {}) -> Result<i32, {}> {{\n        {}\n    }}\n}}",
        info.impl_generics, trait_path, info.name, info.type_args, info.where_clause, fmt_ty, err_ty, body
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
    if info.is_union && !matches!(derive_name, "Copy" | "Clone") {
        return Err(MacroError::new(
            format!("`#[derive({})]` is not supported on `union` items", derive_name),
            call_site_span,
        ));
    }
    match derive_name {
        "Serialize" => synthesize_serialize_impl(&info, trait_ctx),
        "Deserialize" => synthesize_deserialize_impl(&info, trait_ctx),
        "Copy" => synthesize_marker_impl(&info, "Copy"),
        "Eq" => synthesize_marker_impl(&info, "Eq"),
        "Clone" => synthesize_clone_impl(&info),
        "Default" => synthesize_default_impl(&info),
        "PartialEq" => synthesize_partial_eq_impl(&info),
        "Hash" => synthesize_hash_impl(&info, trait_ctx),
        "Debug" => synthesize_debug_impl(&info, trait_ctx),
        other => Err(MacroError::new(
            format!("Unsupported built-in derive macro `{}`", other),
            call_site_span,
        )),
    }
}
