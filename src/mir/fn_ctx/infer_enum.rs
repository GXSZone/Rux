//! Pure builtin aggregate type lookups and function prefix helpers for [super::FnLowerer].

use super::*;

pub(in crate::mir) fn fn_self_prefix(table: &AstTable, func: &FunctionDef) -> Option<String> {
    if let Some(sidx) = func.receiver_struct {
        if let Some(sdef) = table.structs.get(sidx) {
            return Some(table.symbols.resolve(sdef.name).to_string());
        }
    }
    table
        .symbols
        .resolve(func.name)
        .rsplit_once("::")
        .map(|(pfx, _)| pfx.to_string())
}

impl<'a> FnLowerer<'a> {
    pub(super) fn find_builtin_enum_idx(&self, primary: &str, mono_prefix: &str) -> u32 {
        self.table
            .enums
            .iter()
            .position(|e| self.table.symbols.resolve(e.name) == primary)
            .or_else(|| {
                self.table
                    .enums
                    .iter()
                    .position(|e| self.table.symbols.resolve(e.name).starts_with(mono_prefix))
            })
            .unwrap_or(0) as u32
    }

    /// Returns the fixed `(TypeId, slot_count)` for known zero-dependency stdlib constructors/accessors.
    pub(super) fn infer_fixed_builtin_agg_ty(&self, cname: &str) -> Option<(TypeId, u16)> {
        if matches!(cname, "Vec::new" | "Vec::with_capacity") {
            return Some((TypeId::VEC_I32, 4));
        }
        if matches!(cname, "HashMap::new" | "HashMap::with_capacity") {
            return Some((TypeId::map_of(TypeId::I32, TypeId::I32), 6));
        }
        if matches!(
            cname,
            "String::new"
                | "String::from"
                | "String::clone"
                | "to_string"
                | "str::to_string"
                | "String::to_string"
                | "str::to_owned"
                | "to_owned"
                | "__rux_cli_arg"
        ) {
            return Some((TypeId::STRING, 4));
        }
        if cname == "__rux_fs_read_to_string" {
            let eidx = self.find_builtin_enum_idx("__Result_String_i32", "Result");
            return Some((TypeId::enum_type(eidx), 5));
        }
        if cname == "__rux_fs_read" {
            let eidx = self.find_builtin_enum_idx("__Result_Vec_u8_i32", "Result");
            return Some((TypeId::enum_type(eidx), 5));
        }
        if cname == "String::as_str" {
            return Some((TypeId::STR, 4));
        }
        if cname == "String::as_bytes" {
            return Some((TypeId::BYTES, 4));
        }
        if cname == "__rux_str_parse_i32" {
            let eidx = self.find_builtin_enum_idx("Result", "__Result_");
            return Some((TypeId::enum_type(eidx), 2));
        }
        None
    }
}
