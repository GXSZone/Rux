use super::table::{AR_HEADER_LEN, AR_MAGIC};
use super::*;
use crate::core::cold_meta::{InlineHint, ProcMacroKind, ProcMacroMeta};
use crate::core::ext_meta::{ExternAbi, ExternLinkLib, LinkLibKind};
use crate::core::rmeta::{
    compute_crate_svh, encode_cold_meta_snapshot, encode_exports_section, mangle_crate_pub_symbol,
    CrateExportEntry, CrateMetadataBlob, ExportItemKind, ExportedMacroRule, RmetaHeader,
    RUXM01_MAGIC, RUXM01_VERSION,
};
use crate::core::{Span, FN_FLAG_EXTERN};

fn make_ar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::from(*AR_MAGIC);
    for &(name, data) in members {
        let mut hdr = [b' '; AR_HEADER_LEN];
        let name_bytes = format!("{}/", name);
        let nlen = name_bytes.len().min(16);
        hdr[0..nlen].copy_from_slice(&name_bytes.as_bytes()[..nlen]);
        let sz_str = format!("{}", data.len());
        hdr[48..48 + sz_str.len()].copy_from_slice(sz_str.as_bytes());
        hdr[58..60].copy_from_slice(b"`\n");
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
    }
    out
}

fn build_sample_dep_rmeta(crate_name: &str, svh_seed: &str) -> Vec<u8> {
    let src = r#"
        pub struct Pair { pub left: i32, pub right: i32 }
        pub fn add_pair(p: Pair) -> i32 { p.left + p.right }
        #[inline(always)]
        pub fn inc(x: i32) -> i32 { x + 1 }
        pub fn id<T>(v: T) -> T { v }
    "#;
    let mut up = PodParser::parse_module_with_extern_setup(src, None, |p| {
        p.install_extern_parse_hooks()
    })
    .expect("parse upstream");
    let derive_sym = up.symbols.intern("MyDerive");
    let derive_fn = up.symbols.intern("derive_my");
    up.cold.push_proc_macro(ProcMacroMeta {
        kind: ProcMacroKind::Derive,
        macro_name: derive_sym,
        fn_name: derive_fn,
        fn_idx: None,
        helper_attrs: vec![up.symbols.intern("helper_attr")],
        span: Span::new(0, 10),
    });
    let svh = compute_crate_svh(crate_name, Some(svh_seed), b"iface", &[]);
    let mut exports = Vec::new();
    for (i, st) in up.structs.iter().enumerate() {
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Struct,
            item_idx: i as u32,
            name_sym: st.name,
            link_name: mangle_crate_pub_symbol(svh, crate_name, "", up.symbols.resolve(st.name)),
            abi: ExternAbi::Rust,
            inline_hint: InlineHint::None,
            is_generic: false,
            sig_hash: 0x1111,
        });
    }
    for (i, f) in up.functions.iter().enumerate() {
        exports.push(CrateExportEntry {
            kind: ExportItemKind::Function,
            item_idx: i as u32,
            name_sym: f.name,
            link_name: mangle_crate_pub_symbol(svh, crate_name, "", up.symbols.resolve(f.name)),
            abi: ExternAbi::Rust,
            inline_hint: up.cold.fn_attrs(i).inline_hint,
            is_generic: f.is_generic,
            sig_hash: 0x2222 + i as u64,
        });
    }
    exports.push(CrateExportEntry {
        kind: ExportItemKind::ProcMacro,
        item_idx: 0,
        name_sym: derive_sym,
        link_name: mangle_crate_pub_symbol(svh, crate_name, "", "derive_my"),
        abi: ExternAbi::Rust,
        inline_hint: InlineHint::None,
        is_generic: false,
        sig_hash: 0x3333,
    });
    let ruxast_bytes = up.pod.encode_ruxast_full_snapshot();
    let cold_bytes = encode_cold_meta_snapshot(&up.cold);
    let blob = CrateMetadataBlob {
        header: RmetaHeader {
            magic: RUXM01_MAGIC,
            version: RUXM01_VERSION,
            target_id: 0,
            crate_type: 2,
            edition: 21,
            flags: 0,
            crate_svh: svh,
            crate_name_off: 64,
            crate_name_len: crate_name.len() as u32,
            exports_off: 0,
            exports_len: 0,
            ruxast_off: 0,
            ruxast_len: ruxast_bytes.len() as u32,
            cold_off: 0,
            cold_len: cold_bytes.len() as u32,
            header_checksum: 0,
        },
        crate_name: crate_name.to_string(),
        deps: Vec::new(),
        link_libs: vec![ExternLinkLib {
            name: "m".to_string(),
            kind: LinkLibKind::Dylib,
            modifiers: Vec::new(),
        }],
        symbols: up.symbols.iter_strings().to_vec(),
        exports,
        functions: up.functions,
        fn_attrs: up.fn_attrs,
        structs: up.structs,
        enums: up.enums,
        traits: up.traits,
        trait_impls: up.trait_impls,
        constants: up.constants,
        imports: up.imports,
        macro_rules: vec![ExportedMacroRule {
            name: "make_val".to_string(),
            raw_source: "#[macro_export] macro_rules! make_val { ($e:expr) => { $e + 40 }; }"
                .to_string(),
        }],
        fn_param_borrows: up.fn_param_borrows,
        fn_param_muts: up.fn_param_muts,
        fn_ret_borrows: up.fn_ret_borrows,
        struct_has_drop: up.struct_has_drop,
        struct_field_borrows: up.struct_field_borrows,
        ruxast_bytes,
        cold_bytes,
        type_arena: crate::core::snapshot_type_arena(),
    };
    let exports_bytes = encode_exports_section(&blob);
    let exports_off = 64 + crate_name.len() as u32;
    let ruxast_off = exports_off + exports_bytes.len() as u32;
    let cold_off = ruxast_off + blob.ruxast_bytes.len() as u32;
    let hdr = RmetaHeader {
        exports_off,
        exports_len: exports_bytes.len() as u32,
        ruxast_off,
        ruxast_len: blob.ruxast_bytes.len() as u32,
        cold_off,
        cold_len: blob.cold_bytes.len() as u32,
        ..blob.header
    };
    let mut raw = Vec::new();
    raw.extend_from_slice(&hdr.finalize_bytes());
    raw.extend_from_slice(crate_name.as_bytes());
    raw.extend_from_slice(&exports_bytes);
    raw.extend_from_slice(&blob.ruxast_bytes);
    raw.extend_from_slice(&blob.cold_bytes);
    raw
}

#[test]
fn rlib_ar_extraction_and_extern_crate_injection() {
    let rmeta_bytes = build_sample_dep_rmeta("dep", "v1");
    let rlib_bytes = make_ar_archive(&[("dep.o", b"\x7fELF"), ("lib.rmeta", &rmeta_bytes)]);
    let mut externs = ExternCrateTable::new();
    let entry = externs
        .insert_auto_bytes("dep", &rlib_bytes)
        .expect("decode rlib");
    assert_eq!(entry.crate_name, "dep");
    assert!(!entry.blob.macro_rules.is_empty());

    let resolved_fn = resolve_extern_path(&externs, "dep::add_pair").expect("resolve fn");
    assert_eq!(resolved_fn.kind, ExternItemKind::Function);
    assert!(resolved_fn.link_name.starts_with("_R"));
    let resolved_macro = resolve_extern_path(&externs, "dep::make_val").expect("resolve macro");
    assert_eq!(resolved_macro.kind, ExternItemKind::MacroRules);

    let downstream_src = r#"
        use dep::add_pair;
        fn main() -> i32 {
            let p = dep::Pair { left: dep::make_val!(2), right: 3 };
            add_pair(p)
        }
    "#;
    let (table, state) =
        parse_module_with_externs(downstream_src, &externs).expect("parse with externs");
    assert!(table
        .structs
        .iter()
        .any(|s| table.symbols.resolve(s.name) == "dep::Pair"));
    let add_pair_sym = table
        .symbols
        .lookup("dep::add_pair")
        .expect("dep::add_pair sym");
    assert!(table
        .cold
        .pools()
        .ext
        .view()
        .extern_fns
        .iter()
        .any(|ef| ef.local_name == add_pair_sym && ef.link_name.starts_with("_R")));
    assert!(
        (state
            .extern_fn_sigs
            .get(&add_pair_sym)
            .expect("sig")
            .fn_flags()
            & FN_FLAG_EXTERN)
            != 0
    );
    assert!(state
        .staged_templates
        .iter()
        .any(|t| t.qual_name == "dep::inc"));
    assert!(table
        .cold
        .pools()
        .proc_macro_defs
        .iter()
        .any(|pm| table.symbols.resolve(pm.macro_name) == "MyDerive"));
}
