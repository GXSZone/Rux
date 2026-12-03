//! Wave A6 View-Mask Soundness & Precision Test Suite.
//!
//! Verifies:
//! 1. Exact intra-module `FieldAccessFootprint` split-borrow precision on >16-field structs (20 & 70 fields).
//! 2. Mandatory conservative fallback on cross-module 64B `FunctionSignature` boundaries (no unsound misses).
//! 3. Zero-regression behavior for `<= 16`-field structs (`Exact16` & `samples/view_borrow_killer.rs`).

use rux::core::pod_ast::{AstTable, FunctionSignature};
use rux::sema::{
    populate_ast_view_masks, populate_signature_view_mask, signature_has_view_mask_overflow,
    SemaAnalyzer, VIEW_MASK_OVERFLOW_BIT,
};
use rux::syntax::PodParser;
use std::fs;

fn build_struct_decl(name: &str, field_count: usize) -> String {
    let mut fields = String::new();
    for i in 0..field_count {
        if i > 0 {
            fields.push_str(", ");
        }
        fields.push_str(&format!("pub f{}: i32", i));
    }
    format!("pub struct {} {{ {} }}\n", name, fields)
}

fn build_struct_init(name: &str, field_count: usize) -> String {
    let mut inits = String::new();
    for i in 0..field_count {
        if i > 0 {
            inits.push_str(", ");
        }
        inits.push_str(&format!("f{}: {}", i, i));
    }
    format!("{} {{ {} }}", name, inits)
}

fn parse_and_populate(src: &str) -> AstTable {
    let mut tbl = PodParser::parse_module(src)
        .unwrap_or_else(|e| panic!("parse failed: {:?}\nsource:\n{}", e, src));
    populate_ast_view_masks(&mut tbl);
    tbl
}

fn collect_module_sigs(table: &AstTable, with_overflow_flag: bool) -> Vec<FunctionSignature> {
    table
        .functions
        .iter()
        .map(|f| {
            let mut sig = table.signature("", Some(f));
            if with_overflow_flag {
                populate_signature_view_mask(table, f, &mut sig);
            }
            sig
        })
        .collect()
}

fn find_fn<'a>(table: &'a AstTable, name: &str) -> &'a rux::core::pod_ast::FunctionDef {
    table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == name)
        .unwrap_or_else(|| panic!("missing function `{}`", name))
}

#[test]
fn test_intra_module_20_fields_exact_split_borrow_and_overflow_masks() {
    let decl = build_struct_decl("Wide20", 20);
    let init = build_struct_init("Wide20", 20);

    let methods = r#"
impl Wide20 {
    pub fn read_f16(&self) -> i32 { self.f16 }
    pub fn bump_f16(&mut self, d: i32) { self.f16 += d; }
    pub fn bump_f17(&mut self, d: i32) { self.f17 += d; }
    pub fn bump_f2(&mut self, d: i32) { self.f2 += d; }
    pub fn outer_bump_f17(&mut self) { self.bump_f17(1); }
}
"#;

    // 1. Intra-module disjoint high-order split borrows (&mut self.f16 + bump_f17/outer_bump_f17/bump_f2) must pass.
    let ok_src = format!(
        "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r16: &mut i32 = &mut w.f16;\n    w.bump_f17(5);\n    w.outer_bump_f17();\n    w.bump_f2(3);\n    *r16 += 10;\n}}\n",
        decl, methods, init
    );
    let ok_tbl = parse_and_populate(&ok_src);
    let f_bump17 = find_fn(&ok_tbl, "Wide20::bump_f17");
    let f_outer17 = find_fn(&ok_tbl, "Wide20::outer_bump_f17");
    let f_read16 = find_fn(&ok_tbl, "Wide20::read_f16");
    let f_bump2 = find_fn(&ok_tbl, "Wide20::bump_f2");

    assert_eq!(f_bump17.self_write_mask, 1u16 << 15);
    assert_eq!(f_outer17.self_write_mask, 1u16 << 15);
    assert_eq!(f_read16.self_read_mask, 1u16 << 15);
    assert_eq!(f_bump2.self_write_mask, 1u16 << 2);

    let mut sig_17 = ok_tbl.signature("", Some(f_bump17));
    populate_signature_view_mask(&ok_tbl, f_bump17, &mut sig_17);
    assert_ne!(sig_17._reserved & VIEW_MASK_OVERFLOW_BIT, 0);
    assert!(signature_has_view_mask_overflow(&sig_17));

    let mut sig_2 = ok_tbl.signature("", Some(f_bump2));
    populate_signature_view_mask(&ok_tbl, f_bump2, &mut sig_2);
    assert_eq!(sig_2._reserved & VIEW_MASK_OVERFLOW_BIT, 0);
    assert!(!signature_has_view_mask_overflow(&sig_2));

    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok() && ok_rep.interproc_view_borrows >= 3,
        "Expected exact intra-module 20-field split-borrows to pass, got {:?}",
        ok_rep
    );

    // 2. Intra-module direct & transitive overlaps on f17 must be rejected with E0499.
    for call_expr in ["w.bump_f17(5);", "w.outer_bump_f17();"] {
        let bad_src = format!(
            "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r17: &mut i32 = &mut w.f17;\n    {}\n    *r17 += 1;\n}}\n",
            decl, methods, init, call_expr
        );
        let bad_tbl = parse_and_populate(&bad_src);
        let bad_rep = SemaAnalyzer::analyze(&bad_tbl);
        assert!(
            bad_rep.diagnostics.iter().any(|d| d.code == "E0499"),
            "Expected E0499 for overlapping intra-module `{}` with &mut w.f17, got {:?}",
            call_expr,
            bad_rep.diagnostics
        );
    }

    // 3. Intra-module read vs active &mut f16 -> E0502; read vs active &f16 -> pass.
    let bad_rd_src = format!(
        "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r16: &mut i32 = &mut w.f16;\n    let _ = w.read_f16();\n    *r16 += 1;\n}}\n",
        decl, methods, init
    );
    let bad_rd_rep = SemaAnalyzer::analyze(&parse_and_populate(&bad_rd_src));
    assert!(
        bad_rd_rep.diagnostics.iter().any(|d| d.code == "E0502"),
        "Expected E0502 when reading f16 while &mut w.f16 active, got {:?}",
        bad_rd_rep.diagnostics
    );

    let ok_rd_src = format!(
        "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r16: &i32 = &w.f16;\n    let v: i32 = w.read_f16();\n    let _ = *r16 + v;\n}}\n",
        decl, methods, init
    );
    let ok_rd_rep = SemaAnalyzer::analyze(&parse_and_populate(&ok_rd_src));
    assert!(
        ok_rd_rep.is_ok(),
        "Expected shared &w.f16 + read_f16() to pass, got {:?}",
        ok_rd_rep.diagnostics
    );
}

#[test]
fn test_intra_module_70_fields_multiword_footprint_and_transitive_call() {
    let decl = build_struct_decl("Wide70", 70);
    let init = build_struct_init("Wide70", 70);

    let methods = r#"
impl Wide70 {
    pub fn read_f68(&self) -> i32 { self.f68 }
    pub fn bump_f68(&mut self) { self.f68 += 1; }
    pub fn bump_f69(&mut self) { self.f69 += 1; }
    pub fn outer_bump_f69(&mut self) { self.bump_f69(); }
}
"#;

    // f68 and f69 live in the second u64 word (bits 68 and 69 >= 64).
    let ok_src = format!(
        "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r68: &mut i32 = &mut w.f68;\n    w.bump_f69();\n    w.outer_bump_f69();\n    *r68 += 1;\n}}\n",
        decl, methods, init
    );
    let ok_rep = SemaAnalyzer::analyze(&parse_and_populate(&ok_src));
    assert!(
        ok_rep.is_ok() && ok_rep.interproc_view_borrows >= 2,
        "Expected 70-field disjoint borrows (f68 vs f69) to pass, got {:?}",
        ok_rep
    );

    let bad_src = format!(
        "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r69: &mut i32 = &mut w.f69;\n    w.outer_bump_f69();\n    *r69 += 1;\n}}\n",
        decl, methods, init
    );
    let bad_rep = SemaAnalyzer::analyze(&parse_and_populate(&bad_src));
    assert!(
        bad_rep.diagnostics.iter().any(|d| d.code == "E0499"),
        "Expected E0499 for transitive f69 mutation while &mut w.f69 active, got {:?}",
        bad_rep.diagnostics
    );

    let bad_rd_src = format!(
        "{}\n{}\nfn main() {{\n    let mut w = {};\n    let r68: &mut i32 = &mut w.f68;\n    let _ = w.read_f68();\n    *r68 += 1;\n}}\n",
        decl, methods, init
    );
    let bad_rd_rep = SemaAnalyzer::analyze(&parse_and_populate(&bad_rd_src));
    assert!(
        bad_rd_rep.diagnostics.iter().any(|d| d.code == "E0502"),
        "Expected E0502 for reading f68 while &mut w.f68 active, got {:?}",
        bad_rd_rep.diagnostics
    );
}

#[test]
fn test_cross_module_20_and_70_fields_conservative_soundness_fallback() {
    let decl20 = build_struct_decl("Wide20", 20);
    let init20 = build_struct_init("Wide20", 20);
    let mod_a_20 = format!(
        "{}\nimpl Wide20 {{\n    pub fn touch_f18(&mut self) {{ self.f18 += 1; }}\n    pub fn read_f18(&self) -> i32 {{ self.f18 }}\n    pub fn touch_f2(&mut self) {{ self.f2 += 1; }}\n}}\n",
        decl20
    );
    let tbl_a_20 = parse_and_populate(&mod_a_20);

    for with_overflow_flag in [false, true] {
        let ext_sigs = collect_module_sigs(&tbl_a_20, with_overflow_flag);

        // 1. Active &mut s.f16 + cross-module touch_f18 (both method & path syntax) -> E0499!
        for call_stmt in [
            "s.touch_f18();",
            "Wide20::touch_f18(&mut s);",
            "mod_a::Wide20::touch_f18(&mut s);",
        ] {
            let caller_src = format!(
                "{}\nfn main() {{\n    let mut s = {};\n    let r16: &mut i32 = &mut s.f16;\n    {}\n    *r16 += 1;\n}}\n",
                decl20, init20, call_stmt
            );
            let caller_tbl = parse_and_populate(&caller_src);
            let rep = SemaAnalyzer::analyze_with_external_sigs(&caller_tbl, &ext_sigs);
            assert!(
                rep.diagnostics.iter().any(|d| d.code == "E0499"),
                "overflow_flag={}: expected conservative E0499 for `&mut s.f16` + `{}` , got {:?}",
                with_overflow_flag,
                call_stmt,
                rep.diagnostics
            );
        }

        // 2. Active &s.f16 + cross-module touch_f18 -> E0502!
        let shr_mut_src = format!(
            "{}\nfn main() {{\n    let mut s = {};\n    let r16: &i32 = &s.f16;\n    s.touch_f18();\n    let _ = *r16;\n}}\n",
            decl20, init20
        );
        let shr_mut_rep = SemaAnalyzer::analyze_with_external_sigs(
            &parse_and_populate(&shr_mut_src),
            &ext_sigs,
        );
        assert!(
            shr_mut_rep.diagnostics.iter().any(|d| d.code == "E0502"),
            "expected conservative E0502 for `&s.f16` + cross-module touch_f18, got {:?}",
            shr_mut_rep.diagnostics
        );

        // 3. Active &mut s.f15 (pos == 15) + cross-module touch_f18 -> E0499!
        let f15_src = format!(
            "{}\nfn main() {{\n    let mut s = {};\n    let r15: &mut i32 = &mut s.f15;\n    s.touch_f18();\n    *r15 += 1;\n}}\n",
            decl20, init20
        );
        let f15_rep =
            SemaAnalyzer::analyze_with_external_sigs(&parse_and_populate(&f15_src), &ext_sigs);
        assert!(
            f15_rep.diagnostics.iter().any(|d| d.code == "E0499"),
            "expected conservative E0499 for `&mut s.f15` + cross-module touch_f18, got {:?}",
            f15_rep.diagnostics
        );

        // 4. Active &mut s.f16 + cross-module read_f18 -> E0502!
        let rd_mut_src = format!(
            "{}\nfn main() {{\n    let mut s = {};\n    let r16: &mut i32 = &mut s.f16;\n    let _ = s.read_f18();\n    *r16 += 1;\n}}\n",
            decl20, init20
        );
        let rd_mut_rep =
            SemaAnalyzer::analyze_with_external_sigs(&parse_and_populate(&rd_mut_src), &ext_sigs);
        assert!(
            rd_mut_rep.diagnostics.iter().any(|d| d.code == "E0502"),
            "expected conservative E0502 for `&mut s.f16` + cross-module read_f18, got {:?}",
            rd_mut_rep.diagnostics
        );

        // 5. Active &s.f16 + cross-module read_f18 -> shared concurrent read allowed!
        let rd_shr_src = format!(
            "{}\nfn main() {{\n    let mut s = {};\n    let r16: &i32 = &s.f16;\n    let v: i32 = s.read_f18();\n    let _ = *r16 + v;\n}}\n",
            decl20, init20
        );
        let rd_shr_rep =
            SemaAnalyzer::analyze_with_external_sigs(&parse_and_populate(&rd_shr_src), &ext_sigs);
        assert!(
            rd_shr_rep.is_ok(),
            "expected shared `&s.f16` + cross-module read_f18 to pass, got {:?}",
            rd_shr_rep.diagnostics
        );

        // 6. Active &mut s.f16 + cross-module touch_f2 (only bit 2 set, bit 15 clear) -> safe pass!
        let f2_ok_src = format!(
            "{}\nfn main() {{\n    let mut s = {};\n    let r16: &mut i32 = &mut s.f16;\n    s.touch_f2();\n    *r16 += 1;\n}}\n",
            decl20, init20
        );
        let f2_ok_rep =
            SemaAnalyzer::analyze_with_external_sigs(&parse_and_populate(&f2_ok_src), &ext_sigs);
        assert!(
            f2_ok_rep.is_ok(),
            "expected `&mut s.f16` + cross-module touch_f2 to pass safely, got {:?}",
            f2_ok_rep.diagnostics
        );
    }

    // 7. 70-field cross-module conservative fallback: &mut s.f68 + touch_f69 -> E0499!
    let decl70 = build_struct_decl("Wide70", 70);
    let init70 = build_struct_init("Wide70", 70);
    let mod_a_70 = format!(
        "{}\nimpl Wide70 {{ pub fn touch_f69(&mut self) {{ self.f69 += 1; }} }}\n",
        decl70
    );
    let tbl_a_70 = parse_and_populate(&mod_a_70);
    let sigs_70 = collect_module_sigs(&tbl_a_70, true);
    let caller_70_src = format!(
        "{}\nfn main() {{\n    let mut s = {};\n    let r68: &mut i32 = &mut s.f68;\n    s.touch_f69();\n    *r68 += 1;\n}}\n",
        decl70, init70
    );
    let rep_70 = SemaAnalyzer::analyze_with_external_sigs(
        &parse_and_populate(&caller_70_src),
        &sigs_70,
    );
    assert!(
        rep_70.diagnostics.iter().any(|d| d.code == "E0499"),
        "expected conservative E0499 on 70-field cross-module call, got {:?}",
        rep_70.diagnostics
    );
}

#[test]
fn test_cross_module_missing_struct_def_and_reserved_overflow_bit_soundness() {
    let decl20 = build_struct_decl("Wide20", 20);
    let mod_a = format!(
        "{}\nimpl Wide20 {{\n    pub fn zeroed() -> Self {{ {} }}\n    pub fn touch_f18(&mut self) {{ self.f18 += 1; }}\n}}\n",
        decl20,
        build_struct_init("Wide20", 20)
    );
    let tbl_a = parse_and_populate(&mod_a);
    let mut ext_sigs = collect_module_sigs(&tbl_a, true);

    // Also synthesize a pure `_reserved = VIEW_MASK_OVERFLOW_BIT` external signature with zeroed masks
    // to verify fallback detection on `_reserved` bit 3 alone.
    let mut overflow_only_sig = ext_sigs[0];
    overflow_only_sig.name_hash = {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in b"Wide20::opaque_hi" {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    };
    overflow_only_sig.self_read_mask = 0;
    overflow_only_sig.self_write_mask = 0;
    overflow_only_sig._reserved = VIEW_MASK_OVERFLOW_BIT;
    ext_sigs.push(overflow_only_sig);

    // Consumer does not declare `Wide20` locally; borrows `s.f16` across module boundary.
    let mod_b = r#"
use crate::mod_a::Wide20;
fn main() {
    let mut s = Wide20::zeroed();
    let r16: &mut i32 = &mut s.f16;
    Wide20::touch_f18(&mut s);
    *r16 += 1;
}
"#;
    let tbl_b = parse_and_populate(mod_b);
    let rep_b = SemaAnalyzer::analyze_with_external_sigs(&tbl_b, &ext_sigs);
    assert!(
        rep_b.diagnostics.iter().any(|d| d.code == "E0499"),
        "expected conservative E0499 even without local StructDef in caller module, got {:?}",
        rep_b.diagnostics
    );

    let caller_reserved_src = format!(
        "{}\nfn main() {{\n    let mut s = {};\n    let r16: &mut i32 = &mut s.f16;\n    Wide20::opaque_hi(&mut s);\n    *r16 += 1;\n}}\n",
        decl20,
        build_struct_init("Wide20", 20)
    );
    let rep_res = SemaAnalyzer::analyze_with_external_sigs(
        &parse_and_populate(&caller_reserved_src),
        &ext_sigs,
    );
    assert!(
        rep_res.diagnostics.iter().any(|d| d.code == "E0499"),
        "expected E0499 when `_reserved & VIEW_MASK_OVERFLOW_BIT != 0`, got {:?}",
        rep_res.diagnostics
    );
}

#[test]
fn test_16_field_fast_path_and_existing_view_borrow_parity() {
    let decl16 = build_struct_decl("Exact16", 16);
    let init16 = build_struct_init("Exact16", 16);
    let methods16 = r#"
impl Exact16 {
    pub fn bump_f14(&mut self) { self.f14 += 1; }
    pub fn bump_f15(&mut self) { self.f15 += 1; }
}
"#;
    let mod_a = format!("{}\n{}", decl16, methods16);
    let tbl_a = parse_and_populate(&mod_a);
    let f14 = find_fn(&tbl_a, "Exact16::bump_f14");
    let f15 = find_fn(&tbl_a, "Exact16::bump_f15");
    assert_eq!(f14.self_write_mask, 1u16 << 14);
    assert_eq!(f15.self_write_mask, 1u16 << 15);
    let mut sig15 = tbl_a.signature("", Some(f15));
    populate_signature_view_mask(&tbl_a, f15, &mut sig15);
    assert_eq!(sig15._reserved & VIEW_MASK_OVERFLOW_BIT, 0);

    let ext_sigs = collect_module_sigs(&tbl_a, true);
    let ok_src = format!(
        "{}\n{}\nfn main() {{\n    let mut s = {};\n    let r14: &mut i32 = &mut s.f14;\n    s.bump_f15();\n    *r14 += 1;\n}}\n",
        decl16, methods16, init16
    );
    let ok_rep = SemaAnalyzer::analyze(&parse_and_populate(&ok_src));
    assert!(ok_rep.is_ok(), "Exact16 intra-module disjoint failed: {:?}", ok_rep.diagnostics);

    let cross_ok_src = format!(
        "{}\nfn main() {{\n    let mut s = {};\n    let r14: &mut i32 = &mut s.f14;\n    s.bump_f15();\n    *r14 += 1;\n}}\n",
        decl16, init16
    );
    let cross_ok_rep =
        SemaAnalyzer::analyze_with_external_sigs(&parse_and_populate(&cross_ok_src), &ext_sigs);
    assert!(
        cross_ok_rep.is_ok(),
        "Exact16 cross-module f14 vs f15 must remain exact and pass: {:?}",
        cross_ok_rep.diagnostics
    );

    let cross_bad_src = format!(
        "{}\nfn main() {{\n    let mut s = {};\n    let r15: &mut i32 = &mut s.f15;\n    s.bump_f15();\n    *r15 += 1;\n}}\n",
        decl16, init16
    );
    let cross_bad_rep =
        SemaAnalyzer::analyze_with_external_sigs(&parse_and_populate(&cross_bad_src), &ext_sigs);
    assert!(
        cross_bad_rep.diagnostics.iter().any(|d| d.code == "E0499"),
        "Exact16 cross-module f15 overlap must report E0499: {:?}",
        cross_bad_rep.diagnostics
    );

    let killer_src = fs::read_to_string("samples/view_borrow_killer.rs").unwrap();
    let k_rep = SemaAnalyzer::analyze(&parse_and_populate(&killer_src));
    assert!(k_rep.is_ok() && k_rep.interproc_view_borrows == 2);
}
