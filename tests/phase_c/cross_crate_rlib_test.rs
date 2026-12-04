//! # Phase C3 End-to-End Cross-Crate `.rmeta` + `.rlib` Integration Suite
//!
//! Exercises the full Wave C3 pipeline from `.rmeta` (`RUXM01`) and relocatable `.obj`/`.o`
//! packaging into `.rlib` (`!<arch>\n`), through downstream `--extern` resolution
//! (`parse_module_with_externs` -> `analyze_with_extern_crates` -> `lower_module_with_extern_crates`
//! -> `StaticLinker::link_*_with_ext`), HostJIT & native PE32+ execution, `rustc -O` parity,
//! Weak-ODR / COMDAT deduplication, SVH (`E0460`) / privacy (`E0603`) / coherence (`E0117`),
//! multi-target ELF64 / Mach-O object roundtrips, and `#![no_std]` zero-bloat isolation.

use rux::core::ext_meta::CrateType;
use rux::core::rmeta::{
    mangle_crate_pub_symbol, mangle_mono_symbol, CrateMetadataBlob, ExportItemKind,
    ExportedMacroRule, ExternCrateRef, RUXM01_MAGIC,
};
use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, JitExecutor};
use rux::link::ext::{parse_ext_object, ExtInput, ExtLinkOptions, ExtObjectArch, ExtSymBinding};
use rux::link::{emit_relocatable_object, is_weak_odr_symbol, StaticLinker};
use rux::mir::{compute_mono_sig_hash, ExternCrateRegistry, MirLowerer};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::service::{
    collect_exported_fn_symbols, compute_input_svh, decode_rmeta_artifact,
    default_rlib_object_name, encode_rmeta_artifact, pack_rlib_archive, unpack_rlib_archive,
    verify_extern_svh, RmetaBuildInput, EDITION_2021,
};
use rux::syntax::extern_crate::{parse_module_with_externs, ExternCrateTable};
use rux::syntax::PodParser;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rux_c3_{}_{}_{}", tag, std::process::id(), seq));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

struct BuiltCrateArtifact {
    svh: u64,
    rmeta_bytes: Vec<u8>,
    rlib_bytes: Vec<u8>,
}

fn compile_library_crate(
    crate_name: &str,
    src: &str,
    macro_rules: &[ExportedMacroRule],
    deps: &[ExternCrateRef],
    metadata_flag: Option<&str>,
    target: TargetTriple,
) -> BuiltCrateArtifact {
    let mut ast = PodParser::parse_module(src)
        .unwrap_or_else(|e| panic!("parse upstream `{}` failed: {:?}", crate_name, e));
    populate_ast_view_masks(&mut ast);
    let sema = SemaAnalyzer::analyze(&ast);
    assert!(
        sema.is_ok(),
        "sema upstream `{}` failed: {:?}",
        crate_name,
        sema.diagnostics
    );

    let input = RmetaBuildInput {
        ast: &ast,
        crate_name,
        target,
        edition: EDITION_2021,
        metadata_flag,
        crate_type: CrateType::Rlib,
        deps,
        macro_rules,
        exported_symbols: &[],
    };
    let svh = compute_input_svh(&input);
    let rmeta_bytes = encode_rmeta_artifact(&input);
    assert!(rmeta_bytes.starts_with(&RUXM01_MAGIC));

    let mir = MirLowerer::lower_module_for_target(&ast, OptLevel::O0, target);
    let objects = StaticLinker::compile_module_objects(&mir, target, OptLevel::O0);
    let public_mangled = collect_exported_fn_symbols(&ast, crate_name, svh);
    let obj_bytes =
        emit_relocatable_object(target, crate_name, svh, &objects, &[], &public_mangled)
            .unwrap_or_else(|e| panic!("emit_relocatable_object `{}` failed: {}", crate_name, e));
    let obj_name = default_rlib_object_name(crate_name, svh, target);
    let rlib_bytes = pack_rlib_archive(crate_name, svh, &rmeta_bytes, &obj_name, &obj_bytes, &[])
        .unwrap_or_else(|e| panic!("pack_rlib_archive `{}` failed: {}", crate_name, e));

    BuiltCrateArtifact {
        svh,
        rmeta_bytes,
        rlib_bytes,
    }
}

fn run_rustc_reference(src: &str, tag: &str) -> (i32, String) {
    let tmp = make_temp_dir(tag);
    let rs_path = tmp.0.join("ref_app.rs");
    let exe_path = tmp
        .0
        .join(if cfg!(windows) { "ref_app.exe" } else { "ref_app" });
    fs::write(&rs_path, src).expect("write rustc reference");
    let compile = Command::new("rustc")
        .arg("-O")
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("invoke rustc -O");
    assert!(
        compile.status.success(),
        "rustc -O failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&exe_path).output().expect("run rustc binary");
    (
        run.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&run.stdout)
            .replace("\r\n", "\n")
            .into(),
    )
}

#[test]
fn test_cross_crate_rlib_host_jit_native_pe_and_rustc_parity() {
    let crate_a_src = r#"
        pub struct Pair {
            pub left: i32,
            pub right: i32,
        }

        impl Pair {
            pub fn new(left: i32, right: i32) -> Pair {
                Pair { left: left, right: right }
            }

            pub fn sum(&self) -> i32 {
                self.left + self.right
            }
        }

        pub enum OpKind {
            Add,
            Weighted(i32),
        }

        pub trait Scorable {
            fn score(&self) -> i32;
        }

        impl Scorable for Pair {
            fn score(&self) -> i32 {
                self.left * 2 + self.right
            }
        }

        pub struct Boxed<T> {
            pub val: T,
        }

        pub fn box_probe(v: i32) -> i32 {
            let b = Boxed { val: v };
            b.val
        }

        pub fn map_pair<T>(x: T, y: T) -> T {
            x
        }

        pub fn eval_choice(p: Pair, op: OpKind) -> i32 {
            match op {
                OpKind::Add => p.left + p.right,
                OpKind::Weighted(w) => p.left * w + p.right,
            }
        }

        pub fn combine_nums(a: i32, b: i32) -> i32 {
            a * 3 + b
        }
    "#;

    let macro_src = "#[macro_export] macro_rules! add_bias { ($e:expr) => { $e + 7 }; }";
    let macros = vec![ExportedMacroRule {
        name: "add_bias".to_string(),
        raw_source: macro_src.to_string(),
    }];

    let host = TargetTriple::host();
    let crate_a = compile_library_crate("crate_a", crate_a_src, &macros, &[], None, host);

    let tmp = make_temp_dir("e2e_parity");
    let rmeta_path = tmp.0.join("libcrate_a.rmeta");
    let rlib_path = tmp.0.join("libcrate_a.rlib");
    fs::write(&rmeta_path, &crate_a.rmeta_bytes).unwrap();
    fs::write(&rlib_path, &crate_a.rlib_bytes).unwrap();

    // Verify decoded `.rmeta` matches RUXM01 and contains exports/macros.
    let decoded = decode_rmeta_artifact(&fs::read(&rmeta_path).unwrap()).expect("decode rmeta");
    assert_eq!(decoded.crate_name, "crate_a");
    assert_eq!(decoded.header.crate_svh, crate_a.svh);
    assert!(decoded
        .exports
        .iter()
        .any(|e| e.kind == ExportItemKind::Function && !e.is_generic));
    assert!(decoded
        .exports
        .iter()
        .any(|e| e.kind == ExportItemKind::Function && e.is_generic));

    let mut externs = ExternCrateTable::new();
    externs
        .register_extern_spec(&format!("crate_a={}", rlib_path.display()))
        .expect("register --extern crate_a");

    let app_src = r#"
        use crate_a::{combine_nums, eval_choice, map_pair};

        fn main() -> i32 {
            let p = crate_a::Pair { left: crate_a::add_bias!(3), right: 4 };
            let s = p.sum();
            let sc = p.score();
            let ch = eval_choice(p, crate_a::OpKind::Weighted(2));
            let m = map_pair(5, 9);
            let base = combine_nums(m, s);
            let b_val = crate_a::box_probe(6);
            let total = base + sc + ch + b_val;
            println!("s={} sc={} ch={} base={} total={}", s, sc, ch, base, total);
            total
        }
    "#;

    let (mut app_ast, _state) =
        parse_module_with_externs(app_src, &externs).expect("parse_module_with_externs");
    populate_ast_view_masks(&mut app_ast);
    let sema = SemaAnalyzer::analyze_with_extern_crates(&app_ast, &externs.blobs());
    assert!(
        sema.is_ok(),
        "downstream sema failed: {:?}",
        sema.diagnostics
    );

    let reg = ExternCrateRegistry::from_blobs(&externs.blobs()).expect("ExternCrateRegistry");
    let ext_opts = ExtLinkOptions {
        inputs: vec![ExtInput::FilePath(rlib_path.clone())],
        ..Default::default()
    };

    for opt in [OptLevel::O0, OptLevel::O2] {
        let mir = MirLowerer::lower_module_with_extern_crates(&app_ast, &reg, opt, host);
        assert!(
            mir.functions
                .iter()
                .any(|f| f.symbol_name.starts_with("_RM_") && f.symbol_name.contains("map_pair")),
            "expected monomorphized _RM_* symbol for crate_a::map_pair at {:?}",
            opt
        );

        let jit_img = StaticLinker::link_host_jit_with_ext(
            &mir,
            opt,
            JitExecutor::host_callbacks(),
            &ext_opts,
        )
        .expect("link_host_jit_with_ext failed");
        let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("HostJIT exec failed");

        let native_img = StaticLinker::link_standalone_with_ext(&mir, host, opt, &ext_opts)
            .expect("link_standalone_with_ext failed");
        let bin = emit_binary(&native_img, 0, 0).expect("emit_binary failed");
        let exe_path = tmp.0.join(if cfg!(windows) {
            format!("app_{:?}.exe", opt)
        } else {
            format!("app_{:?}", opt)
        });
        fs::write(&exe_path, &bin.bytes).unwrap();
        let nat_out = Command::new(&exe_path).output().expect("run native exe");
        let nat_code = nat_out.status.code().unwrap_or(-1);
        let nat_stdout = String::from_utf8_lossy(&nat_out.stdout).replace("\r\n", "\n");

        assert_eq!(
            jit_rep.exit_code, nat_code,
            "exit mismatch at {:?}: jit_out={:?} nat_out={:?}",
            opt, jit_rep.stdout, nat_stdout
        );
        assert_eq!(
            jit_rep.stdout.replace("\r\n", "\n"),
            nat_stdout,
            "stdout mismatch at {:?}",
            opt
        );
        assert_eq!(jit_rep.live_allocs, 0, "JIT leak at {:?}", opt);

        if opt == OptLevel::O2 {
            let rustc_ref = format!(
                r#"
                mod crate_a {{
                    #[derive(Clone, Copy)]
                    pub struct Pair {{
                        pub left: i32,
                        pub right: i32,
                    }}
                    impl Pair {{
                        pub fn sum(&self) -> i32 {{ self.left + self.right }}
                    }}
                    pub enum OpKind {{
                        Add,
                        Weighted(i32),
                    }}
                    pub trait Scorable {{
                        fn score(&self) -> i32;
                    }}
                    impl Scorable for Pair {{
                        fn score(&self) -> i32 {{ self.left * 2 + self.right }}
                    }}
                    pub struct Boxed<T> {{
                        pub val: T,
                    }}
                    pub fn box_probe(v: i32) -> i32 {{
                        let b = Boxed {{ val: v }};
                        b.val
                    }}
                    pub fn map_pair<T>(x: T, _y: T) -> T {{ x }}
                    pub fn eval_choice(p: Pair, op: OpKind) -> i32 {{
                        match op {{
                            OpKind::Add => p.left + p.right,
                            OpKind::Weighted(w) => p.left * w + p.right,
                        }}
                    }}
                    pub fn combine_nums(a: i32, b: i32) -> i32 {{ a * 3 + b }}
                    #[macro_export]
                    macro_rules! add_bias {{ ($e:expr) => {{ $e + 7 }}; }}
                    pub use add_bias;
                }}
                use crate_a::{{combine_nums, eval_choice, map_pair, Scorable}};
                fn main() {{
                    let p = crate_a::Pair {{ left: crate_a::add_bias!(3), right: 4 }};
                    let s = p.sum();
                    let sc = p.score();
                    let ch = eval_choice(p, crate_a::OpKind::Weighted(2));
                    let m = map_pair(5, 9);
                    let base = combine_nums(m, s);
                    let b_val = crate_a::box_probe(6);
                    let total = base + sc + ch + b_val;
                    println!("s={{}} sc={{}} ch={{}} base={{}} total={{}}", s, sc, ch, base, total);
                    std::process::exit(total);
                }}
                "#
            );
            let (ref_code, ref_stdout) = run_rustc_reference(&rustc_ref, "rustc_c3_parity");
            assert_eq!(nat_code, ref_code, "rustc -O exit code parity mismatch");
            assert_eq!(nat_stdout, ref_stdout, "rustc -O stdout parity mismatch");
        }
    }
}

#[test]
fn test_cross_crate_weak_odr_comdat_monomorphization_dedup() {
    let host = TargetTriple::host();
    let shared_src = r#"
        pub fn mix<T>(x: T) -> T {
            x
        }
    "#;
    let shared_ast = PodParser::parse_module(shared_src).unwrap();
    let shared_input = RmetaBuildInput::new(&shared_ast, "shared_gen", host);
    let shared_blob = decode_rmeta_artifact(&encode_rmeta_artifact(&shared_input)).unwrap();
    let shared_reg = ExternCrateRegistry::from_blobs(&[shared_blob]).unwrap();

    let mono_sym = mangle_mono_symbol(
        compute_mono_sig_hash(
            "shared_gen",
            "mix",
            &[rux::core::TypeId::I32],
            rux::core::TypeId::I32,
            &[rux::core::TypeId::I32],
            &shared_ast,
        ),
        "shared_gen::mix",
    );
    assert!(is_weak_odr_symbol(&mono_sym));

    let build_consumer_rlib = |crate_name: &str, fn_name: &str, bias: i32| -> (Vec<u8>, String) {
        let src = format!(
            r#"
            pub fn {fn_name}(v: i32) -> i32 {{
                shared_gen::mix(v) + {bias}
            }}
            "#,
            fn_name = fn_name,
            bias = bias
        );
        let mut ast = PodParser::parse_module(&src).unwrap();
        populate_ast_view_masks(&mut ast);
        let mir = MirLowerer::lower_module_with_extern_crates(&ast, &shared_reg, OptLevel::O0, host);
        let objects = StaticLinker::compile_module_objects(&mir, host, OptLevel::O0);
        let input = RmetaBuildInput::new(&ast, crate_name, host);
        let svh = compute_input_svh(&input);
        let rmeta_bytes = encode_rmeta_artifact(&input);
        let pub_sym = mangle_crate_pub_symbol(svh, crate_name, "", fn_name);
        let obj_bytes = emit_relocatable_object(
            host,
            crate_name,
            svh,
            &objects,
            &[],
            &[(fn_name.to_string(), pub_sym.clone())],
        )
        .expect("emit relocatable");
        let obj_name = default_rlib_object_name(crate_name, svh, host);
        let rlib = pack_rlib_archive(crate_name, svh, &rmeta_bytes, &obj_name, &obj_bytes, &[])
            .expect("pack rlib");
        (rlib, pub_sym)
    };

    let (rlib_x, sym_x) = build_consumer_rlib("crate_x", "calc_x", 10);
    let (rlib_y, sym_y) = build_consumer_rlib("crate_y", "calc_y", 20);

    let unpacked_x = unpack_rlib_archive(&rlib_x).unwrap();
    let unpacked_y = unpack_rlib_archive(&rlib_y).unwrap();
    let parsed_x = parse_ext_object("x", &unpacked_x.objects[0].bytes).unwrap();
    let parsed_y = parse_ext_object("y", &unpacked_y.objects[0].bytes).unwrap();
    let has_weak_x = parsed_x.symbols.iter().any(|s| {
        s.name.starts_with("_RM_")
            && s.name.contains("mix")
            && (s.binding == ExtSymBinding::Weak
                || s.section_idx
                    .and_then(|i| parsed_x.sections.get(i))
                    .is_some_and(|sec| sec.comdat_key.is_some()))
    });
    let has_weak_y = parsed_y.symbols.iter().any(|s| {
        s.name.starts_with("_RM_")
            && s.name.contains("mix")
            && (s.binding == ExtSymBinding::Weak
                || s.section_idx
                    .and_then(|i| parsed_y.sections.get(i))
                    .is_some_and(|sec| sec.comdat_key.is_some()))
    });
    assert!(has_weak_x && has_weak_y, "both rlibs must emit Weak/COMDAT _RM_* symbols");

    let mut externs = ExternCrateTable::new();
    externs.insert_rlib_bytes("crate_x", &rlib_x).unwrap();
    externs.insert_rlib_bytes("crate_y", &rlib_y).unwrap();

    let app_src = r#"
        fn main() -> i32 {
            crate_x::calc_x(3) + crate_y::calc_y(4)
        }
    "#;
    let (mut app_ast, _) = parse_module_with_externs(app_src, &externs).unwrap();
    populate_ast_view_masks(&mut app_ast);
    let reg = ExternCrateRegistry::from_blobs(&externs.blobs()).unwrap();
    let mir = MirLowerer::lower_module_with_extern_crates(&app_ast, &reg, OptLevel::O0, host);
    let ext_opts = ExtLinkOptions {
        inputs: vec![
            ExtInput::ArchiveBytes {
                name: "libcrate_x.rlib".into(),
                bytes: rlib_x,
            },
            ExtInput::ArchiveBytes {
                name: "libcrate_y.rlib".into(),
                bytes: rlib_y,
            },
        ],
        ..Default::default()
    };

    let jit_img =
        StaticLinker::link_host_jit_with_ext(&mir, OptLevel::O0, JitExecutor::host_callbacks(), &ext_opts)
            .expect("link_host_jit_with_ext must dedup _RM_* without duplicate symbol errors");
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0).expect("JIT exec");
    assert_eq!(jit_rep.exit_code, 37);

    let native_img = StaticLinker::link_standalone_with_ext(&mir, host, OptLevel::O0, &ext_opts)
        .expect("link_standalone_with_ext must dedup _RM_* without duplicate symbol errors");
    assert!(native_img.symbol_offsets.contains_key(&sym_x));
    assert!(native_img.symbol_offsets.contains_key(&sym_y));
    let bin = emit_binary(&native_img, 0, 0).unwrap();
    let tmp = make_temp_dir("weak_odr");
    let exe_path = tmp.0.join(if cfg!(windows) { "app.exe" } else { "app" });
    fs::write(&exe_path, &bin.bytes).unwrap();
    let out = Command::new(&exe_path).output().unwrap();
    assert_eq!(out.status.code(), Some(37));
}

#[test]
fn test_e0460_svh_mismatch_and_cross_crate_privacy_coherence() {
    let host = TargetTriple::host();
    let src_v1 = r#"
        pub struct Token {
            pub id: i32,
        }
        pub trait Tag {
            fn tag(&self) -> i32;
        }
        pub fn public_api(x: i32) -> i32 {
            x + 1
        }
        pub fn secret_impl(x: i32) -> i32 {
            x * 2
        }
    "#;
    let src_v2 = r#"
        pub struct Token {
            pub id: i32,
            pub extra: i32,
        }
        pub trait Tag {
            fn tag(&self) -> i32;
        }
        pub fn public_api(x: i32) -> i32 {
            x + 2
        }
        pub fn secret_impl(x: i32) -> i32 {
            x * 2
        }
    "#;

    let art_v1 = compile_library_crate("crate_a", src_v1, &[], &[], Some("v1"), host);
    let art_v2 = compile_library_crate("crate_a", src_v2, &[], &[], Some("v2"), host);
    assert_ne!(art_v1.svh, art_v2.svh);

    let blob_v1 = decode_rmeta_artifact(&art_v1.rmeta_bytes).unwrap();
    let blob_v2 = decode_rmeta_artifact(&art_v2.rmeta_bytes).unwrap();

    let mid_ast = PodParser::parse_module("pub fn mid() -> i32 { crate_a::public_api(1) }").unwrap();
    let mid_deps = [ExternCrateRef {
        name: "crate_a".to_string(),
        svh: art_v1.svh,
    }];
    let mid_input = RmetaBuildInput {
        ast: &mid_ast,
        crate_name: "crate_b",
        target: host,
        edition: EDITION_2021,
        metadata_flag: None,
        crate_type: CrateType::Rlib,
        deps: &mid_deps,
        macro_rules: &[],
        exported_symbols: &[],
    };
    let mid_blob = decode_rmeta_artifact(&encode_rmeta_artifact(&mid_input)).unwrap();

    // Direct SVH mismatch check (`E0460`).
    verify_extern_svh(&mid_deps, &[blob_v1.clone()]).expect("v1 SVH matches");
    let svh_err = verify_extern_svh(&mid_deps, &[blob_v2.clone()])
        .expect_err("recompiled crate_a v2 must trigger E0460");
    assert!(svh_err.contains("E0460"), "got: {}", svh_err);

    // Transitive SVH mismatch in SemaAnalyzer (`E0460`).
    let ok_app = PodParser::parse_module("fn main() -> i32 { 0 }").unwrap();
    let svh_sema = SemaAnalyzer::analyze_with_extern_crates(&ok_app, &[mid_blob, blob_v2]);
    assert!(
        svh_sema.diagnostics.iter().any(|d| d.code == "E0460"),
        "expected E0460 in sema diagnostics, got {:?}",
        svh_sema.diagnostics
    );

    // Simulate non-pub upstream item by stripping `secret_impl` from `exports` while keeping its declaration.
    let mut priv_blob: CrateMetadataBlob = blob_v1.clone();
    let secret_sym_idx = priv_blob
        .symbols
        .iter()
        .position(|s| s == "secret_impl")
        .expect("secret_impl symbol");
    priv_blob
        .exports
        .retain(|e| !(e.kind == ExportItemKind::Function && e.name_sym.0 as usize == secret_sym_idx));

    let mut priv_externs = ExternCrateTable::new();
    priv_externs.insert_blob("crate_a", priv_blob).unwrap();
    let bad_priv_src = r#"
        fn main() -> i32 {
            crate_a::secret_impl(3)
        }
    "#;
    let (priv_ast, _) = parse_module_with_externs(bad_priv_src, &priv_externs).unwrap();
    let priv_sema = SemaAnalyzer::analyze_with_extern_crates(&priv_ast, &priv_externs.blobs());
    assert!(
        priv_sema.diagnostics.iter().any(|d| d.code == "E0603"),
        "expected E0603 privacy error, got {:?}",
        priv_sema.diagnostics
    );

    // Cross-crate orphan coherence check (`E0117`).
    let mut coh_externs = ExternCrateTable::new();
    coh_externs.insert_blob("crate_a", blob_v1).unwrap();
    let orphan_src = r#"
        impl crate_a::Tag for crate_a::Token {
            fn tag(&self) -> i32 { 1 }
        }
        fn main() -> i32 { 0 }
    "#;
    let (orphan_ast, _) = parse_module_with_externs(orphan_src, &coh_externs).unwrap();
    let coh_sema = SemaAnalyzer::analyze_with_extern_crates(&orphan_ast, &coh_externs.blobs());
    assert!(
        coh_sema.diagnostics.iter().any(|d| d.code == "E0117"),
        "expected E0117 coherence error, got {:?}",
        coh_sema.diagnostics
    );
}

#[test]
fn test_multi_target_relocatable_objects_and_zero_bloat_isolation() {
    let lib_src = r#"
        pub fn compute(x: i32) -> i32 {
            x * 2 + 5
        }
        pub fn passthrough<T>(v: T) -> T {
            v
        }
    "#;
    let mut ast = PodParser::parse_module(lib_src).unwrap();
    populate_ast_view_masks(&mut ast);

    for (target, exp_arch) in [
        (TargetTriple::X86_64Linux, Some(ExtObjectArch::X86_64)),
        (TargetTriple::AArch64Linux, Some(ExtObjectArch::AArch64)),
        (TargetTriple::AArch64MacOS, None),
    ] {
        let art = compile_library_crate("multi_dep", lib_src, &[], &[], None, target);
        let unpacked = unpack_rlib_archive(&art.rlib_bytes).expect("unpack multi-target rlib");
        assert_eq!(unpacked.metadata.crate_name, "multi_dep");
        assert_eq!(unpacked.objects.len(), 1);
        let obj = &unpacked.objects[0];
        assert!(obj.name.ends_with(".o"), "unexpected obj name: {}", obj.name);

        let expected_pub = mangle_crate_pub_symbol(art.svh, "multi_dep", "", "compute");
        if let Some(arch) = exp_arch {
            assert!(obj.bytes.starts_with(b"\x7FELF"), "expected ELF64 ET_REL");
            assert_eq!(u16::from_le_bytes([obj.bytes[16], obj.bytes[17]]), 1);
            let parsed = parse_ext_object(&obj.name, &obj.bytes).expect("roundtrip parse ELF64");
            assert_eq!(parsed.arch, arch);
            assert!(
                parsed
                    .symbols
                    .iter()
                    .any(|s| s.name == expected_pub && s.binding == ExtSymBinding::Global),
                "missing global symbol `{}` in ELF64",
                expected_pub
            );
        } else {
            assert_eq!(&obj.bytes[0..4], &[0xCF, 0xFA, 0xED, 0xFE]);
            assert_eq!(u32::from_le_bytes([obj.bytes[4], obj.bytes[5], obj.bytes[6], obj.bytes[7]]), 0x0100_000C);
            assert_eq!(u32::from_le_bytes([obj.bytes[12], obj.bytes[13], obj.bytes[14], obj.bytes[15]]), 1);
            let mac_sym = format!("_{}", expected_pub);
            assert!(
                obj.bytes.windows(mac_sym.len()).any(|w| w == mac_sym.as_bytes()),
                "missing Mach-O symbol `{}`",
                mac_sym
            );
        }
    }

    // Verify `#![no_std]` sample compiled without `--extern` retains 0 external bloat.
    let showcase_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join("showcase.rs");
    let showcase_src = fs::read_to_string(&showcase_path).expect("read showcase.rs");
    let mut showcase_ast = PodParser::parse_module(&showcase_src).unwrap();
    populate_ast_view_masks(&mut showcase_ast);
    assert!(showcase_ast.cold.pools().ext.view().extern_fns.is_empty());
    let sema = SemaAnalyzer::analyze(&showcase_ast);
    assert!(sema.is_ok(), "showcase sema failed: {:?}", sema.diagnostics);

    let mir = MirLowerer::lower_module_for_target(&showcase_ast, OptLevel::O2, TargetTriple::X86_64Windows);
    assert!(mir.extern_imports.is_empty(), "expected 0 extern_imports on no_std sample");
    let linked = StaticLinker::link_standalone(&mir, TargetTriple::X86_64Windows, OptLevel::O2)
        .expect("link showcase");
    assert!(linked.ext_dyn_imports.is_empty(), "expected 0 ext_dyn_imports");
    assert_eq!(linked.std_rt_mask, 0, "expected std_rt_mask == 0");
    let pe = emit_binary(&linked, 0, 0).expect("emit PE32+");
    assert!(
        pe.bytes.len() <= 2048,
        "showcase PE32+ bloated to {} bytes (> 2048)",
        pe.bytes.len()
    );
}
