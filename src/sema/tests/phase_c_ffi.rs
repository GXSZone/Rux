//! Phase C Wave C1 semantic analysis tests for `extern` unsafe boundaries,
//! variadic C calls, `#[no_mangle]`/`#[export_name]` collisions, and FFI `#[repr]`.

use crate::sema::SemaAnalyzer;
use crate::syntax::PodParser;

#[test]
fn test_extern_fn_and_static_unsafe_boundary_e0133() {
    let bad_src = r#"
extern "C" {
    fn c_abs(x: i32) -> i32;
    static EXT_VAL: i32;
    static mut EXT_MUT: i32;
}

fn bad_fn() -> i32 {
    let a = c_abs(-5);
    let b = EXT_VAL;
    EXT_MUT = 10;
    a + b
}
"#;
    let bad_tbl = PodParser::parse_module(bad_src).expect("must parse");
    let bad_rep = SemaAnalyzer::analyze(&bad_tbl);
    let e0133_count = bad_rep
        .diagnostics
        .iter()
        .filter(|d| d.code == "E0133")
        .count();
    assert_eq!(
        e0133_count, 3,
        "expected 3 E0133 errors (call, read, write), got: {:?}",
        bad_rep.diagnostics
    );

    let immut_write_src = r#"
extern "C" {
    static EXT_IMMUT: i32;
}
unsafe fn bad_write() {
    EXT_IMMUT = 42;
}
"#;
    let iw_tbl = PodParser::parse_module(immut_write_src).expect("must parse");
    let iw_rep = SemaAnalyzer::analyze(&iw_tbl);
    assert!(
        iw_rep.diagnostics.iter().any(|d| d.code == "E0594"),
        "expected E0594 on immutable extern static write: {:?}",
        iw_rep.diagnostics
    );

    let ok_src = r#"
extern "C" {
    fn c_abs(x: i32) -> i32;
    static EXT_VAL: i32;
    static mut EXT_MUT: i32;
}

unsafe fn ok_fn() -> i32 {
    let a = c_abs(-5);
    let b = EXT_VAL;
    EXT_MUT = 10;
    a + b
}
"#;
    let ok_tbl = PodParser::parse_module(ok_src).expect("must parse");
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok(),
        "unsafe access to extern fn/static must pass: {:?}",
        ok_rep.diagnostics
    );
}

#[test]
fn test_variadic_and_non_variadic_extern_calls_and_fn_ptrs() {
    let ok_var_src = r#"
extern "C" {
    fn c_printf(fmt: *const u8, ...) -> i32;
    fn c_add(a: i32, b: i32) -> i32;
}

unsafe fn ok_calls(fmt: *const u8) -> i32 {
    let a = c_printf(fmt);
    let b = c_printf(fmt, 1, 2.5, fmt);
    let c = c_add(10, 20);
    let fp: unsafe extern "C" fn(*const u8, ...) -> i32 = c_printf;
    let d = fp(fmt, 99);
    a + b + c + d
}
"#;
    let ok_tbl = PodParser::parse_module(ok_var_src).expect("must parse");
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok(),
        "valid variadic/non-variadic extern calls must pass: {:?}",
        ok_rep.diagnostics
    );

    let bad_nonvar_src = r#"
extern "C" {
    fn c_add(a: i32, b: i32) -> i32;
    fn c_printf(fmt: *const u8, ...) -> i32;
}

unsafe fn bad_calls(fmt: *const u8) -> i32 {
    let x = c_add(1, 2, 3);
    let y = c_printf();
    let z = c_printf(true);
    x + y + z
}
"#;
    let bad_tbl = PodParser::parse_module(bad_nonvar_src).expect("must parse");
    let bad_rep = SemaAnalyzer::analyze(&bad_tbl);
    let e0401 = bad_rep.diagnostics.iter().filter(|d| d.code == "E0401").count();
    let e0308 = bad_rep.diagnostics.iter().filter(|d| d.code == "E0308").count();
    assert_eq!(e0401, 2, "expected 2 E0401 errors: {:?}", bad_rep.diagnostics);
    assert_eq!(e0308, 1, "expected 1 E0308 error: {:?}", bad_rep.diagnostics);

    let bad_abi_coerce_src = r#"
fn rust_cb(x: i32) -> i32 { x + 1 }
fn bad_coerce() {
    let fp: extern "C" fn(i32) -> i32 = rust_cb;
    let _ = fp;
}
"#;
    let abi_tbl = PodParser::parse_module(bad_abi_coerce_src).expect("must parse");
    let abi_rep = SemaAnalyzer::analyze(&abi_tbl);
    assert!(
        abi_rep.diagnostics.iter().any(|d| d.code == "E0308"),
        "expected E0308 when coercing Rust fn to extern \"C\" fn: {:?}",
        abi_rep.diagnostics
    );
}

#[test]
fn test_export_collisions_and_ffi_repr_checks() {
    let collision_src = r#"
mod a {
    #[no_mangle]
    pub extern "C" fn shared_sym() -> i32 { 1 }
}

#[export_name = "shared_sym"]
pub extern "C" fn other_fn() -> i32 { 2 }
"#;
    let col_tbl = PodParser::parse_module(collision_src).expect("must parse");
    let col_rep = SemaAnalyzer::analyze(&col_tbl);
    assert!(
        col_rep.diagnostics.iter().any(|d| d.code == "E0428"),
        "expected E0428 on colliding exported symbols: {:?}",
        col_rep.diagnostics
    );

    let bad_repr_src = r#"
struct RustOnly { x: i32 }

extern "C" {
    fn takes_rust_by_val(r: RustOnly) -> i32;
}
"#;
    let repr_tbl = PodParser::parse_module(bad_repr_src).expect("must parse");
    let repr_rep = SemaAnalyzer::analyze(&repr_tbl);
    assert!(
        repr_rep.diagnostics.iter().any(|d| d.code == "E0517"),
        "expected E0517 on #[repr(Rust)] struct in extern \"C\": {:?}",
        repr_rep.diagnostics
    );

    let ok_repr_src = r#"
#[repr(C)]
struct CPoint { x: f64, y: f64 }

#[repr(transparent)]
struct Handle { ptr: *mut u8 }

#[repr(u8)]
enum Status { Ok = 0, Err = 1 }

struct OpaqueState { hidden: i32 }

extern "C" {
    fn use_ffi_types(p: CPoint, h: Handle, s: Status, op: *mut OpaqueState) -> CPoint;
}
"#;
    let ok_tbl = PodParser::parse_module(ok_repr_src).expect("must parse");
    let ok_rep = SemaAnalyzer::analyze(&ok_tbl);
    assert!(
        ok_rep.is_ok(),
        "valid #[repr(C/transparent/u8)] and opaque ptrs must pass: {:?}",
        ok_rep.diagnostics
    );
}
