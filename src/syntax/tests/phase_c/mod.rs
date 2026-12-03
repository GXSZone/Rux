//! Phase C Wave C1 & C2 frontend unit tests: `extern` blocks, variadics,
//! `#[link]`/`#[no_mangle]`/`#[export_name]`/`#[repr(transparent)]`,
//! `extern "C" fn` pointer types, target-aware `CfgEnv` evaluation,
//! modular `std` shards, lazy `StdModuleMask` injection, and format/macro expansion.

mod std_wave_c2;

use crate::core::ext_meta::{CfgEnv, ExternAbi, LinkLibKind};
use crate::core::layout::ReprKind;
use crate::core::cold_meta::ColdReprTarget;
use crate::core::pod_ast::{ExprView, StmtView};
use crate::core::{StmtId, TargetTriple, TypeId};
use crate::syntax::PodParser;

#[test]
fn test_extern_c_and_system_blocks_variadics_statics_and_link_attrs() {
    let src = r#"
#[link(name = "user32", kind = "dylib")]
extern "system" {
    pub fn MessageBoxA(hwnd: *mut u8, text: *const u8, cap: *const u8, utype: u32) -> i32;
}

#[link(name = "c_helper", kind = "static")]
extern "C" {
    #[link_name = "snprintf"]
    pub fn c_snprintf(buf: *mut u8, cap: usize, fmt: *const u8, ...) -> i32;
    static ERRNO_CODE: i32;
    pub static mut GLOBAL_FLAGS: u64;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFGetTypeID(cf: *const u8) -> usize;
}

mod ffi {
    extern "C" {
        pub fn puts(s: *const u8) -> i32;
    }
}

unsafe fn call_site(buf: *mut u8, msg: *const u8) -> i32 {
    let _ = ffi::puts(msg);
    let _ = ERRNO_CODE;
    GLOBAL_FLAGS = 7u64;
    c_snprintf(buf, 64usize, msg, 42, 3.14)
}
"#;
    let table = PodParser::parse_module(src).expect("extern blocks must parse cleanly");
    let ext = table.cold.pools().ext.view();
    assert_eq!(ext.link_libs.len(), 3);
    assert_eq!(ext.link_libs[0].name, "user32");
    assert_eq!(ext.link_libs[0].kind, LinkLibKind::Dylib);
    assert_eq!(ext.link_libs[1].name, "c_helper");
    assert_eq!(ext.link_libs[1].kind, LinkLibKind::Static);
    assert_eq!(ext.link_libs[2].name, "CoreFoundation");
    assert_eq!(ext.link_libs[2].kind, LinkLibKind::Framework);

    assert_eq!(ext.extern_fns.len(), 4);
    let msgbox = &ext.extern_fns[0];
    assert_eq!(table.symbols.resolve(msgbox.local_name), "MessageBoxA");
    assert_eq!(msgbox.abi, ExternAbi::System);
    assert_eq!(msgbox.lib_name.as_deref(), Some("user32"));
    assert!(!msgbox.is_variadic);
    assert!(msgbox.is_unsafe);
    assert_eq!(msgbox.params.len(), 4);
    assert_eq!(msgbox.return_ty, TypeId::I32);

    let snp = &ext.extern_fns[1];
    assert_eq!(table.symbols.resolve(snp.local_name), "c_snprintf");
    assert_eq!(snp.link_name, "snprintf");
    assert_eq!(snp.abi, ExternAbi::C);
    assert_eq!(snp.lib_name.as_deref(), Some("c_helper"));
    assert!(snp.is_variadic);
    assert_eq!(snp.params.len(), 3);

    let puts = &ext.extern_fns[3];
    assert_eq!(table.symbols.resolve(puts.local_name), "ffi::puts");
    assert_eq!(puts.link_name, "puts");
    assert_eq!(puts.lib_name, None);

    assert_eq!(ext.extern_statics.len(), 2);
    assert_eq!(table.symbols.resolve(ext.extern_statics[0].local_name), "ERRNO_CODE");
    assert!(!ext.extern_statics[0].is_mut);
    assert_eq!(ext.extern_statics[0].ty, TypeId::I32);
    assert_eq!(table.symbols.resolve(ext.extern_statics[1].local_name), "GLOBAL_FLAGS");
    assert!(ext.extern_statics[1].is_mut);
    assert_eq!(ext.extern_statics[1].ty, TypeId::U64);
}

#[test]
fn test_export_attrs_repr_transparent_and_extern_fn_ptr_types() {
    let src = r#"
#[repr(transparent)]
struct Handle {
    raw: *mut u8,
}

#[no_mangle]
pub extern "C" fn add_c(a: i32, b: i32) -> i32 {
    a + b
}

#[export_name = "custom_win_cb"]
pub unsafe extern "system" fn my_cb(h: Handle) -> i32 {
    0
}

fn take_ptrs(
    rust_fp: fn(i32) -> i32,
    c_fp: extern "C" fn(i32) -> i32,
    sys_fp: unsafe extern "system" fn(i32) -> i32,
    var_fp: unsafe extern "C" fn(*const u8, ...) -> i32,
) -> i32 {
    0
}
"#;
    let table = PodParser::parse_module(src).expect("export attrs and extern fn ptrs must parse");
    assert_eq!(
        table.cold.repr(ColdReprTarget::Struct(0)).kind,
        ReprKind::Transparent
    );

    let ext = table.cold.pools().ext.view();
    assert_eq!(ext.fn_exports.len(), 2);
    assert!(ext.fn_exports[0].no_mangle);
    assert_eq!(ext.fn_exports[0].abi, ExternAbi::C);
    assert_eq!(ext.fn_exports[1].export_name.as_deref(), Some("custom_win_cb"));
    assert_eq!(ext.fn_exports[1].abi, ExternAbi::System);

    let take_fn = table
        .functions
        .iter()
        .find(|f| table.symbols.resolve(f.name) == "take_ptrs")
        .unwrap();
    let t_rust = take_fn.params[0].1;
    let t_c = take_fn.params[1].1;
    let t_sys = take_fn.params[2].1;
    let t_var = take_fn.params[3].1;

    assert_ne!(t_rust, t_c, "fn and extern \"C\" fn must not collide");
    assert_ne!(t_c, t_sys);
    assert_ne!(t_c, t_var);

    let sig_rust = t_rust.fn_ptr_idx().unwrap();
    let sig_c = t_c.fn_ptr_idx().unwrap();
    let sig_sys = t_sys.fn_ptr_idx().unwrap();
    let sig_var = t_var.fn_ptr_idx().unwrap();

    assert_eq!(table.cold.fn_ptr_abi(sig_rust), (ExternAbi::Rust, false));
    assert_eq!(table.cold.fn_ptr_abi(sig_c), (ExternAbi::C, false));
    assert_eq!(table.cold.fn_ptr_abi(sig_sys), (ExternAbi::System, false));
    assert_eq!(table.cold.fn_ptr_abi(sig_var), (ExternAbi::C, true));
}

#[test]
fn test_cfg_env_cross_target_and_cfg_macro_eval() {
    let src = r#"
#[cfg(windows)]
fn only_win() -> i32 { 1 }

#[cfg(unix)]
fn only_unix() -> i32 { 2 }

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu", target_family = "unix"))]
fn linux_x64_gnu() -> i32 { 3 }

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn macos_arm64() -> i32 { 4 }

#[cfg(feature = "simd")]
fn with_simd() -> i32 { 5 }

#[cfg(debug_assertions)]
fn debug_only() -> i32 { 6 }

#[cfg(test)]
fn test_only() -> i32 { 7 }

#[cfg(all(custom_flag, mode = "fast"))]
fn custom_fast() -> i32 { 8 }

fn check_cfg_macros() -> bool {
    let a = cfg!(windows);
    let b = cfg!(target_os = "linux");
    let c = cfg!(feature = "simd");
    let d = cfg!(mode = "fast");
    let e = cfg!(debug_assertions);
    a && b && c && d && e
}
"#;
    let mut linux_env = CfgEnv::new(TargetTriple::X86_64Linux);
    linux_env.features.push("simd".to_string());
    linux_env.cfgs.push(("custom_flag".to_string(), None));
    linux_env.cfgs.push(("mode".to_string(), Some("fast".to_string())));
    linux_env.test_mode = true;
    linux_env.debug_assertions = true;

    let linux_tbl =
        PodParser::parse_module_with_cfg(src, &linux_env).expect("linux cfg parse must succeed");
    let linux_names: Vec<&str> = linux_tbl
        .functions
        .iter()
        .map(|f| linux_tbl.symbols.resolve(f.name))
        .collect();
    assert!(!linux_names.contains(&"only_win"));
    assert!(linux_names.contains(&"only_unix"));
    assert!(linux_names.contains(&"linux_x64_gnu"));
    assert!(!linux_names.contains(&"macos_arm64"));
    assert!(linux_names.contains(&"with_simd"));
    assert!(linux_names.contains(&"debug_only"));
    assert!(linux_names.contains(&"test_only"));
    assert!(linux_names.contains(&"custom_fast"));

    let macro_fn = linux_tbl
        .functions
        .iter()
        .find(|f| linux_tbl.symbols.resolve(f.name) == "check_cfg_macros")
        .unwrap();
    let mut bools = Vec::new();
    for off in 0..macro_fn.stmt_len as usize {
        if let Some((StmtView::Let { init, .. }, _)) =
            linux_tbl.pod.stmt_node(StmtId(macro_fn.stmt_start + off as u32))
        {
            if let Some((ExprView::BoolLit(b), _)) = linux_tbl.pod.expr_node(init) {
                bools.push(b);
            }
        }
    }
    assert_eq!(bools, vec![false, true, true, true, true]);

    let win_env = CfgEnv::new(TargetTriple::X86_64Windows);
    let win_tbl =
        PodParser::parse_module_with_cfg(src, &win_env).expect("windows cfg parse must succeed");
    let win_names: Vec<&str> = win_tbl
        .functions
        .iter()
        .map(|f| win_tbl.symbols.resolve(f.name))
        .collect();
    assert!(win_names.contains(&"only_win"));
    assert!(!win_names.contains(&"only_unix"));
    assert!(!win_names.contains(&"with_simd"));
    assert!(!win_names.contains(&"debug_only"));
    assert!(!win_names.contains(&"test_only"));
    assert!(!win_names.contains(&"custom_fast"));

    let mac_env = CfgEnv::new(TargetTriple::AArch64MacOS);
    let mac_tbl =
        PodParser::parse_module_with_cfg(src, &mac_env).expect("macos cfg parse must succeed");
    let mac_names: Vec<&str> = mac_tbl
        .functions
        .iter()
        .map(|f| mac_tbl.symbols.resolve(f.name))
        .collect();
    assert!(mac_names.contains(&"only_unix"));
    assert!(mac_names.contains(&"macos_arm64"));
    assert!(!mac_names.contains(&"linux_x64_gnu"));
}

#[test]
fn test_no_ffi_keeps_ast_ext_meta_empty() {
    let src = r#"
fn add(a: i32, b: i32) -> i32 {
    a + b
}
"#;
    let table = PodParser::parse_module(src).expect("plain function must parse");
    assert!(table.cold.pools().ext.is_empty());
    assert_eq!(table.cold.pools().ext.heap_bytes(), 0);
}

#[test]
fn test_mod_no_mangle_variadic_fn_ptr_binding_and_repr_c_enum() {
    let src = r#"
#[repr(u8)]
enum Status {
    Ok = 0,
    Err = 1,
}

mod a {
    #[no_mangle]
    pub extern "C" fn shared_sym() -> i32 { 1 }
}

extern "C" {
    fn c_printf(fmt: *const u8, ...) -> i32;
}

unsafe fn bind_var_fn_ptr(fmt: *const u8) -> i32 {
    let fp: unsafe extern "C" fn(*const u8, ...) -> i32 = c_printf;
    fp(fmt, 99)
}
"#;
    let table = PodParser::parse_module(src).expect("mod no_mangle + variadic fn ptr must parse");
    let ext = table.cold.pools().ext.view();
    assert_eq!(ext.fn_exports.len(), 1);
    assert!(ext.fn_exports[0].no_mangle);
    assert_eq!(ext.extern_fns.len(), 1);
    assert!(ext.extern_fns[0].is_variadic);
    assert_eq!(
        table.cold.repr(ColdReprTarget::Enum(0)).int_repr,
        Some(crate::core::layout::ReprInt::U8)
    );
}
