//! Native OS dynamic library loader (`.dll` / `.so` / `.dylib`) and subprocess
//! RPC fallback dispatcher for `#[proc_macro*]` plugins.
//!
//! Loads compiled procedural macro shared libraries via `LoadLibraryW` /
//! `LoadLibraryA` + `GetProcAddress` on Windows and `dlopen` / `dlsym` on Unix,
//! dispatches `RUXTS01` packets or C-ABI UTF-8 source buffers, and frees library
//! handles deterministically on `Drop`. Falls back to out-of-process RPC
//! (`RUX_PROC_MACRO_BIN` or companion `.exe`) when the target is an executable
//! or the native shared library does not expose an in-process symbol.

use super::tt::{MacroError, TokenStream, TokenTree};
use crate::core::Span;
use crate::syntax::lexer::{Token, TokenKind};
use std::ffi::{c_void, CString};
use std::path::{Path, PathBuf};

const RUXTS01_MAGIC: [u8; 8] = *b"RUXTS01\0";
const MAX_DYLIB_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const INITIAL_DYLIB_BUF_BYTES: usize = 4096;

/// C-ABI `RUXTS01` or UTF-8 source packet dispatch entry point exported by a proc-macro dylib.
pub type RuxProcDispatchFn = unsafe extern "C" fn(
    req_ptr: *const u8,
    req_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32;

/// Named C-ABI source/packet dispatch entry point for multi-macro shared libraries.
pub type RuxProcDispatchStrFn = unsafe extern "C" fn(
    name_ptr: *const u8,
    name_len: usize,
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut u8;
    fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut u8;
    fn GetProcAddress(h_module: *mut u8, lp_proc_name: *const u8) -> *const u8;
    fn FreeLibrary(h_lib_module: *mut u8) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(filename: *const i8, flags: i32) -> *mut u8;
    fn dlsym(handle: *mut u8, symbol: *const i8) -> *const u8;
    fn dlclose(handle: *mut u8) -> i32;
    fn dlerror() -> *const i8;
}

/// RAII wrapper around a native OS shared library handle.
pub struct OsDylib {
    handle: *mut u8,
    path: PathBuf,
}

impl OsDylib {
    /// Opens a native `.dll`, `.so`, or `.dylib` at `path`.
    pub fn open(path: &Path) -> Result<Self, String> {
        Ok(Self { handle: open_os_library(path)?, path: path.to_path_buf() })
    }

    /// Resolves an exported symbol address by exact C symbol name.
    pub fn symbol(&self, name: &str) -> Option<*const c_void> {
        let c_name = CString::new(name).ok()?;
        let ptr = lookup_os_symbol(self.handle, &c_name);
        if ptr.is_null() { None } else { Some(ptr.cast::<c_void>()) }
    }

    /// Returns the filesystem path of this loaded dynamic library.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for OsDylib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            close_os_library(self.handle);
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(windows)]
fn open_os_library(path: &Path) -> Result<*mut u8, String> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: `wide` is NUL-terminated UTF-16 valid for `LoadLibraryW`.
    let mut handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        if let Some(c_path) = path.to_str().and_then(|s| CString::new(s).ok()) {
            // SAFETY: `c_path` is a NUL-terminated C string valid for `LoadLibraryA`.
            handle = unsafe { LoadLibraryA(c_path.as_ptr().cast::<u8>()) };
        }
    }
    if handle.is_null() {
        // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
        let code = unsafe { GetLastError() };
        return Err(format!("Failed to load proc-macro library `{}` (Win32 error {})", path.display(), code));
    }
    Ok(handle)
}

#[cfg(windows)]
fn lookup_os_symbol(handle: *mut u8, name: &CString) -> *const u8 {
    // SAFETY: `handle` is an open HMODULE and `name` is NUL-terminated ASCII.
    unsafe { GetProcAddress(handle, name.as_ptr().cast::<u8>()) }
}

#[cfg(windows)]
fn close_os_library(handle: *mut u8) {
    // SAFETY: `handle` was returned by `LoadLibraryW`/`LoadLibraryA` and is freed once in `Drop`.
    unsafe { let _ = FreeLibrary(handle); }
}

#[cfg(unix)]
fn open_os_library(path: &Path) -> Result<*mut u8, String> {
    use std::ffi::CStr;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("Invalid NUL byte in library path `{}`", path.display()))?;
    // SAFETY: `c_path` is a valid NUL-terminated C string (`RTLD_NOW = 2`).
    let handle = unsafe { dlopen(c_path.as_ptr().cast(), 2) };
    if handle.is_null() {
        // SAFETY: `dlerror` returns a NUL-terminated error string or null.
        let err_ptr = unsafe { dlerror() };
        let detail = if err_ptr.is_null() {
            "unknown dlopen error".to_string()
        } else {
            // SAFETY: non-null `dlerror()` pointer is valid C string until next dl* call.
            unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy().into_owned()
        };
        return Err(format!("Failed to load proc-macro library `{}`: {}", path.display(), detail));
    }
    Ok(handle)
}

#[cfg(unix)]
fn lookup_os_symbol(handle: *mut u8, name: &CString) -> *const u8 {
    // SAFETY: `handle` was returned by `dlopen` and `name` is NUL-terminated.
    unsafe { dlsym(handle, name.as_ptr().cast()) }
}

#[cfg(unix)]
fn close_os_library(handle: *mut u8) {
    // SAFETY: `handle` was returned by `dlopen` and is closed once in `Drop`.
    unsafe { let _ = dlclose(handle); }
}

#[cfg(not(any(windows, unix)))]
fn open_os_library(path: &Path) -> Result<*mut u8, String> {
    Err(format!("Native dylib proc-macro loading is unsupported on this target for `{}`", path.display()))
}
#[cfg(not(any(windows, unix)))]
fn lookup_os_symbol(_handle: *mut u8, _name: &CString) -> *const u8 { std::ptr::null() }
#[cfg(not(any(windows, unix)))]
fn close_os_library(_handle: *mut u8) {}

/// Returns `true` when `path` carries a native dynamic library extension (`.dll`, `.so`, `.dylib`).
pub fn is_dylib_path(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
        ext.eq_ignore_ascii_case("dll") || ext.eq_ignore_ascii_case("so") || ext.eq_ignore_ascii_case("dylib")
    })
}

/// Resolves the global `RUX_PROC_MACRO_BIN` override executable/library path if set.
pub fn resolve_proc_macro_bin_env() -> Option<PathBuf> {
    let val = std::env::var("RUX_PROC_MACRO_BIN").ok()?;
    let trimmed = val.trim();
    if trimmed.is_empty() { None } else { Some(PathBuf::from(trimmed)) }
}

fn find_subprocess_fallback(plugin_path: &Path) -> Option<PathBuf> {
    if let Some(bin_env) = resolve_proc_macro_bin_env() {
        if !is_dylib_path(&bin_env) && bin_env.is_file() {
            return Some(bin_env);
        }
    }
    for cand in [plugin_path.with_extension("exe"), plugin_path.with_extension("")] {
        if cand != plugin_path && cand.is_file() {
            return Some(cand);
        }
    }
    None
}

enum DylibDispatchResult {
    Expanded(Result<TokenStream, MacroError>),
    MissingSymbolOrLoad(String),
}

fn decode_dylib_response(
    bytes: &[u8],
    span: Span,
    decode_packet: fn(&[u8]) -> Result<TokenStream, MacroError>,
) -> Result<TokenStream, MacroError> {
    if bytes.starts_with(&RUXTS01_MAGIC) {
        return decode_packet(bytes);
    }
    let trimmed = bytes.iter().position(|&b| b == 0).map_or(bytes, |end| &bytes[..end]);
    let text = std::str::from_utf8(trimmed)
        .map_err(|_| MacroError::new("Proc-macro dylib returned non-UTF-8 source response", span))?;
    TokenStream::from_source(text)
}

fn run_buffer_protocol<F>(
    plugin_path: &Path,
    span: Span,
    decode_packet: fn(&[u8]) -> Result<TokenStream, MacroError>,
    mut invoke: F,
) -> Result<TokenStream, MacroError>
where
    F: FnMut(*mut u8, usize, *mut usize) -> i32,
{
    let mut out_buf = vec![0u8; INITIAL_DYLIB_BUF_BYTES];
    let mut out_len: usize = 0;
    let mut status = invoke(out_buf.as_mut_ptr(), out_buf.len(), &mut out_len);
    if status > 0 && out_len > out_buf.len() {
        if out_len > MAX_DYLIB_RESPONSE_BYTES {
            return Err(MacroError::new(
                format!("Proc-macro dylib `{}` requested excessive buffer ({} bytes)", plugin_path.display(), out_len),
                span,
            ));
        }
        out_buf.resize(out_len, 0);
        out_len = 0;
        status = invoke(out_buf.as_mut_ptr(), out_buf.len(), &mut out_len);
    }
    let used = out_len.min(out_buf.len());
    if status != 0 {
        let msg = std::str::from_utf8(&out_buf[..used]).ok().map(str::trim).filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Proc-macro dylib `{}` failed with status {}", plugin_path.display(), status));
        return Err(MacroError::new(msg, span));
    }
    decode_dylib_response(&out_buf[..used], span, decode_packet)
}

fn try_invoke_dylib(
    dylib_path: &Path,
    macro_name: &str,
    input: &TokenStream,
    encode_packet: fn(&TokenStream) -> Vec<u8>,
    decode_packet: fn(&[u8]) -> Result<TokenStream, MacroError>,
) -> DylibDispatchResult {
    let span = input.span();
    let lib = match OsDylib::open(dylib_path) {
        Ok(l) => l,
        Err(msg) => return DylibDispatchResult::MissingSymbolOrLoad(msg),
    };
    let norm = macro_name.replace('-', "_");
    for str_sym in [
        format!("__rux_pm_str_fn_{}", norm),
        format!("__rux_pm_str_derive_{}", norm),
        format!("__rux_pm_str_attr_{}", norm),
    ] {
        if let Some(raw_ptr) = lib.symbol(&str_sym) {
            // SAFETY: Symbol adheres to `RuxProcDispatchFn` receiving UTF-8 token source.
            let func: RuxProcDispatchFn = unsafe { std::mem::transmute(raw_ptr) };
            let src_in = input.to_source_string();
            let in_b = src_in.as_bytes();
            let res = run_buffer_protocol(dylib_path, span, decode_packet, |out_ptr, out_cap, out_len| unsafe {
                func(in_b.as_ptr(), in_b.len(), out_ptr, out_cap, out_len)
            });
            return DylibDispatchResult::Expanded(res);
        }
    }
    let per_macro_sym = format!("__rux_pm_{}", norm);
    for sym_name in [per_macro_sym.as_str(), "__rux_proc_macro_dispatch", "RUXTS01"] {
        if let Some(raw_ptr) = lib.symbol(sym_name) {
            // SAFETY: Symbol adheres to `RuxProcDispatchFn` C-ABI contract.
            let func: RuxProcDispatchFn = unsafe { std::mem::transmute(raw_ptr) };
            let req = encode_packet(input);
            let res = run_buffer_protocol(dylib_path, span, decode_packet, |out_ptr, out_cap, out_len| unsafe {
                func(req.as_ptr(), req.len(), out_ptr, out_cap, out_len)
            });
            return DylibDispatchResult::Expanded(res);
        }
    }
    if let Some(raw_ptr) = lib.symbol("__rux_proc_macro_dispatch_str") {
        // SAFETY: Symbol adheres to `RuxProcDispatchStrFn` C-ABI contract.
        let func: RuxProcDispatchStrFn = unsafe { std::mem::transmute(raw_ptr) };
        let src_in = input.to_source_string();
        let (name_b, in_b) = (macro_name.as_bytes(), src_in.as_bytes());
        let res = run_buffer_protocol(dylib_path, span, decode_packet, |out_ptr, out_cap, out_len| unsafe {
            func(name_b.as_ptr(), name_b.len(), in_b.as_ptr(), in_b.len(), out_ptr, out_cap, out_len)
        });
        return DylibDispatchResult::Expanded(res);
    }
    DylibDispatchResult::MissingSymbolOrLoad(format!(
        "Native dylib `{}` exports none of `__rux_proc_macro_dispatch`, `RUXTS01`, or `{}`",
        dylib_path.display(),
        per_macro_sym
    ))
}

/// Invokes an external procedural macro plugin at `plugin_path`, preferring native
/// OS dylib dispatch for `.dll`/`.so`/`.dylib` libraries and seamlessly falling back
/// to subprocess RPC (`RUX_PROC_MACRO_BIN` / companion `.exe`) when needed.
pub fn invoke_proc_macro_plugin(
    plugin_path: &Path,
    macro_name: &str,
    input: &TokenStream,
    encode_packet: fn(&TokenStream) -> Vec<u8>,
    decode_packet: fn(&[u8]) -> Result<TokenStream, MacroError>,
    process_fallback: fn(&Path, &TokenStream) -> Result<TokenStream, MacroError>,
) -> Result<TokenStream, MacroError> {
    if !is_dylib_path(plugin_path) {
        return process_fallback(plugin_path, input);
    }
    match try_invoke_dylib(plugin_path, macro_name, input, encode_packet, decode_packet) {
        DylibDispatchResult::Expanded(res) => res,
        DylibDispatchResult::MissingSymbolOrLoad(reason) => {
            if let Some(exe) = find_subprocess_fallback(plugin_path) {
                return process_fallback(&exe, input);
            }
            Err(MacroError::new(reason, input.span()))
        }
    }
}

pub(super) fn eval_inline_proc_macro_body(
    body: &TokenStream,
    input: &TokenStream,
    span: Span,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};

    fn dylib_ext() -> &'static str {
        if cfg!(windows) { "dll" } else if cfg!(target_os = "macos") { "dylib" } else { "so" }
    }

    fn compile_with_rustc(rs_path: &Path, out_path: &Path, crate_type: Option<&str>) {
        let rustc = option_env!("RUSTC").unwrap_or("rustc");
        let mut cmd = Command::new(rustc);
        cmd.arg("--edition").arg("2021");
        if let Some(ct) = crate_type {
            cmd.arg("--crate-type").arg(ct);
        }
        let status = cmd.arg(rs_path).arg("-o").arg(out_path).status().expect("invoke rustc");
        assert!(status.success(), "rustc failed building {}", out_path.display());
    }

    fn encode_test_packet(input: &TokenStream) -> Vec<u8> {
        let src = input.to_source_string();
        let mut out = Vec::with_capacity(12 + src.len());
        out.extend_from_slice(&RUXTS01_MAGIC);
        out.extend_from_slice(&(src.len() as u32).to_le_bytes());
        out.extend_from_slice(src.as_bytes());
        out
    }

    fn decode_test_packet(bytes: &[u8]) -> Result<TokenStream, MacroError> {
        if bytes.len() < 12 || !bytes.starts_with(&RUXTS01_MAGIC) {
            return Err(MacroError::new("bad test packet", Span::default()));
        }
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let text = std::str::from_utf8(&bytes[12..12 + len]).expect("utf8 packet");
        TokenStream::from_source(text)
    }

    fn subprocess_test_fallback(exe: &Path, input: &TokenStream) -> Result<TokenStream, MacroError> {
        let mut child = Command::new(exe).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()
            .map_err(|e| MacroError::new(format!("spawn failed: {}", e), input.span()))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&encode_test_packet(input)).expect("write stdin");
        }
        let out = child.wait_with_output().expect("wait output");
        assert!(out.status.success());
        decode_test_packet(&out.stdout)
    }

    #[test]
    fn test_native_dylib_ruxts01_and_c_str_dispatch_and_free() {
        let temp_dir = std::env::temp_dir().join(format!("rux_proc_dylib_native_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");
        let rs_path = temp_dir.join("native_plugin.rs");
        let dll_path = temp_dir.join(format!("native_plugin.{}", dylib_ext()));
        let plugin_src = r#"
#[no_mangle]
pub unsafe extern "C" fn __rux_proc_macro_dispatch(
    req_ptr: *const u8, req_len: usize, out_ptr: *mut u8, out_cap: usize, out_len: *mut usize,
) -> i32 {
    let req = std::slice::from_raw_parts(req_ptr, req_len);
    if req.len() < 12 || &req[0..8] != b"RUXTS01\0" { return -1; }
    let len = u32::from_le_bytes([req[8], req[9], req[10], req[11]]) as usize;
    let mut body = req[12..12 + len].to_vec();
    body.extend_from_slice(b" ok");
    let mut resp = Vec::with_capacity(12 + body.len());
    resp.extend_from_slice(b"RUXTS01\0");
    resp.extend_from_slice(&(body.len() as u32).to_le_bytes());
    resp.extend_from_slice(&body);
    *out_len = resp.len();
    if out_cap < resp.len() { return 1; }
    std::ptr::copy_nonoverlapping(resp.as_ptr(), out_ptr, resp.len());
    0
}
#[no_mangle]
pub unsafe extern "C" fn RUXTS01(
    _req_ptr: *const u8, _req_len: usize, out_ptr: *mut u8, out_cap: usize, out_len: *mut usize,
) -> i32 {
    let src = b"fn from_c_buf() -> i32 { 42 }";
    *out_len = src.len();
    if out_cap < src.len() { return 1; }
    std::ptr::copy_nonoverlapping(src.as_ptr(), out_ptr, src.len());
    0
}
"#;
        std::fs::write(&rs_path, plugin_src).expect("write native_plugin.rs");
        compile_with_rustc(&rs_path, &dll_path, Some("cdylib"));

        let input = TokenStream::from_source("fn hello() {}").expect("input stream");
        let output = invoke_proc_macro_plugin(
            &dll_path, "demo", &input, encode_test_packet, decode_test_packet, subprocess_test_fallback,
        ).expect("native dylib RUXTS01 dispatch");
        assert_eq!(output.to_source_string(), "fn hello() {} ok");

        {
            let lib = OsDylib::open(&dll_path).expect("open native dylib");
            let sym = lib.symbol("RUXTS01").expect("resolve RUXTS01 symbol");
            let func: RuxProcDispatchFn = unsafe { std::mem::transmute(sym) };
            let req = encode_test_packet(&input);
            let ts = run_buffer_protocol(&dll_path, Span::default(), decode_test_packet, |p, cap, len| unsafe {
                func(req.as_ptr(), req.len(), p, cap, len)
            }).expect("RUXTS01 C-ABI source response");
            assert_eq!(ts.to_source_string(), "fn from_c_buf() -> i32 { 42 }");
        }
        std::fs::remove_file(&dll_path).expect("unlinking freed dylib must succeed");
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_dylib_fallback_to_companion_exe_and_executable_path() {
        let temp_dir = std::env::temp_dir().join(format!("rux_proc_dylib_fallback_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");

        let stub_rs = temp_dir.join("stub_lib.rs");
        let dll_path = temp_dir.join(format!("companion_plugin.{}", dylib_ext()));
        std::fs::write(&stub_rs, "pub extern \"C\" fn unrelated_symbol() -> i32 { 1 }\n").expect("write stub");
        compile_with_rustc(&stub_rs, &dll_path, Some("cdylib"));

        let exe_rs = temp_dir.join("companion_exe.rs");
        let exe_path = if cfg!(windows) { temp_dir.join("companion_plugin.exe") } else { temp_dir.join("companion_plugin") };
        let exe_src = "use std::io::{Read, Write};\nfn main() { let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap(); assert_eq!(&b[0..8], b\"RUXTS01\\0\"); std::io::stdout().write_all(&b).unwrap(); }\n";
        std::fs::write(&exe_rs, exe_src).expect("write companion_exe.rs");
        compile_with_rustc(&exe_rs, &exe_path, None);

        let input = TokenStream::from_source("let x = 7;").expect("input tokens");
        let fallback_out = invoke_proc_macro_plugin(
            &dll_path, "missing_sym", &input, encode_test_packet, decode_test_packet, subprocess_test_fallback,
        ).expect("dylib without symbol must fall back to companion exe");
        assert_eq!(fallback_out.to_source_string(), "let x = 7;");
        let direct_exe_out = invoke_proc_macro_plugin(
            &exe_path, "direct_exe", &input, encode_test_packet, decode_test_packet, subprocess_test_fallback,
        ).expect("executable path must dispatch via subprocess RPC");
        assert_eq!(direct_exe_out.to_source_string(), "let x = 7;");
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
