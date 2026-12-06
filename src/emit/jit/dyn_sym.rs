//! Host JIT dynamic symbol resolution (`LoadLibraryA`/`GetProcAddress` on Windows,
//! `dlopen`/`dlsym` on Unix), RW `.data`/`.bss` allocation, and `DynImportPatch` relocation.

use crate::link::{DynImportPatch, DynImportPatchKind, LinkedImage};
use std::borrow::Cow;
use std::collections::HashMap;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Read-write host memory region holding initialized `rw_data` followed by zeroed `bss_size`.
pub(super) struct JitRwRegion {
    buf: Box<[u8]>,
}

impl JitRwRegion {
    pub(super) fn allocate(rw_data: &[u8], bss_size: usize) -> Result<Self, String> {
        let total = rw_data
            .len()
            .checked_add(bss_size)
            .ok_or_else(|| "JIT RW/BSS region size overflow".to_string())?;
        let mut buf = vec![0u8; total].into_boxed_slice();
        if !rw_data.is_empty() {
            buf[..rw_data.len()].copy_from_slice(rw_data);
        }
        Ok(Self { buf })
    }

    pub(super) fn ptr_and_len(&mut self) -> (*mut u8, usize) {
        (self.buf.as_mut_ptr(), self.buf.len())
    }

    #[cfg(test)]
    pub(super) fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[cfg(test)]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf
    }
}

#[cfg(windows)]
mod os_dyn {
    use std::ffi::CString;
    use std::ptr;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut u8;
        fn GetProcAddress(h_module: *mut u8, lp_proc_name: *const u8) -> *const u8;
        fn GetModuleHandleA(lp_module_name: *const u8) -> *mut u8;
        fn FreeLibrary(h_lib_module: *mut u8) -> i32;
    }

    pub(super) struct DynLibHandle {
        handle: *mut u8,
        owned: bool,
    }

    impl Drop for DynLibHandle {
        fn drop(&mut self) {
            if self.owned && !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `LoadLibraryA` and is freed once on drop.
                unsafe {
                    let _ = FreeLibrary(self.handle);
                }
            }
        }
    }

    pub(super) fn open_library(name: &str) -> Result<DynLibHandle, String> {
        if name.is_empty() {
            // SAFETY: Passing null returns the current process module handle (not ref-counted).
            let handle = unsafe { GetModuleHandleA(ptr::null()) };
            if handle.is_null() {
                return Err("GetModuleHandleA(NULL) failed for JIT dynamic symbols".to_string());
            }
            return Ok(DynLibHandle {
                handle,
                owned: false,
            });
        }
        let c_name = CString::new(name)
            .map_err(|_| format!("Invalid NUL byte in dynamic library name `{}`", name))?;
        // SAFETY: `c_name` is a valid NUL-terminated ASCII/ANSI string.
        let handle = unsafe { LoadLibraryA(c_name.as_ptr() as *const u8) };
        if handle.is_null() {
            return Err(format!("JIT LoadLibraryA failed for `{}`", name));
        }
        Ok(DynLibHandle {
            handle,
            owned: true,
        })
    }

    pub(super) fn resolve_symbol(
        lib: &DynLibHandle,
        lib_name: &str,
        sym_name: &str,
    ) -> Result<u64, String> {
        let c_sym = CString::new(sym_name)
            .map_err(|_| format!("Invalid NUL byte in dynamic symbol name `{}`", sym_name))?;
        // SAFETY: `lib.handle` is a live HMODULE and `c_sym` is NUL-terminated.
        let addr = unsafe { GetProcAddress(lib.handle, c_sym.as_ptr() as *const u8) };
        if addr.is_null() {
            return Err(format!(
                "JIT GetProcAddress failed for `{}` in `{}`",
                sym_name, lib_name
            ));
        }
        Ok(addr as usize as u64)
    }
}

#[cfg(unix)]
mod os_dyn {
    use std::ffi::{CStr, CString};
    use std::ptr;

    const RTLD_LAZY: i32 = 0x0001;

    unsafe extern "C" {
        fn dlopen(filename: *const i8, flags: i32) -> *mut u8;
        fn dlsym(handle: *mut u8, symbol: *const i8) -> *const u8;
        fn dlclose(handle: *mut u8) -> i32;
        fn dlerror() -> *const i8;
    }

    pub(super) struct DynLibHandle {
        handle: *mut u8,
        owned: bool,
    }

    impl Drop for DynLibHandle {
        fn drop(&mut self) {
            if self.owned && !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `dlopen` and is closed once on drop.
                unsafe {
                    let _ = dlclose(self.handle);
                }
            }
        }
    }

    pub(super) fn open_library(name: &str) -> Result<DynLibHandle, String> {
        if name.is_empty() {
            // SAFETY: `dlopen(NULL, RTLD_LAZY)` opens the global symbol table of the current process.
            let handle = unsafe { dlopen(ptr::null(), RTLD_LAZY) };
            if handle.is_null() {
                return Err("JIT dlopen(NULL, RTLD_LAZY) failed".to_string());
            }
            return Ok(DynLibHandle {
                handle,
                owned: true,
            });
        }
        let c_name = CString::new(name)
            .map_err(|_| format!("Invalid NUL byte in dynamic library name `{}`", name))?;
        // SAFETY: `c_name` is a valid NUL-terminated string.
        let handle = unsafe { dlopen(c_name.as_ptr(), RTLD_LAZY) };
        if handle.is_null() {
            // SAFETY: `dlerror()` returns a thread-safe static/TLS C string describing the error.
            let err_ptr = unsafe { dlerror() };
            let detail = if err_ptr.is_null() {
                "unknown dlopen error".to_string()
            } else {
                unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy().into_owned()
            };
            return Err(format!("JIT dlopen failed for `{}`: {}", name, detail));
        }
        Ok(DynLibHandle {
            handle,
            owned: true,
        })
    }

    pub(super) fn resolve_symbol(
        lib: &DynLibHandle,
        lib_name: &str,
        sym_name: &str,
    ) -> Result<u64, String> {
        let c_sym = CString::new(sym_name)
            .map_err(|_| format!("Invalid NUL byte in dynamic symbol name `{}`", sym_name))?;
        // SAFETY: Clear any stale `dlerror()`, call `dlsym`, and check `dlerror()` / null pointer.
        unsafe {
            let _ = dlerror();
            let addr = dlsym(lib.handle, c_sym.as_ptr());
            let err_ptr = dlerror();
            if !err_ptr.is_null() || addr.is_null() {
                let detail = if err_ptr.is_null() {
                    "symbol address is null".to_string()
                } else {
                    CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                };
                return Err(format!(
                    "JIT dlsym failed for `{}` in `{}`: {}",
                    sym_name, lib_name, detail
                ));
            }
            Ok(addr as usize as u64)
        }
    }
}

pub(super) struct PreparedJitImage<'a> {
    pub(super) code: Cow<'a, [u8]>,
    _libs: Vec<os_dyn::DynLibHandle>,
    _rw_region: Option<JitRwRegion>,
}

impl<'a> PreparedJitImage<'a> {
    pub(super) fn validate_rw_region(&mut self) -> Result<(), String> {
        if let Some(rw) = &mut self._rw_region {
            let (ptr, len) = rw.ptr_and_len();
            if len > 0 && ptr.is_null() {
                return Err("JIT RW/BSS allocation returned null pointer".to_string());
            }
        }
        Ok(())
    }
}

/// Resolves all external dynamic symbols, allocates RW/BSS memory if non-empty, and patches
/// `DynImportPatch` slots in a local code buffer without altering `LinkedImage`.
pub(super) fn prepare_jit_image<'a>(image: &'a LinkedImage) -> Result<PreparedJitImage<'a>, String> {
    let rw_region = if !image.rw_data.is_empty() || image.bss_size > 0 {
        Some(JitRwRegion::allocate(&image.rw_data, image.bss_size)?)
    } else {
        None
    };

    if image.ext_dyn_imports.is_empty() {
        return Ok(PreparedJitImage {
            code: Cow::Borrowed(&image.code),
            _libs: Vec::new(),
            _rw_region: rw_region,
        });
    }

    let mut libs = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut resolved_addrs: Vec<Vec<u64>> = Vec::with_capacity(image.ext_dyn_imports.len());
    let mut all_patches: Vec<DynImportPatch> = Vec::new();

    for group in &image.ext_dyn_imports {
        let needs_os_lib = group
            .symbols
            .iter()
            .any(|s| super::std_rt::resolve_std_rt_symbol(s).is_none());
        let lib = if needs_os_lib {
            Some(os_dyn::open_library(&group.lib_name)?)
        } else {
            None
        };
        let mut syms = Vec::with_capacity(group.symbols.len());
        for sym_name in &group.symbols {
            if let Some(host_addr) = super::std_rt::resolve_std_rt_symbol(sym_name) {
                syms.push(host_addr);
            } else {
                let handle = lib.as_ref().expect("opened when OS symbol needed");
                syms.push(os_dyn::resolve_symbol(handle, &group.lib_name, sym_name)?);
            }
        }
        if let Some(handle) = lib {
            libs.push(handle);
        }
        resolved_addrs.push(syms);
        all_patches.extend_from_slice(&group.patches);
    }

    if all_patches.is_empty() {
        return Ok(PreparedJitImage {
            code: Cow::Borrowed(&image.code),
            _libs: libs,
            _rw_region: rw_region,
        });
    }

    let mut buf = image.code.clone();
    let code_len = image.code.len();
    let mut iat_slots: HashMap<(u16, u16), usize> = HashMap::new();
    let mut plt_thunks: HashMap<(u16, u16), usize> = HashMap::new();
    let mut a64_veneers: HashMap<(u16, u16), usize> = HashMap::new();

    // First pass: validate bounds and allocate any needed indirect IAT pointer slots.
    for patch in &all_patches {
        let _target_addr = lookup_resolved_addr(&resolved_addrs, patch)?;
        let width = match patch.kind {
            DynImportPatchKind::X64RipDisp32 => 6,
            DynImportPatchKind::X64Rel32Plt => 5,
            DynImportPatchKind::AArch64Bl26 => 4,
            DynImportPatchKind::Abs64 | DynImportPatchKind::AArch64AdrpLdr => 8,
        };
        let end = patch
            .patch_offset_in_code
            .checked_add(width)
            .ok_or_else(|| "JIT DynImportPatch offset overflow".to_string())?;
        if end > code_len {
            return Err(format!(
                "JIT DynImportPatch offset {}..{} exceeds code size {}",
                patch.patch_offset_in_code, end, code_len
            ));
        }

        if matches!(
            patch.kind,
            DynImportPatchKind::X64RipDisp32
                | DynImportPatchKind::X64Rel32Plt
                | DynImportPatchKind::AArch64AdrpLdr
        ) {
            let key = (patch.import_group_idx, patch.sym_idx);
            if !iat_slots.contains_key(&key) {
                let aligned = align_up(buf.len(), 8);
                buf.resize(aligned, 0);
                let slot_off = buf.len();
                let addr = lookup_resolved_addr(&resolved_addrs, patch)?;
                buf.extend_from_slice(&addr.to_le_bytes());
                iat_slots.insert(key, slot_off);
            }
        }
    }

    // Second pass: emit trampolines/veneers and patch every instruction slot.
    for patch in &all_patches {
        let key = (patch.import_group_idx, patch.sym_idx);
        let target_addr = lookup_resolved_addr(&resolved_addrs, patch)?;
        let off = patch.patch_offset_in_code;

        match patch.kind {
            DynImportPatchKind::Abs64 => {
                buf[off..off + 8].copy_from_slice(&target_addr.to_le_bytes());
            }
            DynImportPatchKind::X64RipDisp32 => {
                // `patch_offset_in_code` points to the start of 6B `FF 15 <disp32>`.
                let slot_off = iat_slots[&key];
                let disp32 = i32::try_from((slot_off as i64) - ((off as i64) + 6))
                    .map_err(|_| "JIT X64RipDisp32 displacement overflow".to_string())?;
                buf[off + 2..off + 6].copy_from_slice(&disp32.to_le_bytes());
            }
            DynImportPatchKind::X64Rel32Plt => {
                // `patch_offset_in_code` points to the start of 5B `E8 <rel32>`.
                let thunk_off = if let Some(&existing) = plt_thunks.get(&key) {
                    existing
                } else {
                    let slot_off = iat_slots[&key];
                    let t_off = buf.len();
                    buf.push(0xFF);
                    buf.push(0x25);
                    let disp32 = i32::try_from((slot_off as i64) - ((t_off as i64) + 6))
                        .map_err(|_| "JIT X64Rel32Plt thunk displacement overflow".to_string())?;
                    buf.extend_from_slice(&disp32.to_le_bytes());
                    plt_thunks.insert(key, t_off);
                    t_off
                };
                let rel32 = i32::try_from((thunk_off as i64) - ((off as i64) + 5))
                    .map_err(|_| "JIT X64Rel32Plt rel32 overflow".to_string())?;
                buf[off + 1..off + 5].copy_from_slice(&rel32.to_le_bytes());
            }
            DynImportPatchKind::AArch64Bl26 => {
                let veneer_off = if let Some(&existing) = a64_veneers.get(&key) {
                    existing
                } else {
                    let aligned = align_up(buf.len(), 4);
                    buf.resize(aligned, 0);
                    let v_off = buf.len();
                    // ldr x16, #8; br x16; .quad target_addr
                    buf.extend_from_slice(&0x5800_0050u32.to_le_bytes());
                    buf.extend_from_slice(&0xD61F_0200u32.to_le_bytes());
                    buf.extend_from_slice(&target_addr.to_le_bytes());
                    a64_veneers.insert(key, v_off);
                    v_off
                };
                let delta_words = ((veneer_off as i64) - (off as i64)) >> 2;
                if !(-(1 << 25)..(1 << 25)).contains(&delta_words) {
                    return Err("JIT AArch64Bl26 veneer out of 26-bit branch range".to_string());
                }
                let orig = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                let patched = (orig & 0xFC00_0000) | ((delta_words as u32) & 0x03FF_FFFF);
                buf[off..off + 4].copy_from_slice(&patched.to_le_bytes());
            }
            DynImportPatchKind::AArch64AdrpLdr => {
                let slot_off = iat_slots[&key];
                let insn0 = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
                let insn1 = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
                let page_delta = ((slot_off as i64) >> 12) - ((off as i64) >> 12);
                let immlo = (page_delta & 0x3) as u32;
                let immhi = ((page_delta >> 2) & 0x7_FFFF) as u32;
                let new_insn0 = (insn0 & 0x9F00_001F) | (immlo << 29) | (immhi << 5);
                let imm12 = ((slot_off & 0xFFF) >> 3) as u32;
                let new_insn1 = (insn1 & 0xFFC0_03FF) | ((imm12 & 0xFFF) << 10);
                buf[off..off + 4].copy_from_slice(&new_insn0.to_le_bytes());
                buf[off + 4..off + 8].copy_from_slice(&new_insn1.to_le_bytes());
            }
        }
    }

    Ok(PreparedJitImage {
        code: Cow::Owned(buf),
        _libs: libs,
        _rw_region: rw_region,
    })
}

#[inline]
fn lookup_resolved_addr(resolved: &[Vec<u64>], patch: &DynImportPatch) -> Result<u64, String> {
    resolved
        .get(patch.import_group_idx as usize)
        .and_then(|syms| syms.get(patch.sym_idx as usize))
        .copied()
        .ok_or_else(|| {
            format!(
                "JIT DynImportPatch target ({}, {}) out of bounds",
                patch.import_group_idx, patch.sym_idx
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{OptLevel, TargetTriple};
    use crate::emit::jit::JitExecutor;
    use crate::link::{DynImportGroup, IcfReport, ImageLayoutStats};

    fn make_base_image(code: Vec<u8>) -> LinkedImage {
        LinkedImage {
            target: TargetTriple::host(),
            opt_level: OptLevel::O0,
            code,
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: false,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: Vec::new(),
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
            std_rt_mask: 0, rw_relocs: Vec::new(), debug_info: None,
        }
    }

    #[test]
    fn test_jit_rw_region_copies_rw_data_and_zeroes_bss() {
        let mut img = make_base_image(vec![0xC3]);
        img.rw_data = vec![0xDE, 0xAD, 0xBE, 0xEF];
        img.bss_size = 64;

        let prepared = prepare_jit_image(&img).unwrap();
        let rw = prepared._rw_region.as_ref().expect("rw region allocated");
        assert_eq!(rw.as_slice().len(), 68);
        assert_eq!(&rw.as_slice()[..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(rw.as_slice()[4..].iter().all(|&b| b == 0));

        // Verify RW memory is actually writable.
        let mut rw_region = JitRwRegion::allocate(&img.rw_data, img.bss_size).unwrap();
        rw_region.as_mut_slice()[10] = 0x7F;
        assert_eq!(rw_region.as_slice()[10], 0x7F);
    }

    #[cfg(all(target_arch = "x86_64", windows))]
    #[test]
    fn test_jit_dynamic_symbol_resolution_windows_rip_and_plt() {
        // Test 1: X64RipDisp32 calling msvcrt.dll::abs(-42) -> 42 via 6B `FF 15 <disp32>`
        let mut code_rip = vec![0x48, 0x83, 0xEC, 0x28, 0xB9];
        code_rip.extend_from_slice(&(-42i32).to_le_bytes());
        let patch_rip = code_rip.len();
        code_rip.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

        let mut img_rip = make_base_image(code_rip);
        img_rip.ext_dyn_imports = vec![DynImportGroup {
            lib_name: "msvcrt.dll".to_string(),
            symbols: vec!["abs".to_string()],
            patches: vec![DynImportPatch {
                patch_offset_in_code: patch_rip,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::X64RipDisp32,
            }],
        }];
        let rep_rip = JitExecutor::execute_audited(&img_rip, 0, 0).unwrap();
        assert_eq!(rep_rip.exit_code, 42);

        // Test 2: X64Rel32Plt calling kernel32.dll::MulDiv(6, 7, 1) -> 42 via 5B `E8 <rel32>`
        let mut code_plt = vec![
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
            0xB9, 6, 0, 0, 0, // mov ecx, 6
            0xBA, 7, 0, 0, 0, // mov edx, 7
            0x41, 0xB8, 1, 0, 0, 0, // mov r8d, 1
        ];
        let patch_plt = code_plt.len();
        code_plt.extend_from_slice(&[0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

        let mut img_plt = make_base_image(code_plt);
        img_plt.ext_dyn_imports = vec![DynImportGroup {
            lib_name: "kernel32.dll".to_string(),
            symbols: vec!["MulDiv".to_string()],
            patches: vec![DynImportPatch {
                patch_offset_in_code: patch_plt,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::X64Rel32Plt,
            }],
        }];
        let rep_plt = JitExecutor::execute_audited(&img_plt, 0, 0).unwrap();
        assert_eq!(rep_plt.exit_code, 42);
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    #[test]
    fn test_jit_dynamic_symbol_resolution_unix_libc() {
        let mut code = vec![0x48, 0x83, 0xEC, 0x08, 0xBF];
        code.extend_from_slice(&(-42i32).to_le_bytes());
        let patch_off = code.len();
        code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);

        let mut img = make_base_image(code);
        img.ext_dyn_imports = vec![DynImportGroup {
            lib_name: String::new(),
            symbols: vec!["abs".to_string()],
            patches: vec![DynImportPatch {
                patch_offset_in_code: patch_off,
                import_group_idx: 0,
                sym_idx: 0,
                kind: DynImportPatchKind::X64RipDisp32,
            }],
        }];
        let rep = JitExecutor::execute_audited(&img, 0, 0).unwrap();
        assert_eq!(rep.exit_code, 42);
    }

    #[test]
    fn test_jit_dynamic_symbol_missing_library_returns_error() {
        let mut img = make_base_image(vec![0xC3]);
        img.ext_dyn_imports = vec![DynImportGroup {
            lib_name: "__nonexistent_rux_test_lib_12345__.dll".to_string(),
            symbols: vec!["foo".to_string()],
            patches: Vec::new(),
        }];
        let err = JitExecutor::execute_audited(&img, 0, 0).unwrap_err();
        assert!(err.contains("failed"), "unexpected error: {err}");
    }

    #[test]
    fn test_jit_patch_encodings_abs64_and_aarch64_veneers() {
        #[cfg(windows)]
        let (lib_name, sym_name) = ("kernel32.dll", "GetCurrentProcessId");
        #[cfg(unix)]
        let (lib_name, sym_name) = ("", "abs");

        // 8B Abs64 slot + 4B AArch64 `bl #0` + 8B AArch64 `adrp x16, #0; ldr x16, [x16, #0]`
        let mut code = vec![0u8; 8];
        let bl_off = code.len();
        code.extend_from_slice(&0x9400_0000u32.to_le_bytes());
        let adrp_off = code.len();
        code.extend_from_slice(&0x9000_0010u32.to_le_bytes());
        code.extend_from_slice(&0xF940_0210u32.to_le_bytes());

        let mut img = make_base_image(code);
        img.ext_dyn_imports = vec![DynImportGroup {
            lib_name: lib_name.to_string(),
            symbols: vec![sym_name.to_string()],
            patches: vec![
                DynImportPatch {
                    patch_offset_in_code: 0,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::Abs64,
                },
                DynImportPatch {
                    patch_offset_in_code: bl_off,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::AArch64Bl26,
                },
                DynImportPatch {
                    patch_offset_in_code: adrp_off,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::AArch64AdrpLdr,
                },
            ],
        }];

        let prepared = prepare_jit_image(&img).unwrap();
        let patched_abs = u64::from_le_bytes(prepared.code[0..8].try_into().unwrap());
        assert_ne!(patched_abs, 0);

        let patched_bl = u32::from_le_bytes(prepared.code[bl_off..bl_off + 4].try_into().unwrap());
        assert_eq!(patched_bl >> 26, 0b100101);
        let imm26 = (patched_bl & 0x03FF_FFFF) as usize;
        let veneer_off = bl_off + imm26 * 4;
        assert_eq!(
            u32::from_le_bytes(prepared.code[veneer_off..veneer_off + 4].try_into().unwrap()),
            0x5800_0050
        );
        assert_eq!(
            u32::from_le_bytes(
                prepared.code[veneer_off + 4..veneer_off + 8]
                    .try_into()
                    .unwrap()
            ),
            0xD61F_0200
        );
        assert_eq!(
            u64::from_le_bytes(
                prepared.code[veneer_off + 8..veneer_off + 16]
                    .try_into()
                    .unwrap()
            ),
            patched_abs
        );
    }
}
