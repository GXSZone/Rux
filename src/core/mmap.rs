//! # DP1 `core::mmap` — Zero-Deserialization Read-Only OS `mmap` Binary Snapshot Engine
//!
//! Adheres to the Information Axiom and Ousterhout's Deep Module principle: OS virtual-memory
//! mapping handles remain strictly encapsulated, exposing only the narrow `MmapAstView` random-access API.

use crate::core::pod_ast::{
    read_mapped_expr, read_mapped_stmt, validate_ruxast_bytes, ExprView, PodPool, StmtView,
};
use crate::core::{ExprId, Span, StmtId};
use std::fs;
use std::path::Path;

struct OsReadOnlyMmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    file_handle: *mut std::ffi::c_void,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
}

unsafe impl Send for OsReadOnlyMmap {}
unsafe impl Sync for OsReadOnlyMmap {}

impl OsReadOnlyMmap {
    #[cfg(windows)]
    fn map_file(path: &Path) -> Result<Self, String> {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;

        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const OPEN_EXISTING: u32 = 3;
        const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x0004;
        const INVALID_HANDLE_VALUE: *mut c_void = !0usize as *mut c_void;

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileW(
                lpFileName: *const u16,
                dwDesiredAccess: u32,
                dwShareMode: u32,
                lpSecurityAttributes: *mut c_void,
                dwCreationDisposition: u32,
                dwFlagsAndAttributes: u32,
                hTemplateFile: *mut c_void,
            ) -> *mut c_void;
            fn CreateFileMappingW(
                hFile: *mut c_void,
                lpFileMappingAttributes: *mut c_void,
                flProtect: u32,
                dwMaximumSizeHigh: u32,
                dwMaximumSizeLow: u32,
                lpName: *const u16,
            ) -> *mut c_void;
            fn MapViewOfFile(
                hFileMappingObject: *mut c_void,
                dwDesiredAccess: u32,
                dwFileOffsetHigh: u32,
                dwFileOffsetLow: u32,
                dwNumberOfBytesToMap: usize,
            ) -> *mut c_void;
            fn CloseHandle(hObject: *mut c_void) -> i32;
        }

        let len = fs::metadata(path)
            .map_err(|e| format!("Stat failed: {}", e))?
            .len() as usize;
        if len == 0 {
            return Err("Empty mmap file".into());
        }

        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        unsafe {
            let fh = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                std::ptr::null_mut(),
            );
            if fh.is_null() || fh == INVALID_HANDLE_VALUE {
                return Err("CreateFileW failed".into());
            }
            let mh = CreateFileMappingW(
                fh,
                std::ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mh.is_null() {
                CloseHandle(fh);
                return Err("CreateFileMappingW failed".into());
            }
            let view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, len);
            if view.is_null() {
                CloseHandle(mh);
                CloseHandle(fh);
                return Err("MapViewOfFile failed".into());
            }
            Ok(Self {
                ptr: view as *const u8,
                len,
                file_handle: fh,
                mapping_handle: mh,
            })
        }
    }

    #[cfg(unix)]
    fn map_file(path: &Path) -> Result<Self, String> {
        use std::ffi::c_void;
        use std::os::unix::io::AsRawFd;

        extern "C" {
            fn mmap(
                addr: *mut c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: isize,
            ) -> *mut c_void;
        }

        let file = fs::File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len == 0 {
            return Err("Empty mmap file".into());
        }
        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, 0x1, 0x02, file.as_raw_fd(), 0);
            if ptr.is_null() || ptr == (!0usize as *mut c_void) {
                return Err("POSIX mmap failed".into());
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
    }

    #[inline(always)]
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for OsReadOnlyMmap {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            use std::ffi::c_void;
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
                fn CloseHandle(hObject: *mut c_void) -> i32;
            }
            UnmapViewOfFile(self.ptr as *const c_void);
            CloseHandle(self.mapping_handle);
            CloseHandle(self.file_handle);
        }
        #[cfg(unix)]
        unsafe {
            use std::ffi::c_void;
            extern "C" {
                fn munmap(addr: *mut c_void, len: usize) -> i32;
            }
            munmap(self.ptr as *mut c_void, self.len);
        }
    }
}

/// Zero-deserialization read-only POD view mapping OS pages directly to 16B `PodExpr` / `PodStmt` records.
pub struct MmapAstView {
    mmap: OsReadOnlyMmap,
}

impl MmapAstView {
    /// Writes contiguous 16B `PodPool` arrays to disk via raw block copy and mounts them read-only via `mmap`.
    pub fn write_and_map<P: AsRef<Path>>(pool: &PodPool, path: P) -> Result<Self, String> {
        let target = path.as_ref();
        let buf = pool.encode_ruxast_snapshot();
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(target, &buf).map_err(|e| format!("Write .ruxast failed: {}", e))?;
        Self::open_mapped(target)
    }

    fn open_mapped(path: &Path) -> Result<Self, String> {
        let mmap = OsReadOnlyMmap::map_file(path)?;
        validate_ruxast_bytes(mmap.as_bytes())?;
        Ok(Self { mmap })
    }

    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        self.mmap.as_bytes().len()
    }

    #[inline(always)]
    pub fn get_expr(&self, id: ExprId) -> Option<(ExprView, Span)> {
        read_mapped_expr(self.mmap.as_bytes(), id)
    }

    #[inline(always)]
    pub fn get_stmt(&self, id: StmtId) -> Option<StmtView> {
        read_mapped_stmt(self.mmap.as_bytes(), id)
    }
}
