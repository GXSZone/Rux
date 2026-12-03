//! # `service::cache` -- Single-File Aligned `.ruxcache` (`RUXCACH1`) Container, Quota & Orphan GC
//!
//! Implements Contract 1 (Zero-Garbage Write Boundary) and Contract 2 (`RUXCACH1` binary format):
//! - Read-only OS `mmap` lookup for `check`, `run`, `test`, and cache inspection (0 bytes written).
//! - Atomic single-file in-memory repack and quota enforcement (`<= max_bytes`, default 4 MiB) for `build`.
//! - Zero third-party dependencies, zero `serde`, and zero companion shard files.

use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{ExprView, FunctionSignature, PodPool, StmtView};
use crate::core::{ExprId, OptLevel, Span, StmtId, TargetTriple};
use crate::isa::{CodeReloc, ObjectCode, RelocTarget};
use crate::mir::regalloc::{RegAllocPlan, RegLocation};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub const RUXCACHE_MAGIC: [u8; 8] = *b"RUXCACH1";
pub const RUXCACHE_VERSION: u32 = 1;
pub const DEFAULT_MAX_CACHE_BYTES: usize = 4 * 1024 * 1024;

pub const FLAG_HAS_AST: u32 = 1 << 0;
pub const FLAG_HAS_OBJ: u32 = 1 << 1;
pub const FLAG_HAS_AUX: u32 = 1 << 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuxCacheHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub toc_count: u32,
    pub max_bytes: u64,
    pub toc_offset: u64,
    pub generation_seq: u64,
    pub header_checksum: u64,
    pub reserved: [u8; 16],
}

const _: [(); 64] = [(); std::mem::size_of::<RuxCacheHeader>()];

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheTocEntry {
    pub module_key_hash: u64,
    pub source_hash: u64,
    pub interface_hash: u64,
    pub deps_interface_hash: u64,
    pub signature: FunctionSignature,
    pub ruxast_offset: u64,
    pub obj_offset: u64,
    pub last_gen: u64,
    pub ruxast_len: u32,
    pub obj_len: u32,
    pub flags: u32,
    pub _pad: u32,
}

const _: [(); 136] = [(); std::mem::size_of::<CacheTocEntry>()];

/// Computes the canonical 64-bit module key hash for `.ruxcache` lookup.
pub fn compute_module_key_hash(
    rel_path: &str,
    target: TargetTriple,
    opt: OptLevel,
    test_mode: bool,
) -> u64 {
    let mut buf = Vec::with_capacity(rel_path.len() + 32);
    buf.extend_from_slice(rel_path.as_bytes());
    buf.push(0);
    buf.extend_from_slice(target.as_str().as_bytes());
    buf.push(0);
    buf.push(match opt {
        OptLevel::O0 => 0,
        OptLevel::O2 => 2,
    });
    buf.push(u8::from(test_mode));
    fnv1a_64(&buf)
}

fn compute_header_checksum(hdr: &RuxCacheHeader) -> u64 {
    let mut copy = *hdr;
    copy.header_checksum = 0;
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&copy as *const RuxCacheHeader) as *const u8,
            std::mem::size_of::<RuxCacheHeader>(),
        )
    };
    fnv1a_64(bytes)
}

#[inline]
fn align_up_8(n: usize) -> usize {
    (n + 7) & !7
}

struct ReadOnlyCacheMmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    file_handle: *mut std::ffi::c_void,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
}

unsafe impl Send for ReadOnlyCacheMmap {}
unsafe impl Sync for ReadOnlyCacheMmap {}

impl ReadOnlyCacheMmap {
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
        if len < std::mem::size_of::<RuxCacheHeader>() {
            return Err("Truncated .ruxcache file".into());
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
        if len < std::mem::size_of::<RuxCacheHeader>() {
            return Err("Truncated .ruxcache file".into());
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

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for ReadOnlyCacheMmap {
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

/// Zero-deserialization read-only OS `mmap` handle over `target/.ruxcache`.
pub struct RuxCacheFile {
    mmap: ReadOnlyCacheMmap,
    header: RuxCacheHeader,
}

impl RuxCacheFile {
    /// Opens and validates an existing `RUXCACH1` container in read-only `mmap` mode.
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        let mmap = ReadOnlyCacheMmap::map_file(path)?;
        let raw = mmap.as_bytes();
        let hdr_sz = std::mem::size_of::<RuxCacheHeader>();
        if raw.len() < hdr_sz {
            return Err("Truncated RuxCacheHeader".into());
        }
        let header: RuxCacheHeader =
            unsafe { std::ptr::read_unaligned(raw.as_ptr() as *const RuxCacheHeader) };
        if header.magic != RUXCACHE_MAGIC {
            return Err("Invalid RUXCACH1 magic".into());
        }
        if header.version != RUXCACHE_VERSION {
            return Err(format!("Unsupported RUXCACH1 version {}", header.version));
        }
        if header.header_checksum != compute_header_checksum(&header) {
            return Err("RuxCacheHeader checksum mismatch".into());
        }
        let toc_sz = (header.toc_count as usize)
            .checked_mul(std::mem::size_of::<CacheTocEntry>())
            .ok_or_else(|| "TOC size overflow".to_string())?;
        let toc_end = (header.toc_offset as usize)
            .checked_add(toc_sz)
            .ok_or_else(|| "TOC end overflow".to_string())?;
        if (header.toc_offset as usize) < hdr_sz || toc_end > raw.len() {
            return Err("TOC out of bounds".into());
        }
        let file = Self { mmap, header };
        for entry in file.entries() {
            if (entry.flags & FLAG_HAS_AST) != 0 {
                if entry.ruxast_offset % 8 != 0 {
                    return Err("Unaligned .ruxast payload in cache".into());
                }
                let slice = file
                    .slice_checked(entry.ruxast_offset, entry.ruxast_len)
                    .ok_or_else(|| "Out-of-bounds .ruxast payload".to_string())?;
                if slice.len() < 48 || &slice[..8] != b"RUXAST01" {
                    return Err("Invalid embedded .ruxast header".into());
                }
            }
            if (entry.flags & FLAG_HAS_OBJ) != 0
                && file.slice_checked(entry.obj_offset, entry.obj_len).is_none()
            {
                return Err("Out-of-bounds ObjectCode payload".into());
            }
        }
        Ok(file)
    }

    #[inline]
    pub fn file_len(&self) -> usize {
        self.mmap.as_bytes().len()
    }

    #[inline]
    pub fn header(&self) -> RuxCacheHeader {
        self.header
    }

    pub fn entries(&self) -> Vec<CacheTocEntry> {
        let raw = self.mmap.as_bytes();
        let entry_sz = std::mem::size_of::<CacheTocEntry>();
        let mut out = Vec::with_capacity(self.header.toc_count as usize);
        let base = self.header.toc_offset as usize;
        for i in 0..(self.header.toc_count as usize) {
            let off = base + i * entry_sz;
            let entry: CacheTocEntry =
                unsafe { std::ptr::read_unaligned(raw.as_ptr().add(off) as *const CacheTocEntry) };
            out.push(entry);
        }
        out
    }

    pub fn find_entry(&self, module_key_hash: u64) -> Option<CacheTocEntry> {
        self.entries()
            .into_iter()
            .find(|e| e.module_key_hash == module_key_hash)
    }

    fn slice_checked(&self, offset: u64, len: u32) -> Option<&[u8]> {
        let raw = self.mmap.as_bytes();
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len as usize)?;
        raw.get(start..end)
    }

    pub fn read_ruxast_slice(&self, entry: &CacheTocEntry) -> Option<&[u8]> {
        if (entry.flags & FLAG_HAS_AST) == 0 {
            return None;
        }
        self.slice_checked(entry.ruxast_offset, entry.ruxast_len)
    }

    pub fn decode_objects(&self, entry: &CacheTocEntry) -> Option<(usize, Vec<ObjectCode>)> {
        if (entry.flags & FLAG_HAS_OBJ) == 0 {
            return None;
        }
        let bytes = self.slice_checked(entry.obj_offset, entry.obj_len)?;
        decode_object_bundle(bytes).ok()
    }
}

/// Compact LE encoder/decoder for `ObjectCode` bundles (zero serde).
struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let b = *self.data.get(self.pos).ok_or("EOF")?;
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let s = self.data.get(self.pos..self.pos + 2).ok_or("EOF")?;
        self.pos += 2;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.data.get(self.pos..self.pos + 4).ok_or("EOF")?;
        self.pos += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let s = self.data.get(self.pos..self.pos + 8).ok_or("EOF")?;
        self.pos += 8;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or("Overflow")?;
        let s = self.data.get(self.pos..end).ok_or("EOF")?;
        self.pos = end;
        Ok(s)
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "Invalid UTF-8".to_string())
    }
}

fn push_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn encode_reloc_target(buf: &mut Vec<u8>, target: &RelocTarget) {
    match target {
        RelocTarget::UserFn(name) => {
            buf.push(0);
            push_string(buf, name);
        }
        RelocTarget::RuntimePrintInt => buf.push(1),
        RelocTarget::RuntimePrintIntLn => buf.push(2),
        RelocTarget::RuntimePrintStr { str_idx, newline } => {
            buf.push(3);
            buf.extend_from_slice(&str_idx.to_le_bytes());
            buf.push(u8::from(*newline));
        }
        RelocTarget::RuntimePrintDynStr => buf.push(4),
        RelocTarget::ByteSliceHandle { str_idx } => {
            buf.push(5);
            buf.extend_from_slice(&str_idx.to_le_bytes());
        }
        RelocTarget::RodataAddr { str_idx } => {
            buf.push(6);
            buf.extend_from_slice(&str_idx.to_le_bytes());
        }
        RelocTarget::ImageBaseAddr => buf.push(7),
        RelocTarget::RuntimeFsWrite { path_str, content_str } => {
            buf.push(8);
            buf.extend_from_slice(&path_str.to_le_bytes());
            buf.extend_from_slice(&content_str.to_le_bytes());
        }
        RelocTarget::RuntimeFsSize { path_str } => {
            buf.push(9);
            buf.extend_from_slice(&path_str.to_le_bytes());
        }
        RelocTarget::RuntimeFsReadByte { path_str } => {
            buf.push(10);
            buf.extend_from_slice(&path_str.to_le_bytes());
        }
        RelocTarget::RuntimeOsAllocPage => buf.push(11),
        RelocTarget::RuntimeVecGrow => buf.push(12),
        RelocTarget::RuntimeVecFree => buf.push(13),
        RelocTarget::RuntimeFsReadAll => buf.push(14),
        RelocTarget::RuntimeCliArgs => buf.push(15),
        RelocTarget::RuntimeAssertFail => buf.push(16),
        RelocTarget::FloatConst { bits, is_f64 } => {
            buf.push(17);
            buf.push(u8::from(*is_f64));
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        RelocTarget::RuntimePrintFloat { is_f64, newline } => {
            buf.push(18);
            buf.push(u8::from(*is_f64));
            buf.push(u8::from(*newline));
        }
        RelocTarget::RuntimePrintInt64 { signed, newline } => {
            buf.push(19);
            buf.push(u8::from(*signed));
            buf.push(u8::from(*newline));
        }
    }
}

fn decode_reloc_target(cur: &mut ByteCursor<'_>) -> Result<RelocTarget, String> {
    let tag = cur.read_u8()?;
    match tag {
        0 => Ok(RelocTarget::UserFn(cur.read_string()?)),
        1 => Ok(RelocTarget::RuntimePrintInt),
        2 => Ok(RelocTarget::RuntimePrintIntLn),
        3 => Ok(RelocTarget::RuntimePrintStr {
            str_idx: cur.read_u16()?,
            newline: cur.read_u8()? != 0,
        }),
        4 => Ok(RelocTarget::RuntimePrintDynStr),
        5 => Ok(RelocTarget::ByteSliceHandle { str_idx: cur.read_u16()? }),
        6 => Ok(RelocTarget::RodataAddr { str_idx: cur.read_u16()? }),
        7 => Ok(RelocTarget::ImageBaseAddr),
        8 => Ok(RelocTarget::RuntimeFsWrite {
            path_str: cur.read_u16()?,
            content_str: cur.read_u16()?,
        }),
        9 => Ok(RelocTarget::RuntimeFsSize { path_str: cur.read_u16()? }),
        10 => Ok(RelocTarget::RuntimeFsReadByte { path_str: cur.read_u16()? }),
        11 => Ok(RelocTarget::RuntimeOsAllocPage),
        12 => Ok(RelocTarget::RuntimeVecGrow),
        13 => Ok(RelocTarget::RuntimeVecFree),
        14 => Ok(RelocTarget::RuntimeFsReadAll),
        15 => Ok(RelocTarget::RuntimeCliArgs),
        16 => Ok(RelocTarget::RuntimeAssertFail),
        17 => Ok(RelocTarget::FloatConst {
            is_f64: cur.read_u8()? != 0,
            bits: cur.read_u64()?,
        }),
        18 => Ok(RelocTarget::RuntimePrintFloat {
            is_f64: cur.read_u8()? != 0,
            newline: cur.read_u8()? != 0,
        }),
        19 => Ok(RelocTarget::RuntimePrintInt64 {
            signed: cur.read_u8()? != 0,
            newline: cur.read_u8()? != 0,
        }),
        _ => Err(format!("Unknown RelocTarget tag {}", tag)),
    }
}

fn encode_opt_usize(buf: &mut Vec<u8>, v: Option<usize>) {
    match v {
        Some(x) => {
            buf.push(1);
            buf.extend_from_slice(&(x as u32).to_le_bytes());
        }
        None => buf.push(0),
    }
}

fn decode_opt_usize(cur: &mut ByteCursor<'_>) -> Result<Option<usize>, String> {
    if cur.read_u8()? == 0 {
        Ok(None)
    } else {
        Ok(Some(cur.read_u32()? as usize))
    }
}

fn encode_reg_locations(buf: &mut Vec<u8>, map: &std::collections::HashMap<u16, RegLocation>) {
    buf.extend_from_slice(&(map.len() as u32).to_le_bytes());
    for (&vreg, &loc) in map {
        buf.extend_from_slice(&vreg.to_le_bytes());
        match loc {
            RegLocation::Phys(r) => {
                buf.push(0);
                buf.push(r);
            }
            RegLocation::Spill(slot) => {
                buf.push(1);
                buf.extend_from_slice(&slot.to_le_bytes());
            }
        }
    }
}

fn decode_reg_locations(
    cur: &mut ByteCursor<'_>,
) -> Result<std::collections::HashMap<u16, RegLocation>, String> {
    let loc_count = cur.read_u32()? as usize;
    let mut locations = std::collections::HashMap::with_capacity(loc_count);
    for _ in 0..loc_count {
        let vreg = cur.read_u16()?;
        let loc = match cur.read_u8()? {
            0 => RegLocation::Phys(cur.read_u8()?),
            1 => RegLocation::Spill(cur.read_u16()?),
            t => return Err(format!("Unknown RegLocation tag {}", t)),
        };
        locations.insert(vreg, loc);
    }
    Ok(locations)
}

pub fn encode_object_bundle(entry_fn_offset: usize, objects: &[ObjectCode]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(&(entry_fn_offset as u32).to_le_bytes());
    buf.extend_from_slice(&(objects.len() as u32).to_le_bytes());
    for obj in objects {
        push_string(&mut buf, &obj.symbol_name);
        buf.extend_from_slice(&(obj.code.len() as u32).to_le_bytes());
        buf.extend_from_slice(&obj.code);

        buf.extend_from_slice(&(obj.relocs.len() as u32).to_le_bytes());
        for rel in &obj.relocs {
            buf.extend_from_slice(&(rel.call_offset as u32).to_le_bytes());
            encode_reloc_target(&mut buf, &rel.target);
            encode_opt_usize(&mut buf, rel.addr_load_offset);
            encode_opt_usize(&mut buf, rel.aux_addr_load_offset);
        }

        buf.extend_from_slice(&(obj.strings.len() as u32).to_le_bytes());
        for s in &obj.strings {
            push_string(&mut buf, s);
        }

        buf.push(u8::from(obj.regalloc.has_calls));
        buf.extend_from_slice(&(obj.regalloc.spill_slots as u32).to_le_bytes());
        buf.extend_from_slice(&(obj.regalloc.phys_assigned_count as u32).to_le_bytes());
        buf.extend_from_slice(&(obj.regalloc.spilled_count as u32).to_le_bytes());
        buf.extend_from_slice(&(obj.regalloc.used_pool_indices.len() as u32).to_le_bytes());
        buf.extend_from_slice(&obj.regalloc.used_pool_indices);
        encode_reg_locations(&mut buf, &obj.regalloc.locations);
        buf.extend_from_slice(&(obj.regalloc.fp_spill_slots as u32).to_le_bytes());
        buf.extend_from_slice(&(obj.regalloc.used_fp_pool_indices.len() as u32).to_le_bytes());
        buf.extend_from_slice(&obj.regalloc.used_fp_pool_indices);
        encode_reg_locations(&mut buf, &obj.regalloc.fp_locations);
        buf.extend_from_slice(&(obj.regalloc.fp_vregs.len() as u32).to_le_bytes());
        for (&vreg, &is_f64) in &obj.regalloc.fp_vregs {
            buf.extend_from_slice(&vreg.to_le_bytes());
            buf.push(u8::from(is_f64));
        }
        buf.push(u8::from(obj.regalloc.has_64bit_vreg));
        buf.extend_from_slice(&(obj.regalloc.wide_vregs.len() as u32).to_le_bytes());
        for &vreg in &obj.regalloc.wide_vregs {
            buf.extend_from_slice(&vreg.to_le_bytes());
        }
    }
    buf
}

pub fn decode_object_bundle(bytes: &[u8]) -> Result<(usize, Vec<ObjectCode>), String> {
    let mut cur = ByteCursor::new(bytes);
    let entry_fn_offset = cur.read_u32()? as usize;
    let obj_count = cur.read_u32()? as usize;
    let mut objects = Vec::with_capacity(obj_count);

    for _ in 0..obj_count {
        let symbol_name = cur.read_string()?;
        let code_len = cur.read_u32()? as usize;
        let code = cur.read_bytes(code_len)?.to_vec();

        let reloc_count = cur.read_u32()? as usize;
        let mut relocs = Vec::with_capacity(reloc_count);
        for _ in 0..reloc_count {
            let call_offset = cur.read_u32()? as usize;
            let target = decode_reloc_target(&mut cur)?;
            let addr_load_offset = decode_opt_usize(&mut cur)?;
            let aux_addr_load_offset = decode_opt_usize(&mut cur)?;
            relocs.push(CodeReloc {
                call_offset,
                target,
                addr_load_offset,
                aux_addr_load_offset,
            });
        }

        let str_count = cur.read_u32()? as usize;
        let mut strings = Vec::with_capacity(str_count);
        for _ in 0..str_count {
            strings.push(cur.read_string()?);
        }

        let has_calls = cur.read_u8()? != 0;
        let spill_slots = cur.read_u32()? as usize;
        let phys_assigned_count = cur.read_u32()? as usize;
        let spilled_count = cur.read_u32()? as usize;
        let used_len = cur.read_u32()? as usize;
        let used_pool_indices = cur.read_bytes(used_len)?.to_vec();
        let locations = decode_reg_locations(&mut cur)?;
        let fp_spill_slots = cur.read_u32()? as usize;
        let used_fp_len = cur.read_u32()? as usize;
        let used_fp_pool_indices = cur.read_bytes(used_fp_len)?.to_vec();
        let fp_locations = decode_reg_locations(&mut cur)?;
        let fp_vreg_count = cur.read_u32()? as usize;
        let mut fp_vregs = std::collections::HashMap::with_capacity(fp_vreg_count);
        for _ in 0..fp_vreg_count {
            let vreg = cur.read_u16()?;
            let is_f64 = cur.read_u8()? != 0;
            fp_vregs.insert(vreg, is_f64);
        }
        let has_64bit_vreg = cur.read_u8()? != 0;
        let wide_count = cur.read_u32()? as usize;
        let mut wide_vregs = std::collections::HashSet::with_capacity(wide_count);
        for _ in 0..wide_count {
            wide_vregs.insert(cur.read_u16()?);
        }

        objects.push(ObjectCode {
            symbol_name,
            code,
            relocs,
            strings,
            regalloc: RegAllocPlan {
                has_calls,
                locations,
                used_pool_indices,
                spill_slots,
                phys_assigned_count,
                spilled_count,
                fp_locations,
                used_fp_pool_indices,
                fp_spill_slots,
                fp_vregs,
                wide_vregs,
                has_64bit_vreg,
            },
        });
    }

    Ok((entry_fn_offset, objects))
}

/// Owned module record staged for `RUXCACH1` serialization.
#[derive(Clone)]
pub struct CacheEntryPayload {
    pub module_key_hash: u64,
    pub source_hash: u64,
    pub interface_hash: u64,
    pub deps_interface_hash: u64,
    pub signature: FunctionSignature,
    pub ruxast_bytes: Vec<u8>,
    pub obj_bytes: Vec<u8>,
    pub last_gen: u64,
}

fn push_pod_expr_bytes(buf: &mut Vec<u8>, view: ExprView) {
    let (tag, sub, aux, a, b, c): (u8, u8, u16, u32, u32, u32) = match view {
        ExprView::Tombstone => (0, 0, 0, 0, 0, 0),
        ExprView::IntLit(v) => (1, 0, 0, v as u32, 0, 0),
        ExprView::BoolLit(v) => (2, v as u8, 0, 0, 0, 0),
        ExprView::StrLit(s) => (3, 0, 0, s.0, 0, 0),
        ExprView::Var(s) => (4, 0, 0, s.0, 0, 0),
        ExprView::Binary { op, lhs, rhs } => (5, op as u8, 0, lhs.0, rhs.0, 0),
        ExprView::Borrow { kind, target } => (6, kind as u8, 0, target.0, 0, 0),
        ExprView::BorrowField { kind, base, field } => (7, kind as u8, 0, base.0, field.0, 0),
        ExprView::Deref(t) => (8, 0, 0, t.0, 0, 0),
        ExprView::FieldAccess { base, field } => (9, 0, 0, base.0, field.0, 0),
        ExprView::ArrayIndex { base, index } => (10, 0, 0, base.0, index.0, 0),
        ExprView::StructInit {
            struct_name,
            list_start,
            list_len,
        } => (11, 0, list_len, struct_name.0, list_start, 0),
        ExprView::ArrayLit {
            list_start,
            list_len,
        } => (12, 0, list_len, list_start, 0, 0),
        ExprView::Call {
            callee,
            list_start,
            arg_count,
        } => (13, 0, arg_count, callee.0, list_start, 0),
        ExprView::If {
            cond,
            then_expr,
            else_expr,
            has_else,
        } => (14, has_else as u8, 0, cond.0, then_expr.0, else_expr.0),
        ExprView::ByteStrLit(s) => (15, 0, 0, s.0, 0, 0),
        ExprView::SliceLen(e) => (16, 0, 0, e.0, 0, 0),
        ExprView::SliceIndex { base, index } => (17, 0, 0, base.0, index.0, 0),
        ExprView::EnumInit {
            enum_name,
            variant,
            list_start,
            payload_len,
        } => (18, payload_len, 0, enum_name.0, variant.0, list_start),
        ExprView::Match {
            scrutinee,
            arm_start,
            arm_count,
        } => (19, 0, arm_count, scrutinee.0, arm_start, 0),
        ExprView::SubSlice { base, start, end } => (20, 0, 0, base.0, start.0, end.0),
        ExprView::Try(inner) => (21, 0, 0, inner.0, 0, 0),
        ExprView::Block {
            stmt_start,
            stmt_len,
            tail,
        } => (22, 0, stmt_len, stmt_start, tail.0, 0),
        ExprView::Cast { expr, ty } => (23, 0, 0, expr.0, ty.0, 0),
        ExprView::FloatLit { is_f64, pool_idx } => (24, is_f64 as u8, 0, pool_idx, 0, 0),
        ExprView::UnsafeBlock(b) => (25, 0, 0, b.0, 0, 0),
        ExprView::RawAddrOf { is_mut, target } => (26, is_mut as u8, 0, target.0, 0, 0),
        ExprView::SizeOf(ty) => (28, 0, 0, ty.0, 0, 0),
        ExprView::AlignOf(ty) => (28, 1, 0, ty.0, 0, 0),
        ExprView::UnaryNeg(expr) => (30, 0, 0, expr.0, 0, 0),
        ExprView::UnionInit {
            union_name,
            field,
            value,
        } => (31, 0, 0, union_name.0, field.0, value.0),
        ExprView::InlineAsm(asm_idx) => (27, 0, 0, asm_idx, 0, 0),
        ExprView::Int64Lit {
            is_unsigned,
            pool_idx,
        } => (32, is_unsigned as u8, 0, pool_idx, 0, 0),
        ExprView::Transmute { expr, target_ty } => (29, 0, 0, expr.0, target_ty.0, 0),
    };
    buf.push(tag);
    buf.push(sub);
    buf.extend_from_slice(&aux.to_le_bytes());
    buf.extend_from_slice(&a.to_le_bytes());
    buf.extend_from_slice(&b.to_le_bytes());
    buf.extend_from_slice(&c.to_le_bytes());
}

fn push_pod_stmt_bytes(buf: &mut Vec<u8>, view: StmtView) {
    let (tag, flags, aux, a, b, c): (u8, u8, u16, u32, u32, u32) = match view {
        StmtView::Let {
            name,
            mutable,
            ty,
            init,
        } => (1, mutable as u8, 0, name.0, init.0, ty.0),
        StmtView::Assign { target, value } => (2, 0, 0, target.0, value.0, 0),
        StmtView::FieldAssign { base, field, value } => (3, 0, 0, base.0, field.0, value.0),
        StmtView::IndexAssign { base, index, value } => (4, 0, 0, base.0, index.0, value.0),
        StmtView::DerefAssign { target, value } => (5, 0, 0, target.0, value.0, 0),
        StmtView::Move { source, dest } => (6, 0, 0, source.0, dest.0, 0),
        StmtView::While {
            cond,
            body_start,
            body_len,
        } => (7, 0, 0, cond.0, body_start, body_len),
        StmtView::IfStmt {
            cond,
            then_start,
            then_len,
            else_len,
        } => (8, 0, then_len, cond.0, then_start, else_len as u32),
        StmtView::Print { value, newline } => (9, newline as u8, 0, value.0, 0, 0),
        StmtView::Return(e) => (10, 0, 0, e.0, 0, 0),
        StmtView::Expr(e) => (11, 0, 0, e.0, 0, 0),
        StmtView::Break => (12, 0, 0, 0, 0, 0),
        StmtView::Continue => (13, 0, 0, 0, 0, 0),
        StmtView::PathFieldAssign { target_expr, value } => {
            (14, 0, 0, target_expr.0, value.0, 0)
        }
        StmtView::RawDerefAssign { ptr_expr, value } => (15, 0, 0, ptr_expr.0, value.0, 0),
    };
    buf.push(tag);
    buf.push(flags);
    buf.extend_from_slice(&aux.to_le_bytes());
    buf.extend_from_slice(&a.to_le_bytes());
    buf.extend_from_slice(&b.to_le_bytes());
    buf.extend_from_slice(&c.to_le_bytes());
}

fn encode_pod_to_ruxast(pod: &PodPool) -> Vec<u8> {
    const HDR_ALIGNED: usize = 48;
    let (expr_cnt, stmt_cnt, _) = pod.footprint();
    let exprs_offset = HDR_ALIGNED as u64;
    let stmts_offset = exprs_offset + (expr_cnt * 16) as u64;
    let spans_offset = stmts_offset + (stmt_cnt * 16) as u64;
    let total_len = spans_offset as usize + expr_cnt * std::mem::size_of::<Span>();

    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(b"RUXAST01");
    buf.extend_from_slice(&(expr_cnt as u32).to_le_bytes());
    buf.extend_from_slice(&(stmt_cnt as u32).to_le_bytes());
    buf.extend_from_slice(&exprs_offset.to_le_bytes());
    buf.extend_from_slice(&stmts_offset.to_le_bytes());
    buf.extend_from_slice(&spans_offset.to_le_bytes());
    buf.resize(HDR_ALIGNED, 0);

    let mut spans = Vec::with_capacity(expr_cnt);
    for i in 0..expr_cnt {
        let (view, sp) = pod
            .expr_node(ExprId(i as u32))
            .unwrap_or((ExprView::Tombstone, Span::default()));
        push_pod_expr_bytes(&mut buf, view);
        spans.push(sp);
    }
    for i in 0..stmt_cnt {
        let (view, _) = pod
            .stmt_node(StmtId(i as u32))
            .unwrap_or((StmtView::Break, Span::default()));
        push_pod_stmt_bytes(&mut buf, view);
    }
    for sp in spans {
        buf.extend_from_slice(&sp.start.to_le_bytes());
        buf.extend_from_slice(&sp.end.to_le_bytes());
    }
    buf
}

impl CacheEntryPayload {
    pub fn from_module(
        module_key_hash: u64,
        source_hash: u64,
        interface_hash: u64,
        deps_interface_hash: u64,
        signature: FunctionSignature,
        pod: &PodPool,
        entry_fn_offset: usize,
        objects: &[ObjectCode],
        last_gen: u64,
    ) -> Self {
        let obj_bytes = if objects.is_empty() {
            Vec::new()
        } else {
            encode_object_bundle(entry_fn_offset, objects)
        };
        Self {
            module_key_hash,
            source_hash,
            interface_hash,
            deps_interface_hash,
            signature,
            ruxast_bytes: encode_pod_to_ruxast(pod),
            obj_bytes,
            last_gen,
        }
    }
}

fn serialize_cache_buffer(
    entries: &[CacheEntryPayload],
    max_bytes: usize,
    generation_seq: u64,
) -> Vec<u8> {
    let hdr_sz = std::mem::size_of::<RuxCacheHeader>();
    let mut buf = vec![0u8; hdr_sz];
    let mut toc = Vec::with_capacity(entries.len());

    for item in entries {
        let mut flags = 0u32;
        let mut ruxast_offset = 0u64;
        let mut ruxast_len = 0u32;
        if !item.ruxast_bytes.is_empty() {
            let aligned = align_up_8(buf.len());
            buf.resize(aligned, 0);
            ruxast_offset = buf.len() as u64;
            ruxast_len = item.ruxast_bytes.len() as u32;
            buf.extend_from_slice(&item.ruxast_bytes);
            flags |= FLAG_HAS_AST;
        }

        let mut obj_offset = 0u64;
        let mut obj_len = 0u32;
        if !item.obj_bytes.is_empty() {
            let aligned = align_up_8(buf.len());
            buf.resize(aligned, 0);
            obj_offset = buf.len() as u64;
            obj_len = item.obj_bytes.len() as u32;
            buf.extend_from_slice(&item.obj_bytes);
            flags |= FLAG_HAS_OBJ;
        }

        toc.push(CacheTocEntry {
            module_key_hash: item.module_key_hash,
            source_hash: item.source_hash,
            interface_hash: item.interface_hash,
            deps_interface_hash: item.deps_interface_hash,
            signature: item.signature,
            ruxast_offset,
            obj_offset,
            last_gen: item.last_gen,
            ruxast_len,
            obj_len,
            flags,
            _pad: 0,
        });
    }

    let toc_aligned = align_up_8(buf.len());
    buf.resize(toc_aligned, 0);
    let toc_offset = buf.len() as u64;
    let toc_bytes_len = toc.len() * std::mem::size_of::<CacheTocEntry>();
    let toc_start = buf.len();
    buf.resize(toc_start + toc_bytes_len, 0);
    if toc_bytes_len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                toc.as_ptr() as *const u8,
                buf.as_mut_ptr().add(toc_start),
                toc_bytes_len,
            );
        }
    }

    let mut hdr = RuxCacheHeader {
        magic: RUXCACHE_MAGIC,
        version: RUXCACHE_VERSION,
        toc_count: toc.len() as u32,
        max_bytes: max_bytes as u64,
        toc_offset,
        generation_seq,
        header_checksum: 0,
        reserved: [0u8; 16],
    };
    hdr.header_checksum = compute_header_checksum(&hdr);
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&hdr as *const RuxCacheHeader) as *const u8,
            buf.as_mut_ptr(),
            hdr_sz,
        );
    }
    buf
}

/// Repacks reachable entries, drops orphans/stale hashes, enforces `<= max_bytes` quota,
/// and atomically writes `target/.ruxcache` as a single aligned file.
pub fn write_repacked_cache(
    cache_path: &Path,
    mut entries: Vec<CacheEntryPayload>,
    reachable_keys: &HashSet<u64>,
    max_bytes: usize,
    generation_seq: u64,
) -> Result<usize, String> {
    // Discard orphan modules not present in the reachable project DAG.
    entries.retain(|e| reachable_keys.contains(&e.module_key_hash));

    // If quota cannot even hold the 64B header, remove any stale file and skip writing.
    if max_bytes < std::mem::size_of::<RuxCacheHeader>() {
        if cache_path.exists() {
            let _ = fs::remove_file(cache_path);
        }
        return Ok(0);
    }

    // Phase 1: serialize and check against quota.
    let mut buf = serialize_cache_buffer(&entries, max_bytes, generation_seq);

    // Phase 2: if over quota, drop heavy `obj` payloads oldest `last_gen` first.
    if buf.len() > max_bytes {
        let mut order: Vec<(u64, u64, usize)> = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.obj_bytes.is_empty())
            .map(|(idx, e)| (e.last_gen, e.module_key_hash, idx))
            .collect();
        order.sort_unstable();
        for (_, _, idx) in order {
            entries[idx].obj_bytes.clear();
            buf = serialize_cache_buffer(&entries, max_bytes, generation_seq);
            if buf.len() <= max_bytes {
                break;
            }
        }
    }

    // Phase 3: if still over quota, evict whole entries oldest `last_gen` first.
    while buf.len() > max_bytes && !entries.is_empty() {
        if let Some((oldest_idx, _)) = entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| (e.last_gen, e.module_key_hash))
        {
            entries.remove(oldest_idx);
            buf = serialize_cache_buffer(&entries, max_bytes, generation_seq);
        }
    }

    if let Some(parent) = cache_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create cache dir failed: {}", e))?;
        }
    }
    let len = buf.len();
    fs::write(cache_path, &buf).map_err(|e| format!("Write `{}` failed: {}", cache_path.display(), e))?;
    Ok(len)
}

#[derive(Debug, Clone)]
pub struct CacheStatusReport {
    pub path: String,
    pub exists: bool,
    pub valid: bool,
    pub file_bytes: usize,
    pub max_bytes: usize,
    pub generation_seq: u64,
    pub entries: Vec<CacheTocEntry>,
    pub error: Option<String>,
}

/// Inspects `target/.ruxcache` via read-only `mmap` without modifying disk state.
pub fn inspect_cache(path: &Path) -> CacheStatusReport {
    let disp = path.display().to_string();
    if !path.exists() {
        return CacheStatusReport {
            path: disp,
            exists: false,
            valid: false,
            file_bytes: 0,
            max_bytes: DEFAULT_MAX_CACHE_BYTES,
            generation_seq: 0,
            entries: Vec::new(),
            error: None,
        };
    }
    match RuxCacheFile::open_readonly(path) {
        Ok(file) => {
            let hdr = file.header();
            CacheStatusReport {
                path: disp,
                exists: true,
                valid: true,
                file_bytes: file.file_len(),
                max_bytes: hdr.max_bytes as usize,
                generation_seq: hdr.generation_seq,
                entries: file.entries(),
                error: None,
            }
        }
        Err(e) => {
            let file_bytes = fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
            CacheStatusReport {
                path: disp,
                exists: true,
                valid: false,
                file_bytes,
                max_bytes: DEFAULT_MAX_CACHE_BYTES,
                generation_seq: 0,
                entries: Vec::new(),
                error: Some(e),
            }
        }
    }
}

/// Removes `target/.ruxcache` and build artifacts under `target/`, returning `(files_removed, bytes_reclaimed)`.
pub fn clean_target_dir(target_dir: &Path) -> Result<(usize, u64), String> {
    if !target_dir.exists() {
        return Ok((0, 0));
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    let cache_file = target_dir.join(".ruxcache");
    if cache_file.exists() {
        bytes += fs::metadata(&cache_file).map(|m| m.len()).unwrap_or(0);
        fs::remove_file(&cache_file).map_err(|e| format!("Remove `{}`: {}", cache_file.display(), e))?;
        files += 1;
    }
    if let Ok(entries) = fs::read_dir(target_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                bytes += entry.metadata().map(|m| m.len()).unwrap_or(0);
                fs::remove_file(&p).map_err(|e| format!("Remove `{}`: {}", p.display(), e))?;
                files += 1;
            } else if p.is_dir() {
                let dir_bytes = dir_byte_size(&p);
                fs::remove_dir_all(&p).map_err(|e| format!("Remove `{}`: {}", p.display(), e))?;
                files += 1;
                bytes += dir_bytes;
            }
        }
    }
    Ok((files, bytes))
}

pub fn dir_byte_size(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                total += entry.metadata().map(|m| m.len()).unwrap_or(0);
            } else if p.is_dir() {
                total += dir_byte_size(&p);
            }
        }
    }
    total
}
