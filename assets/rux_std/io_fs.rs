//! Modular Rux `std` shard: `io_fs` (`io::{Read, Write, BufRead, Seek, BufReader,
//! BufWriter, Error, ErrorKind, stdin, stdout, stderr}`, `fs::{File, OpenOptions,
//! read, write, read_to_string, read_dir, metadata, create_dir_all, remove_file, remove_dir_all}`).

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetStdHandle(n_std_handle: u32) -> usize;
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut u8,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: usize,
    ) -> usize;
    fn ReadFile(
        h_file: usize,
        lp_buffer: *mut u8,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: *mut u8,
    ) -> i32;
    fn WriteFile(
        h_file: usize,
        lp_buffer: *const u8,
        n_number_of_bytes_to_write: u32,
        lp_number_of_bytes_written: *mut u32,
        lp_overlapped: *mut u8,
    ) -> i32;
    fn CloseHandle(h_object: usize) -> i32;
    fn GetFileSizeEx(h_file: usize, lp_file_size: *mut i64) -> i32;
    fn SetFilePointerEx(
        h_file: usize,
        li_distance_to_move: i64,
        lp_new_file_pointer: *mut i64,
        dw_move_method: u32,
    ) -> i32;
    fn FindFirstFileW(lp_file_name: *const u16, lp_find_file_data: *mut u8) -> usize;
    fn FindNextFileW(h_find_file: usize, lp_find_file_data: *mut u8) -> i32;
    fn FindClose(h_find_file: usize) -> i32;
    fn CreateDirectoryW(lp_path_name: *const u16, lp_security_attributes: *mut u8) -> i32;
    fn DeleteFileW(lp_file_name: *const u16) -> i32;
    fn RemoveDirectoryW(lp_path_name: *const u16) -> i32;
    fn GetFileAttributesExW(
        lp_file_name: *const u16,
        f_info_level_id: u32,
        lp_file_information: *mut u8,
    ) -> i32;
    fn GetLastError() -> u32;
}

#[cfg(unix)]
#[link(name = "c")]
extern "C" {
    fn open(pathname: *const u8, flags: i32, mode: u32) -> i32;
    fn read(fd: i32, buf: *mut u8, count: usize) -> isize;
    fn write(fd: i32, buf: *const u8, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
    fn fstat(fd: i32, statbuf: *mut u8) -> i32;
    fn stat(pathname: *const u8, statbuf: *mut u8) -> i32;
    fn opendir(name: *const u8) -> *mut u8;
    fn readdir(dirp: *mut u8) -> *mut u8;
    fn closedir(dirp: *mut u8) -> i32;
    fn mkdir(pathname: *const u8, mode: u32) -> i32;
    fn unlink(pathname: *const u8) -> i32;
    fn rmdir(pathname: *const u8) -> i32;
}

pub mod std {
    pub mod io {
        #[derive(Copy, Clone)]
        pub enum ErrorKind {
            NotFound, PermissionDenied, AlreadyExists, WouldBlock, InvalidInput, UnexpectedEof, BrokenPipe, Other,
        }

        #[derive(Copy, Clone)]
        pub struct Error { pub kind: ErrorKind, pub code: i32 }

        impl Error {
            #[inline]
            pub fn new(kind: ErrorKind, code: i32) -> Error { Error { kind, code } }

            #[inline]
            pub fn from_raw_os_error(code: i32) -> Error {
                let kind: ErrorKind = if code == 2 { ErrorKind::NotFound }
                    else if code == 5 || code == 13 { ErrorKind::PermissionDenied }
                    else if code == 17 || code == 80 || code == 183 { ErrorKind::AlreadyExists }
                    else if code == 11 || code == 35 || code == 10035 { ErrorKind::WouldBlock }
                    else if code == 32 || code == 109 { ErrorKind::BrokenPipe }
                    else { ErrorKind::Other };
                Error { kind, code }
            }

            #[cfg(windows)]
            pub fn last_os_error() -> Error {
                let err: u32 = unsafe { GetLastError() };
                Error::from_raw_os_error(err as i32)
            }

            #[cfg(unix)]
            pub fn last_os_error() -> Error { Error { kind: ErrorKind::Other, code: -1 } }

            #[inline]
            pub fn kind(&self) -> ErrorKind { self.kind }
        }

        #[derive(Copy, Clone)]
        pub enum SeekFrom {
            Start(u64),
            End(i64),
            Current(i64),
        }

        pub trait Read {
            fn read(&mut self, buf: &mut [u8]) -> Result<usize, Error>;
        }

        pub trait Write {
            fn write(&mut self, buf: &[u8]) -> Result<usize, Error>;
            fn flush(&mut self) -> Result<i32, Error>;
        }

        pub trait BufRead {
            fn read_line(&mut self, buf: &mut String) -> Result<usize, Error>;
        }

        pub trait Seek {
            fn seek(&mut self, pos: SeekFrom) -> Result<u64, Error>;
        }

        pub struct Stdin {
            pub handle: usize,
        }

        pub struct Stdout {
            pub handle: usize,
        }

        pub struct Stderr {
            pub handle: usize,
        }

        #[cfg(windows)]
        pub fn stdin() -> Stdin {
            let h: usize = unsafe { GetStdHandle(0xFFFFFFF6u32) };
            Stdin { handle: h }
        }

        #[cfg(unix)]
        pub fn stdin() -> Stdin {
            Stdin { handle: 0usize }
        }

        #[cfg(windows)]
        pub fn stdout() -> Stdout {
            let h: usize = unsafe { GetStdHandle(0xFFFFFFF5u32) };
            Stdout { handle: h }
        }

        #[cfg(unix)]
        pub fn stdout() -> Stdout {
            Stdout { handle: 1usize }
        }

        #[cfg(windows)]
        pub fn stderr() -> Stderr {
            let h: usize = unsafe { GetStdHandle(0xFFFFFFF4u32) };
            Stderr { handle: h }
        }

        #[cfg(unix)]
        pub fn stderr() -> Stderr {
            Stderr { handle: 2usize }
        }

        impl Stdout {
            #[cfg(windows)]
            pub fn write_bytes(&mut self, ptr: *const u8, len: usize) -> Result<usize, Error> {
                let mut written: u32 = 0u32;
                let ok: i32 = unsafe {
                    WriteFile(
                        self.handle,
                        ptr,
                        len as u32,
                        &mut written as *mut u32,
                        core::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    return Err(Error::last_os_error());
                }
                Ok(written as usize)
            }

            #[cfg(unix)]
            pub fn write_bytes(&mut self, ptr: *const u8, len: usize) -> Result<usize, Error> {
                let n: isize = unsafe { write(1, ptr, len) };
                if n < 0isize {
                    return Err(Error::last_os_error());
                }
                Ok(n as usize)
            }
        }

        impl Stderr {
            #[cfg(windows)]
            pub fn write_bytes(&mut self, ptr: *const u8, len: usize) -> Result<usize, Error> {
                let mut written: u32 = 0u32;
                let ok: i32 = unsafe {
                    WriteFile(
                        self.handle,
                        ptr,
                        len as u32,
                        &mut written as *mut u32,
                        core::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    return Err(Error::last_os_error());
                }
                Ok(written as usize)
            }

            #[cfg(unix)]
            pub fn write_bytes(&mut self, ptr: *const u8, len: usize) -> Result<usize, Error> {
                let n: isize = unsafe { write(2, ptr, len) };
                if n < 0isize {
                    return Err(Error::last_os_error());
                }
                Ok(n as usize)
            }
        }

        pub struct BufReader<R> {
            pub inner: R,
            pub buf: Vec<u8>,
            pub pos: usize,
            pub cap: usize,
        }

        impl<R> BufReader<R> {
            pub fn new(inner: R) -> BufReader<R> {
                BufReader {
                    inner,
                    buf: Vec::new(),
                    pos: 0usize,
                    cap: 8192usize,
                }
            }

            pub fn with_capacity(capacity: usize, inner: R) -> BufReader<R> {
                BufReader {
                    inner,
                    buf: Vec::new(),
                    pos: 0usize,
                    cap: capacity,
                }
            }

            #[inline]
            pub fn get_ref(&self) -> &R {
                &self.inner
            }

            pub fn read_raw(&mut self, dst: *mut u8, cap: usize) -> Result<usize, i32> {
                if cap == 0usize {
                    return Ok(0usize);
                }
                let blen: usize = self.buf.len();
                if self.pos < blen {
                    let avail: usize = blen - self.pos;
                    let take: usize = if avail < cap { avail } else { cap };
                    let src_ptr: *const u8 = self.buf.as_ptr();
                    unsafe {
                        core::ptr::copy_nonoverlapping(src_ptr.byte_add(self.pos), dst, take);
                    }
                    self.pos += take;
                    if self.pos >= blen {
                        self.buf.clear();
                        self.pos = 0usize;
                    }
                    return Ok(take);
                }
                self.buf.clear();
                self.pos = 0usize;
                let mut chunk: [u8; 512] = [0u8; 512];
                let got: usize = self.inner.read_raw(chunk.as_mut_ptr(), 512usize)?;
                if got == 0usize {
                    return Ok(0usize);
                }
                let take: usize = if got < cap { got } else { cap };
                unsafe {
                    core::ptr::copy_nonoverlapping(chunk.as_ptr(), dst, take);
                }
                let mut i: usize = take;
                while i < got {
                    self.buf.push(chunk[i]);
                    i += 1usize;
                }
                Ok(take)
            }

            pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, std::io::Error> {
                match self.read_raw(buf.as_ptr() as *mut u8, buf.len()) {
                    Result::Ok(n) => Ok(n),
                    Result::Err(e) => Err(std::io::Error::from_raw_os_error(e)),
                }
            }

            pub fn read_line(&mut self, out: &mut String) -> Result<usize, std::io::Error> {
                let mut total: usize = 0usize;
                let mut b: u8 = 0u8;
                loop {
                    let n: usize = match self.read_raw(&mut b as *mut u8, 1usize) {
                        Result::Ok(v) => v,
                        Result::Err(e) => return Err(std::io::Error::from_raw_os_error(e)),
                    };
                    if n == 0usize {
                        break;
                    }
                    out.push_byte(b);
                    total += 1usize;
                    if b == 10u8 {
                        break;
                    }
                }
                Ok(total)
            }
        }

        pub struct BufWriter<W> {
            pub inner: W,
            pub buf: Vec<u8>,
            pub cap: usize,
        }

        impl<W> BufWriter<W> {
            pub fn new(inner: W) -> BufWriter<W> {
                BufWriter {
                    inner,
                    buf: Vec::new(),
                    cap: 8192usize,
                }
            }

            pub fn with_capacity(capacity: usize, inner: W) -> BufWriter<W> {
                BufWriter {
                    inner,
                    buf: Vec::new(),
                    cap: capacity,
                }
            }

            #[inline]
            pub fn get_ref(&self) -> &W {
                &self.inner
            }

            pub fn flush_raw(&mut self) -> Result<i32, i32> {
                let len: usize = self.buf.len();
                if len == 0usize {
                    return Ok(0);
                }
                let mut sent: usize = 0usize;
                let ptr: *const u8 = self.buf.as_ptr();
                while sent < len {
                    let n: usize = unsafe { self.inner.write_raw(ptr.byte_add(sent), len - sent)? };
                    if n == 0usize {
                        self.buf.clear();
                        return Err(-1);
                    }
                    sent += n;
                }
                self.buf.clear();
                Ok(0)
            }

            pub fn write_raw(&mut self, src: *const u8, len: usize) -> Result<usize, i32> {
                if len == 0usize {
                    return Ok(0usize);
                }
                let mut i: usize = 0usize;
                while i < len {
                    let byte_val: u8 = unsafe { *src.byte_add(i) };
                    self.buf.push(byte_val);
                    i += 1usize;
                }
                if self.buf.len() >= self.cap {
                    self.flush_raw()?;
                }
                Ok(len)
            }

            pub fn write(&mut self, buf: &[u8]) -> Result<usize, std::io::Error> {
                match self.write_raw(buf.as_ptr(), buf.len()) {
                    Result::Ok(n) => Ok(n),
                    Result::Err(e) => Err(std::io::Error::from_raw_os_error(e)),
                }
            }

            pub fn write_all(&mut self, buf: &[u8]) -> Result<i32, std::io::Error> {
                match self.write_raw(buf.as_ptr(), buf.len()) {
                    Result::Ok(_) => Ok(0),
                    Result::Err(e) => Err(std::io::Error::from_raw_os_error(e)),
                }
            }

            pub fn flush(&mut self) -> Result<i32, std::io::Error> {
                match self.flush_raw() {
                    Result::Ok(_) => Ok(0),
                    Result::Err(e) => Err(std::io::Error::from_raw_os_error(e)),
                }
            }
        }

        impl<W> Drop for BufWriter<W> {
            fn drop(&mut self) {
                let _ = self.flush_raw();
            }
        }
    }

    pub mod fs {
        pub struct Metadata {
            pub len: u64,
            pub is_dir: bool,
            pub is_file: bool,
        }

        impl Metadata {
            #[inline]
            pub fn len(&self) -> u64 { self.len }
            #[inline]
            pub fn is_dir(&self) -> bool { self.is_dir }
            #[inline]
            pub fn is_file(&self) -> bool { self.is_file }
        }

        #[cfg(unix)]
        fn encode_cstr(s: &str) -> Vec<u8> {
            let mut out: Vec<u8> = Vec::new();
            let bytes = s.as_bytes();
            for i in 0..bytes.len() {
                out.push(bytes[i]);
            }
            out.push(0u8);
            out
        }

        #[cfg(windows)]
        fn encode_utf16_le_nul(s: &str) -> Vec<u8> {
            let mut out: Vec<u8> = Vec::new();
            let bytes = s.as_bytes();
            let mut i: usize = 0usize;
            let n: usize = bytes.len();
            while i < n {
                let b0: u32 = bytes[i] as u32;
                let mut cp: u32 = b0;
                if b0 < 0x80u32 {
                    i += 1usize;
                } else if (b0 & 0xE0u32) == 0xC0u32 && i + 1usize < n {
                    cp = ((b0 & 0x1Fu32) << 6u32) | ((bytes[i + 1usize] as u32) & 0x3Fu32);
                    i += 2usize;
                } else if (b0 & 0xF0u32) == 0xE0u32 && i + 2usize < n {
                    cp = ((b0 & 0x0Fu32) << 12u32)
                        | (((bytes[i + 1usize] as u32) & 0x3Fu32) << 6u32)
                        | ((bytes[i + 2usize] as u32) & 0x3Fu32);
                    i += 3usize;
                } else if (b0 & 0xF8u32) == 0xF0u32 && i + 3usize < n {
                    cp = ((b0 & 0x07u32) << 18u32)
                        | (((bytes[i + 1usize] as u32) & 0x3Fu32) << 12u32)
                        | (((bytes[i + 2usize] as u32) & 0x3Fu32) << 6u32)
                        | ((bytes[i + 3usize] as u32) & 0x3Fu32);
                    i += 4usize;
                } else {
                    cp = 0xFFFDu32;
                    i += 1usize;
                }
                if cp <= 0xFFFFu32 {
                    out.push((cp & 0xFFu32) as u8);
                    out.push(((cp >> 8u32) & 0xFFu32) as u8);
                } else {
                    let v: u32 = cp - 0x10000u32;
                    let hi: u32 = 0xD800u32 + (v >> 10u32);
                    let lo: u32 = 0xDC00u32 + (v & 0x3FFu32);
                    out.push((hi & 0xFFu32) as u8);
                    out.push(((hi >> 8u32) & 0xFFu32) as u8);
                    out.push((lo & 0xFFu32) as u8);
                    out.push(((lo >> 8u32) & 0xFFu32) as u8);
                }
            }
            out.push(0u8);
            out.push(0u8);
            out
        }

        #[cfg(windows)]
        pub fn metadata(path: &str) -> Result<Metadata, i32> {
            let wbuf: Vec<u8> = encode_utf16_le_nul(path);
            let mut info: [u8; 36] = [0u8; 36];
            let ok: i32 = unsafe {
                GetFileAttributesExW(wbuf.as_ptr() as *const u16, 0u32, info.as_mut_ptr())
            };
            if ok == 0 {
                return Err(-1);
            }
            let attrs: u32 = (info[0] as u32)
                | ((info[1] as u32) << 8u32)
                | ((info[2] as u32) << 16u32)
                | ((info[3] as u32) << 24u32);
            let sz_hi: u64 = ((info[28] as u64)
                | ((info[29] as u64) << 8u64)
                | ((info[30] as u64) << 16u64)
                | ((info[31] as u64) << 24u64))
                << 32u64;
            let sz_lo: u64 = (info[32] as u64)
                | ((info[33] as u64) << 8u64)
                | ((info[34] as u64) << 16u64)
                | ((info[35] as u64) << 24u64);
            let is_dir: bool = (attrs & 16u32) != 0u32;
            Ok(Metadata {
                len: sz_hi | sz_lo,
                is_dir,
                is_file: !is_dir,
            })
        }

        #[cfg(unix)]
        pub fn metadata(path: &str) -> Result<Metadata, i32> {
            let cbuf: Vec<u8> = encode_cstr(path);
            let mut st_buf: [u8; 144] = [0u8; 144];
            let rc: i32 = unsafe { stat(cbuf.as_ptr(), st_buf.as_mut_ptr()) };
            if rc != 0 {
                return Err(-1);
            }
            let mode: u32 = (st_buf[24] as u32)
                | ((st_buf[25] as u32) << 8u32)
                | ((st_buf[26] as u32) << 16u32)
                | ((st_buf[27] as u32) << 24u32);
            let is_dir: bool = (mode & 0xF000u32) == 0x4000u32;
            Ok(Metadata { len: 0u64, is_dir, is_file: !is_dir })
        }

        pub struct OsString {
            pub inner: String,
        }

        impl OsString {
            #[inline]
            pub fn into_string(self) -> Result<String, i32> {
                Ok(self.inner)
            }
        }

        pub struct DirEntry {
            pub path: String,
            pub is_dir: bool,
        }

        impl DirEntry {
            pub fn file_name(&self) -> OsString {
                let bytes = self.path.as_bytes();
                let mut start: usize = 0usize;
                let mut i: usize = bytes.len();
                while i > 0usize {
                    let b: u8 = bytes[i - 1usize];
                    if b == 47u8 || b == 92u8 {
                        start = i;
                        break;
                    }
                    i -= 1usize;
                }
                OsString { inner: String::from(&self.path.as_str()[start..bytes.len()]) }
            }

            #[inline]
            pub fn path(&self) -> super::path::PathBuf {
                super::path::PathBuf::from(self.path.as_str())
            }

            #[inline]
            pub fn metadata(&self) -> Result<Metadata, i32> {
                metadata(self.path.as_str())
            }
        }

        pub struct ReadDir {
            pub handle: usize,
            pub entries: Vec<DirEntry>,
            pub idx: usize,
        }

        impl ReadDir {
            pub fn next(&mut self) -> Option<Result<DirEntry, i32>> {
                if self.idx >= self.entries.len() {
                    return None;
                }
                let e = &self.entries[self.idx];
                let item: DirEntry = DirEntry {
                    path: String::from(e.path.as_str()),
                    is_dir: e.is_dir,
                };
                self.idx += 1usize;
                Some(Ok(item))
            }
        }

        pub struct File {
            pub handle: usize,
        }

        pub struct OpenOptions {
            pub read: bool, pub write: bool, pub create: bool, pub truncate: bool, pub append: bool, pub create_new: bool,
        }

        impl File {
            #[cfg(windows)]
            pub fn open_with_flags(
                path: &str,
                rd: bool,
                wr: bool,
                create: bool,
                truncate: bool,
                append: bool,
            ) -> Result<File, i32> {
                let mut access: u32 = 0u32;
                if rd {
                    access |= 0x80000000u32;
                }
                if wr {
                    access |= 0x40000000u32;
                }
                if append {
                    access |= 0x00000004u32;
                }
                let disp: u32 = if create && truncate {
                    2u32
                } else if create {
                    4u32
                } else if truncate {
                    5u32
                } else {
                    3u32
                };
                let wbuf: Vec<u8> = encode_utf16_le_nul(path);
                let h: usize = unsafe {
                    CreateFileW(
                        wbuf.as_ptr() as *const u16,
                        access,
                        3u32,
                        core::ptr::null_mut(),
                        disp,
                        0x80u32,
                        0usize,
                    )
                };
                if h == 0usize || h == 0xFFFFFFFFFFFFFFFFusize {
                    return Err(-1);
                }
                Ok(File { handle: h })
            }

            #[cfg(unix)]
            pub fn open_with_flags(
                path: &str,
                rd: bool,
                wr: bool,
                create: bool,
                truncate: bool,
                append: bool,
            ) -> Result<File, i32> {
                let mut flags: i32 = if rd && wr {
                    2
                } else if wr {
                    1
                } else {
                    0
                };
                if create {
                    flags |= 64;
                }
                if truncate {
                    flags |= 512;
                }
                if append {
                    flags |= 1024;
                }
                let cbuf: Vec<u8> = encode_cstr(path);
                let fd: i32 = unsafe { open(cbuf.as_ptr(), flags, 420u32) };
                if fd < 0 {
                    return Err(-1);
                }
                Ok(File { handle: fd as usize })
            }

            pub fn open(path: &str) -> Result<File, i32> {
                File::open_with_flags(path, true, false, false, false, false)
            }

            pub fn create(path: &str) -> Result<File, i32> {
                File::open_with_flags(path, false, true, true, true, false)
            }

            #[cfg(windows)]
            pub fn read_raw(&mut self, buf: *mut u8, cap: usize) -> Result<usize, i32> {
                let mut read_n: u32 = 0u32;
                let ok: i32 = unsafe {
                    ReadFile(
                        self.handle,
                        buf,
                        cap as u32,
                        &mut read_n as *mut u32,
                        core::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    return Err(-1);
                }
                Ok(read_n as usize)
            }

            #[cfg(unix)]
            pub fn read_raw(&mut self, buf: *mut u8, cap: usize) -> Result<usize, i32> {
                let n: isize = unsafe { read(self.handle as i32, buf, cap) };
                if n < 0isize {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(windows)]
            pub fn write_raw(&mut self, buf: *const u8, len: usize) -> Result<usize, i32> {
                let mut wr_n: u32 = 0u32;
                let ok: i32 = unsafe {
                    WriteFile(
                        self.handle,
                        buf,
                        len as u32,
                        &mut wr_n as *mut u32,
                        core::ptr::null_mut(),
                    )
                };
                if ok == 0 {
                    return Err(-1);
                }
                Ok(wr_n as usize)
            }

            #[cfg(unix)]
            pub fn write_raw(&mut self, buf: *const u8, len: usize) -> Result<usize, i32> {
                let n: isize = unsafe { write(self.handle as i32, buf, len) };
                if n < 0isize {
                    return Err(-1);
                }
                Ok(n as usize)
            }

            #[cfg(windows)]
            pub fn metadata(&self) -> Result<Metadata, i32> {
                let mut sz: i64 = 0i64;
                let ok: i32 = unsafe { GetFileSizeEx(self.handle, &mut sz as *mut i64) };
                if ok == 0 {
                    return Err(-1);
                }
                Ok(Metadata {
                    len: sz as u64,
                    is_dir: false,
                    is_file: true,
                })
            }

            #[cfg(unix)]
            pub fn metadata(&self) -> Result<Metadata, i32> {
                let mut st_buf: [u8; 144] = [0u8; 144];
                let rc: i32 = unsafe { fstat(self.handle as i32, st_buf.as_mut_ptr()) };
                if rc != 0 {
                    return Err(-1);
                }
                Ok(Metadata {
                    len: 0u64,
                    is_dir: false,
                    is_file: true,
                })
            }

            pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, super::io::Error> {
                match self.read_raw(buf.as_ptr() as *mut u8, buf.len()) {
                    Result::Ok(n) => Ok(n),
                    Result::Err(e) => Err(super::io::Error::from_raw_os_error(e)),
                }
            }

            pub fn write(&mut self, buf: &[u8]) -> Result<usize, super::io::Error> {
                match self.write_raw(buf.as_ptr(), buf.len()) {
                    Result::Ok(n) => Ok(n),
                    Result::Err(e) => Err(super::io::Error::from_raw_os_error(e)),
                }
            }

            pub fn write_all(&mut self, buf: &[u8]) -> Result<i32, super::io::Error> {
                let len: usize = buf.len();
                let mut sent: usize = 0usize;
                let ptr: *const u8 = buf.as_ptr();
                while sent < len {
                    let n: usize = match unsafe { self.write_raw(ptr.byte_add(sent), len - sent) } {
                        Result::Ok(v) => v,
                        Result::Err(e) => return Err(super::io::Error::from_raw_os_error(e)),
                    };
                    if n == 0usize {
                        return Err(super::io::Error::new(super::io::ErrorKind::Other, 0));
                    }
                    sent += n;
                }
                Ok(0)
            }

            pub fn flush(&mut self) -> Result<i32, super::io::Error> {
                Ok(0)
            }

            #[cfg(windows)]
            pub fn seek(&mut self, pos: super::io::SeekFrom) -> Result<u64, super::io::Error> {
                let mut dist: i64 = 0i64;
                let mut method: u32 = 0u32;
                match pos {
                    super::io::SeekFrom::Start(v) => {
                        dist = v as i64;
                        method = 0u32;
                    }
                    super::io::SeekFrom::Current(v) => {
                        dist = v;
                        method = 1u32;
                    }
                    super::io::SeekFrom::End(v) => {
                        dist = v;
                        method = 2u32;
                    }
                }
                let mut new_pos: i64 = 0i64;
                let ok: i32 = unsafe {
                    SetFilePointerEx(self.handle, dist, &mut new_pos as *mut i64, method)
                };
                if ok == 0 {
                    return Err(super::io::Error::last_os_error());
                }
                Ok(new_pos as u64)
            }

            #[cfg(unix)]
            pub fn seek(&mut self, pos: super::io::SeekFrom) -> Result<u64, super::io::Error> {
                let mut dist: i64 = 0i64;
                let mut whence: i32 = 0;
                match pos {
                    super::io::SeekFrom::Start(v) => {
                        dist = v as i64;
                        whence = 0;
                    }
                    super::io::SeekFrom::Current(v) => {
                        dist = v;
                        whence = 1;
                    }
                    super::io::SeekFrom::End(v) => {
                        dist = v;
                        whence = 2;
                    }
                }
                let rc: i64 = unsafe { lseek(self.handle as i32, dist, whence) };
                if rc < 0i64 {
                    return Err(super::io::Error::last_os_error());
                }
                Ok(rc as u64)
            }
        }

        impl Drop for File {
            #[cfg(windows)]
            fn drop(&mut self) {
                if self.handle != 0usize && self.handle != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        CloseHandle(self.handle);
                    }
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                if self.handle != 0xFFFFFFFFFFFFFFFFusize {
                    unsafe {
                        close(self.handle as i32);
                    }
                }
            }
        }

        impl OpenOptions {
            pub fn new() -> OpenOptions {
                OpenOptions { read: false, write: false, create: false, truncate: false, append: false, create_new: false }
            }
            pub fn read(&mut self, read: bool) -> &mut OpenOptions { self.read = read; self }
            pub fn write(&mut self, write: bool) -> &mut OpenOptions { self.write = write; self }
            pub fn create(&mut self, create: bool) -> &mut OpenOptions { self.create = create; self }
            pub fn truncate(&mut self, truncate: bool) -> &mut OpenOptions { self.truncate = truncate; self }
            pub fn append(&mut self, append: bool) -> &mut OpenOptions { self.append = append; self }
            pub fn create_new(&mut self, create_new: bool) -> &mut OpenOptions { self.create_new = create_new; self }

            pub fn open(&self, path: &str) -> Result<File, i32> {
                let mut disp_create: bool = self.create;
                if self.create_new {
                    disp_create = true;
                }
                File::open_with_flags(
                    path,
                    self.read,
                    self.write,
                    disp_create,
                    self.truncate,
                    self.append,
                )
            }
        }

        impl File {
            pub fn options() -> OpenOptions {
                OpenOptions::new()
            }
        }

        pub fn read(path: &str) -> Result<Vec<u8>, i32> {
            __rux_fs_read(path)
        }

        pub fn read_to_string(path: &str) -> Result<String, i32> {
            __rux_fs_read_to_string(path)
        }

        #[cfg(windows)]
        pub fn write(path: &str, data: &str) -> i32 {
            let wbuf: Vec<u8> = encode_utf16_le_nul(path);
            let h: usize = unsafe {
                CreateFileW(wbuf.as_ptr() as *const u16, 0x40000000u32, 3u32, core::ptr::null_mut(), 2u32, 0x80u32, 0usize)
            };
            if h == 0usize || h == 0xFFFFFFFFFFFFFFFFusize { return -1; }
            let mut wr_n: u32 = 0u32;
            let ok: i32 = unsafe { WriteFile(h, data.as_ptr(), data.len() as u32, &mut wr_n as *mut u32, core::ptr::null_mut()) };
            unsafe { CloseHandle(h); }
            if ok == 0 { -1 } else { wr_n as i32 }
        }

        #[cfg(unix)]
        pub fn write(path: &str, data: &str) -> i32 {
            let cbuf: Vec<u8> = encode_cstr(path);
            let fd: i32 = unsafe { open(cbuf.as_ptr(), 577i32, 420u32) };
            if fd < 0 { return -1; }
            let n: isize = unsafe { write(fd, data.as_ptr(), data.len()) };
            unsafe { close(fd); }
            if n < 0isize { -1 } else { n as i32 }
        }

        #[cfg(windows)]
        pub fn create_dir_all(path: &str) -> Result<i32, i32> {
            let wbuf: Vec<u8> = encode_utf16_le_nul(path);
            let ok: i32 = unsafe { CreateDirectoryW(wbuf.as_ptr() as *const u16, core::ptr::null_mut()) };
            if ok == 0 { return Err(-1); }
            Ok(0)
        }

        #[cfg(unix)]
        pub fn create_dir_all(path: &str) -> Result<i32, i32> {
            let cbuf: Vec<u8> = encode_cstr(path);
            if unsafe { mkdir(cbuf.as_ptr(), 493u32) } != 0 { return Err(-1); }
            Ok(0)
        }

        #[cfg(windows)]
        pub fn remove_file(path: &str) -> Result<i32, i32> {
            let wbuf: Vec<u8> = encode_utf16_le_nul(path);
            if unsafe { DeleteFileW(wbuf.as_ptr() as *const u16) } == 0 { return Err(-1); }
            Ok(0)
        }

        #[cfg(unix)]
        pub fn remove_file(path: &str) -> Result<i32, i32> {
            let cbuf: Vec<u8> = encode_cstr(path);
            if unsafe { unlink(cbuf.as_ptr()) } != 0 { return Err(-1); }
            Ok(0)
        }

        #[cfg(windows)]
        pub fn remove_dir_all(path: &str) -> Result<i32, i32> {
            let wbuf: Vec<u8> = encode_utf16_le_nul(path);
            if unsafe { RemoveDirectoryW(wbuf.as_ptr() as *const u16) } == 0 { return Err(-1); }
            Ok(0)
        }

        #[cfg(unix)]
        pub fn remove_dir_all(path: &str) -> Result<i32, i32> {
            let cbuf: Vec<u8> = encode_cstr(path);
            if unsafe { rmdir(cbuf.as_ptr()) } != 0 { return Err(-1); }
            Ok(0)
        }

        fn join_dir_entry(dir: &str, name: &str, sep: u8) -> String {
            if dir.len() == 0usize {
                return String::from(name);
            }
            let mut out: String = String::from(dir);
            let db = dir.as_bytes();
            let last: u8 = db[db.len() - 1usize];
            if last != 47u8 && last != 92u8 {
                out.push_byte(sep);
            }
            out.push_str(name);
            out
        }

        #[cfg(windows)]
        pub fn read_dir(path: &str) -> Result<ReadDir, i32> {
            let mut pattern: String = join_dir_entry(path, "*", 92u8);
            let wbuf: Vec<u8> = encode_utf16_le_nul(pattern.as_str());
            let mut fdata: [u8; 592] = [0u8; 592];
            let h: usize = unsafe { FindFirstFileW(wbuf.as_ptr() as *const u16, fdata.as_mut_ptr()) };
            if h == 0usize || h == 0xFFFFFFFFFFFFFFFFusize {
                return Err(-1);
            }
            let mut entries: Vec<DirEntry> = Vec::new();
            loop {
                let attrs: u32 = (fdata[0] as u32) | ((fdata[1] as u32) << 8u32)
                    | ((fdata[2] as u32) << 16u32) | ((fdata[3] as u32) << 24u32);
                let mut name: String = String::new();
                let mut off: usize = 44usize;
                while off + 1usize < 564usize {
                    let ch: u16 = (fdata[off] as u16) | ((fdata[off + 1usize] as u16) << 8u16);
                    if ch == 0u16 { break; }
                    if ch < 0x80u16 {
                        name.push_byte(ch as u8);
                    } else if ch < 0x800u16 {
                        name.push_byte((0xC0u16 | (ch >> 6u16)) as u8);
                        name.push_byte((0x80u16 | (ch & 0x3Fu16)) as u8);
                    } else {
                        name.push_byte((0xE0u16 | (ch >> 12u16)) as u8);
                        name.push_byte((0x80u16 | ((ch >> 6u16) & 0x3Fu16)) as u8);
                        name.push_byte((0x80u16 | (ch & 0x3Fu16)) as u8);
                    }
                    off += 2usize;
                }
                if name.len() > 0usize && name.as_str() != "." && name.as_str() != ".." {
                    let is_d: bool = (attrs & 16u32) != 0u32;
                    entries.push(DirEntry { path: join_dir_entry(path, name.as_str(), 92u8), is_dir: is_d });
                }
                if unsafe { FindNextFileW(h, fdata.as_mut_ptr()) } == 0 { break; }
            }
            unsafe { FindClose(h); }
            Ok(ReadDir { handle: 0usize, entries, idx: 0usize })
        }

        #[cfg(unix)]
        pub fn read_dir(path: &str) -> Result<ReadDir, i32> {
            let cbuf: Vec<u8> = encode_cstr(path);
            let dirp: *mut u8 = unsafe { opendir(cbuf.as_ptr()) };
            if core::ptr::is_null(dirp) {
                return Err(-1);
            }
            let mut entries: Vec<DirEntry> = Vec::new();
            loop {
                let ent: *mut u8 = unsafe { readdir(dirp) };
                if core::ptr::is_null(ent) { break; }
                let dtype: u8 = unsafe { *ent.byte_add(18usize) };
                let mut name: String = String::new();
                let mut k: usize = 0usize;
                while k < 255usize {
                    let b: u8 = unsafe { *ent.byte_add(19usize + k) };
                    if b == 0u8 { break; }
                    name.push_byte(b);
                    k += 1usize;
                }
                if name.len() > 0usize && name.as_str() != "." && name.as_str() != ".." {
                    entries.push(DirEntry {
                        path: join_dir_entry(path, name.as_str(), 47u8),
                        is_dir: dtype == 4u8,
                    });
                }
            }
            unsafe { closedir(dirp); }
            Ok(ReadDir { handle: 0usize, entries, idx: 0usize })
        }
    }
}
