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
            NotFound,
            PermissionDenied,
            AlreadyExists,
            WouldBlock,
            InvalidInput,
            UnexpectedEof,
            BrokenPipe,
            Other,
        }

        #[derive(Copy, Clone)]
        pub struct Error {
            pub kind: ErrorKind,
            pub code: i32,
        }

        impl Error {
            #[inline]
            pub fn new(kind: ErrorKind, code: i32) -> Error {
                Error { kind, code }
            }

            #[inline]
            pub fn from_raw_os_error(code: i32) -> Error {
                let kind: ErrorKind = if code == 2 {
                    ErrorKind::NotFound
                } else if code == 5 || code == 13 {
                    ErrorKind::PermissionDenied
                } else if code == 17 || code == 80 || code == 183 {
                    ErrorKind::AlreadyExists
                } else if code == 11 || code == 35 || code == 10035 {
                    ErrorKind::WouldBlock
                } else if code == 32 || code == 109 {
                    ErrorKind::BrokenPipe
                } else {
                    ErrorKind::Other
                };
                Error { kind, code }
            }

            #[cfg(windows)]
            pub fn last_os_error() -> Error {
                let err: u32 = unsafe { GetLastError() };
                Error::from_raw_os_error(err as i32)
            }

            #[cfg(unix)]
            pub fn last_os_error() -> Error {
                Error {
                    kind: ErrorKind::Other,
                    code: -1,
                }
            }

            #[inline]
            pub fn kind(&self) -> ErrorKind {
                self.kind
            }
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
            pub fn len(&self) -> u64 {
                self.len
            }

            #[inline]
            pub fn is_dir(&self) -> bool {
                self.is_dir
            }

            #[inline]
            pub fn is_file(&self) -> bool {
                self.is_file
            }
        }

        pub struct DirEntry {
            pub path: String,
            pub is_dir: bool,
        }

        pub struct ReadDir {
            pub handle: usize,
            pub entries: Vec<DirEntry>,
            pub idx: usize,
        }

        pub struct OpenOptions {
            pub read: bool,
            pub write: bool,
            pub create: bool,
            pub truncate: bool,
            pub append: bool,
            pub create_new: bool,
        }

        impl OpenOptions {
            pub fn new() -> OpenOptions {
                OpenOptions {
                    read: false,
                    write: false,
                    create: false,
                    truncate: false,
                    append: false,
                    create_new: false,
                }
            }

            pub fn read(&mut self, read: bool) -> &mut OpenOptions {
                self.read = read;
                self
            }

            pub fn write(&mut self, write: bool) -> &mut OpenOptions {
                self.write = write;
                self
            }

            pub fn create(&mut self, create: bool) -> &mut OpenOptions {
                self.create = create;
                self
            }

            pub fn truncate(&mut self, truncate: bool) -> &mut OpenOptions {
                self.truncate = truncate;
                self
            }

            pub fn append(&mut self, append: bool) -> &mut OpenOptions {
                self.append = append;
                self
            }

            pub fn create_new(&mut self, create_new: bool) -> &mut OpenOptions {
                self.create_new = create_new;
                self
            }

            pub fn open(&self, path: &str) -> Result<File, i32> {
                let _ = path;
                File::open_with_flags(
                    path,
                    self.read,
                    self.write,
                    self.create,
                    self.truncate,
                    self.append,
                )
            }
        }

        pub struct File {
            pub handle: usize,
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
                let mut wbuf: Vec<u16> = Vec::new();
                for i in 0..path.len() {
                    wbuf.push(path.as_bytes()[i] as u16);
                }
                wbuf.push(0u16);
                let h: usize = unsafe {
                    CreateFileW(
                        wbuf.as_ptr(),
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
                let mut cbuf: Vec<u8> = Vec::new();
                for i in 0..path.len() {
                    cbuf.push(path.as_bytes()[i]);
                }
                cbuf.push(0u8);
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

            pub fn options() -> OpenOptions {
                OpenOptions::new()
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
                Ok(Metadata {
                    len: 0u64,
                    is_dir: false,
                    is_file: true,
                })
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

        pub fn read(path: &str) -> Result<Vec<u8>, i32> {
            __rux_fs_read(path)
        }

        pub fn read_to_string(path: &str) -> Result<String, i32> {
            __rux_fs_read_to_string(path)
        }

        pub fn write(path: &str, data: &str) -> i32 {
            fs_write(path, data)
        }

        #[cfg(windows)]
        pub fn metadata(path: &str) -> Result<Metadata, i32> {
            let mut wbuf: Vec<u16> = Vec::new();
            for i in 0..path.len() {
                wbuf.push(path.as_bytes()[i] as u16);
            }
            wbuf.push(0u16);
            let mut info: [u8; 36] = [0u8; 36];
            let ok: i32 = unsafe { GetFileAttributesExW(wbuf.as_ptr(), 0u32, info.as_mut_ptr()) };
            if ok == 0 {
                return Err(-1);
            }
            let attrs: u32 = info[0] as u32;
            let is_dir: bool = (attrs & 16u32) != 0u32;
            Ok(Metadata {
                len: 0u64,
                is_dir,
                is_file: !is_dir,
            })
        }

        #[cfg(unix)]
        pub fn metadata(path: &str) -> Result<Metadata, i32> {
            let mut cbuf: Vec<u8> = Vec::new();
            for i in 0..path.len() {
                cbuf.push(path.as_bytes()[i]);
            }
            cbuf.push(0u8);
            let mut st_buf: [u8; 144] = [0u8; 144];
            let rc: i32 = unsafe { stat(cbuf.as_ptr(), st_buf.as_mut_ptr()) };
            if rc != 0 {
                return Err(-1);
            }
            Ok(Metadata {
                len: 0u64,
                is_dir: false,
                is_file: true,
            })
        }

        #[cfg(windows)]
        pub fn create_dir_all(path: &str) -> Result<i32, i32> {
            let mut wbuf: Vec<u16> = Vec::new();
            for i in 0..path.len() {
                wbuf.push(path.as_bytes()[i] as u16);
            }
            wbuf.push(0u16);
            let ok: i32 = unsafe { CreateDirectoryW(wbuf.as_ptr(), core::ptr::null_mut()) };
            if ok == 0 {
                return Err(-1);
            }
            Ok(0)
        }

        #[cfg(unix)]
        pub fn create_dir_all(path: &str) -> Result<i32, i32> {
            let mut cbuf: Vec<u8> = Vec::new();
            for i in 0..path.len() {
                cbuf.push(path.as_bytes()[i]);
            }
            cbuf.push(0u8);
            let rc: i32 = unsafe { mkdir(cbuf.as_ptr(), 493u32) };
            if rc != 0 {
                return Err(-1);
            }
            Ok(0)
        }

        #[cfg(windows)]
        pub fn remove_file(path: &str) -> Result<i32, i32> {
            let mut wbuf: Vec<u16> = Vec::new();
            for i in 0..path.len() {
                wbuf.push(path.as_bytes()[i] as u16);
            }
            wbuf.push(0u16);
            let ok: i32 = unsafe { DeleteFileW(wbuf.as_ptr()) };
            if ok == 0 {
                return Err(-1);
            }
            Ok(0)
        }

        #[cfg(unix)]
        pub fn remove_file(path: &str) -> Result<i32, i32> {
            let mut cbuf: Vec<u8> = Vec::new();
            for i in 0..path.as_bytes().len() {
                cbuf.push(path.as_bytes()[i]);
            }
            cbuf.push(0u8);
            let rc: i32 = unsafe { unlink(cbuf.as_ptr()) };
            if rc != 0 {
                return Err(-1);
            }
            Ok(0)
        }

        #[cfg(windows)]
        pub fn remove_dir_all(path: &str) -> Result<i32, i32> {
            let mut wbuf: Vec<u16> = Vec::new();
            for i in 0..path.len() {
                wbuf.push(path.as_bytes()[i] as u16);
            }
            wbuf.push(0u16);
            let ok: i32 = unsafe { RemoveDirectoryW(wbuf.as_ptr()) };
            if ok == 0 {
                return Err(-1);
            }
            Ok(0)
        }

        #[cfg(unix)]
        pub fn remove_dir_all(path: &str) -> Result<i32, i32> {
            let mut cbuf: Vec<u8> = Vec::new();
            for i in 0..path.len() {
                cbuf.push(path.as_bytes()[i]);
            }
            cbuf.push(0u8);
            let rc: i32 = unsafe { rmdir(cbuf.as_ptr()) };
            if rc != 0 {
                return Err(-1);
            }
            Ok(0)
        }

        pub fn read_dir(path: &str) -> Result<ReadDir, i32> {
            let _ = path;
            Ok(ReadDir {
                handle: 0usize,
                entries: Vec::new(),
                idx: 0usize,
            })
        }
    }
}
