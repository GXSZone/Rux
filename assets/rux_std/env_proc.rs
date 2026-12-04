//! Modular Rux `std` shard: `env_proc` (`env::{args, vars, var, set_var, current_dir,
//! temp_dir, current_exe}`, `process::{Command, Child, Output, ExitStatus, Stdio, exit}`).

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCommandLineW() -> *const u16;
    fn GetEnvironmentVariableW(lp_name: *const u16, lp_buffer: *mut u16, n_size: u32) -> u32;
    fn SetEnvironmentVariableW(lp_name: *const u16, lp_value: *const u16) -> i32;
    fn GetEnvironmentStringsW() -> *const u16;
    fn FreeEnvironmentStringsW(lpsz_env_block: *const u16) -> i32;
    fn GetCurrentDirectoryW(n_buffer_length: u32, lp_buffer: *mut u16) -> u32;
    fn SetCurrentDirectoryW(lp_path_name: *const u16) -> i32;
    fn GetTempPathW(n_buffer_length: u32, lp_buffer: *mut u16) -> u32;
    fn GetModuleFileNameW(h_module: usize, lp_filename: *mut u16, n_size: u32) -> u32;
    fn CreatePipe(
        h_read_pipe: *mut usize,
        h_write_pipe: *mut usize,
        lp_pipe_attributes: *mut u8,
        n_size: u32,
    ) -> i32;
    fn SetHandleInformation(h_object: usize, dw_mask: u32, dw_flags: u32) -> i32;
    fn CreateProcessW(
        lp_application_name: *const u16,
        lp_command_line: *mut u16,
        lp_process_attributes: *mut u8,
        lp_thread_attributes: *mut u8,
        b_inherit_handles: i32,
        dw_creation_flags: u32,
        lp_environment: *mut u8,
        lp_current_directory: *const u16,
        lp_startup_info: *mut u8,
        lp_process_information: *mut u8,
    ) -> i32;
    fn WaitForSingleObject(h_handle: usize, dw_milliseconds: u32) -> u32;
    fn GetExitCodeProcess(h_process: usize, lp_exit_code: *mut u32) -> i32;
    fn TerminateProcess(h_process: usize, u_exit_code: u32) -> i32;
    fn GetLastError() -> u32;
    fn GetStdHandle(n_std_handle: u32) -> usize;
    fn ReadFile(
        h_file: usize,
        lp_buffer: *mut u8,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: *mut u8,
    ) -> i32;
    fn CloseHandle(h_object: usize) -> i32;
    fn ExitProcess(u_exit_code: u32);
}

#[cfg(unix)]
#[link(name = "c")]
extern "C" {
    fn getenv(name: *const u8) -> *const u8;
    fn setenv(name: *const u8, value: *const u8, overwrite: i32) -> i32;
    fn unsetenv(name: *const u8) -> i32;
    fn getcwd(buf: *mut u8, size: usize) -> *mut u8;
    fn chdir(path: *const u8) -> i32;
    fn pipe(pipefd: *mut i32) -> i32;
    fn fork() -> i32;
    fn dup2(oldfd: i32, newfd: i32) -> i32;
    fn read(fd: i32, buf: *mut u8, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn execvp(file: *const u8, argv: *const *const u8) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn _exit(status: i32);
}

pub mod std {
    pub mod env {
        #[derive(Copy, Clone)]
        pub enum VarError {
            NotPresent,
            NotUnicode,
        }

        pub struct Args {
            pub idx: i32,
            pub total: i32,
        }

        pub struct Vars {
            pub items: Vec<String>,
            pub idx: usize,
        }

        pub fn args() -> Args {
            let total: i32 = __rux_cli_argc();
            Args { idx: 0, total }
        }

        #[cfg(windows)]
        pub(super) fn encode_utf16_le_nul(s: &str) -> Vec<u8> {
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
        fn push_utf8_cp(out: &mut String, cp: u32) {
            if cp < 0x80u32 {
                out.push_byte(cp as u8);
            } else if cp < 0x800u32 {
                out.push_byte((0xC0u32 | (cp >> 6u32)) as u8);
                out.push_byte((0x80u32 | (cp & 0x3Fu32)) as u8);
            } else if cp < 0x10000u32 {
                out.push_byte((0xE0u32 | (cp >> 12u32)) as u8);
                out.push_byte((0x80u32 | ((cp >> 6u32) & 0x3Fu32)) as u8);
                out.push_byte((0x80u32 | (cp & 0x3Fu32)) as u8);
            } else {
                out.push_byte((0xF0u32 | (cp >> 18u32)) as u8);
                out.push_byte((0x80u32 | ((cp >> 12u32) & 0x3Fu32)) as u8);
                out.push_byte((0x80u32 | ((cp >> 6u32) & 0x3Fu32)) as u8);
                out.push_byte((0x80u32 | (cp & 0x3Fu32)) as u8);
            }
        }

        #[cfg(windows)]
        fn decode_utf16_le(raw: *const u8, units: usize) -> String {
            let mut out: String = String::new();
            let mut i: usize = 0usize;
            while i < units {
                let b0: u32 = unsafe { *raw.byte_add(i * 2usize) } as u32;
                let b1: u32 = unsafe { *raw.byte_add(i * 2usize + 1usize) } as u32;
                let u: u32 = b0 | (b1 << 8u32);
                if u == 0u32 {
                    break;
                }
                if u >= 0xD800u32 && u <= 0xDBFFu32 && i + 1usize < units {
                    let nb0: u32 = unsafe { *raw.byte_add((i + 1usize) * 2usize) } as u32;
                    let nb1: u32 = unsafe { *raw.byte_add((i + 1usize) * 2usize + 1usize) } as u32;
                    let lo: u32 = nb0 | (nb1 << 8u32);
                    if lo >= 0xDC00u32 && lo <= 0xDFFFu32 {
                        let cp: u32 = 0x10000u32 + (((u - 0xD800u32) << 10u32) | (lo - 0xDC00u32));
                        push_utf8_cp(&mut out, cp);
                        i += 2usize;
                        continue;
                    }
                }
                push_utf8_cp(&mut out, u);
                i += 1usize;
            }
            out
        }

        #[cfg(windows)]
        fn collect_env_vars() -> Vec<String> {
            let mut items: Vec<String> = Vec::new();
            let block: *const u16 = unsafe { GetEnvironmentStringsW() };
            if !core::ptr::is_null(block as *const u8) {
                let mut off: usize = 0usize;
                let raw: *const u8 = block as *const u8;
                loop {
                    let mut len: usize = 0usize;
                    loop {
                        let b0: u16 = unsafe { *raw.byte_add((off + len) * 2usize) } as u16;
                        let b1: u16 = unsafe { *raw.byte_add((off + len) * 2usize + 1usize) } as u16;
                        if (b0 | (b1 << 8u16)) == 0u16 {
                            break;
                        }
                        len += 1usize;
                    }
                    if len == 0usize {
                        break;
                    }
                    let entry: String = decode_utf16_le(unsafe { raw.byte_add(off * 2usize) }, len);
                    items.push(entry);
                    off += len + 1usize;
                }
                unsafe {
                    FreeEnvironmentStringsW(block);
                }
            }
            items
        }

        #[cfg(unix)]
        fn collect_env_vars() -> Vec<String> {
            Vec::new()
        }

        pub fn vars() -> Vars {
            Vars { items: collect_env_vars(), idx: 0usize }
        }

        impl Vars {
            pub fn next(&mut self) -> Option<(String, String)> {
                while self.idx < self.items.len() {
                    let s: &str = self.items[self.idx].as_str();
                    self.idx += 1usize;
                    let bytes = s.as_bytes();
                    let n: usize = bytes.len();
                    let mut eq_pos: usize = n;
                    let mut i: usize = 0usize;
                    while i < n {
                        if bytes[i] == 61u8 {
                            eq_pos = i;
                            break;
                        }
                        i += 1usize;
                    }
                    if eq_pos > 0usize && eq_pos < n {
                        let mut k: String = String::new();
                        let mut v: String = String::new();
                        let mut j: usize = 0usize;
                        while j < eq_pos {
                            k.push_byte(bytes[j]);
                            j += 1usize;
                        }
                        j = eq_pos + 1usize;
                        while j < n {
                            v.push_byte(bytes[j]);
                            j += 1usize;
                        }
                        return Some((k, v));
                    }
                }
                None
            }
        }

        #[cfg(unix)]
        pub(super) fn encode_cstr_nul(s: &str) -> Vec<u8> {
            let mut out: Vec<u8> = Vec::new();
            for i in 0..s.len() {
                out.push(s.as_bytes()[i]);
            }
            out.push(0u8);
            out
        }

        #[cfg(unix)]
        fn decode_cstr(ptr: *const u8) -> String {
            let mut out: String = String::new();
            if core::ptr::is_null(ptr) {
                return out;
            }
            let mut i: usize = 0usize;
            loop {
                let b: u8 = unsafe { *ptr.byte_add(i) };
                if b == 0u8 {
                    break;
                }
                out.push_byte(b);
                i += 1usize;
            }
            out
        }

        #[cfg(windows)]
        pub fn var(key: &str) -> Result<String, VarError> {
            let wkey: Vec<u8> = encode_utf16_le_nul(key);
            let mut buf: [u8; 1024] = [0u8; 1024];
            let n: u32 = unsafe {
                GetEnvironmentVariableW(
                    wkey.as_ptr() as *const u16,
                    buf.as_mut_ptr() as *mut u16,
                    512u32,
                )
            };
            if n == 0u32 {
                if unsafe { GetLastError() } != 203u32 {
                    return Ok(String::new());
                }
                return Err(VarError::NotPresent);
            }
            if n <= 511u32 {
                return Ok(decode_utf16_le(buf.as_ptr(), n as usize));
            }
            let alloc_sz: usize = ((n as usize) + 1usize) * 2usize;
            let raw_buf: *mut u8 = unsafe { __rux_rt_alloc_zeroed(alloc_sz, 2usize) };
            let n2: u32 = unsafe {
                GetEnvironmentVariableW(
                    wkey.as_ptr() as *const u16,
                    raw_buf as *mut u16,
                    n,
                )
            };
            let res: String = if n2 > 0u32 {
                decode_utf16_le(raw_buf, n2 as usize)
            } else {
                String::new()
            };
            unsafe {
                __rux_rt_dealloc(raw_buf, alloc_sz, 2usize);
            }
            if n2 == 0u32 {
                return Err(VarError::NotPresent);
            }
            Ok(res)
        }

        #[cfg(unix)]
        pub fn var(key: &str) -> Result<String, VarError> {
            let ckey: Vec<u8> = encode_cstr_nul(key);
            let p: *const u8 = unsafe { getenv(ckey.as_ptr()) };
            if core::ptr::is_null(p) {
                return Err(VarError::NotPresent);
            }
            Ok(decode_cstr(p))
        }

        #[cfg(windows)]
        pub fn set_var(key: &str, val: &str) {
            let wkey: Vec<u8> = encode_utf16_le_nul(key);
            let wval: Vec<u8> = encode_utf16_le_nul(val);
            unsafe {
                SetEnvironmentVariableW(
                    wkey.as_ptr() as *const u16,
                    wval.as_ptr() as *const u16,
                );
            }
        }

        #[cfg(unix)]
        pub fn set_var(key: &str, val: &str) {
            let ckey: Vec<u8> = encode_cstr_nul(key);
            let cval: Vec<u8> = encode_cstr_nul(val);
            unsafe {
                setenv(ckey.as_ptr(), cval.as_ptr(), 1);
            }
        }

        #[cfg(windows)]
        pub fn remove_var(key: &str) {
            let wkey: Vec<u8> = encode_utf16_le_nul(key);
            unsafe {
                SetEnvironmentVariableW(wkey.as_ptr() as *const u16, core::ptr::null());
            }
        }

        #[cfg(unix)]
        pub fn remove_var(key: &str) {
            let ckey: Vec<u8> = encode_cstr_nul(key);
            unsafe {
                unsetenv(ckey.as_ptr());
            }
        }

        #[cfg(windows)]
        pub fn current_dir() -> Result<String, i32> {
            let mut buf: [u8; 1024] = [0u8; 1024];
            let n: u32 = unsafe { GetCurrentDirectoryW(512u32, buf.as_mut_ptr() as *mut u16) };
            if n == 0u32 {
                return Err(-1);
            }
            Ok(decode_utf16_le(buf.as_ptr(), n as usize))
        }

        #[cfg(unix)]
        pub fn current_dir() -> Result<String, i32> {
            let mut buf: [u8; 512] = [0u8; 512];
            let p: *mut u8 = unsafe { getcwd(buf.as_mut_ptr(), 512usize) };
            if core::ptr::is_null(p) {
                return Err(-1);
            }
            Ok(decode_cstr(buf.as_ptr()))
        }

        #[cfg(windows)]
        pub fn temp_dir() -> String {
            let mut buf: [u8; 1024] = [0u8; 1024];
            let n: u32 = unsafe { GetTempPathW(512u32, buf.as_mut_ptr() as *mut u16) };
            if n == 0u32 {
                return String::new();
            }
            decode_utf16_le(buf.as_ptr(), n as usize)
        }

        #[cfg(unix)]
        pub fn temp_dir() -> String {
            String::from("/tmp")
        }

        #[cfg(windows)]
        pub fn current_exe() -> Result<String, i32> {
            let mut buf: [u8; 1024] = [0u8; 1024];
            let n: u32 = unsafe { GetModuleFileNameW(0usize, buf.as_mut_ptr() as *mut u16, 512u32) };
            if n == 0u32 {
                return Err(-1);
            }
            Ok(decode_utf16_le(buf.as_ptr(), n as usize))
        }

        #[cfg(unix)]
        pub fn current_exe() -> Result<String, i32> {
            Ok(String::from("/proc/self/exe"))
        }
    }

    pub mod process {
        #[derive(Copy, Clone)]
        pub struct Stdio {
            pub mode: i32,
        }

        impl Stdio {
            #[inline]
            pub fn piped() -> Stdio {
                Stdio { mode: 1 }
            }

            #[inline]
            pub fn inherit() -> Stdio {
                Stdio { mode: 0 }
            }

            #[inline]
            pub fn null() -> Stdio {
                Stdio { mode: 2 }
            }
        }

        #[derive(Copy, Clone)]
        pub struct ExitStatus {
            pub code: i32,
        }

        impl ExitStatus {
            #[inline]
            pub fn success(&self) -> bool {
                self.code == 0
            }

            #[inline]
            pub fn code(&self) -> i32 {
                self.code
            }
        }

        pub struct Output {
            pub status: ExitStatus,
            pub stdout: Vec<u8>,
            pub stderr: Vec<u8>,
        }

        pub struct Child {
            pub handle: usize,
            pub pid: i32,
            pub stdout_handle: usize,
            pub stderr_handle: usize,
        }

        #[cfg(windows)]
        fn read_pipe_all(h: usize) -> Vec<u8> {
            let mut out: Vec<u8> = Vec::new();
            if h == 0usize || h == 0xFFFFFFFFFFFFFFFFusize {
                return out;
            }
            let mut chunk: [u8; 512] = [0u8; 512];
            loop {
                let mut n: u32 = 0u32;
                let ok: i32 = unsafe {
                    ReadFile(
                        h,
                        chunk.as_mut_ptr(),
                        512u32,
                        &mut n as *mut u32,
                        core::ptr::null_mut(),
                    )
                };
                if ok == 0 || n == 0u32 {
                    break;
                }
                let mut i: usize = 0usize;
                while i < (n as usize) {
                    out.push(chunk[i]);
                    i += 1usize;
                }
            }
            unsafe {
                CloseHandle(h);
            }
            out
        }

        #[cfg(unix)]
        fn read_pipe_all(fd_h: usize) -> Vec<u8> {
            let mut out: Vec<u8> = Vec::new();
            if fd_h == 0usize {
                return out;
            }
            let fd: i32 = (fd_h - 1usize) as i32;
            let mut chunk: [u8; 512] = [0u8; 512];
            loop {
                let n: isize = unsafe { read(fd, chunk.as_mut_ptr(), 512usize) };
                if n <= 0isize {
                    break;
                }
                let mut i: usize = 0usize;
                while i < (n as usize) {
                    out.push(chunk[i]);
                    i += 1usize;
                }
            }
            unsafe {
                close(fd);
            }
            out
        }

        #[cfg(windows)]
        fn read_u64_le(ptr: *const u8, off: usize) -> usize {
            let mut v: u64 = 0u64;
            let mut i: usize = 0usize;
            while i < 8usize {
                let b: u64 = unsafe { *ptr.byte_add(off + i) } as u64;
                v |= b << ((i * 8usize) as u64);
                i += 1usize;
            }
            v as usize
        }

        #[cfg(windows)]
        fn write_u32_le(ptr: *mut u8, off: usize, val: u32) {
            unsafe {
                *ptr.byte_add(off) = (val & 0xFFu32) as u8;
                *ptr.byte_add(off + 1usize) = ((val >> 8u32) & 0xFFu32) as u8;
                *ptr.byte_add(off + 2usize) = ((val >> 16u32) & 0xFFu32) as u8;
                *ptr.byte_add(off + 3usize) = ((val >> 24u32) & 0xFFu32) as u8;
            }
        }

        #[cfg(windows)]
        fn write_usize_le(ptr: *mut u8, off: usize, val: usize) {
            let v: u64 = val as u64;
            let mut i: usize = 0usize;
            while i < 8usize {
                unsafe {
                    *ptr.byte_add(off + i) = ((v >> ((i * 8usize) as u64)) & 0xFFu64) as u8;
                }
                i += 1usize;
            }
        }

        impl Child {
            #[cfg(windows)]
            pub fn wait(&mut self) -> Result<ExitStatus, i32> {
                if self.handle == 0usize {
                    return Err(-1);
                }
                unsafe {
                    WaitForSingleObject(self.handle, 0xFFFFFFFFu32);
                }
                let mut code: u32 = 0u32;
                let ok: i32 = unsafe { GetExitCodeProcess(self.handle, &mut code as *mut u32) };
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = 0usize;
                if ok == 0 {
                    return Err(-1);
                }
                Ok(ExitStatus { code: code as i32 })
            }

            #[cfg(unix)]
            pub fn wait(&mut self) -> Result<ExitStatus, i32> {
                let mut status: i32 = 0;
                let rc: i32 = unsafe { waitpid(self.pid, &mut status as *mut i32, 0) };
                if rc < 0 {
                    return Err(-1);
                }
                let exit_code: i32 = (status >> 8) & 0xFF;
                Ok(ExitStatus { code: exit_code })
            }

            #[cfg(windows)]
            pub fn kill(&mut self) -> Result<i32, i32> {
                if self.handle == 0usize {
                    return Err(-1);
                }
                let ok: i32 = unsafe { TerminateProcess(self.handle, 1u32) };
                if ok == 0 {
                    return Err(-1);
                }
                Ok(0)
            }

            #[cfg(unix)]
            pub fn kill(&mut self) -> Result<i32, i32> {
                let rc: i32 = unsafe { kill(self.pid, 9) };
                if rc != 0 {
                    return Err(-1);
                }
                Ok(0)
            }

            #[inline]
            pub fn id(&self) -> u32 {
                self.pid as u32
            }

            pub fn wait_with_output(&mut self) -> Result<Output, i32> {
                let out_bytes: Vec<u8> = read_pipe_all(self.stdout_handle);
                self.stdout_handle = 0usize;
                let err_bytes: Vec<u8> = read_pipe_all(self.stderr_handle);
                self.stderr_handle = 0usize;
                let status: ExitStatus = self.wait()?;
                Ok(Output {
                    status,
                    stdout: out_bytes,
                    stderr: err_bytes,
                })
            }
        }

        impl Drop for Child {
            #[cfg(windows)]
            fn drop(&mut self) {
                unsafe {
                    if self.stdout_handle != 0usize {
                        CloseHandle(self.stdout_handle);
                    }
                    if self.stderr_handle != 0usize {
                        CloseHandle(self.stderr_handle);
                    }
                    if self.handle != 0usize {
                        CloseHandle(self.handle);
                    }
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                unsafe {
                    if self.stdout_handle != 0usize {
                        close((self.stdout_handle - 1usize) as i32);
                    }
                    if self.stderr_handle != 0usize {
                        close((self.stderr_handle - 1usize) as i32);
                    }
                }
            }
        }

        pub struct Command {
            pub program: String,
            pub args: Vec<String>,
            pub cwd: String,
            pub env_keys: Vec<String>,
            pub env_vals: Vec<String>,
            pub env_cleared: bool,
            pub stdin_cfg: Stdio,
            pub stdout_cfg: Stdio,
            pub stderr_cfg: Stdio,
        }

        impl Command {
            pub fn new(program: &str) -> Command {
                Command {
                    program: String::from(program),
                    args: Vec::new(),
                    cwd: String::new(),
                    env_keys: Vec::new(),
                    env_vals: Vec::new(),
                    env_cleared: false,
                    stdin_cfg: Stdio::inherit(),
                    stdout_cfg: Stdio::inherit(),
                    stderr_cfg: Stdio::inherit(),
                }
            }

            pub fn arg(&mut self, arg: &str) -> &mut Command {
                self.args.push(String::from(arg));
                self
            }

            pub fn args(&mut self, args: &[&str]) -> &mut Command {
                let mut i: usize = 0usize;
                while i < args.len() {
                    self.args.push(String::from(args[i]));
                    i += 1usize;
                }
                self
            }

            pub fn env(&mut self, key: &str, val: &str) -> &mut Command {
                self.env_keys.push(String::from(key));
                self.env_vals.push(String::from(val));
                self
            }

            pub fn env_clear(&mut self) -> &mut Command {
                self.env_keys.clear();
                self.env_vals.clear();
                self.env_cleared = true;
                self
            }

            pub fn current_dir(&mut self, dir: &str) -> &mut Command {
                self.cwd = String::from(dir);
                self
            }

            pub fn stdin(&mut self, cfg: Stdio) -> &mut Command {
                self.stdin_cfg = cfg;
                self
            }

            pub fn stdout(&mut self, cfg: Stdio) -> &mut Command {
                self.stdout_cfg = cfg;
                self
            }

            pub fn stderr(&mut self, cfg: Stdio) -> &mut Command {
                self.stderr_cfg = cfg;
                self
            }

            #[cfg(windows)]
            fn append_win_arg(out: &mut String, arg: &str) {
                let bytes = arg.as_bytes();
                let mut needs_quote: bool = bytes.len() == 0usize;
                let mut i: usize = 0usize;
                while i < bytes.len() {
                    let b: u8 = bytes[i];
                    if b == 32u8 || b == 9u8 || b == 34u8 {
                        needs_quote = true;
                        break;
                    }
                    i += 1usize;
                }
                if !needs_quote {
                    out.push_str(arg);
                    return;
                }
                out.push_byte(34u8);
                let mut bs: usize = 0usize;
                let mut j: usize = 0usize;
                while j < bytes.len() {
                    let b: u8 = bytes[j];
                    if b == 92u8 {
                        bs += 1usize;
                    } else if b == 34u8 {
                        let mut k: usize = 0usize;
                        while k < bs * 2usize + 1usize {
                            out.push_byte(92u8);
                            k += 1usize;
                        }
                        out.push_byte(34u8);
                        bs = 0usize;
                    } else {
                        let mut k: usize = 0usize;
                        while k < bs {
                            out.push_byte(92u8);
                            k += 1usize;
                        }
                        bs = 0usize;
                        out.push_byte(b);
                    }
                    j += 1usize;
                }
                let mut k: usize = 0usize;
                while k < bs * 2usize {
                    out.push_byte(92u8);
                    k += 1usize;
                }
                out.push_byte(34u8);
            }

            #[cfg(windows)]
            pub fn spawn(&mut self) -> Result<Child, i32> {
                let mut cmd_str: String = String::new();
                Command::append_win_arg(&mut cmd_str, self.program.as_str());
                let mut ai: usize = 0usize;
                while ai < self.args.len() {
                    cmd_str.push_byte(32u8);
                    Command::append_win_arg(&mut cmd_str, self.args[ai].as_str());
                    ai += 1usize;
                }
                let mut cmdline: Vec<u8> = super::env::encode_utf16_le_nul(cmd_str.as_str());
                let cwd_w: Vec<u8> = if self.cwd.is_empty() {
                    Vec::new()
                } else {
                    super::env::encode_utf16_le_nul(self.cwd.as_str())
                };
                let cwd_ptr: *const u16 = if self.cwd.is_empty() {
                    core::ptr::null()
                } else {
                    cwd_w.as_ptr() as *const u16
                };

                let mut si: [u8; 104] = [0u8; 104];
                write_u32_le(si.as_mut_ptr(), 0usize, 104u32);
                let mut out_r: usize = 0usize;
                let mut out_w: usize = 0usize;
                let mut err_r: usize = 0usize;
                let mut err_w: usize = 0usize;
                let need_pipes: bool =
                    self.stdout_cfg.mode == 1 || self.stderr_cfg.mode == 1;
                let mut inherit_handles: i32 = 0;
                if need_pipes {
                    let mut sa: [u8; 24] = [0u8; 24];
                    write_u32_le(sa.as_mut_ptr(), 0usize, 24u32);
                    write_u32_le(sa.as_mut_ptr(), 16usize, 1u32);
                    if self.stdout_cfg.mode == 1 {
                        if unsafe {
                            CreatePipe(
                                &mut out_r as *mut usize,
                                &mut out_w as *mut usize,
                                sa.as_mut_ptr(),
                                0u32,
                            )
                        } == 0
                        {
                            return Err(-1);
                        }
                        unsafe {
                            SetHandleInformation(out_r, 1u32, 0u32);
                        }
                    }
                    if self.stderr_cfg.mode == 1 {
                        if unsafe {
                            CreatePipe(
                                &mut err_r as *mut usize,
                                &mut err_w as *mut usize,
                                sa.as_mut_ptr(),
                                0u32,
                            )
                        } == 0
                        {
                            if out_r != 0usize {
                                unsafe {
                                    CloseHandle(out_r);
                                    CloseHandle(out_w);
                                }
                            }
                            return Err(-1);
                        }
                        unsafe {
                            SetHandleInformation(err_r, 1u32, 0u32);
                        }
                    }
                    inherit_handles = 1;
                    write_u32_le(si.as_mut_ptr(), 60usize, 0x100u32);
                    let std_in: usize = unsafe { GetStdHandle(0xFFFFFFF6u32) };
                    let std_out: usize = if out_w != 0usize {
                        out_w
                    } else {
                        unsafe { GetStdHandle(0xFFFFFFF5u32) }
                    };
                    let std_err: usize = if err_w != 0usize {
                        err_w
                    } else {
                        unsafe { GetStdHandle(0xFFFFFFF4u32) }
                    };
                    write_usize_le(si.as_mut_ptr(), 80usize, std_in);
                    write_usize_le(si.as_mut_ptr(), 88usize, std_out);
                    write_usize_le(si.as_mut_ptr(), 96usize, std_err);
                }

                let mut env_buf: Vec<u8> = Vec::new();
                let has_custom_env: bool = self.env_cleared || !self.env_keys.is_empty();
                if has_custom_env {
                    let mut m_keys: Vec<String> = Vec::new();
                    let mut m_vals: Vec<String> = Vec::new();
                    if !self.env_cleared {
                        let mut vs = super::env::vars();
                        while let Option::Some(pair) = vs.next() {
                            m_keys.push(pair.0);
                            m_vals.push(pair.1);
                        }
                    }
                    let mut ei: usize = 0usize;
                    while ei < self.env_keys.len() {
                        m_keys.push(String::from(self.env_keys[ei].as_str()));
                        m_vals.push(String::from(self.env_vals[ei].as_str()));
                        ei += 1usize;
                    }
                    let mut mi: usize = 0usize;
                    while mi < m_keys.len() {
                        let mut kv: String = String::from(m_keys[mi].as_str());
                        kv.push_byte(61u8);
                        kv.push_str(m_vals[mi].as_str());
                        let wkv: Vec<u8> = super::env::encode_utf16_le_nul(kv.as_str());
                        for wi in 0..wkv.len() {
                            env_buf.push(wkv[wi]);
                        }
                        mi += 1usize;
                    }
                    env_buf.push(0u8);
                    env_buf.push(0u8);
                }
                let env_ptr: *mut u8 = if has_custom_env { env_buf.as_mut_ptr() } else { core::ptr::null_mut() };
                let cflags: u32 = if has_custom_env { 0x00000400u32 } else { 0u32 };
                let mut pi: [u8; 24] = [0u8; 24];
                let ok: i32 = unsafe {
                    CreateProcessW(
                        core::ptr::null(),
                        cmdline.as_mut_ptr() as *mut u16,
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        inherit_handles,
                        cflags,
                        env_ptr,
                        cwd_ptr,
                        si.as_mut_ptr(),
                        pi.as_mut_ptr(),
                    )
                };
                if out_w != 0usize {
                    unsafe {
                        CloseHandle(out_w);
                    }
                }
                if err_w != 0usize {
                    unsafe {
                        CloseHandle(err_w);
                    }
                }
                if ok == 0 {
                    if out_r != 0usize {
                        unsafe {
                            CloseHandle(out_r);
                        }
                    }
                    if err_r != 0usize {
                        unsafe {
                            CloseHandle(err_r);
                        }
                    }
                    return Err(-1);
                }
                let h_proc: usize = read_u64_le(pi.as_ptr(), 0usize);
                let h_thread: usize = read_u64_le(pi.as_ptr(), 8usize);
                if h_thread != 0usize {
                    unsafe {
                        CloseHandle(h_thread);
                    }
                }
                let pid_u32: u32 = (pi[16] as u32)
                    | ((pi[17] as u32) << 8u32)
                    | ((pi[18] as u32) << 16u32)
                    | ((pi[19] as u32) << 24u32);
                Ok(Child {
                    handle: h_proc,
                    pid: pid_u32 as i32,
                    stdout_handle: out_r,
                    stderr_handle: err_r,
                })
            }

            #[cfg(unix)]
            pub fn spawn(&mut self) -> Result<Child, i32> {
                let mut out_fds: [i32; 2] = [0; 2];
                let mut err_fds: [i32; 2] = [0; 2];
                if self.stdout_cfg.mode == 1 {
                    if unsafe { pipe(out_fds.as_mut_ptr()) } != 0 {
                        return Err(-1);
                    }
                }
                if self.stderr_cfg.mode == 1 {
                    if unsafe { pipe(err_fds.as_mut_ptr()) } != 0 {
                        return Err(-1);
                    }
                }
                let prog_c: Vec<u8> = super::env::encode_cstr_nul(self.program.as_str());
                let mut arg_bufs: Vec<Vec<u8>> = Vec::new();
                let mut ai: usize = 0usize;
                while ai < self.args.len() {
                    arg_bufs.push(super::env::encode_cstr_nul(self.args[ai].as_str()));
                    ai += 1usize;
                }
                let pid: i32 = unsafe { fork() };
                if pid < 0 {
                    return Err(-1);
                }
                if pid == 0 {
                    if self.stdout_cfg.mode == 1 {
                        unsafe {
                            close(out_fds[0]);
                            dup2(out_fds[1], 1);
                            close(out_fds[1]);
                        }
                    }
                    if self.stderr_cfg.mode == 1 {
                        unsafe {
                            close(err_fds[0]);
                            dup2(err_fds[1], 2);
                            close(err_fds[1]);
                        }
                    }
                    let mut argv: Vec<*const u8> = Vec::new();
                    argv.push(prog_c.as_ptr());
                    let mut j: usize = 0usize;
                    while j < arg_bufs.len() {
                        argv.push(arg_bufs[j].as_ptr());
                        j += 1usize;
                    }
                    argv.push(core::ptr::null());
                    let mut ei: usize = 0usize;
                    while ei < self.env_keys.len() {
                        let ek: Vec<u8> = super::env::encode_cstr_nul(self.env_keys[ei].as_str());
                        let ev: Vec<u8> = super::env::encode_cstr_nul(self.env_vals[ei].as_str());
                        unsafe {
                            setenv(ek.as_ptr(), ev.as_ptr(), 1);
                        }
                        ei += 1usize;
                    }
                    unsafe {
                        execvp(prog_c.as_ptr(), argv.as_ptr());
                        _exit(127);
                    }
                }
                let mut out_h: usize = 0usize;
                let mut err_h: usize = 0usize;
                if self.stdout_cfg.mode == 1 {
                    unsafe {
                        close(out_fds[1]);
                    }
                    out_h = (out_fds[0] as usize) + 1usize;
                }
                if self.stderr_cfg.mode == 1 {
                    unsafe {
                        close(err_fds[1]);
                    }
                    err_h = (err_fds[0] as usize) + 1usize;
                }
                Ok(Child {
                    handle: 0usize,
                    pid,
                    stdout_handle: out_h,
                    stderr_handle: err_h,
                })
            }

            pub fn output(&mut self) -> Result<Output, i32> {
                if self.stdout_cfg.mode == 0 {
                    self.stdout_cfg = Stdio::piped();
                }
                if self.stderr_cfg.mode == 0 {
                    self.stderr_cfg = Stdio::piped();
                }
                let mut child: Child = self.spawn()?;
                child.wait_with_output()
            }

            pub fn status(&mut self) -> Result<ExitStatus, i32> {
                let mut child: Child = self.spawn()?;
                child.wait()
            }
        }

        pub fn exit(code: i32) {
            process_exit(code);
        }
    }
}
