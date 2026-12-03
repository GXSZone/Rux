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

        pub fn vars() -> Vars {
            Vars {
                items: Vec::new(),
                idx: 0usize,
            }
        }

        #[cfg(windows)]
        pub fn var(key: &str) -> Result<String, VarError> {
            let mut wkey: Vec<u16> = Vec::new();
            for i in 0..key.len() {
                wkey.push(key.as_bytes()[i] as u16);
            }
            wkey.push(0u16);
            let mut buf: Vec<u16> = vec![0u16; 512];
            let n: u32 = unsafe { GetEnvironmentVariableW(wkey.as_ptr(), buf.as_mut_ptr(), 512u32) };
            if n == 0u32 {
                return Err(VarError::NotPresent);
            }
            Ok(String::new())
        }

        #[cfg(unix)]
        pub fn var(key: &str) -> Result<String, VarError> {
            let mut ckey: Vec<u8> = Vec::new();
            for i in 0..key.len() {
                ckey.push(key.as_bytes()[i]);
            }
            ckey.push(0u8);
            let p: *const u8 = unsafe { getenv(ckey.as_ptr()) };
            if core::ptr::is_null(p) {
                return Err(VarError::NotPresent);
            }
            Ok(String::new())
        }

        #[cfg(windows)]
        pub fn set_var(key: &str, val: &str) {
            let mut wkey: Vec<u16> = Vec::new();
            for i in 0..key.len() {
                wkey.push(key.as_bytes()[i] as u16);
            }
            wkey.push(0u16);
            let mut wval: Vec<u16> = Vec::new();
            for i in 0..val.len() {
                wval.push(val.as_bytes()[i] as u16);
            }
            wval.push(0u16);
            unsafe {
                SetEnvironmentVariableW(wkey.as_ptr(), wval.as_ptr());
            }
        }

        #[cfg(unix)]
        pub fn set_var(key: &str, val: &str) {
            let mut ckey: Vec<u8> = Vec::new();
            for i in 0..key.len() {
                ckey.push(key.as_bytes()[i]);
            }
            ckey.push(0u8);
            let mut cval: Vec<u8> = Vec::new();
            for i in 0..val.len() {
                cval.push(val.as_bytes()[i]);
            }
            cval.push(0u8);
            unsafe {
                setenv(ckey.as_ptr(), cval.as_ptr(), 1);
            }
        }

        #[cfg(windows)]
        pub fn current_dir() -> Result<String, i32> {
            let mut buf: Vec<u16> = vec![0u16; 512];
            let n: u32 = unsafe { GetCurrentDirectoryW(512u32, buf.as_mut_ptr()) };
            if n == 0u32 {
                return Err(-1);
            }
            Ok(String::new())
        }

        #[cfg(unix)]
        pub fn current_dir() -> Result<String, i32> {
            let mut buf: Vec<u8> = vec![0u8; 512];
            let p: *mut u8 = unsafe { getcwd(buf.as_mut_ptr(), 512usize) };
            if core::ptr::is_null(p) {
                return Err(-1);
            }
            Ok(String::new())
        }

        #[cfg(windows)]
        pub fn temp_dir() -> String {
            let mut buf: Vec<u16> = vec![0u16; 512];
            let _ = unsafe { GetTempPathW(512u32, buf.as_mut_ptr()) };
            String::new()
        }

        #[cfg(unix)]
        pub fn temp_dir() -> String {
            String::from("/tmp")
        }

        #[cfg(windows)]
        pub fn current_exe() -> Result<String, i32> {
            let mut buf: Vec<u16> = vec![0u16; 512];
            let n: u32 = unsafe { GetModuleFileNameW(0usize, buf.as_mut_ptr(), 512u32) };
            if n == 0u32 {
                return Err(-1);
            }
            Ok(String::new())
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

        impl Child {
            #[cfg(windows)]
            pub fn wait(&mut self) -> Result<ExitStatus, i32> {
                unsafe {
                    WaitForSingleObject(self.handle, 0xFFFFFFFFu32);
                }
                let mut code: u32 = 0u32;
                let ok: i32 = unsafe { GetExitCodeProcess(self.handle, &mut code as *mut u32) };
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
                let status: ExitStatus = self.wait()?;
                Ok(Output {
                    status,
                    stdout: Vec::new(),
                    stderr: Vec::new(),
                })
            }
        }

        pub struct Command {
            pub program: String,
            pub args: Vec<String>,
            pub cwd: String,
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
                    stdin_cfg: Stdio::inherit(),
                    stdout_cfg: Stdio::inherit(),
                    stderr_cfg: Stdio::inherit(),
                }
            }

            pub fn arg(&mut self, arg: &str) -> &mut Command {
                self.args.push(String::from(arg));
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
            pub fn spawn(&mut self) -> Result<Child, i32> {
                let mut cmdline: Vec<u16> = Vec::new();
                for i in 0..self.program.len() {
                    cmdline.push(self.program.as_bytes()[i] as u16);
                }
                cmdline.push(0u16);
                let mut si: [u8; 104] = [0u8; 104];
                let mut pi: [u8; 24] = [0u8; 24];
                let ok: i32 = unsafe {
                    CreateProcessW(
                        core::ptr::null(),
                        cmdline.as_mut_ptr(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        0,
                        0u32,
                        core::ptr::null_mut(),
                        core::ptr::null(),
                        si.as_mut_ptr(),
                        pi.as_mut_ptr(),
                    )
                };
                if ok == 0 {
                    return Err(-1);
                }
                Ok(Child {
                    handle: 0usize,
                    pid: 0,
                    stdout_handle: 0usize,
                    stderr_handle: 0usize,
                })
            }

            #[cfg(unix)]
            pub fn spawn(&mut self) -> Result<Child, i32> {
                let pid: i32 = unsafe { fork() };
                if pid < 0 {
                    return Err(-1);
                }
                if pid == 0 {
                    unsafe {
                        _exit(127);
                    }
                }
                Ok(Child {
                    handle: 0usize,
                    pid,
                    stdout_handle: 0usize,
                    stderr_handle: 0usize,
                })
            }

            pub fn output(&mut self) -> Result<Output, i32> {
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
