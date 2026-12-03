//! # DP5b `isa::aarch64::verifier` -- Bit-Accurate In-Memory AArch64 Verification VM
//!
//! Executes linked AArch64 machine-code images directly on any host platform (including Windows
//! and Linux x86-64) with isolated stack/anonymous-mmap arenas and captured standard output.

use std::collections::HashMap;

const VM_STACK_BASE: u64 = 0x7FFF_0000_0000_0000;
const VM_STACK_SIZE: usize = 64 * 1024;
const VM_MMAP_BASE: u64 = 0x5000_0000;
const VM_MMAP_INIT_SIZE: usize = 64 * 1024;
const VM_MMAP_MAX_SIZE: usize = 16 * 1024 * 1024;
const VM_EXIT_LR_SENTINEL: u64 = 0xFFFF_0000_DEAD_BEE0;
const VM_MAX_STEPS: usize = 5_000_000;

struct VmOpenFile {
    data: Vec<u8>,
    pos: usize,
}

struct Arm64Cpu<'a> {
    code: &'a [u8],
    x: [u64; 31],
    d: [u64; 32],
    sp: u64,
    pc: usize,
    n: bool,
    z: bool,
    c: bool,
    v: bool,
    exclusive_addr: Option<u64>,
    steps: u64,
    stack: Vec<u8>,
    mmap_arena: Vec<u8>,
    mmap_cursor: usize,
    mmap_free_blocks: Vec<(usize, usize)>,
    mmap_live: HashMap<u64, usize>,
    fds: HashMap<i64, VmOpenFile>,
    next_fd: i64,
    cli_args: &'a [String],
    stdout: String,
    stderr: String,
}

impl<'a> Arm64Cpu<'a> {
    fn new(
        code: &'a [u8],
        entry_byte_offset: usize,
        arg0: i32,
        arg1: i32,
        cli_args: &'a [String],
    ) -> Self {
        let mut x = [0u64; 31];
        x[0] = (arg0 as u32) as u64;
        x[1] = (arg1 as u32) as u64;
        x[30] = VM_EXIT_LR_SENTINEL;
        Self {
            code,
            x,
            d: [0u64; 32],
            sp: VM_STACK_BASE + (VM_STACK_SIZE - 16) as u64,
            pc: entry_byte_offset,
            n: false,
            z: false,
            c: false,
            v: false,
            exclusive_addr: None,
            steps: 0,
            stack: vec![0u8; VM_STACK_SIZE],
            mmap_arena: vec![0u8; VM_MMAP_INIT_SIZE],
            mmap_cursor: 0,
            mmap_free_blocks: Vec::new(),
            mmap_live: HashMap::new(),
            fds: HashMap::new(),
            next_fd: 3,
            cli_args,
            stdout: String::new(),
            stderr: String::new(),
        }
    }

    #[inline(always)]
    pub(super) fn read_x_zr(&self, reg: u8) -> u64 {
        if reg >= 31 { 0 } else { self.x[reg as usize] }
    }

    #[inline(always)]
    pub(super) fn write_x_zr(&mut self, reg: u8, val: u64) {
        if reg < 31 {
            self.x[reg as usize] = val;
        }
    }

    #[inline(always)]
    pub(super) fn read_w_zr(&self, reg: u8) -> u32 {
        self.read_x_zr(reg) as u32
    }

    #[inline(always)]
    pub(super) fn write_w_zr(&mut self, reg: u8, val: u32) {
        if reg < 31 {
            self.x[reg as usize] = val as u64;
        }
    }

    #[inline(always)]
    fn write_zr(&mut self, sf: u32, reg: u8, val: u64) {
        if sf == 1 {
            self.write_x_zr(reg, val);
        } else {
            self.write_w_zr(reg, val as u32);
        }
    }

    #[inline(always)]
    pub(super) fn read_x_sp(&self, reg: u8) -> u64 {
        if reg == 31 { self.sp } else { self.x[(reg & 0x1F) as usize] }
    }

    #[inline(always)]
    pub(super) fn write_x_sp(&mut self, reg: u8, val: u64) {
        if reg == 31 {
            self.sp = val;
        } else {
            self.x[(reg & 0x1F) as usize] = val;
        }
    }

    #[inline(always)]
    fn alu_add_sub_64(&mut self, lhs: u64, rhs: u64, is_sub: bool, set_flags: bool) -> u64 {
        let (r, c_flag, v_flag) = if !is_sub {
            let (r, carry) = lhs.overflowing_add(rhs);
            let (_, ovf) = (lhs as i64).overflowing_add(rhs as i64);
            (r, carry, ovf)
        } else {
            let (r, borrow) = lhs.overflowing_sub(rhs);
            let (_, ovf) = (lhs as i64).overflowing_sub(rhs as i64);
            (r, !borrow, ovf)
        };
        if set_flags {
            self.n = (r as i64) < 0;
            self.z = r == 0;
            self.c = c_flag;
            self.v = v_flag;
        }
        r
    }

    #[inline(always)]
    fn alu_add_sub_32(&mut self, lhs: u32, rhs: u32, is_sub: bool, set_flags: bool) -> u32 {
        let (r, c_flag, v_flag) = if !is_sub {
            let (r, carry) = lhs.overflowing_add(rhs);
            let (_, ovf) = (lhs as i32).overflowing_add(rhs as i32);
            (r, carry, ovf)
        } else {
            let (r, borrow) = lhs.overflowing_sub(rhs);
            let (_, ovf) = (lhs as i32).overflowing_sub(rhs as i32);
            (r, !borrow, ovf)
        };
        if set_flags {
            self.n = (r as i32) < 0;
            self.z = r == 0;
            self.c = c_flag;
            self.v = v_flag;
        }
        r
    }

    #[inline(always)]
    fn set_logic_flags(&mut self, sf: u32, res: u64) {
        self.n = if sf == 1 { (res as i64) < 0 } else { (res as u32 as i32) < 0 };
        self.z = if sf == 1 { res == 0 } else { (res as u32) == 0 };
        self.c = false;
        self.v = false;
    }

    #[inline(always)]
    fn eval_cond(&self, cond: u8) -> bool {
        match cond & 0xF {
            0x0 => self.z,
            0x1 => !self.z,
            0x2 => self.c,
            0x3 => !self.c,
            0x4 => self.n,
            0x5 => !self.n,
            0x6 => self.v,
            0x7 => !self.v,
            0x8 => self.c && !self.z,
            0x9 => !self.c || self.z,
            0xA => self.n == self.v,
            0xB => self.n != self.v,
            0xC => !self.z && (self.n == self.v),
            0xD => self.z || (self.n != self.v),
            _ => true,
        }
    }

    pub(super) fn mem_read(&self, addr: u64, size: usize) -> Result<u64, String> {
        let end = addr.saturating_add(size as u64);
        if addr >= VM_STACK_BASE && end <= VM_STACK_BASE + VM_STACK_SIZE as u64 {
            let off = (addr - VM_STACK_BASE) as usize;
            return Ok(read_le_uint(&self.stack[off..off + size]));
        }
        if addr >= VM_MMAP_BASE && end <= VM_MMAP_BASE + self.mmap_arena.len() as u64 {
            let off = (addr - VM_MMAP_BASE) as usize;
            return Ok(read_le_uint(&self.mmap_arena[off..off + size]));
        }
        if end <= self.code.len() as u64 {
            let off = addr as usize;
            return Ok(read_le_uint(&self.code[off..off + size]));
        }
        Err(format!(
            "Arm64VerifierVm: memory read out of bounds at 0x{:X} (size={})",
            addr, size
        ))
    }

    pub(super) fn mem_write(&mut self, addr: u64, size: usize, val: u64) -> Result<(), String> {
        self.exclusive_addr = None;
        let end = addr.saturating_add(size as u64);
        if addr >= VM_STACK_BASE && end <= VM_STACK_BASE + VM_STACK_SIZE as u64 {
            let off = (addr - VM_STACK_BASE) as usize;
            self.stack[off..off + size].copy_from_slice(&val.to_le_bytes()[..size]);
            return Ok(());
        }
        if addr >= VM_MMAP_BASE && end <= VM_MMAP_BASE + self.mmap_arena.len() as u64 {
            let off = (addr - VM_MMAP_BASE) as usize;
            self.mmap_arena[off..off + size].copy_from_slice(&val.to_le_bytes()[..size]);
            return Ok(());
        }
        Err(format!(
            "Arm64VerifierVm: memory write out of bounds at 0x{:X} (size={})",
            addr, size
        ))
    }

    fn read_c_string(&self, addr: u64) -> Result<String, String> {
        let mut bytes = Vec::new();
        for i in 0..4096u64 {
            let b = self.mem_read(addr.wrapping_add(i), 1)? as u8;
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn alloc_fd(&mut self, data: Vec<u8>) -> i64 {
        let fd = self.next_fd;
        self.next_fd += 1;
        self.fds.insert(fd, VmOpenFile { data, pos: 0 });
        fd
    }

    fn step_svc(&mut self, svc_imm16: u16) -> Result<Option<i32>, String> {
        let (x8, x16) = (self.x[8], self.x[16]);
        let is_darwin = svc_imm16 == 0x80 || (x8 == 0 && x16 != 0);
        // Linux `exit` (93) or macOS `exit` (1 / 0x2000001).
        if (!is_darwin && x8 == 93) || (is_darwin && (x16 == 1 || x16 == 0x2000_001)) {
            return Ok(Some(self.x[0] as i32));
        }
        // Linux `write` (64) or macOS `write` (4 / 0x2000004) targeting stdout (1) or stderr (2).
        if ((!is_darwin && x8 == 64) || (is_darwin && (x16 == 4 || x16 == 0x2000_004)))
            && (self.x[0] == 1 || self.x[0] == 2)
        {
            let (fd, buf, len) = (self.x[0], self.x[1], self.x[2] as usize);
            let mut raw = Vec::with_capacity(len);
            for i in 0..len {
                raw.push(self.mem_read(buf.wrapping_add(i as u64), 1)? as u8);
            }
            let text = String::from_utf8_lossy(&raw);
            if fd == 1 {
                self.stdout.push_str(&text);
            } else {
                self.stderr.push_str(&text);
            }
            self.x[0] = self.x[2];
            self.c = false;
            self.pc += 4;
            return Ok(None);
        }
        // Linux `openat` (56).
        if !is_darwin && x8 == 56 {
            let path = self.read_c_string(self.x[1])?;
            if path == "/proc/self/cmdline" {
                let mut data = Vec::new();
                for arg in self.cli_args {
                    data.extend_from_slice(arg.as_bytes());
                    data.push(0);
                }
                self.x[0] = self.alloc_fd(data) as u64;
            } else if let Ok(data) = std::fs::read(&path) {
                self.x[0] = self.alloc_fd(data) as u64;
            } else {
                self.x[0] = (-2i64) as u64; // -ENOENT
            }
            self.c = false;
            self.pc += 4;
            return Ok(None);
        }
        // macOS `open` (5 / 0x2000005).
        if is_darwin && (x16 == 5 || x16 == 0x2000_005) {
            let path = self.read_c_string(self.x[0])?;
            if let Ok(data) = std::fs::read(&path) {
                self.x[0] = self.alloc_fd(data) as u64;
                self.c = false;
            } else {
                self.x[0] = 2; // ENOENT
                self.c = true;
            }
            self.pc += 4;
            return Ok(None);
        }
        // Linux `read` (63) or macOS `read` (3 / 0x2000003).
        if (!is_darwin && x8 == 63) || (is_darwin && (x16 == 3 || x16 == 0x2000_003)) {
            let fd = self.x[0] as i64;
            let (buf, count) = (self.x[1], self.x[2] as usize);
            if let Some(f) = self.fds.get(&fd) {
                let avail = f.data.len().saturating_sub(f.pos);
                let n = avail.min(count);
                let chunk = f.data[f.pos..f.pos + n].to_vec();
                for (i, &b) in chunk.iter().enumerate() {
                    self.mem_write(buf.wrapping_add(i as u64), 1, b as u64)?;
                }
                if let Some(f_mut) = self.fds.get_mut(&fd) {
                    f_mut.pos += n;
                }
                self.x[0] = n as u64;
                self.c = false;
            } else if is_darwin {
                self.x[0] = 9; // EBADF
                self.c = true;
            } else {
                self.x[0] = (-9i64) as u64;
            }
            self.pc += 4;
            return Ok(None);
        }
        // Linux `pread64` (67) or macOS `pread` (153 / 0x2000099).
        if (!is_darwin && x8 == 67) || (is_darwin && (x16 == 153 || x16 == 0x2000_099)) {
            let fd = self.x[0] as i64;
            let (buf, count, off) = (self.x[1], self.x[2] as usize, self.x[3] as usize);
            if let Some(f) = self.fds.get(&fd) {
                let avail = f.data.len().saturating_sub(off);
                let n = avail.min(count);
                let chunk = f.data[off..off + n].to_vec();
                for (i, &b) in chunk.iter().enumerate() {
                    self.mem_write(buf.wrapping_add(i as u64), 1, b as u64)?;
                }
                self.x[0] = n as u64;
                self.c = false;
            } else if is_darwin {
                self.x[0] = 9;
                self.c = true;
            } else {
                self.x[0] = (-9i64) as u64;
            }
            self.pc += 4;
            return Ok(None);
        }
        // Linux `lseek` (62) or macOS `lseek` (199 / 0x20000C7).
        if (!is_darwin && x8 == 62) || (is_darwin && (x16 == 199 || x16 == 0x2000_0C7)) {
            let fd = self.x[0] as i64;
            let off = self.x[1] as i64;
            let whence = self.x[2] as i32;
            if let Some(f) = self.fds.get_mut(&fd) {
                let base = match whence {
                    0 => 0i64,
                    1 => f.pos as i64,
                    2 => f.data.len() as i64,
                    _ => -1i64,
                };
                let new_pos = base.saturating_add(off);
                if base < 0 || new_pos < 0 {
                    if is_darwin {
                        self.x[0] = 22; // EINVAL
                        self.c = true;
                    } else {
                        self.x[0] = (-22i64) as u64;
                    }
                } else {
                    f.pos = new_pos as usize;
                    self.x[0] = new_pos as u64;
                    self.c = false;
                }
            } else if is_darwin {
                self.x[0] = 9;
                self.c = true;
            } else {
                self.x[0] = (-9i64) as u64;
            }
            self.pc += 4;
            return Ok(None);
        }
        // Linux `close` (57) or macOS `close` (6 / 0x2000006).
        if (!is_darwin && x8 == 57) || (is_darwin && (x16 == 6 || x16 == 0x2000_006)) {
            let fd = self.x[0] as i64;
            self.fds.remove(&fd);
            self.x[0] = 0;
            self.c = false;
            self.pc += 4;
            return Ok(None);
        }
        // Linux `getpid` (172) or macOS `getpid` (20 / 0x2000014).
        if (!is_darwin && x8 == 172) || (is_darwin && (x16 == 20 || x16 == 0x2000_014)) {
            self.x[0] = 1000;
            self.c = false;
            self.pc += 4;
            return Ok(None);
        }
        // macOS `__sysctl` (202 / 0x20000CA): supports `CTL_KERN(1), KERN_PROCARGS2(49)`.
        if is_darwin && (x16 == 202 || x16 == 0x2000_0CA) {
            let (mib_ptr, mib_len, oldp, oldlenp) =
                (self.x[0], self.x[1] as usize, self.x[2], self.x[3]);
            if mib_len >= 2 {
                let mib0 = self.mem_read(mib_ptr, 4)? as u32;
                let mib1 = self.mem_read(mib_ptr.wrapping_add(4), 4)? as u32;
                if mib0 == 1 && mib1 == 49 {
                    let mut buf = Vec::new();
                    buf.extend_from_slice(&(self.cli_args.len() as u32).to_le_bytes());
                    if let Some(first) = self.cli_args.first() {
                        buf.extend_from_slice(first.as_bytes());
                    }
                    buf.push(0);
                    while buf.len() % 4 != 0 {
                        buf.push(0);
                    }
                    for arg in self.cli_args {
                        buf.extend_from_slice(arg.as_bytes());
                        buf.push(0);
                    }
                    if oldp == 0 {
                        if oldlenp != 0 {
                            self.mem_write(oldlenp, 8, buf.len() as u64)?;
                        }
                        self.x[0] = 0;
                        self.c = false;
                    } else {
                        let cap = if oldlenp != 0 {
                            self.mem_read(oldlenp, 8)? as usize
                        } else {
                            0
                        };
                        if cap < buf.len() {
                            self.x[0] = 12; // ENOMEM
                            self.c = true;
                        } else {
                            for (i, &b) in buf.iter().enumerate() {
                                self.mem_write(oldp.wrapping_add(i as u64), 1, b as u64)?;
                            }
                            if oldlenp != 0 {
                                self.mem_write(oldlenp, 8, buf.len() as u64)?;
                            }
                            self.x[0] = 0;
                            self.c = false;
                        }
                    }
                    self.pc += 4;
                    return Ok(None);
                }
            }
            self.x[0] = 22; // EINVAL
            self.c = true;
            self.pc += 4;
            return Ok(None);
        }
        // Anonymous `mmap` (`222` on Linux AArch64, `197` / `0x20000C5` on macOS ARM64).
        if (!is_darwin && x8 == 222) || (is_darwin && (x16 == 197 || x16 == 0x2000_0C5)) {
            let req = ((self.x[1] as usize).max(4096) + 4095) & !4095;
            let mut offset = None;
            for i in 0..self.mmap_free_blocks.len() {
                let (b_off, b_len) = self.mmap_free_blocks[i];
                if b_len >= req {
                    self.mmap_free_blocks.swap_remove(i);
                    if b_len > req {
                        self.mmap_free_blocks.push((b_off + req, b_len - req));
                    }
                    self.mmap_arena[b_off..b_off + req].fill(0);
                    offset = Some(b_off);
                    break;
                }
            }
            let offset = match offset {
                Some(off) => off,
                None => {
                    let off = self.mmap_cursor;
                    let end = off.saturating_add(req).min(VM_MMAP_MAX_SIZE);
                    if end > self.mmap_arena.len() {
                        self.mmap_arena.resize(end, 0);
                    }
                    self.mmap_cursor = end;
                    off
                }
            };
            let addr = VM_MMAP_BASE + offset as u64;
            self.mmap_live.insert(addr, req);
            self.x[0] = addr;
            self.c = false;
            self.pc += 4;
            return Ok(None);
        }
        // `munmap` (`215` on Linux AArch64, `73` / `0x2000049` on macOS ARM64).
        if (!is_darwin && x8 == 215) || (is_darwin && (x16 == 73 || x16 == 0x2000_049)) {
            let addr = self.x[0];
            let len = ((self.x[1] as usize).max(4096) + 4095) & !4095;
            self.mmap_live.remove(&addr);
            if addr >= VM_MMAP_BASE {
                let off = (addr - VM_MMAP_BASE) as usize;
                let end = off.saturating_add(len).min(self.mmap_arena.len());
                if end > off {
                    self.mmap_arena[off..end].fill(0);
                    if end == self.mmap_cursor {
                        self.mmap_cursor = off;
                    } else {
                        self.mmap_free_blocks.push((off, end - off));
                    }
                }
            }
            self.x[0] = 0;
            self.c = false;
            self.pc += 4;
            return Ok(None);
        }
        self.pc += 4;
        Ok(None)
    }

    fn run(mut self) -> Result<Arm64ExecReport, String> {
        for _ in 0..VM_MAX_STEPS {
            if self.pc as u64 == VM_EXIT_LR_SENTINEL {
                return Ok(Arm64ExecReport {
                    exit_code: self.x[0] as i32,
                    stdout: self.stdout,
                    stderr: self.stderr,
                    live_mmap_allocs: self.mmap_live.len(),
                });
            }
            if self.pc % 4 != 0 || self.pc + 4 > self.code.len() {
                return Err(format!(
                    "Arm64VerifierVm: PC out of bounds at 0x{:X} (code len=0x{:X})",
                    self.pc,
                    self.code.len()
                ));
            }
            let inst = u32::from_le_bytes([
                self.code[self.pc],
                self.code[self.pc + 1],
                self.code[self.pc + 2],
                self.code[self.pc + 3],
            ]);
            self.steps += 1;
            if let Some(exit_code) = self.step_inst(inst)? {
                return Ok(Arm64ExecReport {
                    exit_code,
                    stdout: self.stdout,
                    stderr: self.stderr,
                    live_mmap_allocs: self.mmap_live.len(),
                });
            }
        }
        Err(format!(
            "Arm64VerifierVm: step limit ({}) exceeded at PC=0x{:X}",
            VM_MAX_STEPS, self.pc
        ))
    }

    fn step_inst(&mut self, inst: u32) -> Result<Option<i32>, String> {
        // 1. Hints (NOP / YIELD / WFE / WFI / SEV), Barriers (DMB / DSB / ISB / CLREX), MRS & 2. SVC
        if (inst & 0xFFFF_F01F) == 0xD503_201F {
            self.pc += 4;
            return Ok(None);
        }
        if (inst & 0xFFFF_F0DF) == 0xD503_309F || (inst & 0xFFFF_F0FF) == 0xD503_30DF {
            self.pc += 4;
            return Ok(None);
        }
        if (inst & 0xFFFF_F0FF) == 0xD503_305F {
            self.exclusive_addr = None;
            self.pc += 4;
            return Ok(None);
        }
        if (inst & 0xFFFF_FFE0) == 0xD53B_E040 || (inst & 0xFFFF_FFE0) == 0xD53B_E020 {
            let rt = (inst & 0x1F) as u8;
            self.write_x_zr(rt, self.steps);
            self.pc += 4;
            return Ok(None);
        }
        if (inst & 0xFFE0_001F) == 0xD400_0001 {
            return self.step_svc(((inst >> 5) & 0xFFFF) as u16);
        }
        if (inst & 0xFFE0_001F) == 0xD420_0000 {
            return Err(format!(
                "Arm64VerifierVm: BRK #{} at 0x{:X}",
                (inst >> 5) & 0xFFFF,
                self.pc
            ));
        }

        // 3. Unconditional branch (register): BR / BLR / RET
        if (inst & 0xFE1F_FC1F) == 0xD61F_0000 {
            let target = self.read_x_zr(((inst >> 5) & 0x1F) as u8);
            match (inst >> 21) & 0xF {
                0 => {
                    self.pc = target as usize;
                    return Ok(None);
                }
                1 => {
                    self.x[30] = (self.pc + 4) as u64;
                    self.pc = target as usize;
                    return Ok(None);
                }
                2 => {
                    if target == VM_EXIT_LR_SENTINEL {
                        return Ok(Some(self.x[0] as i32));
                    }
                    self.pc = target as usize;
                    return Ok(None);
                }
                _ => {}
            }
        }

        // 4. Unconditional branch (immediate): B / BL
        if (inst & 0x7C00_0000) == 0x1400_0000 {
            let offset = sign_extend((inst & 0x03FF_FFFF) as u64, 26) * 4;
            if (inst >> 31) != 0 {
                self.x[30] = (self.pc + 4) as u64;
            }
            self.pc = ((self.pc as i64).wrapping_add(offset)) as usize;
            return Ok(None);
        }

        // 5. Compare and branch: CBZ / CBNZ
        if (inst & 0x7E00_0000) == 0x3400_0000 {
            let rt = (inst & 0x1F) as u8;
            let val = if (inst >> 31) != 0 {
                self.read_x_zr(rt)
            } else {
                self.read_w_zr(rt) as u64
            };
            if (val != 0) == (((inst >> 24) & 1) != 0) {
                let offset = sign_extend(((inst >> 5) & 0x0007_FFFF) as u64, 19) * 4;
                self.pc = ((self.pc as i64).wrapping_add(offset)) as usize;
            } else {
                self.pc += 4;
            }
            return Ok(None);
        }

        // 6. Test bit and branch: TBZ / TBNZ
        if (inst & 0x7E00_0000) == 0x3600_0000 {
            let bit_pos = ((inst >> 31) << 5) | ((inst >> 19) & 0x1F);
            let bit_set = ((self.read_x_zr((inst & 0x1F) as u8) >> bit_pos) & 1) != 0;
            if bit_set == (((inst >> 24) & 1) != 0) {
                let offset = sign_extend(((inst >> 5) & 0x3FFF) as u64, 14) * 4;
                self.pc = ((self.pc as i64).wrapping_add(offset)) as usize;
            } else {
                self.pc += 4;
            }
            return Ok(None);
        }

        // 7. Conditional branch: B.cond
        if (inst & 0xFF00_0010) == 0x5400_0000 {
            if self.eval_cond((inst & 0xF) as u8) {
                let offset = sign_extend(((inst >> 5) & 0x0007_FFFF) as u64, 19) * 4;
                self.pc = ((self.pc as i64).wrapping_add(offset)) as usize;
            } else {
                self.pc += 4;
            }
            return Ok(None);
        }

        // 8. PC-relative addressing: ADR / ADRP
        if (inst & 0x1F00_0000) == 0x1000_0000 {
            let imm21 = ((((inst >> 5) & 0x0007_FFFF) as u64) << 2) | (((inst >> 29) & 0x3) as u64);
            let offset = sign_extend(imm21, 21);
            let val = if (inst >> 31) != 0 {
                ((self.pc as i64) & !0xFFF).wrapping_add(offset << 12) as u64
            } else {
                (self.pc as i64).wrapping_add(offset) as u64
            };
            self.write_x_zr((inst & 0x1F) as u8, val);
            self.pc += 4;
            return Ok(None);
        }

        // 9. Add/subtract (immediate): ADD / ADDS / SUB / SUBS
        if (inst & 0x1F80_0000) == 0x1100_0000 {
            let sf = (inst >> 31) & 1;
            let is_sub = ((inst >> 30) & 1) != 0;
            let set_flags = ((inst >> 29) & 1) != 0;
            let imm12 = ((inst >> 10) & 0x0FFF) as u64;
            let imm = if ((inst >> 22) & 1) == 1 { imm12 << 12 } else { imm12 };
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;

            if sf == 1 {
                let res = self.alu_add_sub_64(self.read_x_sp(rn), imm, is_sub, set_flags);
                if set_flags {
                    self.write_x_zr(rd, res);
                } else {
                    self.write_x_sp(rd, res);
                }
            } else {
                let res = self.alu_add_sub_32(self.read_x_sp(rn) as u32, imm as u32, is_sub, set_flags);
                if !set_flags && rd == 31 {
                    self.sp = res as u64;
                } else {
                    self.write_w_zr(rd, res);
                }
            }
            self.pc += 4;
            return Ok(None);
        }

        // 10. Move wide (immediate): MOVN / MOVZ / MOVK
        if (inst & 0x1F80_0000) == 0x1280_0000 {
            let sf = (inst >> 31) & 1;
            let hw = (inst >> 21) & 0x3;
            let imm16 = ((inst >> 5) & 0xFFFF) as u64;
            let rd = (inst & 0x1F) as u8;
            let shift = if sf == 1 { hw * 16 } else { (hw & 1) * 16 };
            let old = if sf == 1 { self.read_x_zr(rd) } else { self.read_w_zr(rd) as u64 };
            let res = match (inst >> 29) & 0x3 {
                0 => !(imm16 << shift),
                2 => imm16 << shift,
                3 => (old & !(0xFFFFu64 << shift)) | (imm16 << shift),
                _ => {
                    return Err(format!(
                        "Arm64VerifierVm: invalid move-wide opc at 0x{:X}: 0x{:08X}",
                        self.pc, inst
                    ));
                }
            };
            self.write_zr(sf, rd, res);
            self.pc += 4;
            return Ok(None);
        }

        // 11. Logical (immediate): AND / ORR / EOR / ANDS
        if (inst & 0x1F80_0000) == 0x1200_0000 {
            let sf = (inst >> 31) & 1;
            let opc = (inst >> 29) & 0x3;
            let width = if sf == 1 { 64 } else { 32 };
            let Some(mask) = decode_logical_imm(
                (inst >> 22) & 1,
                (inst >> 10) & 0x3F,
                (inst >> 16) & 0x3F,
                width,
            ) else {
                return Err(format!(
                    "Arm64VerifierVm: invalid logical immediate at 0x{:X}: 0x{:08X}",
                    self.pc, inst
                ));
            };
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;
            let lhs = if sf == 1 { self.read_x_zr(rn) } else { self.read_w_zr(rn) as u64 };
            let res = match opc {
                0 | 3 => lhs & mask,
                1 => lhs | mask,
                _ => lhs ^ mask,
            };
            if opc == 3 {
                self.set_logic_flags(sf, res);
                self.write_zr(sf, rd, res);
            } else if rd == 31 {
                self.sp = if sf == 1 { res } else { (res as u32) as u64 };
            } else {
                self.write_zr(sf, rd, res);
            }
            self.pc += 4;
            return Ok(None);
        }

        // 12. Bitfield: SBFM / BFM / UBFM
        if (inst & 0x1F80_0000) == 0x1300_0000 {
            let sf = (inst >> 31) & 1;
            let opc = (inst >> 29) & 0x3;
            let immr = (inst >> 16) & 0x3F;
            let imms = (inst >> 10) & 0x3F;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;
            let width = if sf == 1 { 64 } else { 32 };
            let src = if sf == 1 { self.read_x_zr(rn) } else { self.read_w_zr(rn) as u64 };
            let dst_old = if sf == 1 { self.read_x_zr(rd) } else { self.read_w_zr(rd) as u64 };

            let res = if imms >= immr {
                let len = imms - immr + 1;
                let mask = if len >= 64 { u64::MAX } else { (1u64 << len) - 1 };
                let mut bits = (src >> immr) & mask;
                match opc {
                    0 => {
                        if ((src >> imms) & 1) != 0 && len < 64 {
                            bits |= !mask;
                        }
                        bits
                    }
                    1 => (dst_old & !mask) | bits,
                    _ => bits,
                }
            } else {
                let len = imms + 1;
                let shift = width - immr;
                let src_mask = if len >= 64 { u64::MAX } else { (1u64 << len) - 1 };
                let mut bits = (src & src_mask) << shift;
                match opc {
                    0 => {
                        let top = shift + len;
                        if ((src >> imms) & 1) != 0 && top < 64 {
                            bits |= u64::MAX << top;
                        }
                        bits
                    }
                    1 => (dst_old & !(src_mask << shift)) | bits,
                    _ => bits,
                }
            };
            self.write_zr(sf, rd, res);
            self.pc += 4;
            return Ok(None);
        }

        // 13. Add/subtract (shifted & extended register)
        if (inst & 0x1F00_0000) == 0x0B00_0000 {
            let sf = (inst >> 31) & 1;
            let is_sub = ((inst >> 30) & 1) != 0;
            let set_flags = ((inst >> 29) & 1) != 0;
            let is_ext = ((inst >> 21) & 1) != 0;
            let rm = ((inst >> 16) & 0x1F) as u8;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;

            if sf == 1 {
                let lhs = if is_ext { self.read_x_sp(rn) } else { self.read_x_zr(rn) };
                let rhs = if is_ext {
                    extend_reg_val(self.read_x_zr(rm), (inst >> 13) & 0x7, (inst >> 10) & 0x7)
                } else {
                    shift_val_64(self.read_x_zr(rm), (inst >> 22) & 0x3, (inst >> 10) & 0x3F)
                };
                let res = self.alu_add_sub_64(lhs, rhs, is_sub, set_flags);
                if is_ext && !set_flags {
                    self.write_x_sp(rd, res);
                } else {
                    self.write_x_zr(rd, res);
                }
            } else {
                let lhs = if is_ext { self.read_x_sp(rn) as u32 } else { self.read_w_zr(rn) };
                let rhs = if is_ext {
                    extend_reg_val(self.read_x_zr(rm), (inst >> 13) & 0x7, (inst >> 10) & 0x7) as u32
                } else {
                    shift_val_32(self.read_w_zr(rm), (inst >> 22) & 0x3, (inst >> 10) & 0x3F)
                };
                let res = self.alu_add_sub_32(lhs, rhs, is_sub, set_flags);
                if is_ext && !set_flags && rd == 31 {
                    self.sp = res as u64;
                } else {
                    self.write_w_zr(rd, res);
                }
            }
            self.pc += 4;
            return Ok(None);
        }

        // 14. Logical (shifted register): AND / BIC / ORR / ORN / EOR / EON / ANDS / BICS
        if (inst & 0x1F00_0000) == 0x0A00_0000 {
            let sf = (inst >> 31) & 1;
            let opc = (inst >> 29) & 0x3;
            let shift_type = (inst >> 22) & 0x3;
            let invert_rm = ((inst >> 21) & 1) != 0;
            let rm = ((inst >> 16) & 0x1F) as u8;
            let imm6 = (inst >> 10) & 0x3F;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;

            let (lhs, mut rhs) = if sf == 1 {
                (self.read_x_zr(rn), shift_val_64(self.read_x_zr(rm), shift_type, imm6))
            } else {
                (
                    self.read_w_zr(rn) as u64,
                    shift_val_32(self.read_w_zr(rm), shift_type, imm6) as u64,
                )
            };
            if invert_rm {
                rhs = if sf == 1 { !rhs } else { (!rhs) & 0xFFFF_FFFF };
            }
            let res = match opc {
                0 | 3 => lhs & rhs,
                1 => lhs | rhs,
                _ => lhs ^ rhs,
            };
            if opc == 3 {
                self.set_logic_flags(sf, res);
            }
            self.write_zr(sf, rd, res);
            self.pc += 4;
            return Ok(None);
        }

        // 15. Data-processing (2-source): UDIV / SDIV / LSLV / LSRV / ASRV / RORV
        if (inst & 0x5FE0_0000) == 0x1AC0_0000 {
            let sf = (inst >> 31) & 1;
            let rm = ((inst >> 16) & 0x1F) as u8;
            let opcode = (inst >> 10) & 0x3F;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;

            let res = if sf == 1 {
                let (a, b) = (self.read_x_zr(rn), self.read_x_zr(rm));
                match opcode {
                    0x02 => if b == 0 { 0 } else { a / b },
                    0x03 => if b == 0 { 0 } else { ((a as i64).wrapping_div(b as i64)) as u64 },
                    0x08 => a << ((b as u32) & 63),
                    0x09 => a >> ((b as u32) & 63),
                    0x0A => ((a as i64) >> ((b as u32) & 63)) as u64,
                    0x0B => a.rotate_right((b as u32) & 63),
                    _ => {
                        return Err(format!(
                            "Arm64VerifierVm: unsupported dp2 opcode 0x{:X} at 0x{:X}",
                            opcode, self.pc
                        ));
                    }
                }
            } else {
                let (a, b) = (self.read_w_zr(rn), self.read_w_zr(rm));
                let r32 = match opcode {
                    0x02 => if b == 0 { 0 } else { a / b },
                    0x03 => if b == 0 { 0 } else { ((a as i32).wrapping_div(b as i32)) as u32 },
                    0x08 => a << (b & 31),
                    0x09 => a >> (b & 31),
                    0x0A => ((a as i32) >> (b & 31)) as u32,
                    0x0B => a.rotate_right(b & 31),
                    _ => {
                        return Err(format!(
                            "Arm64VerifierVm: unsupported dp2 opcode 0x{:X} at 0x{:X}",
                            opcode, self.pc
                        ));
                    }
                };
                r32 as u64
            };
            self.write_zr(sf, rd, res);
            self.pc += 4;
            return Ok(None);
        }

        // 15b. Data-processing (1-source): RBIT / REV / CLZ
        if (inst & 0x7FFF_0000) == 0x5AC0_0000 {
            let sf = (inst >> 31) & 1;
            let opcode = (inst >> 10) & 0x3F;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;
            let res = match (sf, opcode) {
                (0, 0x00) => self.read_w_zr(rn).reverse_bits() as u64,
                (1, 0x00) => self.read_x_zr(rn).reverse_bits(),
                (0, 0x02) => self.read_w_zr(rn).swap_bytes() as u64,
                (1, 0x03) => self.read_x_zr(rn).swap_bytes(),
                (0, 0x04) => self.read_w_zr(rn).leading_zeros() as u64,
                (1, 0x04) => self.read_x_zr(rn).leading_zeros() as u64,
                _ => {
                    return Err(format!(
                        "Arm64VerifierVm: unsupported dp1 opcode 0x{:X} at 0x{:X}",
                        opcode, self.pc
                    ));
                }
            };
            self.write_zr(sf, rd, res);
            self.pc += 4;
            return Ok(None);
        }

        // 16. Conditional select: CSEL / CSINC / CSINV / CSNEG
        if (inst & 0x3FE0_0000) == 0x1A80_0000 {
            let sf = (inst >> 31) & 1;
            let op = (inst >> 30) & 1;
            let rm = ((inst >> 16) & 0x1F) as u8;
            let cond = ((inst >> 12) & 0xF) as u8;
            let op2 = (inst >> 10) & 0x3;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;

            let res = if self.eval_cond(cond) {
                self.read_x_zr(rn)
            } else {
                let m = self.read_x_zr(rm);
                match (op, op2) {
                    (0, 0) => m,
                    (0, 1) => m.wrapping_add(1),
                    (1, 0) => !m,
                    (1, 1) => (!m).wrapping_add(1),
                    _ => m,
                }
            };
            self.write_zr(sf, rd, res);
            self.pc += 4;
            return Ok(None);
        }

        // 17. Data-processing (3-source): MADD / MSUB / SMADDL / SMSUBL / UMADDL / UMSUBL
        if (inst & 0x1F00_0000) == 0x1B00_0000 {
            let sf = (inst >> 31) & 1;
            let op31 = (inst >> 21) & 0x7;
            let rm = ((inst >> 16) & 0x1F) as u8;
            let is_sub = ((inst >> 15) & 1) != 0;
            let ra = ((inst >> 10) & 0x1F) as u8;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rd = (inst & 0x1F) as u8;

            let acc = |a: u64, prod: u64| {
                if is_sub { a.wrapping_sub(prod) } else { a.wrapping_add(prod) }
            };
            match (sf, op31) {
                (0, 0) => {
                    let prod = self.read_w_zr(rn).wrapping_mul(self.read_w_zr(rm));
                    self.write_w_zr(rd, acc(self.read_w_zr(ra) as u64, prod as u64) as u32);
                }
                (1, 0) => {
                    let prod = self.read_x_zr(rn).wrapping_mul(self.read_x_zr(rm));
                    self.write_x_zr(rd, acc(self.read_x_zr(ra), prod));
                }
                (1, 1) => {
                    let prod = (self.read_w_zr(rn) as i32 as i64)
                        .wrapping_mul(self.read_w_zr(rm) as i32 as i64);
                    self.write_x_zr(rd, acc(self.read_x_zr(ra), prod as u64));
                }
                (1, 2) => {
                    let prod = (self.read_x_zr(rn) as i64 as i128)
                        * (self.read_x_zr(rm) as i64 as i128);
                    self.write_x_zr(rd, (prod >> 64) as u64);
                }
                (1, 5) => {
                    let prod = (self.read_w_zr(rn) as u64).wrapping_mul(self.read_w_zr(rm) as u64);
                    self.write_x_zr(rd, acc(self.read_x_zr(ra), prod));
                }
                (1, 6) => {
                    let prod = (self.read_x_zr(rn) as u128) * (self.read_x_zr(rm) as u128);
                    self.write_x_zr(rd, (prod >> 64) as u64);
                }
                _ => {
                    return Err(format!(
                        "Arm64VerifierVm: unsupported dp3 op at 0x{:X}: 0x{:08X}",
                        self.pc, inst
                    ));
                }
            }
            self.pc += 4;
            return Ok(None);
        }

        // 17b. Load/Store Exclusive & Load-Acquire/Store-Release (LDXR/LDAXR/STXR/STLXR/LDAR/STLR)
        if (inst & 0x3F00_0000) == 0x0800_0000 {
            let size_code = (inst >> 30) & 0x3;
            let byte_size = 1usize << size_code;
            let o2 = (inst >> 23) & 1;
            let is_load = ((inst >> 22) & 1) != 0;
            let o1 = (inst >> 21) & 1;
            let rs = ((inst >> 16) & 0x1F) as u8;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rt = (inst & 0x1F) as u8;
            if o1 != 0 {
                return Err(format!(
                    "Arm64VerifierVm: unsupported exclusive pair instruction 0x{:08X} at 0x{:X}",
                    inst, self.pc
                ));
            }
            let addr = self.read_x_sp(rn);
            match (o2, is_load) {
                (1, true) => {
                    let raw = self.mem_read(addr, byte_size)?;
                    if byte_size == 8 {
                        self.write_x_zr(rt, raw);
                    } else {
                        self.write_w_zr(rt, raw as u32);
                    }
                }
                (1, false) => {
                    let val = if byte_size == 8 {
                        self.read_x_zr(rt)
                    } else {
                        self.read_w_zr(rt) as u64
                    };
                    self.mem_write(addr, byte_size, val)?;
                }
                (0, true) => {
                    let raw = self.mem_read(addr, byte_size)?;
                    if byte_size == 8 {
                        self.write_x_zr(rt, raw);
                    } else {
                        self.write_w_zr(rt, raw as u32);
                    }
                    self.exclusive_addr = Some(addr);
                }
                (0, false) => {
                    if self.exclusive_addr == Some(addr) {
                        let val = if byte_size == 8 {
                            self.read_x_zr(rt)
                        } else {
                            self.read_w_zr(rt) as u64
                        };
                        self.mem_write(addr, byte_size, val)?;
                        self.write_w_zr(rs, 0);
                    } else {
                        self.exclusive_addr = None;
                        self.write_w_zr(rs, 1);
                    }
                }
                _ => unreachable!(),
            }
            self.pc += 4;
            return Ok(None);
        }

        // 18. Load/Store Pair: STP / LDP
        if (inst & 0x3E00_0000) == 0x2800_0000 {
            let opc = (inst >> 30) & 0x3;
            let mode = (inst >> 23) & 0x7;
            let is_load = ((inst >> 22) & 1) != 0;
            let rt2 = ((inst >> 10) & 0x1F) as u8;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rt = (inst & 0x1F) as u8;

            let scale: usize = if (opc & 2) != 0 { 8 } else { 4 };
            let offset = sign_extend(((inst >> 15) & 0x7F) as u64, 7) * (scale as i64);
            let base = self.read_x_sp(rn);
            let addr = match mode {
                1 => base,
                2 | 3 => (base as i64).wrapping_add(offset) as u64,
                _ => {
                    return Err(format!(
                        "Arm64VerifierVm: unsupported LDP/STP mode at 0x{:X}: 0x{:08X}",
                        self.pc, inst
                    ));
                }
            };

            if is_load {
                let v1 = self.mem_read(addr, scale)?;
                let v2 = self.mem_read(addr.wrapping_add(scale as u64), scale)?;
                if scale == 8 {
                    self.write_x_zr(rt, v1);
                    self.write_x_zr(rt2, v2);
                } else if opc == 1 {
                    self.write_x_zr(rt, (v1 as u32 as i32 as i64) as u64);
                    self.write_x_zr(rt2, (v2 as u32 as i32 as i64) as u64);
                } else {
                    self.write_w_zr(rt, v1 as u32);
                    self.write_w_zr(rt2, v2 as u32);
                }
            } else if scale == 8 {
                self.mem_write(addr, 8, self.read_x_zr(rt))?;
                self.mem_write(addr.wrapping_add(8), 8, self.read_x_zr(rt2))?;
            } else {
                self.mem_write(addr, 4, self.read_w_zr(rt) as u64)?;
                self.mem_write(addr.wrapping_add(4), 4, self.read_w_zr(rt2) as u64)?;
            }

            if mode == 1 || mode == 3 {
                self.write_x_sp(rn, (base as i64).wrapping_add(offset) as u64);
            }
            self.pc += 4;
            return Ok(None);
        }

        // 19. Load/Store Register (unsigned immediate, register offset, unscaled/pre/post imm9)
        if (inst & 0x3E00_0000) == 0x3800_0000 {
            let size_code = (inst >> 30) & 0x3;
            let byte_size = 1usize << size_code;
            let opc = (inst >> 22) & 0x3;
            let rn = ((inst >> 5) & 0x1F) as u8;
            let rt = (inst & 0x1F) as u8;

            let base = self.read_x_sp(rn);
            let mut writeback: Option<u64> = None;

            let addr = if ((inst >> 24) & 1) != 0 {
                base.wrapping_add((((inst >> 10) & 0x0FFF) as u64) * (byte_size as u64))
            } else if ((inst >> 21) & 1) != 0 && ((inst >> 10) & 0x3) == 0x2 {
                let rm = ((inst >> 16) & 0x1F) as u8;
                let shift = if ((inst >> 12) & 1) != 0 { size_code } else { 0 };
                base.wrapping_add(extend_reg_val(self.read_x_zr(rm), (inst >> 13) & 0x7, shift))
            } else {
                let simm = sign_extend(((inst >> 12) & 0x1FF) as u64, 9);
                let computed = (base as i64).wrapping_add(simm) as u64;
                match (inst >> 10) & 0x3 {
                    0 => computed,
                    1 => {
                        writeback = Some(computed);
                        base
                    }
                    3 => {
                        writeback = Some(computed);
                        computed
                    }
                    _ => {
                        return Err(format!(
                            "Arm64VerifierVm: invalid load/store mode at 0x{:X}: 0x{:08X}",
                            self.pc, inst
                        ));
                    }
                }
            };

            if opc == 0 {
                let val = if byte_size == 8 {
                    self.read_x_zr(rt)
                } else {
                    self.read_w_zr(rt) as u64
                };
                self.mem_write(addr, byte_size, val)?;
            } else {
                let raw = self.mem_read(addr, byte_size)?;
                match (size_code, opc) {
                    (0, 1) => self.write_w_zr(rt, (raw as u8) as u32),
                    (0, 2) => self.write_x_zr(rt, ((raw as i8) as i64) as u64),
                    (0, 3) => self.write_w_zr(rt, ((raw as i8) as i32) as u32),
                    (1, 1) => self.write_w_zr(rt, (raw as u16) as u32),
                    (1, 2) => self.write_x_zr(rt, ((raw as i16) as i64) as u64),
                    (1, 3) => self.write_w_zr(rt, ((raw as i16) as i32) as u32),
                    (2, 1) => self.write_w_zr(rt, raw as u32),
                    (2, 2) => self.write_x_zr(rt, ((raw as u32 as i32) as i64) as u64),
                    (3, 1) => self.write_x_zr(rt, raw),
                    _ => {
                        return Err(format!(
                            "Arm64VerifierVm: unsupported load opc ({},{}) at 0x{:X}",
                            size_code, opc, self.pc
                        ));
                    }
                }
            }

            if let Some(wb) = writeback {
                self.write_x_sp(rn, wb);
            }
            self.pc += 4;
            return Ok(None);
        }

        if super::verifier_fp::step_fp_inst(self, inst)? {
            return Ok(None);
        }

        Err(format!(
            "Arm64VerifierVm: unsupported instruction 0x{:08X} at byte offset 0x{:X}",
            inst, self.pc
        ))
    }
}

impl<'a> super::verifier_fp::FpVmHost for Arm64Cpu<'a> {
    fn pc(&self) -> usize {
        self.pc
    }
    fn advance_pc(&mut self) {
        self.pc += 4;
    }
    fn read_x_zr(&self, reg: u8) -> u64 {
        Arm64Cpu::read_x_zr(self, reg)
    }
    fn write_x_zr(&mut self, reg: u8, val: u64) {
        Arm64Cpu::write_x_zr(self, reg, val);
    }
    fn read_w_zr(&self, reg: u8) -> u32 {
        Arm64Cpu::read_w_zr(self, reg)
    }
    fn write_w_zr(&mut self, reg: u8, val: u32) {
        Arm64Cpu::write_w_zr(self, reg, val);
    }
    fn read_x_sp(&self, reg: u8) -> u64 {
        Arm64Cpu::read_x_sp(self, reg)
    }
    fn write_x_sp(&mut self, reg: u8, val: u64) {
        Arm64Cpu::write_x_sp(self, reg, val);
    }
    fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.n = n;
        self.z = z;
        self.c = c;
        self.v = v;
    }
    fn mem_read(&self, addr: u64, size: usize) -> Result<u64, String> {
        Arm64Cpu::mem_read(self, addr, size)
    }
    fn mem_write(&mut self, addr: u64, size: usize, val: u64) -> Result<(), String> {
        Arm64Cpu::mem_write(self, addr, size, val)
    }
    fn read_d_reg(&self, reg: u8) -> u64 {
        self.d[(reg & 0x1F) as usize]
    }
    fn write_d_reg(&mut self, reg: u8, val: u64) {
        self.d[(reg & 0x1F) as usize] = val;
    }
}

#[inline(always)]
fn read_le_uint(slice: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf[..slice.len()].copy_from_slice(slice);
    u64::from_le_bytes(buf)
}

#[inline(always)]
pub(super) fn sign_extend(val: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val << shift) as i64) >> shift
}

#[inline(always)]
fn shift_val_32(val: u32, shift_type: u32, amt: u32) -> u32 {
    let a = amt & 31;
    match shift_type & 3 {
        0 => val << a,
        1 => val >> a,
        2 => ((val as i32) >> a) as u32,
        _ => val.rotate_right(a),
    }
}

#[inline(always)]
fn shift_val_64(val: u64, shift_type: u32, amt: u32) -> u64 {
    let a = amt & 63;
    match shift_type & 3 {
        0 => val << a,
        1 => val >> a,
        2 => ((val as i64) >> a) as u64,
        _ => val.rotate_right(a),
    }
}

#[inline(always)]
pub(super) fn extend_reg_val(val: u64, option: u32, shift: u32) -> u64 {
    let ext = match option & 7 {
        0 => (val as u8) as u64,
        1 => (val as u16) as u64,
        2 => (val as u32) as u64,
        3 => val,
        4 => ((val as i8) as i64) as u64,
        5 => ((val as i16) as i64) as u64,
        6 => ((val as i32) as i64) as u64,
        _ => val,
    };
    ext << shift.min(4)
}

fn decode_logical_imm(n: u32, imms: u32, immr: u32, width: u32) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    if esize > width {
        return None;
    }
    let levels = esize - 1;
    let s = imms & levels;
    if s == levels {
        return None;
    }
    let r = immr & levels;
    let welem: u64 = if s + 1 == 64 { u64::MAX } else { (1u64 << (s + 1)) - 1 };
    let rotated = if esize == 64 {
        welem.rotate_right(r)
    } else {
        let mask = (1u64 << esize) - 1;
        let r_mod = r % esize;
        ((welem >> r_mod) | (welem << (esize - r_mod))) & mask
    };
    let mut pattern = rotated;
    let mut cur = esize;
    while cur < width {
        pattern |= pattern << cur;
        cur *= 2;
    }
    Some(if width == 32 { pattern & 0xFFFF_FFFF } else { pattern })
}

/// Execution report from `Arm64VerifierVm::execute_with_report`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Arm64ExecReport {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub live_mmap_allocs: usize,
}

/// Cross-platform in-memory AArch64 machine-code verifier VM.
pub struct Arm64VerifierVm;

impl Arm64VerifierVm {
    pub fn execute_at(
        code: &[u8],
        entry_byte_offset: usize,
        arg0: i32,
        arg1: i32,
    ) -> Result<i32, String> {
        Self::execute_with_stdout(code, entry_byte_offset, arg0, arg1).map(|(ret, _)| ret)
    }

    pub fn execute_with_stdout(
        code: &[u8],
        entry_byte_offset: usize,
        arg0: i32,
        arg1: i32,
    ) -> Result<(i32, String), String> {
        let rep = Self::execute_with_report(code, entry_byte_offset, arg0, arg1, &[])?;
        Ok((rep.exit_code, rep.stdout))
    }

    pub fn execute_with_report(
        code: &[u8],
        entry_byte_offset: usize,
        arg0: i32,
        arg1: i32,
        cli_args: &[String],
    ) -> Result<Arm64ExecReport, String> {
        if entry_byte_offset % 4 != 0 || entry_byte_offset >= code.len() {
            return Err(format!(
                "Arm64VerifierVm: invalid entry offset {} (code len={})",
                entry_byte_offset,
                code.len()
            ));
        }
        Arm64Cpu::new(code, entry_byte_offset, arg0, arg1, cli_args).run()
    }
}
