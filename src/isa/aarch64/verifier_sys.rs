//! Syscall simulation (`SVC`) and instruction-decoding helpers for `Arm64VerifierVm`.

use std::collections::HashMap;

pub(super) const VM_MMAP_BASE: u64 = 0x5000_0000;
pub(super) const VM_MMAP_INIT_SIZE: usize = 64 * 1024;
const VM_MMAP_MAX_SIZE: usize = 16 * 1024 * 1024;

struct VmOpenFile {
    data: Vec<u8>,
    pos: usize,
}

/// Memory access contract implemented by `Arm64VerifierVm` memory for syscall handlers.
pub(super) trait SysVmMem {
    fn mem_read(&self, addr: u64, size: usize) -> Result<u64, String>;
    fn mem_write(&mut self, addr: u64, size: usize, val: u64) -> Result<(), String>;
    fn mmap_arena_mut(&mut self) -> &mut Vec<u8>;
}

/// Encapsulated syscall, file-descriptor, and mmap-arena metadata state for `Arm64VerifierVm`.
pub(super) struct VmSysState<'a> {
    mmap_cursor: usize,
    mmap_free_blocks: Vec<(usize, usize)>,
    mmap_live: HashMap<u64, usize>,
    fds: HashMap<i64, VmOpenFile>,
    next_fd: i64,
    cli_args: &'a [String],
    stdout: String,
    stderr: String,
}

impl<'a> VmSysState<'a> {
    pub(super) fn new(cli_args: &'a [String]) -> Self {
        Self {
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

    pub(super) fn into_report_parts(self) -> (String, String, usize) {
        (self.stdout, self.stderr, self.mmap_live.len())
    }

    fn alloc_fd(&mut self, data: Vec<u8>) -> i64 {
        let fd = self.next_fd;
        self.next_fd += 1;
        self.fds.insert(fd, VmOpenFile { data, pos: 0 });
        fd
    }

    fn read_c_string<M: SysVmMem>(mem: &M, addr: u64) -> Result<String, String> {
        let mut bytes = Vec::new();
        for i in 0..4096u64 {
            let b = mem.mem_read(addr.wrapping_add(i), 1)? as u8;
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn write_bytes<M: SysVmMem>(mem: &mut M, addr: u64, data: &[u8]) -> Result<(), String> {
        for (i, &b) in data.iter().enumerate() {
            mem.mem_write(addr.wrapping_add(i as u64), 1, b as u64)?;
        }
        Ok(())
    }

    fn set_errno(x: &mut [u64; 31], c_flag: &mut bool, is_darwin: bool, darwin_err: u64, linux_neg: i64) {
        if is_darwin {
            x[0] = darwin_err;
            *c_flag = true;
        } else {
            x[0] = linux_neg as u64;
        }
    }

    /// Simulates a Linux AArch64 or Darwin ARM64 `SVC` system call.
    pub(super) fn step_svc<M: SysVmMem>(
        &mut self,
        mem: &mut M,
        x: &mut [u64; 31],
        c_flag: &mut bool,
        pc: &mut usize,
        svc_imm16: u16,
    ) -> Result<Option<i32>, String> {
        let (x8, x16) = (x[8], x[16]);
        let is_darwin = svc_imm16 == 0x80 || (x8 == 0 && x16 != 0);

        // Linux `exit` (93) or macOS `exit` (1 / 0x2000001).
        if (!is_darwin && x8 == 93) || (is_darwin && (x16 == 1 || x16 == 0x2000_001)) {
            return Ok(Some(x[0] as i32));
        }

        // Linux `write` (64) or macOS `write` (4 / 0x2000004) targeting stdout (1) or stderr (2).
        if ((!is_darwin && x8 == 64) || (is_darwin && (x16 == 4 || x16 == 0x2000_004)))
            && (x[0] == 1 || x[0] == 2)
        {
            let (fd, buf, len) = (x[0], x[1], x[2] as usize);
            let mut raw = Vec::with_capacity(len);
            for i in 0..len {
                raw.push(mem.mem_read(buf.wrapping_add(i as u64), 1)? as u8);
            }
            let text = String::from_utf8_lossy(&raw);
            if fd == 1 {
                self.stdout.push_str(&text);
            } else {
                self.stderr.push_str(&text);
            }
            x[0] = x[2];
            *c_flag = false;
            *pc += 4;
            return Ok(None);
        }

        // Linux `openat` (56).
        if !is_darwin && x8 == 56 {
            let path = Self::read_c_string(mem, x[1])?;
            if path == "/proc/self/cmdline" {
                let mut data = Vec::new();
                for arg in self.cli_args {
                    data.extend_from_slice(arg.as_bytes());
                    data.push(0);
                }
                x[0] = self.alloc_fd(data) as u64;
            } else if let Ok(data) = std::fs::read(&path) {
                x[0] = self.alloc_fd(data) as u64;
            } else {
                x[0] = (-2i64) as u64; // -ENOENT
            }
            *c_flag = false;
            *pc += 4;
            return Ok(None);
        }

        // macOS `open` (5 / 0x2000005).
        if is_darwin && (x16 == 5 || x16 == 0x2000_005) {
            let path = Self::read_c_string(mem, x[0])?;
            if let Ok(data) = std::fs::read(&path) {
                x[0] = self.alloc_fd(data) as u64;
                *c_flag = false;
            } else {
                x[0] = 2; // ENOENT
                *c_flag = true;
            }
            *pc += 4;
            return Ok(None);
        }

        // Linux `read` (63) or macOS `read` (3 / 0x2000003).
        if (!is_darwin && x8 == 63) || (is_darwin && (x16 == 3 || x16 == 0x2000_003)) {
            let fd = x[0] as i64;
            let (buf, count) = (x[1], x[2] as usize);
            if let Some(f) = self.fds.get(&fd) {
                let avail = f.data.len().saturating_sub(f.pos);
                let n = avail.min(count);
                let chunk = f.data[f.pos..f.pos + n].to_vec();
                Self::write_bytes(mem, buf, &chunk)?;
                if let Some(f_mut) = self.fds.get_mut(&fd) {
                    f_mut.pos += n;
                }
                x[0] = n as u64;
                *c_flag = false;
            } else {
                Self::set_errno(x, c_flag, is_darwin, 9, -9); // EBADF
            }
            *pc += 4;
            return Ok(None);
        }

        // Linux `pread64` (67) or macOS `pread` (153 / 0x2000099).
        if (!is_darwin && x8 == 67) || (is_darwin && (x16 == 153 || x16 == 0x2000_099)) {
            let fd = x[0] as i64;
            let (buf, count, off) = (x[1], x[2] as usize, x[3] as usize);
            if let Some(f) = self.fds.get(&fd) {
                let avail = f.data.len().saturating_sub(off);
                let n = avail.min(count);
                let chunk = f.data[off..off + n].to_vec();
                Self::write_bytes(mem, buf, &chunk)?;
                x[0] = n as u64;
                *c_flag = false;
            } else {
                Self::set_errno(x, c_flag, is_darwin, 9, -9);
            }
            *pc += 4;
            return Ok(None);
        }

        // Linux `lseek` (62) or macOS `lseek` (199 / 0x20000C7).
        if (!is_darwin && x8 == 62) || (is_darwin && (x16 == 199 || x16 == 0x2000_0C7)) {
            let fd = x[0] as i64;
            let off = x[1] as i64;
            let whence = x[2] as i32;
            if let Some(f) = self.fds.get_mut(&fd) {
                let base = match whence {
                    0 => 0i64,
                    1 => f.pos as i64,
                    2 => f.data.len() as i64,
                    _ => -1i64,
                };
                let new_pos = base.saturating_add(off);
                if base < 0 || new_pos < 0 {
                    Self::set_errno(x, c_flag, is_darwin, 22, -22); // EINVAL
                } else {
                    f.pos = new_pos as usize;
                    x[0] = new_pos as u64;
                    *c_flag = false;
                }
            } else {
                Self::set_errno(x, c_flag, is_darwin, 9, -9);
            }
            *pc += 4;
            return Ok(None);
        }

        // Linux `close` (57) or macOS `close` (6 / 0x2000006).
        if (!is_darwin && x8 == 57) || (is_darwin && (x16 == 6 || x16 == 0x2000_006)) {
            let fd = x[0] as i64;
            self.fds.remove(&fd);
            x[0] = 0;
            *c_flag = false;
            *pc += 4;
            return Ok(None);
        }

        // Linux `getpid` (172) or macOS `getpid` (20 / 0x2000014).
        if (!is_darwin && x8 == 172) || (is_darwin && (x16 == 20 || x16 == 0x2000_014)) {
            x[0] = 1000;
            *c_flag = false;
            *pc += 4;
            return Ok(None);
        }

        // macOS `__sysctl` (202 / 0x20000CA): supports `CTL_KERN(1), KERN_PROCARGS2(49)`.
        if is_darwin && (x16 == 202 || x16 == 0x2000_0CA) {
            let (mib_ptr, mib_len, oldp, oldlenp) = (x[0], x[1] as usize, x[2], x[3]);
            if mib_len >= 2 {
                let mib0 = mem.mem_read(mib_ptr, 4)? as u32;
                let mib1 = mem.mem_read(mib_ptr.wrapping_add(4), 4)? as u32;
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
                            mem.mem_write(oldlenp, 8, buf.len() as u64)?;
                        }
                        x[0] = 0;
                        *c_flag = false;
                    } else {
                        let cap = if oldlenp != 0 {
                            mem.mem_read(oldlenp, 8)? as usize
                        } else {
                            0
                        };
                        if cap < buf.len() {
                            x[0] = 12; // ENOMEM
                            *c_flag = true;
                        } else {
                            Self::write_bytes(mem, oldp, &buf)?;
                            if oldlenp != 0 {
                                mem.mem_write(oldlenp, 8, buf.len() as u64)?;
                            }
                            x[0] = 0;
                            *c_flag = false;
                        }
                    }
                    *pc += 4;
                    return Ok(None);
                }
            }
            x[0] = 22; // EINVAL
            *c_flag = true;
            *pc += 4;
            return Ok(None);
        }

        // Anonymous `mmap` (`222` on Linux AArch64, `197` / `0x20000C5` on macOS ARM64).
        if (!is_darwin && x8 == 222) || (is_darwin && (x16 == 197 || x16 == 0x2000_0C5)) {
            let req = ((x[1] as usize).max(4096) + 4095) & !4095;
            let mut offset = None;
            let arena = mem.mmap_arena_mut();
            for i in 0..self.mmap_free_blocks.len() {
                let (b_off, b_len) = self.mmap_free_blocks[i];
                if b_len >= req {
                    self.mmap_free_blocks.swap_remove(i);
                    if b_len > req {
                        self.mmap_free_blocks.push((b_off + req, b_len - req));
                    }
                    arena[b_off..b_off + req].fill(0);
                    offset = Some(b_off);
                    break;
                }
            }
            let offset = match offset {
                Some(off) => off,
                None => {
                    let off = self.mmap_cursor;
                    let end = off.saturating_add(req).min(VM_MMAP_MAX_SIZE);
                    if end > arena.len() {
                        arena.resize(end, 0);
                    }
                    self.mmap_cursor = end;
                    off
                }
            };
            let addr = VM_MMAP_BASE + offset as u64;
            self.mmap_live.insert(addr, req);
            x[0] = addr;
            *c_flag = false;
            *pc += 4;
            return Ok(None);
        }

        // `munmap` (`215` on Linux AArch64, `73` / `0x2000049` on macOS ARM64).
        if (!is_darwin && x8 == 215) || (is_darwin && (x16 == 73 || x16 == 0x2000_049)) {
            let addr = x[0];
            let len = ((x[1] as usize).max(4096) + 4095) & !4095;
            self.mmap_live.remove(&addr);
            if addr >= VM_MMAP_BASE {
                let arena = mem.mmap_arena_mut();
                let off = (addr - VM_MMAP_BASE) as usize;
                let end = off.saturating_add(len).min(arena.len());
                if end > off {
                    arena[off..end].fill(0);
                    if end == self.mmap_cursor {
                        self.mmap_cursor = off;
                    } else {
                        self.mmap_free_blocks.push((off, end - off));
                    }
                }
            }
            x[0] = 0;
            *c_flag = false;
            *pc += 4;
            return Ok(None);
        }

        *pc += 4;
        Ok(None)
    }
}

#[inline(always)]
pub(super) fn read_le_uint(slice: &[u8]) -> u64 {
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
pub(super) fn shift_val_32(val: u32, shift_type: u32, amt: u32) -> u32 {
    let a = amt & 31;
    match shift_type & 3 {
        0 => val << a,
        1 => val >> a,
        2 => ((val as i32) >> a) as u32,
        _ => val.rotate_right(a),
    }
}

#[inline(always)]
pub(super) fn shift_val_64(val: u64, shift_type: u32, amt: u32) -> u64 {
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

pub(super) fn decode_logical_imm(n: u32, imms: u32, immr: u32, width: u32) -> Option<u64> {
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
