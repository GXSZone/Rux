//! Modular Rux `std` shard: `os_ext` (`std::path::{Path, PathBuf}`).

mod os_probe {
    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileAttributesW(lp_file_name: *const u16) -> u32;
    }

    #[cfg(unix)]
    #[link(name = "c")]
    extern "C" {
        fn stat(pathname: *const u8, statbuf: *mut u8) -> i32;
    }

    #[cfg(windows)]
    fn encode_wpath(s: &str) -> Vec<u8> {
        let mut buf: Vec<u8> = Vec::with_capacity(s.len() * 2usize + 2usize);
        let bytes = s.as_bytes();
        let mut i: usize = 0usize;
        while i < bytes.len() {
            let b: u8 = bytes[i];
            if b < 128u8 {
                buf.push(b);
                buf.push(0u8);
                i += 1usize;
            } else {
                buf.push(63u8);
                buf.push(0u8);
                i += 1usize;
            }
        }
        buf.push(0u8);
        buf.push(0u8);
        buf
    }

    #[cfg(windows)]
    pub fn probe_path_kind(path: &str) -> i32 {
        let wbuf: Vec<u8> = encode_wpath(path);
        let attrs: u32 = unsafe { GetFileAttributesW(wbuf.as_ptr() as *const u16) };
        if attrs == 0xFFFFFFFFu32 {
            return 0;
        }
        if (attrs & 16u32) != 0u32 {
            2
        } else {
            1
        }
    }

    #[cfg(unix)]
    pub fn probe_path_kind(path: &str) -> i32 {
        let mut cbuf: Vec<u8> = Vec::with_capacity(path.len() + 1usize);
        let bytes = path.as_bytes();
        let mut i: usize = 0usize;
        while i < bytes.len() {
            cbuf.push(bytes[i]);
            i += 1usize;
        }
        cbuf.push(0u8);
        let mut st_buf: [u8; 144] = [0u8; 144];
        let rc: i32 = unsafe { stat(cbuf.as_ptr(), st_buf.as_mut_ptr()) };
        if rc != 0 {
            return 0;
        }
        let mode: u32 = (st_buf[24] as u32)
            | ((st_buf[25] as u32) << 8u32)
            | ((st_buf[26] as u32) << 16u32)
            | ((st_buf[27] as u32) << 24u32);
        if (mode & 0xF000u32) == 0x4000u32 {
            2
        } else {
            1
        }
    }
}

pub mod std {
    pub mod path {
        pub struct Path {
            pub inner: String,
        }

        pub struct PathBuf {
            pub inner: String,
        }

        fn is_sep(b: u8) -> bool {
            b == 47u8 || b == 92u8
        }

        fn is_abs_bytes(bytes: &[u8]) -> bool {
            if bytes.len() == 0usize {
                return false;
            }
            if is_sep(bytes[0]) {
                return true;
            }
            bytes.len() >= 2usize && bytes[1] == 58u8
        }

        #[cfg(windows)]
        fn sep_byte() -> u8 { 92u8 }

        #[cfg(unix)]
        fn sep_byte() -> u8 { 47u8 }

        fn join_path_strings(base: &str, extra: &str) -> String {
            let eb = extra.as_bytes();
            if is_abs_bytes(eb) || base.len() == 0usize {
                return String::from(extra);
            }
            let bb = base.as_bytes();
            let mut out: String = String::from(base);
            if eb.len() == 0usize {
                return out;
            }
            let last: u8 = bb[bb.len() - 1usize];
            if !is_sep(last) {
                out.push_byte(sep_byte());
            }
            out.push_str(extra);
            out
        }

        fn slice_str_range(s: &str, start: usize, end: usize) -> &str {
            &s[start..end]
        }

        fn find_last_sep(bytes: &[u8], limit: usize) -> usize {
            let mut i: usize = limit;
            while i > 0usize {
                let idx: usize = i - 1usize;
                if is_sep(bytes[idx]) {
                    return idx + 1usize;
                }
                i -= 1usize;
            }
            0usize
        }

        fn trim_trailing_seps(bytes: &[u8]) -> usize {
            let mut end: usize = bytes.len();
            while end > 1usize && is_sep(bytes[end - 1usize]) {
                if end == 3usize && bytes[1] == 58u8 {
                    break;
                }
                end -= 1usize;
            }
            end
        }

        fn parent_end(bytes: &[u8]) -> Option<usize> {
            let end: usize = trim_trailing_seps(bytes);
            if end == 0usize {
                return None;
            }
            let sep_pos: usize = find_last_sep(bytes, end);
            if sep_pos == 0usize {
                if end > 0usize {
                    return Some(0usize);
                }
                return None;
            }
            let mut pend: usize = sep_pos - 1usize;
            if pend == 0usize {
                return Some(1usize);
            }
            if pend == 2usize && bytes[1] == 58u8 {
                return Some(3usize);
            }
            while pend > 1usize && is_sep(bytes[pend - 1usize]) {
                pend -= 1usize;
            }
            Some(pend)
        }

        fn file_name_bounds(bytes: &[u8]) -> Option<(usize, usize)> {
            let end: usize = trim_trailing_seps(bytes);
            if end == 0usize {
                return None;
            }
            if end == 1usize && is_sep(bytes[0]) {
                return None;
            }
            if end == 3usize && bytes[1] == 58u8 && is_sep(bytes[2]) {
                return None;
            }
            let start: usize = find_last_sep(bytes, end);
            if start >= end {
                return None;
            }
            Some((start, end))
        }

        fn slice_file_name(s: &str) -> Option<&str> {
            match file_name_bounds(s.as_bytes()) {
                Option::Some(bounds) => Some(slice_str_range(s, bounds.0, bounds.1)),
                Option::None => None,
            }
        }

        fn slice_file_stem(s: &str) -> Option<&str> {
            let bytes = s.as_bytes();
            match file_name_bounds(bytes) {
                Option::Some(bounds) => {
                    let st: usize = bounds.0;
                    let en: usize = bounds.1;
                    let mut i: usize = en;
                    while i > st + 1usize {
                        let idx: usize = i - 1usize;
                        if bytes[idx] == 46u8 {
                            return Some(slice_str_range(s, st, idx));
                        }
                        i -= 1usize;
                    }
                    Some(slice_str_range(s, st, en))
                }
                Option::None => None,
            }
        }

        fn slice_extension(s: &str) -> Option<&str> {
            let bytes = s.as_bytes();
            match file_name_bounds(bytes) {
                Option::Some(bounds) => {
                    let st: usize = bounds.0;
                    let en: usize = bounds.1;
                    let mut i: usize = en;
                    while i > st + 1usize {
                        let idx: usize = i - 1usize;
                        if bytes[idx] == 46u8 {
                            return Some(slice_str_range(s, idx + 1usize, en));
                        }
                        i -= 1usize;
                    }
                    None
                }
                Option::None => None,
            }
        }

        impl Path {
            #[inline]
            pub fn new(s: &str) -> Path {
                Path { inner: String::from(s) }
            }

            #[inline]
            pub fn as_str(&self) -> &str {
                self.inner.as_str()
            }

            #[inline]
            pub fn to_str(&self) -> Option<&str> {
                Some(self.inner.as_str())
            }

            #[inline]
            pub fn display(&self) -> &str {
                self.inner.as_str()
            }

            #[inline]
            pub fn to_path_buf(&self) -> PathBuf {
                PathBuf { inner: String::from(self.inner.as_str()) }
            }

            #[inline]
            pub fn join(&self, path: &str) -> PathBuf {
                PathBuf { inner: join_path_strings(self.inner.as_str(), path) }
            }

            pub fn parent(&self) -> Option<PathBuf> {
                let bytes = self.inner.as_bytes();
                match parent_end(bytes) {
                    Option::Some(pend) => {
                        let s: &str = slice_str_range(self.inner.as_str(), 0usize, pend);
                        Some(PathBuf { inner: String::from(s) })
                    }
                    Option::None => None,
                }
            }

            pub fn file_name(&self) -> Option<&str> {
                slice_file_name(self.inner.as_str())
            }

            pub fn file_stem(&self) -> Option<&str> {
                slice_file_stem(self.inner.as_str())
            }

            pub fn extension(&self) -> Option<&str> {
                slice_extension(self.inner.as_str())
            }

            #[inline]
            pub fn exists(&self) -> bool {
                crate::os_probe::probe_path_kind(self.inner.as_str()) != 0
            }

            #[inline]
            pub fn is_dir(&self) -> bool {
                crate::os_probe::probe_path_kind(self.inner.as_str()) == 2
            }

            #[inline]
            pub fn is_file(&self) -> bool {
                crate::os_probe::probe_path_kind(self.inner.as_str()) == 1
            }
        }

        impl PathBuf {
            #[inline]
            pub fn new() -> PathBuf {
                PathBuf { inner: String::new() }
            }

            #[inline]
            pub fn from(s: &str) -> PathBuf {
                PathBuf { inner: String::from(s) }
            }

            #[inline]
            pub fn push(&mut self, path: &str) {
                self.inner = join_path_strings(self.inner.as_str(), path);
            }

            #[inline]
            pub fn join(&self, path: &str) -> PathBuf {
                PathBuf { inner: join_path_strings(self.inner.as_str(), path) }
            }

            pub fn pop(&mut self) -> bool {
                let bytes = self.inner.as_bytes();
                match parent_end(bytes) {
                    Option::Some(pend) => {
                        let s: &str = slice_str_range(self.inner.as_str(), 0usize, pend);
                        self.inner = String::from(s);
                        true
                    }
                    Option::None => false,
                }
            }

            #[inline]
            pub fn as_path(&self) -> Path {
                Path { inner: String::from(self.inner.as_str()) }
            }

            #[inline]
            pub fn as_str(&self) -> &str {
                self.inner.as_str()
            }

            #[inline]
            pub fn to_str(&self) -> Option<&str> {
                Some(self.inner.as_str())
            }

            #[inline]
            pub fn display(&self) -> &str {
                self.inner.as_str()
            }

            #[inline]
            pub fn into_string(self) -> String {
                self.inner
            }

            #[inline]
            pub fn parent(&self) -> Option<PathBuf> {
                self.as_path().parent()
            }

            #[inline]
            pub fn file_name(&self) -> Option<&str> {
                slice_file_name(self.inner.as_str())
            }

            #[inline]
            pub fn file_stem(&self) -> Option<&str> {
                slice_file_stem(self.inner.as_str())
            }

            #[inline]
            pub fn extension(&self) -> Option<&str> {
                slice_extension(self.inner.as_str())
            }

            #[inline]
            pub fn exists(&self) -> bool {
                crate::os_probe::probe_path_kind(self.inner.as_str()) != 0
            }

            #[inline]
            pub fn is_dir(&self) -> bool {
                crate::os_probe::probe_path_kind(self.inner.as_str()) == 2
            }

            #[inline]
            pub fn is_file(&self) -> bool {
                crate::os_probe::probe_path_kind(self.inner.as_str()) == 1
            }
        }
    }
}
