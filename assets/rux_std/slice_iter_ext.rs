//! Modular Rux `std` shard: `slice_iter_ext`
//! (`str::{lines, split, strip_prefix, contains, replace, chars}`,
//!  `slice::{sort, sort_by_key, split, windows, chunks, binary_search}`,
//!  `iter::{Iter, Enumerate, Zip, collect_result}`).

pub mod std {
    pub mod str {
        pub fn contains(s: &str, pat: &str) -> bool {
            let sb = s.as_bytes();
            let pb = pat.as_bytes();
            if pb.len() == 0usize {
                return true;
            }
            if pb.len() > sb.len() {
                return false;
            }
            let limit: usize = sb.len() - pb.len();
            let mut i: usize = 0usize;
            while i <= limit {
                let mut ok: bool = true;
                let mut j: usize = 0usize;
                while j < pb.len() {
                    if sb[i + j] != pb[j] {
                        ok = false;
                        break;
                    }
                    j += 1usize;
                }
                if ok {
                    return true;
                }
                i += 1usize;
            }
            false
        }

        pub fn strip_prefix(s: &str, pat: &str) -> Option<&str> {
            let sb = s.as_bytes();
            let pb = pat.as_bytes();
            if pb.len() > sb.len() {
                return None;
            }
            let mut i: usize = 0usize;
            while i < pb.len() {
                if sb[i] != pb[i] {
                    return None;
                }
                i += 1usize;
            }
            Some(&s[pb.len()..sb.len()])
        }

        pub fn strip_suffix(s: &str, pat: &str) -> Option<&str> {
            let sb = s.as_bytes();
            let pb = pat.as_bytes();
            if pb.len() > sb.len() {
                return None;
            }
            let off: usize = sb.len() - pb.len();
            let mut i: usize = 0usize;
            while i < pb.len() {
                if sb[off + i] != pb[i] {
                    return None;
                }
                i += 1usize;
            }
            Some(&s[0usize..off])
        }

        pub fn lines(s: &str) -> Vec<String> {
            let mut out: Vec<String> = Vec::new();
            let sb = s.as_bytes();
            let n: usize = sb.len();
            if n == 0usize {
                return out;
            }
            let mut start: usize = 0usize;
            let mut i: usize = 0usize;
            while i < n {
                if sb[i] == 10u8 {
                    let mut end: usize = i;
                    if end > start && sb[end - 1usize] == 13u8 {
                        end -= 1usize;
                    }
                    out.push(String::from(&s[start..end]));
                    start = i + 1usize;
                }
                i += 1usize;
            }
            if start < n {
                let mut end: usize = n;
                if end > start && sb[end - 1usize] == 13u8 {
                    end -= 1usize;
                }
                out.push(String::from(&s[start..end]));
            }
            out
        }

        pub fn split(s: &str, pat: &str) -> Vec<String> {
            let mut out: Vec<String> = Vec::new();
            let sb = s.as_bytes();
            let pb = pat.as_bytes();
            let n: usize = sb.len();
            let m: usize = pb.len();
            if m == 0usize {
                out.push(String::new());
                let mut k: usize = 0usize;
                while k < n {
                    out.push(String::from(&s[k..k + 1usize]));
                    k += 1usize;
                }
                out.push(String::new());
                return out;
            }
            let mut start: usize = 0usize;
            let mut i: usize = 0usize;
            while i + m <= n {
                let mut matched: bool = true;
                let mut j: usize = 0usize;
                while j < m {
                    if sb[i + j] != pb[j] {
                        matched = false;
                        break;
                    }
                    j += 1usize;
                }
                if matched {
                    out.push(String::from(&s[start..i]));
                    i += m;
                    start = i;
                } else {
                    i += 1usize;
                }
            }
            out.push(String::from(&s[start..n]));
            out
        }

        pub fn replace(s: &str, from: &str, to: &str) -> String {
            let sb = s.as_bytes();
            let fb = from.as_bytes();
            let n: usize = sb.len();
            let m: usize = fb.len();
            let mut out: String = String::new();
            if m == 0usize {
                out.push_str(to);
                let mut k: usize = 0usize;
                while k < n {
                    out.push_byte(sb[k]);
                    out.push_str(to);
                    k += 1usize;
                }
                return out;
            }
            let mut i: usize = 0usize;
            while i < n {
                if i + m <= n {
                    let mut matched: bool = true;
                    let mut j: usize = 0usize;
                    while j < m {
                        if sb[i + j] != fb[j] {
                            matched = false;
                            break;
                        }
                        j += 1usize;
                    }
                    if matched {
                        out.push_str(to);
                        i += m;
                        continue;
                    }
                }
                out.push_byte(sb[i]);
                i += 1usize;
            }
            out
        }

        pub fn chars(s: &str) -> Vec<char> {
            let mut out: Vec<char> = Vec::new();
            let sb = s.as_bytes();
            let n: usize = sb.len();
            let mut i: usize = 0usize;
            while i < n {
                let b0: u32 = sb[i] as u32;
                let mut cp: u32 = b0;
                if b0 < 0x80u32 {
                    i += 1usize;
                } else if (b0 & 0xE0u32) == 0xC0u32 && i + 1usize < n {
                    cp = ((b0 & 0x1Fu32) << 6u32) | ((sb[i + 1usize] as u32) & 0x3Fu32);
                    i += 2usize;
                } else if (b0 & 0xF0u32) == 0xE0u32 && i + 2usize < n {
                    cp = ((b0 & 0x0Fu32) << 12u32)
                        | (((sb[i + 1usize] as u32) & 0x3Fu32) << 6u32)
                        | ((sb[i + 2usize] as u32) & 0x3Fu32);
                    i += 3usize;
                } else if (b0 & 0xF8u32) == 0xF0u32 && i + 3usize < n {
                    cp = ((b0 & 0x07u32) << 18u32)
                        | (((sb[i + 1usize] as u32) & 0x3Fu32) << 12u32)
                        | (((sb[i + 2usize] as u32) & 0x3Fu32) << 6u32)
                        | ((sb[i + 3usize] as u32) & 0x3Fu32);
                    i += 4usize;
                } else {
                    cp = 0xFFFDu32;
                    i += 1usize;
                }
                out.push(cp as char);
            }
            out
        }
    }

    pub mod slice {
        pub fn sort<T>(v: &mut Vec<T>) {
            let n: usize = v.len();
            let ptr: *mut T = v.as_mut_ptr();
            let mut i: usize = 1usize;
            while i < n {
                let mut j: usize = i;
                while j > 0usize {
                    let prev: T = unsafe { core::ptr::read(ptr.add(j - 1usize) as *const T) };
                    let cur: T = unsafe { core::ptr::read(ptr.add(j) as *const T) };
                    if cur < prev {
                        unsafe {
                            core::ptr::write(ptr.add(j - 1usize), cur);
                            core::ptr::write(ptr.add(j), prev);
                        }
                        j -= 1usize;
                    } else {
                        break;
                    }
                }
                i += 1usize;
            }
        }

        pub fn sort_by_key<T, K, F>(v: &mut Vec<T>, mut f: F) {
            let n: usize = v.len();
            let ptr: *mut T = v.as_mut_ptr();
            let mut i: usize = 1usize;
            while i < n {
                let mut j: usize = i;
                while j > 0usize {
                    let prev: T = unsafe { core::ptr::read(ptr.add(j - 1usize) as *const T) };
                    let cur: T = unsafe { core::ptr::read(ptr.add(j) as *const T) };
                    let kp: K = f(&prev);
                    let kc: K = f(&cur);
                    if kc < kp {
                        unsafe {
                            core::ptr::write(ptr.add(j - 1usize), cur);
                            core::ptr::write(ptr.add(j), prev);
                        }
                        j -= 1usize;
                    } else {
                        break;
                    }
                }
                i += 1usize;
            }
        }

        pub fn binary_search<T>(v: &Vec<T>, x: &T) -> Result<usize, usize> {
            let mut lo: usize = 0usize;
            let mut hi: usize = v.len();
            let ptr: *const T = v.as_ptr();
            while lo < hi {
                let mid: usize = lo + (hi - lo) / 2usize;
                let mv: T = unsafe { core::ptr::read(ptr.add(mid)) };
                if mv == *x {
                    return Ok(mid);
                }
                if mv < *x {
                    lo = mid + 1usize;
                } else {
                    hi = mid;
                }
            }
            Err(lo)
        }

        pub fn windows<T>(v: &Vec<T>, size: usize) -> Vec<Vec<T>> {
            let mut out: Vec<Vec<T>> = Vec::new();
            if size == 0usize || size > v.len() {
                return out;
            }
            let limit: usize = v.len() - size;
            let ptr: *const T = v.as_ptr();
            let mut i: usize = 0usize;
            while i <= limit {
                let mut win: Vec<T> = Vec::with_capacity(size);
                let mut j: usize = 0usize;
                while j < size {
                    let item: T = unsafe { core::ptr::read(ptr.add(i + j)) };
                    win.push(item);
                    j += 1usize;
                }
                out.push(win);
                i += 1usize;
            }
            out
        }

        pub fn chunks<T>(v: &Vec<T>, size: usize) -> Vec<Vec<T>> {
            let mut out: Vec<Vec<T>> = Vec::new();
            if size == 0usize {
                return out;
            }
            let n: usize = v.len();
            let ptr: *const T = v.as_ptr();
            let mut i: usize = 0usize;
            while i < n {
                let mut end: usize = i + size;
                if end > n {
                    end = n;
                }
                let mut ch: Vec<T> = Vec::with_capacity(end - i);
                let mut j: usize = i;
                while j < end {
                    let item: T = unsafe { core::ptr::read(ptr.add(j)) };
                    ch.push(item);
                    j += 1usize;
                }
                out.push(ch);
                i = end;
            }
            out
        }

        pub fn split<T, F>(v: &Vec<T>, mut pred: F) -> Vec<Vec<T>> {
            let mut out: Vec<Vec<T>> = Vec::new();
            let n: usize = v.len();
            let ptr: *const T = v.as_ptr();
            let mut cur: Vec<T> = Vec::new();
            let mut i: usize = 0usize;
            while i < n {
                let item: T = unsafe { core::ptr::read(ptr.add(i)) };
                if pred(&item) {
                    out.push(cur);
                    cur = Vec::new();
                } else {
                    cur.push(item);
                }
                i += 1usize;
            }
            out.push(cur);
            out
        }
    }

    pub mod iter {
        pub struct Iter<T> {
            pub ptr: *const T,
            pub idx: usize,
            pub len: usize,
        }

        pub struct Enumerate<T> {
            pub ptr: *const T,
            pub idx: usize,
            pub len: usize,
        }

        pub struct Zip<A, B> {
            pub a_ptr: *const A,
            pub a_len: usize,
            pub b_ptr: *const B,
            pub b_len: usize,
            pub idx: usize,
        }

        impl<T> Iter<T> {
            #[inline]
            pub fn new(v: &Vec<T>) -> Iter<T> {
                Iter::<T> { ptr: v.as_ptr(), idx: 0usize, len: v.len() }
            }

            pub fn next(&mut self) -> Option<T> {
                if self.idx >= self.len {
                    return None;
                }
                let val: T = unsafe { core::ptr::read(self.ptr.add(self.idx)) };
                self.idx += 1usize;
                Some(val)
            }

            #[inline]
            pub fn enumerate(&self) -> Enumerate<T> {
                Enumerate::<T> { ptr: self.ptr, idx: self.idx, len: self.len }
            }

            #[inline]
            pub fn zip<B>(&self, other: Iter<B>) -> Zip<T, B> {
                Zip::<T, B> {
                    a_ptr: self.ptr,
                    a_len: self.len,
                    b_ptr: other.ptr,
                    b_len: other.len,
                    idx: 0usize,
                }
            }

            pub fn any<F>(&mut self, mut pred: F) -> bool {
                while self.idx < self.len {
                    let val: T = unsafe { core::ptr::read(self.ptr.add(self.idx)) };
                    self.idx += 1usize;
                    if pred(val) {
                        return true;
                    }
                }
                false
            }

            pub fn all<F>(&mut self, mut pred: F) -> bool {
                while self.idx < self.len {
                    let val: T = unsafe { core::ptr::read(self.ptr.add(self.idx)) };
                    self.idx += 1usize;
                    if !pred(val) {
                        return false;
                    }
                }
                true
            }

            pub fn filter_map<U, F>(&mut self, mut f: F) -> Vec<U> {
                let mut out: Vec<U> = Vec::new();
                while self.idx < self.len {
                    let val: T = unsafe { core::ptr::read(self.ptr.add(self.idx)) };
                    self.idx += 1usize;
                    if let Option::Some(u) = f(val) {
                        out.push(u);
                    }
                }
                out
            }

            pub fn collect(&mut self) -> Vec<T> {
                let mut out: Vec<T> = Vec::new();
                while self.idx < self.len {
                    let val: T = unsafe { core::ptr::read(self.ptr.add(self.idx)) };
                    self.idx += 1usize;
                    out.push(val);
                }
                out
            }
        }

        impl<T> Enumerate<T> {
            pub fn next(&mut self) -> Option<(usize, T)> {
                if self.idx >= self.len {
                    return None;
                }
                let val: T = unsafe { core::ptr::read(self.ptr.add(self.idx)) };
                let cur: usize = self.idx;
                self.idx += 1usize;
                Some((cur, val))
            }
        }

        impl<A, B> Zip<A, B> {
            pub fn next(&mut self) -> Option<(A, B)> {
                if self.idx >= self.a_len || self.idx >= self.b_len {
                    return None;
                }
                let a: A = unsafe { core::ptr::read(self.a_ptr.add(self.idx)) };
                let b: B = unsafe { core::ptr::read(self.b_ptr.add(self.idx)) };
                self.idx += 1usize;
                Some((a, b))
            }

            pub fn collect(&mut self) -> Vec<(A, B)> {
                let mut out: Vec<(A, B)> = Vec::new();
                while self.idx < self.a_len && self.idx < self.b_len {
                    let a: A = unsafe { core::ptr::read(self.a_ptr.add(self.idx)) };
                    let b: B = unsafe { core::ptr::read(self.b_ptr.add(self.idx)) };
                    self.idx += 1usize;
                    out.push((a, b));
                }
                out
            }
        }

        pub fn collect_result<T, E>(items: Vec<Result<T, E>>) -> Result<Vec<T>, E> {
            let mut out: Vec<T> = Vec::with_capacity(items.len());
            let ptr: *const Result<T, E> = items.as_ptr();
            let mut i: usize = 0usize;
            while i < items.len() {
                let r: Result<T, E> = unsafe { core::ptr::read(ptr.add(i)) };
                match r {
                    Result::Ok(v) => out.push(v),
                    Result::Err(e) => return Err(e),
                }
                i += 1usize;
            }
            Ok(out)
        }
    }
}

pub mod str {
    #[inline]
    pub fn contains(s: &str, pat: &str) -> bool { std::str::contains(s, pat) }
    #[inline]
    pub fn strip_prefix(s: &str, pat: &str) -> Option<&str> { std::str::strip_prefix(s, pat) }
    #[inline]
    pub fn strip_suffix(s: &str, pat: &str) -> Option<&str> { std::str::strip_suffix(s, pat) }
    #[inline]
    pub fn lines(s: &str) -> Vec<String> { std::str::lines(s) }
    #[inline]
    pub fn split(s: &str, pat: &str) -> Vec<String> { std::str::split(s, pat) }
    #[inline]
    pub fn replace(s: &str, from: &str, to: &str) -> String { std::str::replace(s, from, to) }
    #[inline]
    pub fn chars(s: &str) -> Vec<char> { std::str::chars(s) }
}

pub mod String {
    #[inline]
    pub fn contains(s: &String, pat: &str) -> bool { std::str::contains(s.as_str(), pat) }
    #[inline]
    pub fn strip_prefix(s: &String, pat: &str) -> Option<&str> { std::str::strip_prefix(s.as_str(), pat) }
    #[inline]
    pub fn strip_suffix(s: &String, pat: &str) -> Option<&str> { std::str::strip_suffix(s.as_str(), pat) }
    #[inline]
    pub fn lines(s: &String) -> Vec<String> { std::str::lines(s.as_str()) }
    #[inline]
    pub fn split(s: &String, pat: &str) -> Vec<String> { std::str::split(s.as_str(), pat) }
    #[inline]
    pub fn replace(s: &String, from: &str, to: &str) -> String { std::str::replace(s.as_str(), from, to) }
    #[inline]
    pub fn chars(s: &String) -> Vec<char> { std::str::chars(s.as_str()) }

    pub fn from_utf8_lossy(bytes: &Vec<u8>) -> String {
        let mut out: String = String::with_capacity(bytes.len());
        let mut i: usize = 0usize;
        while i < bytes.len() {
            let b: u8 = bytes[i];
            if b < 128u8 {
                out.push_byte(b);
                i += 1usize;
            } else if (b & 0xE0u8) == 0xC0u8 && i + 1usize < bytes.len() && (bytes[i + 1usize] & 0xC0u8) == 0x80u8 {
                out.push_byte(b);
                out.push_byte(bytes[i + 1usize]);
                i += 2usize;
            } else if (b & 0xF0u8) == 0xE0u8
                && i + 2usize < bytes.len()
                && (bytes[i + 1usize] & 0xC0u8) == 0x80u8
                && (bytes[i + 2usize] & 0xC0u8) == 0x80u8
            {
                out.push_byte(b);
                out.push_byte(bytes[i + 1usize]);
                out.push_byte(bytes[i + 2usize]);
                i += 3usize;
            } else if (b & 0xF8u8) == 0xF0u8
                && i + 3usize < bytes.len()
                && (bytes[i + 1usize] & 0xC0u8) == 0x80u8
                && (bytes[i + 2usize] & 0xC0u8) == 0x80u8
                && (bytes[i + 3usize] & 0xC0u8) == 0x80u8
            {
                out.push_byte(b);
                out.push_byte(bytes[i + 1usize]);
                out.push_byte(bytes[i + 2usize]);
                out.push_byte(bytes[i + 3usize]);
                i += 4usize;
            } else {
                out.push_byte(0xEFu8);
                out.push_byte(0xBFu8);
                out.push_byte(0xBDu8);
                i += 1usize;
            }
        }
        out
    }
}
