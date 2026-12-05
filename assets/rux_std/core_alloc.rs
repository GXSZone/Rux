//! Modular Rux `std` shard: `core_alloc` (`Option`, `Result`, `Box<T>`, `Vec<T>`,
//! `String`, `str`, `slice`, `fmt::{Display, Debug, Formatter}`, `HashMap`, `BTreeMap`, `Rc<T>`).

pub mod std {
    pub mod alloc {
        #[inline]
        pub unsafe fn alloc(size: usize, align: usize) -> *mut u8 {
            __rux_rt_alloc(size, align)
        }

        #[inline]
        pub unsafe fn alloc_zeroed(size: usize, align: usize) -> *mut u8 {
            __rux_rt_alloc_zeroed(size, align)
        }

        #[inline]
        pub unsafe fn realloc(ptr: *mut u8, new_size: usize, align: usize) -> *mut u8 {
            __rux_rt_realloc(ptr, new_size, align)
        }

        #[inline]
        pub unsafe fn dealloc(ptr: *mut u8, size: usize, align: usize) {
            __rux_rt_dealloc(ptr, size, align);
        }
    }

    pub mod option {
        pub enum Option<T> {
            None,
            Some(T),
        }

        impl<T> Option<T> {
            #[inline]
            pub fn is_some(&self) -> bool {
                match self {
                    Option::Some(_) => true,
                    Option::None => false,
                }
            }

            #[inline]
            pub fn is_none(&self) -> bool {
                !self.is_some()
            }

            #[inline]
            pub fn unwrap_or(self, default: T) -> T {
                match self {
                    Option::Some(v) => v,
                    Option::None => default,
                }
            }

            #[inline]
            pub fn unwrap(self) -> T {
                match self {
                    Option::Some(v) => v,
                    Option::None => {
                        __rux_rt_panic_abort("called Option::unwrap() on None".as_ptr(), 31usize);
                        loop {}
                    }
                }
            }
        }
    }

    pub mod result {
        pub enum Result<T, E> {
            Err(E),
            Ok(T),
        }

        impl<T, E> Result<T, E> {
            #[inline]
            pub fn is_ok(&self) -> bool {
                match self {
                    Result::Ok(_) => true,
                    Result::Err(_) => false,
                }
            }

            #[inline]
            pub fn is_err(&self) -> bool {
                !self.is_ok()
            }

            #[inline]
            pub fn unwrap_or(self, default: T) -> T {
                match self {
                    Result::Ok(v) => v,
                    Result::Err(_) => default,
                }
            }

            #[inline]
            pub fn unwrap(self) -> T {
                match self {
                    Result::Ok(v) => v,
                    Result::Err(_) => {
                        __rux_rt_panic_abort("called Result::unwrap() on Err".as_ptr(), 30usize);
                        loop {}
                    }
                }
            }
        }
    }

    pub mod boxed {
        pub struct Box<T> {
            pub ptr: *mut T,
        }

        impl<T> Box<T> {
            pub fn new(val: T) -> Box<T> {
                let sz: usize = core::mem::size_of::<T>();
                let al: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if sz == 0usize { 1usize } else { sz };
                let eff_al: usize = if al == 0usize { 1usize } else { al };
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(eff_sz, eff_al);
                    let typed: *mut T = raw as *mut T;
                    core::ptr::write(typed, val);
                    Box { ptr: typed }
                }
            }

            #[inline]
            pub fn into_raw(b: Box<T>) -> *mut T {
                b.ptr
            }

            #[inline]
            pub unsafe fn from_raw(raw: *mut T) -> Box<T> {
                Box { ptr: raw }
            }

            #[inline]
            pub fn as_ptr(&self) -> *const T {
                self.ptr as *const T
            }

            #[inline]
            pub fn as_mut_ptr(&mut self) -> *mut T {
                self.ptr
            }
        }

        impl<T> Drop for Box<T> {
            fn drop(&mut self) {
                let sz: usize = core::mem::size_of::<T>();
                let al: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if sz == 0usize { 1usize } else { sz };
                let eff_al: usize = if al == 0usize { 1usize } else { al };
                unsafe {
                    if !core::ptr::is_null(self.ptr) {
                        __rux_rt_dealloc(self.ptr as *mut u8, eff_sz, eff_al);
                    }
                }
            }
        }
    }

    pub mod vec {
        pub struct Vec<T> {
            pub ptr: *mut T,
            pub len: usize,
            pub cap: usize,
        }

        impl<T> Vec<T> {
            #[inline]
            pub fn new() -> Vec<T> {
                Vec {
                    ptr: core::ptr::null_mut(),
                    len: 0usize,
                    cap: 0usize,
                }
            }

            pub fn with_capacity(cap: usize) -> Vec<T> {
                if cap == 0usize {
                    return Vec {
                        ptr: core::ptr::null_mut(),
                        len: 0usize,
                        cap: 0usize,
                    };
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let bytes: usize = cap * (if esz == 0usize { 1usize } else { esz });
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(bytes, eff_al);
                    Vec {
                        ptr: raw as *mut T,
                        len: 0usize,
                        cap,
                    }
                }
            }

            #[inline]
            pub fn len(&self) -> usize {
                self.len
            }

            #[inline]
            pub fn capacity(&self) -> usize {
                self.cap
            }

            #[inline]
            pub fn is_empty(&self) -> bool {
                self.len == 0usize
            }

            #[inline]
            pub fn clear(&mut self) {
                self.len = 0usize;
            }

            #[inline]
            pub fn as_ptr(&self) -> *const T {
                self.ptr as *const T
            }

            #[inline]
            pub fn as_mut_ptr(&mut self) -> *mut T {
                self.ptr
            }
        }
    }

    pub mod string {
        // `String` is a built-in compiler aggregate (`TypeId::STRING`) whose methods
        // (`new`, `with_capacity`, `len`, `is_empty`, `capacity`, `as_ptr`, `clear`,
        // `as_str`, `as_bytes`, `push_str`) are lowered directly by `sema`/`mir`.
    }

    pub mod str {
        #[inline]
        pub fn from_utf8(bytes: &[u8]) -> Result<i32, i32> {
            let mut i: usize = 0usize;
            while i < bytes.len() {
                if bytes[i] > 127u8 {
                    // Multi-byte UTF-8 lead validation pass
                    if bytes[i] < 194u8 || bytes[i] > 244u8 {
                        return Err(i as i32);
                    }
                }
                i += 1usize;
            }
            Ok(0)
        }

        #[inline]
        pub fn is_ascii_byte(b: u8) -> bool {
            b <= 127u8
        }
    }

    pub mod slice {
        pub struct SliceParts<T> {
            pub ptr: *const T,
            pub len: usize,
        }

        #[inline]
        pub unsafe fn from_raw_parts<T>(ptr: *const T, len: usize) -> SliceParts<T> {
            SliceParts::<T> { ptr, len }
        }
    }

    pub mod fmt {
        pub struct Error {
            pub code: i32,
        }

        pub struct Formatter {
            pub flags: u32,
            pub width: usize,
            pub precision: usize,
            pub buf: String,
        }

        impl Formatter {
            pub fn new() -> Formatter {
                Formatter {
                    flags: 0u32,
                    width: 0usize,
                    precision: 0usize,
                    buf: String::new(),
                }
            }

            pub fn write_str(&mut self, s: &str) -> Result<i32, Error> {
                self.buf.push_str(s);
                Ok(0)
            }

            pub fn write_char(&mut self, c: char) -> Result<i32, Error> {
                self.buf.push(c);
                Ok(0)
            }

            pub fn finish(self) -> String {
                self.buf
            }
        }

        pub trait Write {
            fn write_str(&mut self, s: &str) -> Result<i32, Error>;
            fn write_char(&mut self, _c: char) -> Result<i32, Error> {
                Ok(0)
            }
        }

        impl Write for Formatter {
            fn write_str(&mut self, s: &str) -> Result<i32, Error> {
                self.buf.push_str(s);
                Ok(0)
            }

            fn write_char(&mut self, c: char) -> Result<i32, Error> {
                self.buf.push(c);
                Ok(0)
            }
        }

        pub trait Display {
            fn fmt(&self, f: &mut Formatter) -> Result<i32, Error>;
        }

        pub trait Debug {
            fn fmt(&self, f: &mut Formatter) -> Result<i32, Error>;
        }

        pub trait LowerHex {
            fn fmt(&self, f: &mut Formatter) -> Result<i32, Error>;
        }

        pub trait UpperHex {
            fn fmt(&self, f: &mut Formatter) -> Result<i32, Error>;
        }

        pub struct Arguments {
            pub piece_count: usize,
        }

        pub fn format(args: Arguments) -> String {
            let _ = args.piece_count;
            String::new()
        }
    }

    pub mod cmp {
        #[lang = "eq"]
        pub trait PartialEq {
            fn eq(&self, other: &Self) -> bool;
        }

        #[lang = "partial_ord"]
        pub trait PartialOrd {
            fn lt(&self, other: &Self) -> bool;
            fn le(&self, other: &Self) -> bool {
                self.lt(other) || !other.lt(self)
            }
            fn gt(&self, other: &Self) -> bool {
                other.lt(self)
            }
            fn ge(&self, other: &Self) -> bool {
                !self.lt(other)
            }
        }

        pub struct Reverse<T> {
            pub _0: T,
        }

        impl<T> Reverse<T> {
            #[inline]
            pub fn new(v: T) -> Reverse<T> {
                Reverse::<T> { _0: v }
            }
        }

        impl<T> PartialEq for Reverse<T> {
            #[inline]
            fn eq(&self, other: &Reverse<T>) -> bool {
                self._0 == other._0
            }
        }

        impl<T> PartialOrd for Reverse<T> {
            #[inline]
            fn lt(&self, other: &Reverse<T>) -> bool {
                other._0 < self._0
            }
        }
    }

    pub mod borrow {
        pub enum Cow<B> {
            Borrowed(B),
            Owned(B),
        }

        impl<B> Cow<B> {
            #[inline]
            pub fn is_borrowed(&self) -> bool {
                match self {
                    Cow::Borrowed(_) => true,
                    Cow::Owned(_) => false,
                }
            }

            #[inline]
            pub fn is_owned(&self) -> bool {
                match self {
                    Cow::Borrowed(_) => false,
                    Cow::Owned(_) => true,
                }
            }

            #[inline]
            pub fn into_owned(self) -> B {
                match self {
                    Cow::Borrowed(v) => v,
                    Cow::Owned(v) => v,
                }
            }

            #[inline]
            pub fn as_ref(&self) -> &B {
                match self {
                    Cow::Borrowed(v) => v,
                    Cow::Owned(v) => v,
                }
            }
        }
    }

    pub mod collections {
        pub struct HashMap<K, V> {
            pub buckets: *mut u8,
            pub len: usize,
            pub cap: usize,
            pub key_marker: *const K,
            pub val_marker: *const V,
        }

        impl<K, V> HashMap<K, V> {
            pub fn new() -> HashMap<K, V> {
                HashMap {
                    buckets: core::ptr::null_mut(),
                    len: 0usize,
                    cap: 0usize,
                    key_marker: core::ptr::null(),
                    val_marker: core::ptr::null(),
                }
            }

            #[inline]
            pub fn len(&self) -> usize {
                self.len
            }

            #[inline]
            pub fn is_empty(&self) -> bool {
                self.len == 0usize
            }
        }
    }

    pub mod rc {
        #[repr(C)]
        pub struct RcBox<T> {
            pub strong: usize,
            pub weak: usize,
            pub value: T,
        }

        pub struct Rc<T> {
            pub ptr: *mut RcBox<T>,
        }

        impl<T> Rc<T> {
            pub fn new(value: T) -> Rc<T> {
                let sz: usize = core::mem::size_of::<RcBox<T>>();
                let al: usize = core::mem::align_of::<RcBox<T>>();
                let eff_sz: usize = if sz == 0usize { 16usize } else { sz };
                let eff_al: usize = if al == 0usize { 8usize } else { al };
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(eff_sz, eff_al);
                    let boxed: *mut RcBox<T> = raw as *mut RcBox<T>;
                    core::ptr::write(
                        boxed,
                        RcBox::<T> {
                            strong: 1usize,
                            weak: 1usize,
                            value,
                        },
                    );
                    Rc { ptr: boxed }
                }
            }

            pub fn strong_count(this: &Rc<T>) -> usize {
                unsafe {
                    if core::ptr::is_null(this.ptr) {
                        return 0usize;
                    }
                    (*this.ptr).strong
                }
            }

            pub fn clone(&self) -> Rc<T> {
                unsafe {
                    if !core::ptr::is_null(self.ptr) {
                        (*self.ptr).strong += 1usize;
                    }
                    Rc { ptr: self.ptr }
                }
            }
        }

        impl<T> Drop for Rc<T> {
            fn drop(&mut self) {
                unsafe {
                    if !core::ptr::is_null(self.ptr) {
                        if (*self.ptr).strong > 1usize {
                            (*self.ptr).strong -= 1usize;
                        } else {
                            let sz: usize = core::mem::size_of::<RcBox<T>>();
                            let al: usize = core::mem::align_of::<RcBox<T>>();
                            let eff_sz: usize = if sz == 0usize { 16usize } else { sz };
                            let eff_al: usize = if al == 0usize { 8usize } else { al };
                            __rux_rt_dealloc(self.ptr as *mut u8, eff_sz, eff_al);
                        }
                    }
                }
            }
        }
    }
}
