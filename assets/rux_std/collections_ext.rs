//! Modular Rux `std` shard: `collections_ext` (`BTreeMap`, `BTreeSet`, `VecDeque`).

pub mod std {
    pub mod collections {
        pub struct BTreeMap<K, V> {
            pub keys: *mut K,
            pub vals: *mut V,
            pub len: usize,
            pub cap: usize,
        }

        impl<K, V> BTreeMap<K, V> {
            #[inline]
            pub fn new() -> BTreeMap<K, V> {
                BTreeMap::<K, V> {
                    keys: core::ptr::null_mut(),
                    vals: core::ptr::null_mut(),
                    len: 0usize,
                    cap: 0usize,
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

            #[inline]
            pub fn clear(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let _k: K = unsafe { core::ptr::read(self.keys.add(i) as *const K) };
                    let _v: V = unsafe { core::ptr::read(self.vals.add(i) as *const V) };
                    i += 1usize;
                }
                self.len = 0usize;
            }

            fn grow(&mut self) {
                let new_cap: usize = if self.cap == 0usize { 8usize } else { self.cap * 2usize };
                let ksz: usize = core::mem::size_of::<K>();
                let kal: usize = core::mem::align_of::<K>();
                let vsz: usize = core::mem::size_of::<V>();
                let val: usize = core::mem::align_of::<V>();
                let ek_sz: usize = if ksz == 0usize { 1usize } else { ksz };
                let ek_al: usize = if kal == 0usize { 1usize } else { kal };
                let ev_sz: usize = if vsz == 0usize { 1usize } else { vsz };
                let ev_al: usize = if val == 0usize { 1usize } else { val };
                unsafe {
                    let nk: *mut K = __rux_rt_alloc(new_cap * ek_sz, ek_al) as *mut K;
                    let nv: *mut V = __rux_rt_alloc(new_cap * ev_sz, ev_al) as *mut V;
                    let mut i: usize = 0usize;
                    while i < self.len {
                        core::ptr::copy_nonoverlapping(self.keys.add(i) as *const u8, nk.add(i) as *mut u8, ek_sz);
                        core::ptr::copy_nonoverlapping(self.vals.add(i) as *const u8, nv.add(i) as *mut u8, ev_sz);
                        i += 1usize;
                    }
                    if !core::ptr::is_null(self.keys) && self.cap > 0usize {
                        __rux_rt_dealloc(self.keys as *mut u8, self.cap * ek_sz, ek_al);
                    }
                    if !core::ptr::is_null(self.vals) && self.cap > 0usize {
                        __rux_rt_dealloc(self.vals as *mut u8, self.cap * ev_sz, ev_al);
                    }
                    self.keys = nk;
                    self.vals = nv;
                    self.cap = new_cap;
                }
                if false {
                    self.__rux_drop();
                }
            }

            fn find_idx(&self, key: &K) -> usize {
                let mut lo: usize = 0usize;
                let mut hi: usize = self.len;
                while lo < hi {
                    let mid: usize = lo + (hi - lo) / 2usize;
                    if unsafe { *self.keys.add(mid) } < *key {
                        lo = mid + 1usize;
                    } else {
                        hi = mid;
                    }
                }
                lo
            }

            pub fn insert(&mut self, key: K, val: V) -> Option<V> {
                let idx: usize = self.find_idx(&key);
                if idx < self.len {
                    if unsafe { *self.keys.add(idx) } == key {
                        unsafe {
                            let old_v: V = core::ptr::read(self.vals.add(idx) as *const V);
                            core::ptr::write(self.vals.add(idx), val);
                            return Some(old_v);
                        }
                    }
                }
                if self.len == self.cap {
                    self.grow();
                }
                let ksz: usize = core::mem::size_of::<K>();
                let vsz: usize = core::mem::size_of::<V>();
                let ek_sz: usize = if ksz == 0usize { 1usize } else { ksz };
                let ev_sz: usize = if vsz == 0usize { 1usize } else { vsz };
                let mut j: usize = self.len;
                while j > idx {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            self.keys.add(j - 1usize) as *const u8,
                            self.keys.add(j) as *mut u8,
                            ek_sz,
                        );
                        core::ptr::copy_nonoverlapping(
                            self.vals.add(j - 1usize) as *const u8,
                            self.vals.add(j) as *mut u8,
                            ev_sz,
                        );
                    }
                    j -= 1usize;
                }
                unsafe {
                    core::ptr::write(self.keys.add(idx), key);
                    core::ptr::write(self.vals.add(idx), val);
                }
                self.len += 1usize;
                None
            }

            pub fn get(&self, key: &K) -> Option<&V> {
                let idx: usize = self.find_idx(key);
                if idx < self.len {
                    if unsafe { *self.keys.add(idx) } == *key {
                        return Some(unsafe { &*self.vals.add(idx) });
                    }
                }
                None
            }

            pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
                let idx: usize = self.find_idx(key);
                if idx < self.len {
                    if unsafe { *self.keys.add(idx) } == *key {
                        let vp: *mut V = unsafe { self.vals.add(idx) };
                        return Some(unsafe { core::mem::transmute::<*mut V, &mut V>(vp) });
                    }
                }
                None
            }

            pub fn contains_key(&self, key: &K) -> bool {
                let idx: usize = self.find_idx(key);
                if idx < self.len {
                    return unsafe { *self.keys.add(idx) } == *key;
                }
                false
            }

            pub fn remove(&mut self, key: &K) -> Option<V> {
                let idx: usize = self.find_idx(key);
                if idx >= self.len {
                    return None;
                }
                if unsafe { *self.keys.add(idx) } != *key {
                    return None;
                }
                let ksz: usize = core::mem::size_of::<K>();
                let vsz: usize = core::mem::size_of::<V>();
                let ek_sz: usize = if ksz == 0usize { 1usize } else { ksz };
                let ev_sz: usize = if vsz == 0usize { 1usize } else { vsz };
                unsafe {
                    let _old_k: K = core::ptr::read(self.keys.add(idx) as *const K);
                    let old_v: V = core::ptr::read(self.vals.add(idx) as *const V);
                    let mut j: usize = idx;
                    while j + 1usize < self.len {
                        core::ptr::copy_nonoverlapping(
                            self.keys.add(j + 1usize) as *const u8,
                            self.keys.add(j) as *mut u8,
                            ek_sz,
                        );
                        core::ptr::copy_nonoverlapping(
                            self.vals.add(j + 1usize) as *const u8,
                            self.vals.add(j) as *mut u8,
                            ev_sz,
                        );
                        j += 1usize;
                    }
                    self.len -= 1usize;
                    Some(old_v)
                }
            }

            pub fn keys(&self) -> Vec<K> {
                let mut out: Vec<K> = Vec::with_capacity(self.len);
                let mut i: usize = 0usize;
                while i < self.len {
                    let k: K = unsafe { core::ptr::read(self.keys.add(i) as *const K) };
                    out.push(k);
                    i += 1usize;
                }
                out
            }

            pub fn values(&self) -> Vec<V> {
                let mut out: Vec<V> = Vec::with_capacity(self.len);
                let mut i: usize = 0usize;
                while i < self.len {
                    let v: V = unsafe { core::ptr::read(self.vals.add(i) as *const V) };
                    out.push(v);
                    i += 1usize;
                }
                out
            }

            #[inline]
            pub fn __key_at(&self, i: usize) -> &K {
                unsafe { &*self.keys.add(i) }
            }

            #[inline]
            pub fn __val_at(&self, i: usize) -> &V {
                unsafe { &*self.vals.add(i) }
            }

            pub fn __rux_drop(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let _k: K = unsafe { core::ptr::read(self.keys.add(i) as *const K) };
                    let _v: V = unsafe { core::ptr::read(self.vals.add(i) as *const V) };
                    i += 1usize;
                }
                let ksz: usize = core::mem::size_of::<K>();
                let kal: usize = core::mem::align_of::<K>();
                let vsz: usize = core::mem::size_of::<V>();
                let val: usize = core::mem::align_of::<V>();
                let ek_sz: usize = if ksz == 0usize { 1usize } else { ksz };
                let ek_al: usize = if kal == 0usize { 1usize } else { kal };
                let ev_sz: usize = if vsz == 0usize { 1usize } else { vsz };
                let ev_al: usize = if val == 0usize { 1usize } else { val };
                unsafe {
                    if !core::ptr::is_null(self.keys) && self.cap > 0usize {
                        __rux_rt_dealloc(self.keys as *mut u8, self.cap * ek_sz, ek_al);
                    }
                    if !core::ptr::is_null(self.vals) && self.cap > 0usize {
                        __rux_rt_dealloc(self.vals as *mut u8, self.cap * ev_sz, ev_al);
                    }
                }
                self.keys = core::ptr::null_mut();
                self.vals = core::ptr::null_mut();
                self.len = 0usize;
                self.cap = 0usize;
            }
        }

        pub struct BTreeSet<T> {
            pub elems: *mut T,
            pub len: usize,
            pub cap: usize,
        }

        impl<T> BTreeSet<T> {
            #[inline]
            pub fn new() -> BTreeSet<T> {
                BTreeSet::<T> {
                    elems: core::ptr::null_mut(),
                    len: 0usize,
                    cap: 0usize,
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

            #[inline]
            pub fn clear(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let _e: T = unsafe { core::ptr::read(self.elems.add(i) as *const T) };
                    i += 1usize;
                }
                self.len = 0usize;
            }

            fn grow(&mut self) {
                let new_cap: usize = if self.cap == 0usize { 8usize } else { self.cap * 2usize };
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    let np: *mut T = __rux_rt_alloc(new_cap * eff_sz, eff_al) as *mut T;
                    let mut i: usize = 0usize;
                    while i < self.len {
                        core::ptr::copy_nonoverlapping(self.elems.add(i) as *const u8, np.add(i) as *mut u8, eff_sz);
                        i += 1usize;
                    }
                    if !core::ptr::is_null(self.elems) && self.cap > 0usize {
                        __rux_rt_dealloc(self.elems as *mut u8, self.cap * eff_sz, eff_al);
                    }
                    self.elems = np;
                    self.cap = new_cap;
                }
                if false {
                    self.__rux_drop();
                }
            }

            fn find_idx(&self, val: &T) -> usize {
                let mut lo: usize = 0usize;
                let mut hi: usize = self.len;
                while lo < hi {
                    let mid: usize = lo + (hi - lo) / 2usize;
                    if unsafe { *self.elems.add(mid) } < *val {
                        lo = mid + 1usize;
                    } else {
                        hi = mid;
                    }
                }
                lo
            }

            pub fn insert(&mut self, val: T) -> bool {
                let idx: usize = self.find_idx(&val);
                if idx < self.len {
                    if unsafe { *self.elems.add(idx) } == val {
                        return false;
                    }
                }
                if self.len == self.cap {
                    self.grow();
                }
                let esz: usize = core::mem::size_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let mut j: usize = self.len;
                while j > idx {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            self.elems.add(j - 1usize) as *const u8,
                            self.elems.add(j) as *mut u8,
                            eff_sz,
                        );
                    }
                    j -= 1usize;
                }
                unsafe {
                    core::ptr::write(self.elems.add(idx), val);
                }
                self.len += 1usize;
                true
            }

            pub fn contains(&self, val: &T) -> bool {
                let idx: usize = self.find_idx(val);
                if idx < self.len {
                    return unsafe { *self.elems.add(idx) } == *val;
                }
                false
            }

            pub fn remove(&mut self, val: &T) -> bool {
                let idx: usize = self.find_idx(val);
                if idx >= self.len {
                    return false;
                }
                if unsafe { *self.elems.add(idx) } != *val {
                    return false;
                }
                let esz: usize = core::mem::size_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let _old_e: T = unsafe { core::ptr::read(self.elems.add(idx) as *const T) };
                let mut j: usize = idx;
                while j + 1usize < self.len {
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            self.elems.add(j + 1usize) as *const u8,
                            self.elems.add(j) as *mut u8,
                            eff_sz,
                        );
                    }
                    j += 1usize;
                }
                self.len -= 1usize;
                true
            }

            pub fn first(&self) -> Option<&T> {
                if self.len == 0usize {
                    return None;
                }
                Some(unsafe { &*self.elems })
            }

            pub fn last(&self) -> Option<&T> {
                if self.len == 0usize {
                    return None;
                }
                Some(unsafe { &*self.elems.add(self.len - 1usize) })
            }

            #[inline]
            pub fn __elem_at(&self, i: usize) -> &T {
                unsafe { &*self.elems.add(i) }
            }

            pub fn __rux_drop(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let _e: T = unsafe { core::ptr::read(self.elems.add(i) as *const T) };
                    i += 1usize;
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    if !core::ptr::is_null(self.elems) && self.cap > 0usize {
                        __rux_rt_dealloc(self.elems as *mut u8, self.cap * eff_sz, eff_al);
                    }
                }
                self.elems = core::ptr::null_mut();
                self.len = 0usize;
                self.cap = 0usize;
            }
        }

        pub struct VecDeque<T> {
            pub ptr: *mut T,
            pub head: usize,
            pub len: usize,
            pub cap: usize,
        }

        impl<T> VecDeque<T> {
            #[inline]
            pub fn new() -> VecDeque<T> {
                VecDeque::<T> {
                    ptr: core::ptr::null_mut(),
                    head: 0usize,
                    len: 0usize,
                    cap: 0usize,
                }
            }

            pub fn with_capacity(cap: usize) -> VecDeque<T> {
                if cap == 0usize {
                    return VecDeque::new();
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                let raw: *mut u8 = unsafe { __rux_rt_alloc(cap * eff_sz, eff_al) };
                VecDeque::<T> {
                    ptr: raw as *mut T,
                    head: 0usize,
                    len: 0usize,
                    cap,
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

            #[inline]
            pub fn capacity(&self) -> usize {
                self.cap
            }

            #[inline]
            pub fn clear(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let phys: usize = (self.head + i) % self.cap;
                    let _e: T = unsafe { core::ptr::read(self.ptr.add(phys) as *const T) };
                    i += 1usize;
                }
                self.head = 0usize;
                self.len = 0usize;
            }

            fn grow(&mut self) {
                let new_cap: usize = if self.cap == 0usize { 8usize } else { self.cap * 2usize };
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    let np: *mut T = __rux_rt_alloc(new_cap * eff_sz, eff_al) as *mut T;
                    let mut i: usize = 0usize;
                    while i < self.len {
                        let phys: usize = (self.head + i) % self.cap;
                        core::ptr::copy_nonoverlapping(self.ptr.add(phys) as *const u8, np.add(i) as *mut u8, eff_sz);
                        i += 1usize;
                    }
                    if !core::ptr::is_null(self.ptr) && self.cap > 0usize {
                        __rux_rt_dealloc(self.ptr as *mut u8, self.cap * eff_sz, eff_al);
                    }
                    self.ptr = np;
                    self.head = 0usize;
                    self.cap = new_cap;
                }
                if false {
                    self.__rux_drop();
                }
            }

            pub fn push_back(&mut self, val: T) {
                if self.len == self.cap {
                    self.grow();
                }
                let tail: usize = (self.head + self.len) % self.cap;
                unsafe {
                    core::ptr::write(self.ptr.add(tail), val);
                }
                self.len += 1usize;
            }

            pub fn push_front(&mut self, val: T) {
                if self.len == self.cap {
                    self.grow();
                }
                self.head = if self.head == 0usize { self.cap - 1usize } else { self.head - 1usize };
                unsafe {
                    core::ptr::write(self.ptr.add(self.head), val);
                }
                self.len += 1usize;
            }

            pub fn pop_front(&mut self) -> Option<T> {
                if self.len == 0usize {
                    return None;
                }
                let val: T = unsafe { core::ptr::read(self.ptr.add(self.head) as *const T) };
                self.head = (self.head + 1usize) % self.cap;
                self.len -= 1usize;
                Some(val)
            }

            pub fn pop_back(&mut self) -> Option<T> {
                if self.len == 0usize {
                    return None;
                }
                let tail: usize = (self.head + self.len - 1usize) % self.cap;
                let val: T = unsafe { core::ptr::read(self.ptr.add(tail) as *const T) };
                self.len -= 1usize;
                Some(val)
            }

            pub fn front(&self) -> Option<&T> {
                if self.len == 0usize {
                    return None;
                }
                Some(unsafe { &*self.ptr.add(self.head) })
            }

            pub fn back(&self) -> Option<&T> {
                if self.len == 0usize {
                    return None;
                }
                let tail: usize = (self.head + self.len - 1usize) % self.cap;
                Some(unsafe { &*self.ptr.add(tail) })
            }

            pub fn get(&self, index: usize) -> Option<&T> {
                if index >= self.len {
                    return None;
                }
                let phys: usize = (self.head + index) % self.cap;
                Some(unsafe { &*self.ptr.add(phys) })
            }

            pub fn __rux_drop(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let phys: usize = (self.head + i) % self.cap;
                    let _e: T = unsafe { core::ptr::read(self.ptr.add(phys) as *const T) };
                    i += 1usize;
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    if !core::ptr::is_null(self.ptr) && self.cap > 0usize {
                        __rux_rt_dealloc(self.ptr as *mut u8, self.cap * eff_sz, eff_al);
                    }
                }
                self.ptr = core::ptr::null_mut();
                self.head = 0usize;
                self.len = 0usize;
                self.cap = 0usize;
            }
        }

        pub struct HashSet<T> {
            pub elems: *mut T,
            pub len: usize,
            pub cap: usize,
        }

        impl<T> HashSet<T> {
            #[inline]
            pub fn new() -> HashSet<T> {
                HashSet::<T> {
                    elems: core::ptr::null_mut(),
                    len: 0usize,
                    cap: 0usize,
                }
            }

            pub fn with_capacity(capacity: usize) -> HashSet<T> {
                if capacity == 0usize {
                    return HashSet::<T>::new();
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                let np: *mut T = unsafe { __rux_rt_alloc(capacity * eff_sz, eff_al) as *mut T };
                HashSet::<T> {
                    elems: np,
                    len: 0usize,
                    cap: capacity,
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

            #[inline]
            pub fn capacity(&self) -> usize {
                self.cap
            }

            #[inline]
            pub fn clear(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let _e: T = unsafe { core::ptr::read(self.elems.add(i) as *const T) };
                    i += 1usize;
                }
                self.len = 0usize;
            }

            fn grow_to(&mut self, new_cap: usize) {
                let target_cap: usize = if new_cap < 8usize { 8usize } else { new_cap };
                if target_cap <= self.cap {
                    return;
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    let np: *mut T = __rux_rt_alloc(target_cap * eff_sz, eff_al) as *mut T;
                    let mut i: usize = 0usize;
                    while i < self.len {
                        core::ptr::copy_nonoverlapping(
                            self.elems.add(i) as *const u8,
                            np.add(i) as *mut u8,
                            eff_sz,
                        );
                        i += 1usize;
                    }
                    if !core::ptr::is_null(self.elems) && self.cap > 0usize {
                        __rux_rt_dealloc(self.elems as *mut u8, self.cap * eff_sz, eff_al);
                    }
                    self.elems = np;
                    self.cap = target_cap;
                }
                if false {
                    self.__rux_drop();
                }
            }

            pub fn reserve(&mut self, additional: usize) {
                let needed: usize = self.len + additional;
                if needed > self.cap {
                    let doubled: usize = self.cap * 2usize;
                    let target: usize = if doubled > needed { doubled } else { needed };
                    self.grow_to(target);
                }
            }

            fn find_idx(&self, val: &T) -> Option<usize> {
                let mut i: usize = 0usize;
                while i < self.len {
                    if unsafe { *self.elems.add(i) } == *val {
                        return Some(i);
                    }
                    i += 1usize;
                }
                None
            }

            pub fn insert(&mut self, val: T) -> bool {
                match self.find_idx(&val) {
                    Some(_) => false,
                    None => {
                        if self.len == self.cap {
                            let next_cap: usize = if self.cap == 0usize { 8usize } else { self.cap * 2usize };
                            self.grow_to(next_cap);
                        }
                        unsafe {
                            core::ptr::write(self.elems.add(self.len), val);
                        }
                        self.len += 1usize;
                        true
                    }
                }
            }

            pub fn contains(&self, val: &T) -> bool {
                match self.find_idx(val) {
                    Some(_) => true,
                    None => false,
                }
            }

            pub fn remove(&mut self, val: &T) -> bool {
                match self.find_idx(val) {
                    None => false,
                    Some(idx) => {
                        let esz: usize = core::mem::size_of::<T>();
                        let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                        let _old_e: T = unsafe { core::ptr::read(self.elems.add(idx) as *const T) };
                        let last: usize = self.len - 1usize;
                        if idx != last {
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    self.elems.add(last) as *const u8,
                                    self.elems.add(idx) as *mut u8,
                                    eff_sz,
                                );
                            }
                        }
                        self.len = last;
                        true
                    }
                }
            }

            pub fn take(&mut self, val: &T) -> Option<T> {
                match self.find_idx(val) {
                    None => None,
                    Some(idx) => {
                        let esz: usize = core::mem::size_of::<T>();
                        let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                        let old_e: T = unsafe { core::ptr::read(self.elems.add(idx) as *const T) };
                        let last: usize = self.len - 1usize;
                        if idx != last {
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    self.elems.add(last) as *const u8,
                                    self.elems.add(idx) as *mut u8,
                                    eff_sz,
                                );
                            }
                        }
                        self.len = last;
                        Some(old_e)
                    }
                }
            }

            pub fn extend(&mut self, mut other: HashSet<T>) {
                if other.len == 0usize {
                    return;
                }
                self.reserve(other.len);
                let mut i: usize = 0usize;
                while i < other.len {
                    let elem: T = unsafe { core::ptr::read(other.elems.add(i) as *const T) };
                    let _ = self.insert(elem);
                    i += 1usize;
                }
                other.len = 0usize;
            }

            #[inline]
            pub fn __elem_at(&self, i: usize) -> &T {
                unsafe { &*self.elems.add(i) }
            }

            pub fn __rux_drop(&mut self) {
                let mut i: usize = 0usize;
                while i < self.len {
                    let _e: T = unsafe { core::ptr::read(self.elems.add(i) as *const T) };
                    i += 1usize;
                }
                let esz: usize = core::mem::size_of::<T>();
                let eal: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if esz == 0usize { 1usize } else { esz };
                let eff_al: usize = if eal == 0usize { 1usize } else { eal };
                unsafe {
                    if !core::ptr::is_null(self.elems) && self.cap > 0usize {
                        __rux_rt_dealloc(self.elems as *mut u8, self.cap * eff_sz, eff_al);
                    }
                }
                self.elems = core::ptr::null_mut();
                self.len = 0usize;
                self.cap = 0usize;
            }
        }
    }
}
