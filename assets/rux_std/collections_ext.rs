//! Modular Rux `std` shard: `collections_ext` (`BTreeMap`, `BTreeSet`, `VecDeque`).

pub mod std {
    pub mod collections {
        pub struct BTreeMap<K, V> {
            pub root: *mut u8,
            pub len: usize,
            pub key_marker: *const K,
            pub val_marker: *const V,
        }

        impl<K, V> BTreeMap<K, V> {
            pub fn new() -> BTreeMap<K, V> {
                BTreeMap {
                    root: core::ptr::null_mut(),
                    len: 0usize,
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

            #[inline]
            pub fn clear(&mut self) {
                self.root = core::ptr::null_mut();
                self.len = 0usize;
            }
        }

        pub struct BTreeSet<T> {
            pub root: *mut u8,
            pub len: usize,
            pub elem_marker: *const T,
        }

        impl<T> BTreeSet<T> {
            pub fn new() -> BTreeSet<T> {
                BTreeSet {
                    root: core::ptr::null_mut(),
                    len: 0usize,
                    elem_marker: core::ptr::null(),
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
                self.root = core::ptr::null_mut();
                self.len = 0usize;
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
                VecDeque {
                    ptr: core::ptr::null_mut(),
                    head: 0usize,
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
            pub fn capacity(&self) -> usize {
                self.cap
            }

            #[inline]
            pub fn clear(&mut self) {
                self.head = 0usize;
                self.len = 0usize;
            }
        }
    }
}
