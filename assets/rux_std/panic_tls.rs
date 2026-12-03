//! Modular Rux `std` shard: `panic_tls` (`thread_local!`, `PanicInfo`,
//! `catch_unwind`, `abort`, and TLS `LocalKey<T>`).

pub mod std {
    pub mod panic {
        #[derive(Copy, Clone)]
        pub struct Location {
            pub file_ptr: *const u8,
            pub file_len: usize,
            pub line: u32,
            pub col: u32,
        }

        impl Location {
            #[inline]
            pub fn new(file_ptr: *const u8, file_len: usize, line: u32, col: u32) -> Location {
                Location {
                    file_ptr,
                    file_len,
                    line,
                    col,
                }
            }

            #[inline]
            pub fn line(&self) -> u32 {
                self.line
            }

            #[inline]
            pub fn column(&self) -> u32 {
                self.col
            }
        }

        pub struct PanicInfo {
            pub msg_ptr: *const u8,
            pub msg_len: usize,
            pub location: Location,
        }

        impl PanicInfo {
            #[inline]
            pub fn new(msg_ptr: *const u8, msg_len: usize, location: Location) -> PanicInfo {
                PanicInfo {
                    msg_ptr,
                    msg_len,
                    location,
                }
            }

            #[inline]
            pub fn location(&self) -> Location {
                self.location
            }
        }

        #[inline]
        pub fn catch_unwind(fn_ptr: usize, env_ptr: usize) -> Result<i32, usize> {
            let payload: usize = __rux_rt_catch_unwind(fn_ptr, env_ptr);
            if payload == 0usize {
                Ok(0)
            } else {
                Err(payload)
            }
        }

        #[inline]
        pub fn resume_unwind(payload: usize) {
            __rux_rt_unwind_raise(payload);
        }

        #[inline]
        pub fn panic_abort(msg_ptr: *const u8, msg_len: usize) {
            __rux_rt_panic_abort(msg_ptr, msg_len);
        }
    }

    pub mod thread_local_rt {
        pub struct LocalKey<T> {
            pub key_slot: *mut u64,
            pub init_fn: usize,
            pub marker: *const T,
        }

        impl<T> LocalKey<T> {
            #[inline]
            pub unsafe fn get_ptr(&self) -> *mut T {
                let raw: *mut u8 = __rux_rt_tls_get(self.key_slot, self.init_fn);
                raw as *mut T
            }
        }
    }

    pub mod process_abort {
        #[inline]
        pub fn abort() {
            __rux_rt_panic_abort(core::ptr::null(), 0usize);
        }
    }
}
