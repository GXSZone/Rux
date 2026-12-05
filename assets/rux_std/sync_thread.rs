//! Modular Rux `std` shard: `sync_thread` (`thread::{spawn, JoinHandle, sleep,
//! yield_now, current}`, `sync::{Arc, Weak, Mutex, RwLock, Condvar, OnceLock, Barrier, mpsc}`).

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateThread(
        lp_thread_attributes: *mut u8,
        dw_stack_size: usize,
        lp_start_address: usize,
        lp_parameter: *mut u8,
        dw_creation_flags: u32,
        lp_thread_id: *mut u32,
    ) -> usize;
    fn WaitForSingleObject(h_handle: usize, dw_milliseconds: u32) -> u32;
    fn CloseHandle(h_object: usize) -> i32;
    fn Sleep(dw_milliseconds: u32);
    fn SwitchToThread() -> i32;
    fn GetCurrentThreadId() -> u32;
    fn InitializeSRWLock(srw_lock: *mut u8);
    fn AcquireSRWLockExclusive(srw_lock: *mut u8);
    fn ReleaseSRWLockExclusive(srw_lock: *mut u8);
    fn AcquireSRWLockShared(srw_lock: *mut u8);
    fn ReleaseSRWLockShared(srw_lock: *mut u8);
    fn InitializeConditionVariable(cond_var: *mut u8);
    fn SleepConditionVariableSRW(
        cond_var: *mut u8,
        srw_lock: *mut u8,
        dw_milliseconds: u32,
        flags: u32,
    ) -> i32;
    fn WakeConditionVariable(cond_var: *mut u8);
    fn WakeAllConditionVariable(cond_var: *mut u8);
}

#[cfg(unix)]
#[link(name = "c")]
extern "C" {
    fn pthread_create(
        thread: *mut usize,
        attr: *const u8,
        start_routine: usize,
        arg: *mut u8,
    ) -> i32;
    fn pthread_join(thread: usize, retval: *mut *mut u8) -> i32;
    fn pthread_self() -> usize;
    fn sched_yield() -> i32;
    fn usleep(usec: u32) -> i32;
    fn pthread_mutex_init(mutex: *mut u8, attr: *const u8) -> i32;
    fn pthread_mutex_lock(mutex: *mut u8) -> i32;
    fn pthread_mutex_unlock(mutex: *mut u8) -> i32;
    fn pthread_rwlock_init(rwlock: *mut u8, attr: *const u8) -> i32;
    fn pthread_rwlock_rdlock(rwlock: *mut u8) -> i32;
    fn pthread_rwlock_wrlock(rwlock: *mut u8) -> i32;
    fn pthread_rwlock_unlock(rwlock: *mut u8) -> i32;
    fn pthread_cond_init(cond: *mut u8, attr: *const u8) -> i32;
    fn pthread_cond_wait(cond: *mut u8, mutex: *mut u8) -> i32;
    fn pthread_cond_signal(cond: *mut u8) -> i32;
    fn pthread_cond_broadcast(cond: *mut u8) -> i32;
}

pub mod std {
    pub mod thread {
        #[derive(Copy, Clone)]
        pub struct Thread {
            pub id: u64,
        }

        impl Thread {
            #[inline]
            pub fn id(&self) -> u64 {
                self.id
            }
        }

        #[repr(C)]
        pub struct JoinHandle<T> {
            pub handle: usize,
            pub result_ptr: *mut T,
            pub panicked: bool,
        }

        impl<T> JoinHandle<T> {
            #[inline]
            pub fn thread(&self) -> std::thread::Thread {
                std::thread::Thread {
                    id: self.handle as u64,
                }
            }

            #[cfg(windows)]
            pub fn join(self) -> Result<T, usize> {
                let sz: usize = core::mem::size_of::<T>();
                let al: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if sz == 0usize { 1usize } else { sz };
                let eff_al: usize = if al == 0usize { 1usize } else { al };
                unsafe {
                    WaitForSingleObject(self.handle, 0xFFFFFFFFu32);
                    CloseHandle(self.handle);
                    if self.panicked {
                        __rux_rt_dealloc(self.result_ptr as *mut u8, eff_sz, eff_al);
                        return Err(1usize);
                    }
                    let val: T = core::ptr::read(self.result_ptr);
                    __rux_rt_dealloc(self.result_ptr as *mut u8, eff_sz, eff_al);
                    Ok(val)
                }
            }

            #[cfg(unix)]
            pub fn join(self) -> Result<T, usize> {
                let sz: usize = core::mem::size_of::<T>();
                let al: usize = core::mem::align_of::<T>();
                let eff_sz: usize = if sz == 0usize { 1usize } else { sz };
                let eff_al: usize = if al == 0usize { 1usize } else { al };
                let mut ret: *mut u8 = core::ptr::null_mut();
                unsafe {
                    pthread_join(self.handle, &mut ret as *mut *mut u8);
                    if self.panicked {
                        __rux_rt_dealloc(self.result_ptr as *mut u8, eff_sz, eff_al);
                        return Err(1usize);
                    }
                    let val: T = core::ptr::read(self.result_ptr);
                    __rux_rt_dealloc(self.result_ptr as *mut u8, eff_sz, eff_al);
                    Ok(val)
                }
            }
        }

        #[cfg(windows)]
        pub fn spawn_raw(start_fn: usize, arg: *mut u8) -> usize {
            let mut tid: u32 = 0u32;
            unsafe {
                CreateThread(
                    core::ptr::null_mut(),
                    0usize,
                    start_fn,
                    arg,
                    0u32,
                    &mut tid as *mut u32,
                )
            }
        }

        #[cfg(unix)]
        pub fn spawn_raw(start_fn: usize, arg: *mut u8) -> usize {
            let mut tid: usize = 0usize;
            unsafe {
                pthread_create(&mut tid as *mut usize, core::ptr::null(), start_fn, arg);
            }
            tid
        }

        pub fn spawn<T>(start_fn: usize, arg: *mut u8) -> JoinHandle<T> {
            let h: usize = spawn_raw(start_fn, arg);
            JoinHandle {
                handle: h,
                result_ptr: arg as *mut T,
                panicked: false,
            }
        }

        #[cfg(windows)]
        #[inline]
        pub fn sleep(millis: u32) {
            unsafe {
                Sleep(millis);
            }
        }

        #[cfg(unix)]
        #[inline]
        pub fn sleep(millis: u32) {
            unsafe {
                usleep(millis * 1000u32);
            }
        }

        #[cfg(windows)]
        #[inline]
        pub fn yield_now() {
            unsafe {
                SwitchToThread();
            }
        }

        #[cfg(unix)]
        #[inline]
        pub fn yield_now() {
            unsafe {
                sched_yield();
            }
        }

        #[cfg(windows)]
        #[inline]
        pub fn current() -> Thread {
            let tid: u32 = unsafe { GetCurrentThreadId() };
            Thread { id: tid as u64 }
        }

        #[cfg(unix)]
        #[inline]
        pub fn current() -> Thread {
            let tid: usize = unsafe { pthread_self() };
            Thread { id: tid as u64 }
        }
    }

    pub mod sync {
        #[repr(C)]
        pub struct ArcInner<T> {
            pub strong: core::sync::atomic::AtomicUsize,
            pub weak: core::sync::atomic::AtomicUsize,
            pub value: T,
        }

        pub struct Arc<T> {
            pub ptr: *mut ArcInner<T>,
        }

        pub struct Weak<T> {
            pub ptr: *mut ArcInner<T>,
        }

        impl<T> Arc<T> {
            pub fn new(value: T) -> Arc<T> {
                let sz: usize = core::mem::size_of::<ArcInner<T>>();
                let al: usize = core::mem::align_of::<ArcInner<T>>();
                let eff_sz: usize = if sz == 0usize { 16usize } else { sz };
                let eff_al: usize = if al == 0usize { 8usize } else { al };
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(eff_sz, eff_al);
                    let inner: *mut ArcInner<T> = raw as *mut ArcInner<T>;
                    core::ptr::write(
                        inner,
                        ArcInner::<T> {
                            strong: core::sync::atomic::AtomicUsize::new(1usize),
                            weak: core::sync::atomic::AtomicUsize::new(1usize),
                            value,
                        },
                    );
                    Arc { ptr: inner }
                }
            }

            pub fn clone(&self) -> Arc<T> {
                unsafe {
                    (*self.ptr)
                        .strong
                        .fetch_add(1usize, core::sync::atomic::Ordering::Relaxed);
                    Arc { ptr: self.ptr }
                }
            }

            pub fn downgrade(this: &Arc<T>) -> Weak<T> {
                unsafe {
                    (*this.ptr)
                        .weak
                        .fetch_add(1usize, core::sync::atomic::Ordering::Relaxed);
                    Weak::<T> { ptr: this.ptr }
                }
            }

            pub fn strong_count(this: &Arc<T>) -> usize {
                unsafe {
                    (*this.ptr)
                        .strong
                        .load(core::sync::atomic::Ordering::SeqCst)
                }
            }

            #[inline]
            pub fn as_ptr(&self) -> *const T {
                let header: usize = 2usize * core::mem::size_of::<usize>();
                let al: usize = core::mem::align_of::<T>();
                let eff_al: usize = if al > 1usize { al } else { 1usize };
                let rem: usize = header % eff_al;
                let off: usize = if rem == 0usize { header } else { header + eff_al - rem };
                unsafe { (self.ptr as *const u8).byte_add(off) as *const T }
            }

            #[inline]
            pub fn deref_inner(&self) -> &T {
                unsafe { &*self.as_ptr() }
            }
        }

        impl<T> Drop for Arc<T> {
            fn drop(&mut self) {
                unsafe {
                    if !core::ptr::is_null(self.ptr) {
                        let prev: usize = (*self.ptr)
                            .strong
                            .fetch_sub(1usize, core::sync::atomic::Ordering::Release);
                        if prev == 1usize {
                            let sz: usize = core::mem::size_of::<ArcInner<T>>();
                            let al: usize = core::mem::align_of::<ArcInner<T>>();
                            let eff_sz: usize = if sz == 0usize { 16usize } else { sz };
                            let eff_al: usize = if al == 0usize { 8usize } else { al };
                            __rux_rt_dealloc(self.ptr as *mut u8, eff_sz, eff_al);
                        }
                    }
                }
            }
        }

        impl<T> Weak<T> {
            pub fn upgrade(&self) -> Option<Arc<T>> {
                unsafe {
                    if core::ptr::is_null(self.ptr) {
                        return None;
                    }
                    let count: usize = (*self.ptr)
                        .strong
                        .load(core::sync::atomic::Ordering::Acquire);
                    if count == 0usize {
                        return None;
                    }
                    (*self.ptr)
                        .strong
                        .fetch_add(1usize, core::sync::atomic::Ordering::Relaxed);
                    Some(Arc::<T> { ptr: self.ptr })
                }
            }
        }

        pub struct MutexGuard<T> {
            pub lock_ptr: *mut u8,
            pub data_ptr: *mut T,
        }

        pub struct Mutex<T> {
            pub lock_bytes: [u64; 8],
            pub poisoned: bool,
            pub data: T,
        }

        impl<T> Mutex<T> {
            #[cfg(windows)]
            pub fn new(value: T) -> Mutex<T> {
                let mut m: Mutex<T> = Mutex {
                    lock_bytes: [0u64; 8],
                    poisoned: false,
                    data: value,
                };
                unsafe {
                    InitializeSRWLock(m.lock_bytes.as_mut_ptr() as *mut u8);
                }
                m
            }

            #[cfg(unix)]
            pub fn new(value: T) -> Mutex<T> {
                let mut m: Mutex<T> = Mutex {
                    lock_bytes: [0u64; 8],
                    poisoned: false,
                    data: value,
                };
                unsafe {
                    pthread_mutex_init(m.lock_bytes.as_mut_ptr() as *mut u8, core::ptr::null());
                }
                m
            }

            #[inline]
            pub fn is_poisoned(&self) -> bool {
                self.poisoned
            }

            #[cfg(windows)]
            pub fn lock(&self) -> Result<MutexGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_ptr() as *mut u8;
                unsafe {
                    AcquireSRWLockExclusive(lp);
                }
                Ok(MutexGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &self.data as *const T as *mut T,
                })
            }

            #[cfg(unix)]
            pub fn lock(&self) -> Result<MutexGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_ptr() as *mut u8;
                unsafe {
                    pthread_mutex_lock(lp);
                }
                Ok(MutexGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &self.data as *const T as *mut T,
                })
            }
        }

        impl<T> MutexGuard<T> {
            #[inline]
            pub fn as_ptr(&self) -> *const T {
                self.data_ptr as *const T
            }

            #[inline]
            pub fn as_mut_ptr(&mut self) -> *mut T {
                self.data_ptr
            }

            #[inline]
            pub fn get(&self) -> T {
                unsafe { core::ptr::read(self.data_ptr) }
            }

            #[inline]
            pub fn set(&mut self, val: T) {
                unsafe {
                    core::ptr::write(self.data_ptr, val);
                }
            }
        }

        impl<T> Drop for MutexGuard<T> {
            #[cfg(windows)]
            fn drop(&mut self) {
                if !core::ptr::is_null(self.lock_ptr) {
                    unsafe {
                        ReleaseSRWLockExclusive(self.lock_ptr);
                    }
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                if !core::ptr::is_null(self.lock_ptr) {
                    unsafe {
                        pthread_mutex_unlock(self.lock_ptr);
                    }
                }
            }
        }

        pub struct RwLock<T> {
            pub lock_bytes: [u64; 8],
            pub data: T,
        }

        pub struct RwLockReadGuard<T> {
            pub lock_ptr: *mut u8,
            pub data_ptr: *const T,
        }

        pub struct RwLockWriteGuard<T> {
            pub lock_ptr: *mut u8,
            pub data_ptr: *mut T,
        }

        impl<T> RwLock<T> {
            #[cfg(windows)]
            pub fn new(value: T) -> RwLock<T> {
                let mut rw: RwLock<T> = RwLock {
                    lock_bytes: [0u64; 8],
                    data: value,
                };
                unsafe {
                    InitializeSRWLock(rw.lock_bytes.as_mut_ptr() as *mut u8);
                }
                rw
            }

            #[cfg(unix)]
            pub fn new(value: T) -> RwLock<T> {
                let mut rw: RwLock<T> = RwLock {
                    lock_bytes: [0u64; 8],
                    data: value,
                };
                unsafe {
                    pthread_rwlock_init(rw.lock_bytes.as_mut_ptr() as *mut u8, core::ptr::null());
                }
                rw
            }

            #[cfg(windows)]
            pub fn read(&self) -> Result<RwLockReadGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_ptr() as *mut u8;
                unsafe {
                    AcquireSRWLockShared(lp);
                }
                Ok(RwLockReadGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &self.data as *const T,
                })
            }

            #[cfg(unix)]
            pub fn read(&self) -> Result<RwLockReadGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_ptr() as *mut u8;
                unsafe {
                    pthread_rwlock_rdlock(lp);
                }
                Ok(RwLockReadGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &self.data as *const T,
                })
            }

            #[cfg(windows)]
            pub fn write(&self) -> Result<RwLockWriteGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_ptr() as *mut u8;
                unsafe {
                    AcquireSRWLockExclusive(lp);
                }
                Ok(RwLockWriteGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &self.data as *const T as *mut T,
                })
            }

            #[cfg(unix)]
            pub fn write(&self) -> Result<RwLockWriteGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_ptr() as *mut u8;
                unsafe {
                    pthread_rwlock_wrlock(lp);
                }
                Ok(RwLockWriteGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &self.data as *const T as *mut T,
                })
            }
        }

        impl<T> RwLockReadGuard<T> {
            #[inline]
            pub fn get(&self) -> T {
                unsafe { core::ptr::read(self.data_ptr) }
            }
        }

        impl<T> RwLockWriteGuard<T> {
            #[inline]
            pub fn get(&self) -> T {
                unsafe { core::ptr::read(self.data_ptr) }
            }

            #[inline]
            pub fn set(&mut self, val: T) {
                unsafe {
                    core::ptr::write(self.data_ptr, val);
                }
            }
        }

        impl<T> Drop for RwLockReadGuard<T> {
            #[cfg(windows)]
            fn drop(&mut self) {
                unsafe {
                    ReleaseSRWLockShared(self.lock_ptr);
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                unsafe {
                    pthread_rwlock_unlock(self.lock_ptr);
                }
            }
        }

        impl<T> Drop for RwLockWriteGuard<T> {
            #[cfg(windows)]
            fn drop(&mut self) {
                unsafe {
                    ReleaseSRWLockExclusive(self.lock_ptr);
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                unsafe {
                    pthread_rwlock_unlock(self.lock_ptr);
                }
            }
        }

        pub struct Condvar {
            pub cond_bytes: [u64; 8],
        }

        impl Condvar {
            #[cfg(windows)]
            pub fn new() -> Condvar {
                let mut c: Condvar = Condvar {
                    cond_bytes: [0u64; 8],
                };
                unsafe {
                    InitializeConditionVariable(c.cond_bytes.as_mut_ptr() as *mut u8);
                }
                c
            }

            #[cfg(unix)]
            pub fn new() -> Condvar {
                let mut c: Condvar = Condvar {
                    cond_bytes: [0u64; 8],
                };
                unsafe {
                    pthread_cond_init(c.cond_bytes.as_mut_ptr() as *mut u8, core::ptr::null());
                }
                c
            }

            #[cfg(windows)]
            pub fn notify_one(&self) {
                unsafe {
                    WakeConditionVariable(self.cond_bytes.as_ptr() as *mut u8);
                }
            }

            #[cfg(unix)]
            pub fn notify_one(&self) {
                unsafe {
                    pthread_cond_signal(self.cond_bytes.as_ptr() as *mut u8);
                }
            }

            #[cfg(windows)]
            pub fn notify_all(&self) {
                unsafe {
                    WakeAllConditionVariable(self.cond_bytes.as_ptr() as *mut u8);
                }
            }

            #[cfg(unix)]
            pub fn notify_all(&self) {
                unsafe {
                    pthread_cond_broadcast(self.cond_bytes.as_ptr() as *mut u8);
                }
            }

            #[cfg(windows)]
            pub fn wait<T>(&self, mut guard: MutexGuard<T>) -> Result<MutexGuard<T>, i32> {
                let lp: *mut u8 = guard.lock_ptr;
                let dp: *mut T = guard.data_ptr;
                guard.lock_ptr = core::ptr::null_mut();
                unsafe {
                    SleepConditionVariableSRW(
                        self.cond_bytes.as_ptr() as *mut u8,
                        lp,
                        0xFFFFFFFFu32,
                        0u32,
                    );
                }
                Ok(MutexGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: dp,
                })
            }

            #[cfg(unix)]
            pub fn wait<T>(&self, mut guard: MutexGuard<T>) -> Result<MutexGuard<T>, i32> {
                let lp: *mut u8 = guard.lock_ptr;
                let dp: *mut T = guard.data_ptr;
                guard.lock_ptr = core::ptr::null_mut();
                unsafe {
                    pthread_cond_wait(self.cond_bytes.as_ptr() as *mut u8, lp);
                }
                Ok(MutexGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: dp,
                })
            }
        }

        pub struct OnceLock<T> {
            pub state: core::sync::atomic::AtomicUsize,
            pub ptr: core::sync::atomic::AtomicUsize,
        }

        impl<T> OnceLock<T> {
            pub fn new() -> OnceLock<T> {
                OnceLock {
                    state: core::sync::atomic::AtomicUsize::new(0usize),
                    ptr: core::sync::atomic::AtomicUsize::new(0usize),
                }
            }

            fn __alloc_and_store(&self, value: T) -> *const T {
                let sz: usize = core::mem::size_of::<T>();
                let al: usize = core::mem::align_of::<T>();
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(
                        if sz == 0usize { 1usize } else { sz },
                        if al == 0usize { 1usize } else { al },
                    );
                    let typed: *mut T = raw as *mut T;
                    core::ptr::write(typed, value);
                    self.ptr
                        .store(typed as usize, core::sync::atomic::Ordering::Release);
                    self.state
                        .store(2usize, core::sync::atomic::Ordering::Release);
                    typed as *const T
                }
            }

            pub fn set(&self, value: T) -> Result<i32, i32> {
                let won: bool = match self.state.compare_exchange(
                    0usize,
                    1usize,
                    core::sync::atomic::Ordering::AcqRel,
                    core::sync::atomic::Ordering::Acquire,
                ) {
                    Ok(_) => true,
                    Err(_) => false,
                };
                if !won {
                    return Err(-1);
                }
                let _ = self.__alloc_and_store(value);
                Ok(0)
            }

            #[inline]
            pub fn get(&self) -> Option<T> {
                if self.state.load(core::sync::atomic::Ordering::Acquire) != 2usize {
                    return None;
                }
                let typed: *const T = self.ptr.load(core::sync::atomic::Ordering::Acquire) as *const T;
                unsafe { Some(core::ptr::read(typed)) }
            }

            pub fn get_or_init<F>(&self, f: F) -> &T {
                loop {
                    let st: usize = self.state.load(core::sync::atomic::Ordering::Acquire);
                    if st == 2usize {
                        let typed: *const T =
                            self.ptr.load(core::sync::atomic::Ordering::Acquire) as *const T;
                        return unsafe { &*typed };
                    }
                    if st == 0usize {
                        let won: bool = match self.state.compare_exchange(
                            0usize,
                            1usize,
                            core::sync::atomic::Ordering::AcqRel,
                            core::sync::atomic::Ordering::Acquire,
                        ) {
                            Ok(_) => true,
                            Err(_) => false,
                        };
                        if won {
                            let val: T = f();
                            let typed: *const T = self.__alloc_and_store(val);
                            return unsafe { &*typed };
                        }
                    }
                }
            }
        }

        impl<T> Drop for OnceLock<T> {
            fn drop(&mut self) {
                let raw_ptr: usize = self.ptr.load(core::sync::atomic::Ordering::Acquire);
                if self.state.load(core::sync::atomic::Ordering::Acquire) == 2usize
                    && raw_ptr != 0usize
                {
                    let sz: usize = core::mem::size_of::<T>();
                    let al: usize = core::mem::align_of::<T>();
                    let eff_sz: usize = if sz == 0usize { 1usize } else { sz };
                    let eff_al: usize = if al == 0usize { 1usize } else { al };
                    let typed: *mut T = raw_ptr as *mut T;
                    unsafe {
                        let _val: T = core::ptr::read(typed);
                        __rux_rt_dealloc(typed as *mut u8, eff_sz, eff_al);
                    }
                    self.ptr.store(0usize, core::sync::atomic::Ordering::Release);
                }
            }
        }

        pub struct BarrierWaitResult {
            pub is_leader: bool,
        }

        pub struct Barrier {
            pub target: usize,
            pub count: core::sync::atomic::AtomicUsize,
        }

        impl Barrier {
            pub fn new(n: usize) -> Barrier {
                Barrier {
                    target: n,
                    count: core::sync::atomic::AtomicUsize::new(0usize),
                }
            }

            pub fn wait(&self) -> BarrierWaitResult {
                let prev: usize = self
                    .count
                    .fetch_add(1usize, core::sync::atomic::Ordering::SeqCst);
                let is_leader: bool = (prev + 1usize) == self.target;
                BarrierWaitResult { is_leader }
            }
        }

        pub mod mpsc {
            #[cfg(windows)]
            fn init_chan_sync(lock_ptr: *mut u8, cond_ptr: *mut u8) {
                unsafe {
                    InitializeSRWLock(lock_ptr);
                    InitializeConditionVariable(cond_ptr);
                }
            }

            #[cfg(unix)]
            fn init_chan_sync(lock_ptr: *mut u8, cond_ptr: *mut u8) {
                unsafe {
                    pthread_mutex_init(lock_ptr, core::ptr::null());
                    pthread_cond_init(cond_ptr, core::ptr::null());
                }
            }

            #[cfg(windows)]
            fn lock_chan(lock_ptr: *mut u8) {
                unsafe {
                    AcquireSRWLockExclusive(lock_ptr);
                }
            }

            #[cfg(unix)]
            fn lock_chan(lock_ptr: *mut u8) {
                unsafe {
                    pthread_mutex_lock(lock_ptr);
                }
            }

            #[cfg(windows)]
            fn unlock_chan(lock_ptr: *mut u8) {
                unsafe {
                    ReleaseSRWLockExclusive(lock_ptr);
                }
            }

            #[cfg(unix)]
            fn unlock_chan(lock_ptr: *mut u8) {
                unsafe {
                    pthread_mutex_unlock(lock_ptr);
                }
            }

            #[cfg(windows)]
            fn wait_chan(cond_ptr: *mut u8, lock_ptr: *mut u8) {
                unsafe {
                    SleepConditionVariableSRW(
                        cond_ptr,
                        lock_ptr,
                        0xFFFFFFFFu32,
                        0u32,
                    );
                }
            }

            #[cfg(unix)]
            fn wait_chan(cond_ptr: *mut u8, lock_ptr: *mut u8) {
                unsafe {
                    pthread_cond_wait(cond_ptr, lock_ptr);
                }
            }

            #[cfg(windows)]
            fn wake_chan(cond_ptr: *mut u8) {
                unsafe {
                    WakeAllConditionVariable(cond_ptr);
                }
            }

            #[cfg(unix)]
            fn wake_chan(cond_ptr: *mut u8) {
                unsafe {
                    pthread_cond_broadcast(cond_ptr);
                }
            }

            pub struct ChannelState<T> {
                pub lock_bytes: [u64; 8],
                pub cond_bytes: [u64; 8],
                pub senders: core::sync::atomic::AtomicUsize,
                pub has_rx: core::sync::atomic::AtomicUsize,
                pub queue: Vec<T>,
                pub head: usize,
                pub closed: bool,
            }

            pub struct Sender<T> {
                pub state: *mut ChannelState<T>,
            }

            pub struct Receiver<T> {
                pub state: *mut ChannelState<T>,
            }

            pub struct ChannelPair<T> {
                pub tx: Sender<T>,
                pub rx: Receiver<T>,
            }

            pub fn channel<T>() -> ChannelPair<T> {
                let sz: usize = core::mem::size_of::<ChannelState<T>>();
                let al: usize = core::mem::align_of::<ChannelState<T>>();
                let eff_sz: usize = if sz == 0usize { 160usize } else { sz };
                let eff_al: usize = if al < 8usize { 8usize } else { al };
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc_zeroed(eff_sz, eff_al);
                    let st: *mut ChannelState<T> = raw as *mut ChannelState<T>;
                    core::ptr::write(
                        st,
                        ChannelState::<T> {
                            lock_bytes: [0u64; 8],
                            cond_bytes: [0u64; 8],
                            senders: core::sync::atomic::AtomicUsize::new(1usize),
                            has_rx: core::sync::atomic::AtomicUsize::new(1usize),
                            queue: Vec::new(),
                            head: 0usize,
                            closed: false,
                        },
                    );
                    init_chan_sync(
                        (*st).lock_bytes.as_mut_ptr() as *mut u8,
                        (*st).cond_bytes.as_mut_ptr() as *mut u8,
                    );
                    ChannelPair::<T> {
                        tx: Sender::<T> { state: st },
                        rx: Receiver::<T> { state: st },
                    }
                }
            }

            impl<T> Sender<T> {
                pub fn send(&self, val: T) -> Result<i32, i32> {
                    let mut st: *mut ChannelState<T> = self.state;
                    if core::ptr::is_null(st) {
                        return Err(-1);
                    }
                    unsafe {
                        let lp: *mut u8 = (*st).lock_bytes.as_ptr() as *mut u8;
                        let cp: *mut u8 = (*st).cond_bytes.as_ptr() as *mut u8;
                        lock_chan(lp);
                        if (*st).closed
                            || (*st)
                                .has_rx
                                .load(core::sync::atomic::Ordering::Acquire)
                                == 0usize
                        {
                            unlock_chan(lp);
                            return Err(-1);
                        }
                        (*st).queue.push(val);
                        wake_chan(cp);
                        unlock_chan(lp);
                        Ok(0)
                    }
                }

                pub fn clone(&self) -> Sender<T> {
                    let st: *mut ChannelState<T> = self.state;
                    if !core::ptr::is_null(st) {
                        unsafe {
                            (*st)
                                .senders
                                .fetch_add(1usize, core::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    Sender::<T> { state: st }
                }
            }

            impl<T> Drop for Sender<T> {
                fn drop(&mut self) {
                    let st: *mut ChannelState<T> = self.state;
                    if core::ptr::is_null(st) {
                        return;
                    }
                    unsafe {
                        let prev: usize = (*st)
                            .senders
                            .fetch_sub(1usize, core::sync::atomic::Ordering::AcqRel);
                        if prev == 1usize {
                            let lp: *mut u8 = (*st).lock_bytes.as_ptr() as *mut u8;
                            let cp: *mut u8 = (*st).cond_bytes.as_ptr() as *mut u8;
                            lock_chan(lp);
                            (*st).closed = true;
                            wake_chan(cp);
                            let rx_alive: usize = (*st)
                                .has_rx
                                .load(core::sync::atomic::Ordering::Acquire);
                            unlock_chan(lp);
                            if rx_alive == 0usize {
                                let _owned: ChannelState<T> = core::ptr::read(st);
                                let sz: usize = core::mem::size_of::<ChannelState<T>>();
                                let al: usize = core::mem::align_of::<ChannelState<T>>();
                                __rux_rt_dealloc(
                                    st as *mut u8,
                                    if sz == 0usize { 160usize } else { sz },
                                    if al < 8usize { 8usize } else { al },
                                );
                            }
                        }
                    }
                }
            }

            impl<T> Receiver<T> {
                fn pop_impl(&self, blocking: bool) -> Result<T, i32> {
                    let mut st: *mut ChannelState<T> = self.state;
                    if core::ptr::is_null(st) {
                        return Err(-1);
                    }
                    unsafe {
                        let lp: *mut u8 = (*st).lock_bytes.as_ptr() as *mut u8;
                        let cp: *mut u8 = (*st).cond_bytes.as_ptr() as *mut u8;
                        lock_chan(lp);
                        if blocking {
                            while (*st).head >= (*st).queue.len() && !(*st).closed {
                                wait_chan(cp, lp);
                            }
                        }
                        let h: usize = (*st).head;
                        let len: usize = (*st).queue.len();
                        if h >= len {
                            unlock_chan(lp);
                            return Err(-1);
                        }
                        let qptr: *const T = (*st).queue.as_ptr();
                        let val: T = core::ptr::read(qptr.add(h));
                        (*st).head = h + 1usize;
                        if (*st).head >= len {
                            (*st).queue.clear();
                            (*st).head = 0usize;
                        }
                        unlock_chan(lp);
                        Ok(val)
                    }
                }

                pub fn try_recv(&self) -> Result<T, i32> {
                    self.pop_impl(false)
                }

                pub fn recv(&self) -> Result<T, i32> {
                    self.pop_impl(true)
                }
            }

            impl<T> Drop for Receiver<T> {
                fn drop(&mut self) {
                    if core::ptr::is_null(self.state) {
                        return;
                    }
                    unsafe {
                        let lp: *mut u8 = (*self.state).lock_bytes.as_ptr() as *mut u8;
                        lock_chan(lp);
                        (*self.state)
                            .has_rx
                            .store(0usize, core::sync::atomic::Ordering::Release);
                        let no_senders: bool = (*self.state)
                            .senders
                            .load(core::sync::atomic::Ordering::Acquire)
                            == 0usize;
                        unlock_chan(lp);
                        if no_senders {
                            let _owned: ChannelState<T> = core::ptr::read(self.state);
                            let sz: usize = core::mem::size_of::<ChannelState<T>>();
                            let al: usize = core::mem::align_of::<ChannelState<T>>();
                            __rux_rt_dealloc(
                                self.state as *mut u8,
                                if sz == 0usize { 160usize } else { sz },
                                if al < 8usize { 8usize } else { al },
                            );
                        }
                    }
                }
            }
        }
    }
}
