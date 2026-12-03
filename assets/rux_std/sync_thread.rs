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

        pub struct JoinHandle<T> {
            pub handle: usize,
            pub result_ptr: *mut T,
            pub panicked: bool,
        }

        impl<T> JoinHandle<T> {
            #[inline]
            pub fn thread(&self) -> Thread {
                Thread {
                    id: self.handle as u64,
                }
            }

            #[cfg(windows)]
            pub fn join(self) -> Result<T, usize> {
                unsafe {
                    WaitForSingleObject(self.handle, 0xFFFFFFFFu32);
                    if self.panicked {
                        return Err(1usize);
                    }
                    let val: T = core::ptr::read(self.result_ptr);
                    __rux_rt_dealloc(
                        self.result_ptr as *mut u8,
                        core::mem::size_of::<T>(),
                        core::mem::align_of::<T>(),
                    );
                    Ok(val)
                }
            }

            #[cfg(unix)]
            pub fn join(self) -> Result<T, usize> {
                let mut ret: *mut u8 = core::ptr::null_mut();
                unsafe {
                    pthread_join(self.handle, &mut ret as *mut *mut u8);
                    if self.panicked {
                        return Err(1usize);
                    }
                    let val: T = core::ptr::read(self.result_ptr);
                    __rux_rt_dealloc(
                        self.result_ptr as *mut u8,
                        core::mem::size_of::<T>(),
                        core::mem::align_of::<T>(),
                    );
                    Ok(val)
                }
            }
        }

        #[cfg(windows)]
        pub fn spawn<T>(start_fn: usize, arg: *mut u8) -> JoinHandle<T> {
            let mut tid: u32 = 0u32;
            let h: usize = unsafe {
                CreateThread(
                    core::ptr::null_mut(),
                    0usize,
                    start_fn,
                    arg,
                    0u32,
                    &mut tid as *mut u32,
                )
            };
            JoinHandle {
                handle: h,
                result_ptr: arg as *mut T,
                panicked: false,
            }
        }

        #[cfg(unix)]
        pub fn spawn<T>(start_fn: usize, arg: *mut u8) -> JoinHandle<T> {
            let mut tid: usize = 0usize;
            unsafe {
                pthread_create(&mut tid as *mut usize, core::ptr::null(), start_fn, arg);
            }
            JoinHandle {
                handle: tid,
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
            pub fn lock(&mut self) -> Result<MutexGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_mut_ptr() as *mut u8;
                unsafe {
                    AcquireSRWLockExclusive(lp);
                }
                Ok(MutexGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &mut self.data as *mut T,
                })
            }

            #[cfg(unix)]
            pub fn lock(&mut self) -> Result<MutexGuard<T>, i32> {
                let lp: *mut u8 = self.lock_bytes.as_mut_ptr() as *mut u8;
                unsafe {
                    pthread_mutex_lock(lp);
                }
                Ok(MutexGuard::<T> {
                    lock_ptr: lp,
                    data_ptr: &mut self.data as *mut T,
                })
            }
        }

        impl<T> Drop for MutexGuard<T> {
            #[cfg(windows)]
            fn drop(&mut self) {
                unsafe {
                    ReleaseSRWLockExclusive(self.lock_ptr);
                }
            }

            #[cfg(unix)]
            fn drop(&mut self) {
                unsafe {
                    pthread_mutex_unlock(self.lock_ptr);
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
            pub fn notify_one(&mut self) {
                unsafe {
                    WakeConditionVariable(self.cond_bytes.as_mut_ptr() as *mut u8);
                }
            }

            #[cfg(unix)]
            pub fn notify_one(&mut self) {
                unsafe {
                    pthread_cond_signal(self.cond_bytes.as_mut_ptr() as *mut u8);
                }
            }

            #[cfg(windows)]
            pub fn notify_all(&mut self) {
                unsafe {
                    WakeAllConditionVariable(self.cond_bytes.as_mut_ptr() as *mut u8);
                }
            }

            #[cfg(unix)]
            pub fn notify_all(&mut self) {
                unsafe {
                    pthread_cond_broadcast(self.cond_bytes.as_mut_ptr() as *mut u8);
                }
            }
        }

        pub struct OnceLock<T> {
            pub state: core::sync::atomic::AtomicUsize,
            pub ptr: *mut T,
        }

        impl<T> OnceLock<T> {
            pub fn new() -> OnceLock<T> {
                OnceLock {
                    state: core::sync::atomic::AtomicUsize::new(0usize),
                    ptr: core::ptr::null_mut(),
                }
            }

            pub fn set(&mut self, value: T) -> Result<i32, i32> {
                if self.state.load(core::sync::atomic::Ordering::Acquire) != 0usize {
                    return Err(-1);
                }
                let sz: usize = core::mem::size_of::<T>();
                let al: usize = core::mem::align_of::<T>();
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(
                        if sz == 0usize { 1usize } else { sz },
                        if al == 0usize { 1usize } else { al },
                    );
                    let typed: *mut T = raw as *mut T;
                    core::ptr::write(typed, value);
                    self.ptr = typed;
                }
                self.state.store(2usize, core::sync::atomic::Ordering::Release);
                Ok(0)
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
            pub struct ChannelState<T> {
                pub queue: Vec<T>,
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
                unsafe {
                    let raw: *mut u8 = __rux_rt_alloc(
                        if sz == 0usize { 24usize } else { sz },
                        if al == 0usize { 8usize } else { al },
                    );
                    let st: *mut ChannelState<T> = raw as *mut ChannelState<T>;
                    core::ptr::write(
                        st,
                        ChannelState::<T> {
                            queue: Vec::new(),
                            closed: false,
                        },
                    );
                    ChannelPair::<T> {
                        tx: Sender::<T> { state: st },
                        rx: Receiver::<T> { state: st },
                    }
                }
            }

            impl<T> Sender<T> {
                pub fn send(&self, val: T) -> Result<i32, i32> {
                    unsafe {
                        if core::ptr::is_null(self.state) || (*self.state).closed {
                            return Err(-1);
                        }
                        (*self.state).queue.push(val);
                        Ok(0)
                    }
                }
            }

            impl<T> Receiver<T> {
                pub fn try_recv(&self) -> Result<T, i32> {
                    unsafe {
                        if core::ptr::is_null(self.state) || (*self.state).queue.is_empty() {
                            return Err(-1);
                        }
                        match (*self.state).queue.pop() {
                            Some(v) => Ok(v),
                            None => Err(-1),
                        }
                    }
                }
            }
        }
    }
}
