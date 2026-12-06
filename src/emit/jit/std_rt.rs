//! Host JIT callbacks for Wave C2 `std` runtime (`alloc`, `tls_get`, `panic_abort`, `catch_unwind`,
//! `unwind_push`, `unwind_pop`, `unwind_raise`) and machine-code `setjmp`/`longjmp` thunks.

use super::{callbacks, platform};
use crate::link::StdHostCallbacks;
use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

const HDR_WORDS: usize = 4; // [user_size, eff_align, counter_arc_raw, reserved]

static NEXT_JIT_TLS_KEY: AtomicU64 = AtomicU64::new(1);
static JIT_STD_ALLOC_PTRS: LazyLock<Mutex<HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
static JIT_INIT_FN_TO_KEY: LazyLock<Mutex<HashMap<usize, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[repr(C)]
struct JitUnwindFrame {
    jmp_buf: [u64; 32],
    prev: *mut JitUnwindFrame,
    drop_head: *mut JitDropNode,
}

#[repr(C)]
struct JitDropNode {
    prev: *mut JitDropNode,
    drop_fn: usize,
    obj_ptr: usize,
}

thread_local! {
    static JIT_STD_LIVE_COUNTER: RefCell<Arc<AtomicIsize>> =
        RefCell::new(Arc::new(AtomicIsize::new(0)));
    static JIT_STD_TLS_MAP: RefCell<HashMap<u64, usize>> = RefCell::new(HashMap::new());
    static JIT_UNWIND_HEAD: Cell<*mut JitUnwindFrame> = const { Cell::new(ptr::null_mut()) };
    static JIT_PANIC_JMP_BUF: Cell<*mut u64> = const { Cell::new(ptr::null_mut()) };
}

pub(super) fn prepare_std_tls_for_run() {
    JIT_STD_LIVE_COUNTER.with(|c| *c.borrow_mut() = Arc::new(AtomicIsize::new(0)));
    JIT_STD_TLS_MAP.with(|m| m.borrow_mut().clear());
    if let Ok(mut map) = JIT_INIT_FN_TO_KEY.lock() {
        map.clear();
    }
    JIT_UNWIND_HEAD.with(|h| h.set(ptr::null_mut()));
    JIT_PANIC_JMP_BUF.with(|p| p.set(ptr::null_mut()));
}

pub(super) fn drain_std_tls_after_run() -> usize {
    let tls_ptrs: Vec<usize> = JIT_STD_TLS_MAP.with(|m| {
        let mut guard = m.borrow_mut();
        let vals: Vec<usize> = guard.values().copied().collect();
        guard.clear();
        vals
    });
    for ptr_addr in tls_ptrs {
        let is_owned_alloc = JIT_STD_ALLOC_PTRS
            .lock()
            .map(|s| s.contains(&ptr_addr))
            .unwrap_or(false);
        if is_owned_alloc {
            host_jit_dealloc(ptr_addr as *mut u8, 0, 8);
        }
    }
    if let Ok(mut map) = JIT_INIT_FN_TO_KEY.lock() {
        map.clear();
    }
    let live = JIT_STD_LIVE_COUNTER.with(|c| {
        let prev = std::mem::replace(&mut *c.borrow_mut(), Arc::new(AtomicIsize::new(0)));
        prev.load(Ordering::SeqCst).max(0) as usize
    });
    JIT_UNWIND_HEAD.with(|h| h.set(ptr::null_mut()));
    JIT_PANIC_JMP_BUF.with(|p| p.set(ptr::null_mut()));
    live
}

/// Returns live `host_jit_alloc` count on the current thread (for leak verification).
pub fn host_jit_std_live_alloc_count() -> usize {
    JIT_STD_LIVE_COUNTER.with(|c| c.borrow().load(Ordering::SeqCst).max(0) as usize)
}

#[inline]
fn normalize_align(align: usize) -> usize {
    let a = align.max(16);
    if a.is_power_of_two() {
        a
    } else {
        a.checked_next_power_of_two().unwrap_or(16)
    }
}

unsafe fn alloc_with_header(size: usize, align: usize, zeroed: bool) -> *mut u8 {
    let eff_align = normalize_align(align);
    let hdr_pad = eff_align.max(HDR_WORDS * std::mem::size_of::<usize>());
    let Some(total) = size.checked_add(hdr_pad) else {
        return ptr::null_mut();
    };
    let Ok(layout) = Layout::from_size_align(total, eff_align) else {
        return ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero power-of-two align and `total >= hdr_pad > 0`.
    let raw = unsafe {
        if zeroed {
            alloc_zeroed(layout)
        } else {
            alloc(layout)
        }
    };
    if raw.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `hdr_pad >= 32` and `raw + hdr_pad` is aligned to `eff_align`.
    unsafe {
        let user_ptr = raw.add(hdr_pad);
        let counter = JIT_STD_LIVE_COUNTER.with(|c| Arc::clone(&c.borrow()));
        counter.fetch_add(1, Ordering::SeqCst);
        let hdr = (user_ptr as *mut usize).sub(HDR_WORDS);
        *hdr = size;
        *hdr.add(1) = eff_align;
        *hdr.add(2) = Arc::into_raw(counter) as usize;
        *hdr.add(3) = 0;
        if let Ok(mut set) = JIT_STD_ALLOC_PTRS.lock() {
            set.insert(user_ptr as usize);
        }
        user_ptr
    }
}

/// Host callback for `__rux_rt_alloc(size, align) -> *mut u8`.
pub extern "C" fn host_jit_alloc(size: usize, align: usize) -> *mut u8 {
    // SAFETY: Allocates with aligned layout header immediately preceding returned pointer.
    unsafe { alloc_with_header(size, align, false) }
}

/// Host callback for `__rux_rt_alloc_zeroed(size, align) -> *mut u8`.
pub extern "C" fn host_jit_alloc_zeroed(size: usize, align: usize) -> *mut u8 {
    // SAFETY: Allocates zeroed memory with aligned layout header.
    unsafe { alloc_with_header(size, align, true) }
}

/// Host callback for `__rux_rt_dealloc(ptr, size, align)`.
pub extern "C" fn host_jit_dealloc(ptr: *mut u8, _size: usize, _align: usize) {
    if ptr.is_null() {
        return;
    }
    if let Ok(mut set) = JIT_STD_ALLOC_PTRS.lock() {
        if !set.remove(&(ptr as usize)) {
            return;
        }
    }
    // SAFETY: `ptr` was returned by `alloc_with_header` and carries `[user_size, eff_align, counter_raw, 0]`.
    unsafe {
        let hdr = (ptr as *const usize).sub(HDR_WORDS);
        let old_size = *hdr;
        let eff_align = *hdr.add(1);
        let counter_raw = *hdr.add(2) as *const AtomicIsize;
        let hdr_pad = eff_align.max(HDR_WORDS * std::mem::size_of::<usize>());
        let raw = ptr.sub(hdr_pad);
        if !counter_raw.is_null() {
            let counter = Arc::from_raw(counter_raw);
            counter.fetch_sub(1, Ordering::SeqCst);
        }
        let layout = Layout::from_size_align_unchecked(old_size + hdr_pad, eff_align);
        dealloc(raw, layout);
    }
}

/// Host callback for `__rux_rt_realloc(ptr, new_size, align) -> *mut u8`.
pub extern "C" fn host_jit_realloc(ptr: *mut u8, new_size: usize, align: usize) -> *mut u8 {
    if ptr.is_null() {
        return host_jit_alloc(new_size, align);
    }
    if new_size == 0 {
        host_jit_dealloc(ptr, 0, align);
        return ptr::null_mut();
    }
    // SAFETY: `ptr` carries `[old_size, eff_align]` immediately preceding it.
    unsafe {
        let hdr = (ptr as *const usize).sub(HDR_WORDS);
        let old_size = *hdr;
        let new_ptr = host_jit_alloc(new_size, align);
        if new_ptr.is_null() {
            return ptr::null_mut();
        }
        let copy_len = old_size.min(new_size);
        if copy_len > 0 {
            ptr::copy_nonoverlapping(ptr, new_ptr, copy_len);
        }
        host_jit_dealloc(ptr, old_size, align);
        new_ptr
    }
}

/// Host callback for `__rux_rt_tls_get(key_slot: *mut u64, init_fn: usize) -> *mut u8`.
pub extern "C" fn host_jit_tls_get(key_slot: *mut u64, init_fn: usize) -> *mut u8 {
    if key_slot.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `key_slot` points to an aligned 64-bit TLS key slot initialized lazily once.
    let slot_atomic = unsafe { AtomicU64::from_ptr(key_slot) };
    let mut key = slot_atomic.load(Ordering::Acquire);
    if key == 0 {
        let mut reused = 0u64;
        if init_fn != 0 {
            if let Ok(map) = JIT_INIT_FN_TO_KEY.lock() {
                if let Some(&k) = map.get(&init_fn) {
                    reused = k;
                }
            }
        }
        if reused != 0 {
            match slot_atomic.compare_exchange(0, reused, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => key = reused,
                Err(winner) => key = winner,
            }
        } else {
            let cand = NEXT_JIT_TLS_KEY.fetch_add(1, Ordering::Relaxed);
            match slot_atomic.compare_exchange(0, cand, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => key = cand,
                Err(winner) => key = winner,
            }
            if init_fn != 0 {
                if let Ok(mut map) = JIT_INIT_FN_TO_KEY.lock() {
                    key = *map.entry(init_fn).or_insert(key);
                }
            }
        }
    }

    if let Some(existing) = JIT_STD_TLS_MAP.with(|m| m.borrow().get(&key).copied()) {
        if existing != 0 {
            return existing as *mut u8;
        }
    }

    if init_fn == 0 {
        return ptr::null_mut();
    }
    // SAFETY: `init_fn` is a valid C-ABI `extern "C" fn() -> *mut u8`.
    let init: extern "C" fn() -> *mut u8 = unsafe { std::mem::transmute(init_fn) };
    let val = init();
    JIT_STD_TLS_MAP.with(|m| {
        m.borrow_mut().insert(key, val as usize);
    });
    val
}

/// Host callback for `__rux_rt_panic_abort(msg_ptr, msg_len)`.
/// Captures any diagnostic text, flags failure code `101`, and unwinds to `JitExecutor` if active.
pub extern "C" fn host_jit_panic_abort(msg_ptr: *const u8, msg_len: usize) {
    if !msg_ptr.is_null() && msg_len > 0 {
        // SAFETY: Caller passes a valid UTF-8 byte slice `(msg_ptr, msg_len)`.
        let raw = unsafe { slice::from_raw_parts(msg_ptr, msg_len) };
        let text = String::from_utf8_lossy(raw);
        callbacks::append_jit_stdout(&text);
    }
    callbacks::mark_jit_panic_abort();
    let trap_buf = JIT_PANIC_JMP_BUF.with(|p| p.get());
    if !trap_buf.is_null() {
        let (_, longjmp_fn) = get_unwind_thunks();
        // SAFETY: `trap_buf` was populated by `setjmp_call` in `call_with_panic_trap`.
        unsafe { longjmp_fn(trap_buf, 101) };
    }
}

/// Host callback for `__rux_rt_catch_unwind(fn_ptr, env_ptr) -> usize`.
pub extern "C" fn host_jit_catch_unwind(fn_ptr: usize, env_ptr: usize) -> usize {
    if fn_ptr == 0 {
        return 0;
    }
    let mut frame = JitUnwindFrame {
        jmp_buf: [0u64; 32],
        prev: JIT_UNWIND_HEAD.with(|h| h.get()),
        drop_head: ptr::null_mut(),
    };
    JIT_UNWIND_HEAD.with(|h| h.set(&mut frame as *mut JitUnwindFrame));
    let (setjmp_call_fn, _) = get_unwind_thunks();
    // SAFETY: `frame.jmp_buf` is valid for the duration of `setjmp_call_fn`; no Rust Drop values live in this frame.
    let rc = unsafe { setjmp_call_fn(frame.jmp_buf.as_mut_ptr(), fn_ptr, env_ptr) };
    JIT_UNWIND_HEAD.with(|h| h.set(frame.prev));
    rc
}

/// Host callback for `__rux_rt_unwind_push(drop_fn, obj_ptr) -> usize`.
pub extern "C" fn host_jit_unwind_push(drop_fn: usize, obj_ptr: usize) -> usize {
    let frame = JIT_UNWIND_HEAD.with(|h| h.get());
    if frame.is_null() {
        return 0;
    }
    // SAFETY: `frame` points to an active `JitUnwindFrame` on the current thread's call stack.
    unsafe {
        let node = Box::into_raw(Box::new(JitDropNode {
            prev: (*frame).drop_head,
            drop_fn,
            obj_ptr,
        }));
        (*frame).drop_head = node;
        node as usize
    }
}

/// Host callback for `__rux_rt_unwind_pop(node_token: usize)`.
pub extern "C" fn host_jit_unwind_pop(node_token: usize) {
    if node_token == 0 {
        return;
    }
    let node_ptr = node_token as *mut JitDropNode;
    let frame = JIT_UNWIND_HEAD.with(|h| h.get());
    // SAFETY: `node_ptr` was created by `host_jit_unwind_push` and not yet freed.
    unsafe {
        if !frame.is_null() {
            let mut cur = &mut (*frame).drop_head as *mut *mut JitDropNode;
            while !(*cur).is_null() {
                if *cur == node_ptr {
                    *cur = (*node_ptr).prev;
                    break;
                }
                cur = &mut (**cur).prev as *mut *mut JitDropNode;
            }
        }
        drop(Box::from_raw(node_ptr));
    }
}

/// Host callback for `__rux_rt_unwind_raise(payload_ptr: usize)`.
pub extern "C" fn host_jit_unwind_raise(payload_ptr: usize) {
    let payload = if payload_ptr == 0 { 1 } else { payload_ptr };
    let frame = JIT_UNWIND_HEAD.with(|h| h.get());
    if frame.is_null() {
        host_jit_panic_abort(ptr::null(), 0);
        return;
    }
    // SAFETY: `frame` is active on this thread; we drain `drop_head` LIFO, pop `frame`, and `longjmp`.
    unsafe {
        while !(*frame).drop_head.is_null() {
            let node_ptr = (*frame).drop_head;
            (*frame).drop_head = (*node_ptr).prev;
            let drop_fn = (*node_ptr).drop_fn;
            let obj_ptr = (*node_ptr).obj_ptr;
            drop(Box::from_raw(node_ptr));
            if drop_fn != 0 {
                let df: extern "C" fn(usize) = std::mem::transmute(drop_fn);
                df(obj_ptr);
            }
        }
        JIT_UNWIND_HEAD.with(|h| h.set((*frame).prev));
        let (_, longjmp_fn) = get_unwind_thunks();
        longjmp_fn((*frame).jmp_buf.as_mut_ptr(), payload);
    }
}

/// Builds the `StdHostCallbacks` table for `HostRuntimeCallbacks::std_cb`.
pub(super) fn build_std_host_callbacks() -> StdHostCallbacks {
    let f_alloc: extern "C" fn(usize, usize) -> *mut u8 = host_jit_alloc;
    let f_zero: extern "C" fn(usize, usize) -> *mut u8 = host_jit_alloc_zeroed;
    let f_realloc: extern "C" fn(*mut u8, usize, usize) -> *mut u8 = host_jit_realloc;
    let f_dealloc: extern "C" fn(*mut u8, usize, usize) = host_jit_dealloc;
    let f_tls: extern "C" fn(*mut u64, usize) -> *mut u8 = host_jit_tls_get;
    let f_panic: extern "C" fn(*const u8, usize) = host_jit_panic_abort;
    let f_catch: extern "C" fn(usize, usize) -> usize = host_jit_catch_unwind;
    let f_push: extern "C" fn(usize, usize) -> usize = host_jit_unwind_push;
    let f_pop: extern "C" fn(usize) = host_jit_unwind_pop;
    let f_raise: extern "C" fn(usize) = host_jit_unwind_raise;
    StdHostCallbacks {
        heap_alloc_fn: f_alloc as usize,
        heap_alloc_zeroed_fn: f_zero as usize,
        heap_realloc_fn: f_realloc as usize,
        heap_dealloc_fn: f_dealloc as usize,
        tls_get_fn: f_tls as usize,
        panic_abort_fn: f_panic as usize,
        catch_unwind_fn: f_catch as usize,
        unwind_push_fn: f_push as usize,
        unwind_pop_fn: f_pop as usize,
        unwind_raise_fn: f_raise as usize,
    }
}

/// Resolves any `__rux_rt_*` dynamic symbol directly to its host JIT callback address.
pub(super) fn resolve_std_rt_symbol(sym_name: &str) -> Option<u64> {
    let cb = build_std_host_callbacks();
    let addr = match sym_name {
        "__rux_rt_alloc" => cb.heap_alloc_fn,
        "__rux_rt_alloc_zeroed" => cb.heap_alloc_zeroed_fn,
        "__rux_rt_realloc" => cb.heap_realloc_fn,
        "__rux_rt_dealloc" => cb.heap_dealloc_fn,
        "__rux_rt_tls_get" => cb.tls_get_fn,
        "__rux_rt_panic_abort" => cb.panic_abort_fn,
        "__rux_rt_catch_unwind" => cb.catch_unwind_fn,
        "__rux_rt_unwind_push" => cb.unwind_push_fn,
        "__rux_rt_unwind_pop" => cb.unwind_pop_fn,
        "__rux_rt_unwind_raise" => cb.unwind_raise_fn,
        _ => return None,
    };
    Some(addr as u64)
}

#[repr(C)]
struct JitEntryArgs {
    entry_fn: unsafe extern "C" fn(i32, i32) -> i32,
    arg0: i32,
    arg1: i32,
    ret: i32,
}

extern "C" fn jit_entry_bridge(env_ptr: usize) {
    // SAFETY: `env_ptr` points to `JitEntryArgs` on the caller's stack.
    unsafe {
        let args = &mut *(env_ptr as *mut JitEntryArgs);
        args.ret = (args.entry_fn)(args.arg0, args.arg1);
    }
}

/// Invokes a JIT entry point under a root panic trap so `PanicAbort` returns exit code `101`.
pub(super) unsafe fn call_with_panic_trap(
    entry_fn: unsafe extern "C" fn(i32, i32) -> i32,
    arg0: i32,
    arg1: i32,
) -> i32 {
    let mut args = JitEntryArgs {
        entry_fn,
        arg0,
        arg1,
        ret: 0,
    };
    let mut trap_buf = [0u64; 32];
    let prev = JIT_PANIC_JMP_BUF.with(|p| p.replace(trap_buf.as_mut_ptr()));
    let bridge: extern "C" fn(usize) = jit_entry_bridge;
    let (setjmp_call_fn, _) = get_unwind_thunks();
    // SAFETY: `trap_buf` lives for this call; `bridge` receives `&mut args`.
    let rc = unsafe {
        setjmp_call_fn(
            trap_buf.as_mut_ptr(),
            bridge as usize,
            &mut args as *mut JitEntryArgs as usize,
        )
    };
    JIT_PANIC_JMP_BUF.with(|p| p.set(prev));
    if rc != 0 {
        101
    } else {
        args.ret
    }
}

type SetjmpCallFn = unsafe extern "C" fn(*mut u64, usize, usize) -> usize;
type LongjmpFn = unsafe extern "C" fn(*mut u64, usize) -> !;

static UNWIND_THUNKS: OnceLock<(usize, usize)> = OnceLock::new();

fn get_unwind_thunks() -> (SetjmpCallFn, LongjmpFn) {
    let &(s_addr, l_addr) = UNWIND_THUNKS.get_or_init(|| {
        let (bytes, longjmp_off) = build_unwind_thunk_bytes();
        let base = platform::alloc_static_rx(&bytes).expect("JIT unwind thunk RX alloc");
        (base as usize, (base as usize) + longjmp_off)
    });
    // SAFETY: `s_addr` and `l_addr` point to immutable RX machine-code thunks.
    unsafe { (std::mem::transmute(s_addr), std::mem::transmute(l_addr)) }
}

#[cfg(all(target_arch = "x86_64", windows))]
fn build_unwind_thunk_bytes() -> (Vec<u8>, usize) {
    let mut c = Vec::with_capacity(256);
    // setjmp_call(rcx=jmp_buf, rdx=fn_ptr, r8=env_ptr) -> rax
    c.extend_from_slice(&[
        0x48, 0x89, 0x19, // mov [rcx+0x00], rbx
        0x48, 0x89, 0x69, 0x08, // mov [rcx+0x08], rbp
        0x48, 0x89, 0x79, 0x10, // mov [rcx+0x10], rdi
        0x48, 0x89, 0x71, 0x18, // mov [rcx+0x18], rsi
        0x4C, 0x89, 0x61, 0x20, // mov [rcx+0x20], r12
        0x4C, 0x89, 0x69, 0x28, // mov [rcx+0x28], r13
        0x4C, 0x89, 0x71, 0x30, // mov [rcx+0x30], r14
        0x4C, 0x89, 0x79, 0x38, // mov [rcx+0x38], r15
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
        0x48, 0x89, 0x61, 0x40, // mov [rcx+0x40], rsp
    ]);
    for (idx, xmm) in (6u8..=15).enumerate() {
        let disp = (0x50 + idx * 16) as i32;
        if xmm >= 8 {
            c.extend_from_slice(&[0xF3, 0x44, 0x0F, 0x7F]);
        } else {
            c.extend_from_slice(&[0xF3, 0x0F, 0x7F]);
        }
        c.push(0x81 | ((xmm & 7) << 3));
        c.extend_from_slice(&disp.to_le_bytes());
    }
    let lea_pos = c.len();
    c.extend_from_slice(&[
        0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + .after]
        0x48, 0x89, 0x41, 0x48, // mov [rcx+0x48], rax
        0x48, 0x89, 0xD0, // mov rax, rdx
        0x4C, 0x89, 0xC1, // mov rcx, r8
        0xFF, 0xD0, // call rax
        0x31, 0xC0, // xor eax, eax
    ]);
    let after_pos = c.len();
    let rel = (after_pos as isize - (lea_pos + 7) as isize) as i32;
    c[lea_pos + 3..lea_pos + 7].copy_from_slice(&rel.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

    // longjmp(rcx=jmp_buf, rdx=val) -> !
    let longjmp_off = c.len();
    c.extend_from_slice(&[0x48, 0x89, 0xD0]); // mov rax, rdx
    for (idx, xmm) in (6u8..=15).enumerate() {
        let disp = (0x50 + idx * 16) as i32;
        if xmm >= 8 {
            c.extend_from_slice(&[0xF3, 0x44, 0x0F, 0x6F]);
        } else {
            c.extend_from_slice(&[0xF3, 0x0F, 0x6F]);
        }
        c.push(0x81 | ((xmm & 7) << 3));
        c.extend_from_slice(&disp.to_le_bytes());
    }
    c.extend_from_slice(&[
        0x48, 0x8B, 0x19, // rbx
        0x48, 0x8B, 0x69, 0x08, // rbp
        0x48, 0x8B, 0x79, 0x10, // rdi
        0x48, 0x8B, 0x71, 0x18, // rsi
        0x4C, 0x8B, 0x61, 0x20, // r12
        0x4C, 0x8B, 0x69, 0x28, // r13
        0x4C, 0x8B, 0x71, 0x30, // r14
        0x4C, 0x8B, 0x79, 0x38, // r15
        0x48, 0x8B, 0x61, 0x40, // rsp
        0x48, 0x8B, 0x49, 0x48, // rcx = resume_rip
        0xFF, 0xE1, // jmp rcx
    ]);
    (c, longjmp_off)
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
fn build_unwind_thunk_bytes() -> (Vec<u8>, usize) {
    let mut c = Vec::with_capacity(128);
    // setjmp_call(rdi=jmp_buf, rsi=fn_ptr, rdx=env_ptr) -> rax
    c.extend_from_slice(&[
        0x48, 0x89, 0x1F, // rbx
        0x48, 0x89, 0x6F, 0x08, // rbp
        0x4C, 0x89, 0x67, 0x10, // r12
        0x4C, 0x89, 0x6F, 0x18, // r13
        0x4C, 0x89, 0x77, 0x20, // r14
        0x4C, 0x89, 0x7F, 0x28, // r15
        0x48, 0x83, 0xEC, 0x08, // sub rsp, 8
        0x48, 0x89, 0x67, 0x30, // rsp
    ]);
    let lea_pos = c.len();
    c.extend_from_slice(&[
        0x48, 0x8D, 0x05, 0, 0, 0, 0,
        0x48, 0x89, 0x47, 0x38, // resume_rip
        0x48, 0x89, 0xF0, // mov rax, rsi
        0x48, 0x89, 0xD7, // mov rdi, rdx
        0xFF, 0xD0, // call rax
        0x31, 0xC0, // xor eax, eax
    ]);
    let after_pos = c.len();
    let rel = (after_pos as isize - (lea_pos + 7) as isize) as i32;
    c[lea_pos + 3..lea_pos + 7].copy_from_slice(&rel.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08, 0xC3]);

    // longjmp(rdi=jmp_buf, rsi=val) -> !
    let longjmp_off = c.len();
    c.extend_from_slice(&[
        0x48, 0x89, 0xF0, // mov rax, rsi
        0x48, 0x8B, 0x1F, // rbx
        0x48, 0x8B, 0x6F, 0x08, // rbp
        0x4C, 0x8B, 0x67, 0x10, // r12
        0x4C, 0x8B, 0x6F, 0x18, // r13
        0x4C, 0x8B, 0x77, 0x20, // r14
        0x4C, 0x8B, 0x7F, 0x28, // r15
        0x48, 0x8B, 0x67, 0x30, // rsp
        0x48, 0x8B, 0x4F, 0x38, // rcx = resume_rip
        0xFF, 0xE1, // jmp rcx
    ]);
    (c, longjmp_off)
}

#[cfg(target_arch = "aarch64")]
fn build_unwind_thunk_bytes() -> (Vec<u8>, usize) {
    let mut insts: Vec<u32> = Vec::with_capacity(64);
    let push_u = |v: &mut Vec<u32>, i: u32| v.push(i);
    let str_x = |rt: u32, rn: u32, slot: u32| 0xF900_0000 | (slot << 10) | (rn << 5) | rt;
    let ldr_x = |rt: u32, rn: u32, slot: u32| 0xF940_0000 | (slot << 10) | (rn << 5) | rt;
    let str_d = |dt: u32, rn: u32, slot: u32| 0xFD00_0000 | (slot << 10) | (rn << 5) | dt;
    let ldr_d = |dt: u32, rn: u32, slot: u32| 0xFD40_0000 | (slot << 10) | (rn << 5) | dt;

    // setjmp_call(x0=jmp_buf, x1=fn_ptr, x2=env_ptr) -> x0
    push_u(&mut insts, 0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    for (i, r) in (19u32..=30).enumerate() {
        push_u(&mut insts, str_x(r, 0, i as u32));
    }
    push_u(&mut insts, 0x9100_03E9); // mov x9, sp
    push_u(&mut insts, str_x(9, 0, 12));
    for (i, d) in (8u32..=15).enumerate() {
        push_u(&mut insts, str_d(d, 0, 14 + i as u32));
    }
    let adr_idx = insts.len();
    push_u(&mut insts, 0); // adr x9, .after
    push_u(&mut insts, str_x(9, 0, 13));
    push_u(&mut insts, 0xAA01_03E9); // mov x9, x1
    push_u(&mut insts, 0xAA02_03E0); // mov x0, x2
    push_u(&mut insts, 0xD63F_0120); // blr x9
    push_u(&mut insts, 0xD280_0000); // movz x0, #0
    let after_idx = insts.len();
    let delta = ((after_idx - adr_idx) * 4) as u32;
    insts[adr_idx] = 0x1000_0009 | ((delta & 3) << 29) | (((delta >> 2) & 0x7_FFFF) << 5);
    push_u(&mut insts, 0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    push_u(&mut insts, 0xD65F_03C0); // ret

    let longjmp_off = insts.len() * 4;
    // longjmp(x0=jmp_buf, x1=val) -> !
    push_u(&mut insts, 0xAA00_03E9); // mov x9, x0
    push_u(&mut insts, 0xAA01_03E0); // mov x0, x1
    for (i, d) in (8u32..=15).enumerate() {
        push_u(&mut insts, ldr_d(d, 9, 14 + i as u32));
    }
    push_u(&mut insts, ldr_x(10, 9, 12));
    push_u(&mut insts, 0x9100_015F); // mov sp, x10
    push_u(&mut insts, ldr_x(10, 9, 13)); // resume_pc
    for (i, r) in (19u32..=30).enumerate() {
        push_u(&mut insts, ldr_x(r, 9, i as u32));
    }
    push_u(&mut insts, 0xD61F_0140); // br x10

    let mut bytes = Vec::with_capacity(insts.len() * 4);
    for insn in insts {
        bytes.extend_from_slice(&insn.to_le_bytes());
    }
    (bytes, longjmp_off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{OptLevel, TargetTriple};
    use crate::emit::jit::JitExecutor;
    use crate::link::{
        DynImportGroup, DynImportPatch, DynImportPatchKind, IcfReport, ImageLayoutStats,
        LinkedImage,
    };
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn make_std_jit_image(code: Vec<u8>, symbols: Vec<String>, patches: Vec<DynImportPatch>) -> LinkedImage {
        LinkedImage {
            target: TargetTriple::host(),
            opt_level: OptLevel::O0,
            code,
            entry_offset: 0,
            has_console_io: false,
            has_sys_io: false,
            uses_cli_args: false,
            win64_iat_patches: Vec::new(),
            symbol_offsets: HashMap::new(),
            icf: IcfReport::default(),
            sections: ImageLayoutStats::default(),
            ext_dyn_imports: vec![DynImportGroup {
                lib_name: String::new(),
                symbols,
                patches,
            }],
            rw_data: Vec::new(),
            bss_size: 0,
            exports: Vec::new(),
            std_rt_mask: 0x0F, rw_relocs: Vec::new(), debug_info: None,
        }
    }

    #[test]
    fn test_host_jit_aligned_alloc_zeroed_realloc_and_dealloc() {
        prepare_std_tls_for_run();
        for align in [16usize, 32, 64, 256, 4096] {
            let p = host_jit_alloc_zeroed(48, align);
            assert!(!p.is_null());
            assert_eq!((p as usize) % align, 0, "align={}", align);
            // Verify zero-initialized
            let slice = unsafe { slice::from_raw_parts_mut(p, 48) };
            assert!(slice.iter().all(|&b| b == 0));
            for (i, b) in slice.iter_mut().enumerate() {
                *b = (i as u8).wrapping_add(1);
            }

            // Grow via realloc and verify preserved prefix + alignment
            let p2 = host_jit_realloc(p, 128, align);
            assert!(!p2.is_null());
            assert_eq!((p2 as usize) % align, 0);
            let s2 = unsafe { slice::from_raw_parts(p2, 48) };
            for (i, &b) in s2.iter().enumerate() {
                assert_eq!(b, (i as u8).wrapping_add(1));
            }
            assert_eq!(host_jit_std_live_alloc_count(), 1);
            host_jit_dealloc(p2, 128, align);
            assert_eq!(host_jit_std_live_alloc_count(), 0);
        }
    }

    static TLS_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn sample_tls_init() -> *mut u8 {
        let n = TLS_INIT_CALLS.fetch_add(1, AtomicOrdering::SeqCst) + 1;
        let ptr = host_jit_alloc(8, 8);
        unsafe { *(ptr as *mut u64) = 0xCAFE_0000 + (n as u64) };
        ptr
    }

    #[test]
    fn test_host_jit_tls_get_init_once_per_thread() {
        prepare_std_tls_for_run();
        TLS_INIT_CALLS.store(0, AtomicOrdering::SeqCst);
        let mut slot: u64 = 0;
        let init_addr = (sample_tls_init as extern "C" fn() -> *mut u8) as usize;

        let p1 = host_jit_tls_get(&mut slot as *mut u64, init_addr);
        let p2 = host_jit_tls_get(&mut slot as *mut u64, init_addr);
        assert_eq!(p1, p2);
        assert_eq!(TLS_INIT_CALLS.load(AtomicOrdering::SeqCst), 1);

        let slot_addr = &mut slot as *mut u64 as usize;
        let child_val = std::thread::spawn(move || {
            let cp1 = host_jit_tls_get(slot_addr as *mut u64, init_addr);
            let cp2 = host_jit_tls_get(slot_addr as *mut u64, init_addr);
            assert_eq!(cp1, cp2);
            let val = unsafe { *(cp1 as *const u64) };
            host_jit_dealloc(cp1, 8, 8);
            val
        })
        .join()
        .unwrap();

        assert_eq!(TLS_INIT_CALLS.load(AtomicOrdering::SeqCst), 2);
        assert_eq!(child_val, 0xCAFE_0002);
        assert_eq!(unsafe { *(p1 as *const u64) }, 0xCAFE_0001);
        host_jit_dealloc(p1, 8, 8);
        let _ = drain_std_tls_after_run();
    }

    #[test]
    fn test_host_jit_catch_unwind_runs_drops_lifo() {
        static DROP_LOG: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

        extern "C" fn record_drop(obj: usize) {
            DROP_LOG.lock().unwrap().push(obj);
        }

        extern "C" fn ok_fn(env: usize) {
            let drop_addr = (record_drop as extern "C" fn(usize)) as usize;
            let tok = host_jit_unwind_push(drop_addr, env);
            host_jit_unwind_pop(tok);
        }

        extern "C" fn panicking_fn(payload: usize) {
            let drop_addr = (record_drop as extern "C" fn(usize)) as usize;
            let _t1 = host_jit_unwind_push(drop_addr, 10);
            let t_pop = host_jit_unwind_push(drop_addr, 99);
            host_jit_unwind_pop(t_pop);
            let _t2 = host_jit_unwind_push(drop_addr, 20);
            let _t3 = host_jit_unwind_push(drop_addr, 30);
            host_jit_unwind_raise(payload);
        }

        DROP_LOG.lock().unwrap().clear();
        let rc_ok = host_jit_catch_unwind((ok_fn as extern "C" fn(usize)) as usize, 777);
        assert_eq!(rc_ok, 0);
        assert!(DROP_LOG.lock().unwrap().is_empty());

        let rc_err =
            host_jit_catch_unwind((panicking_fn as extern "C" fn(usize)) as usize, 0xDEAD_BEEF);
        assert_eq!(rc_err, 0xDEAD_BEEF);
        assert_eq!(*DROP_LOG.lock().unwrap(), vec![30, 20, 10]);
    }

    #[test]
    fn test_jit_executor_patches_std_rt_alloc_and_panic_abort() {
        #[cfg(all(target_arch = "x86_64", windows))]
        let (alloc_img, panic_img) = {
            let mut code = vec![
                0x53, 0x48, 0x83, 0xEC, 0x20, // push rbx; sub rsp, 0x20
                0xB9, 16, 0, 0, 0, // mov ecx, 16
                0xBA, 8, 0, 0, 0, // mov edx, 8
            ];
            let p_alloc = code.len();
            code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
            code.extend_from_slice(&[
                0x48, 0x89, 0xC3, // mov rbx, rax
                0xC7, 0x03, 42, 0, 0, 0, // mov dword ptr [rbx], 42
                0x8B, 0x03, // mov eax, [rbx]
                0x50, 0x48, 0x83, 0xEC, 0x28, // save eax; keep 16B alignment
                0x48, 0x89, 0xD9, // mov rcx, rbx
                0xBA, 16, 0, 0, 0, // mov edx, 16
                0x41, 0xB8, 8, 0, 0, 0, // mov r8d, 8
            ]);
            let p_dealloc = code.len();
            code.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
            code.extend_from_slice(&[
                0x48, 0x83, 0xC4, 0x28, 0x58, // restore eax
                0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3, // add rsp, 0x20; pop rbx; ret
            ]);
            let alloc_img = make_std_jit_image(
                code,
                vec![
                    "__rux_rt_alloc_zeroed".to_string(),
                    "__rux_rt_dealloc".to_string(),
                ],
                vec![
                    DynImportPatch {
                        patch_offset_in_code: p_alloc,
                        import_group_idx: 0,
                        sym_idx: 0,
                        kind: DynImportPatchKind::X64RipDisp32,
                    },
                    DynImportPatch {
                        patch_offset_in_code: p_dealloc,
                        import_group_idx: 0,
                        sym_idx: 1,
                        kind: DynImportPatchKind::X64RipDisp32,
                    },
                ],
            );

            let msg = b"boom!";
            let mut pcode = vec![0x48, 0x83, 0xEC, 0x28, 0x48, 0xB9];
            pcode.extend_from_slice(&(msg.as_ptr() as usize as u64).to_le_bytes());
            pcode.extend_from_slice(&[0xBA, msg.len() as u8, 0, 0, 0]);
            let p_panic = pcode.len();
            pcode.extend_from_slice(&[0xFF, 0x15, 0, 0, 0, 0]);
            pcode.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
            let panic_img = make_std_jit_image(
                pcode,
                vec!["__rux_rt_panic_abort".to_string()],
                vec![DynImportPatch {
                    patch_offset_in_code: p_panic,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::X64RipDisp32,
                }],
            );
            (alloc_img, panic_img)
        };

        #[cfg(all(target_arch = "x86_64", not(windows)))]
        let (alloc_img, panic_img) = {
            let mut code = vec![
                0x53, // push rbx
                0xBF, 16, 0, 0, 0, // mov edi, 16
                0xBE, 8, 0, 0, 0, // mov esi, 8
            ];
            let p_alloc = code.len();
            code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            code.extend_from_slice(&[
                0x48, 0x89, 0xC3, // mov rbx, rax
                0xC7, 0x03, 42, 0, 0, 0, // mov dword ptr [rbx], 42
                0x48, 0x89, 0xDF, // mov rdi, rbx
                0xBE, 16, 0, 0, 0, // mov esi, 16
                0xBA, 8, 0, 0, 0, // mov edx, 8
            ]);
            let p_dealloc = code.len();
            code.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            code.extend_from_slice(&[0xB8, 42, 0, 0, 0, 0x5B, 0xC3]);
            let alloc_img = make_std_jit_image(
                code,
                vec![
                    "__rux_rt_alloc_zeroed".to_string(),
                    "__rux_rt_dealloc".to_string(),
                ],
                vec![
                    DynImportPatch {
                        patch_offset_in_code: p_alloc,
                        import_group_idx: 0,
                        sym_idx: 0,
                        kind: DynImportPatchKind::X64Rel32Plt,
                    },
                    DynImportPatch {
                        patch_offset_in_code: p_dealloc,
                        import_group_idx: 0,
                        sym_idx: 1,
                        kind: DynImportPatchKind::X64Rel32Plt,
                    },
                ],
            );

            let msg = b"boom!";
            let mut pcode = vec![0x48, 0x83, 0xEC, 0x08, 0x48, 0xBF];
            pcode.extend_from_slice(&(msg.as_ptr() as usize as u64).to_le_bytes());
            pcode.extend_from_slice(&[0xBE, msg.len() as u8, 0, 0, 0]);
            let p_panic = pcode.len();
            pcode.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            pcode.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x08, 0xC3]);
            let panic_img = make_std_jit_image(
                pcode,
                vec!["__rux_rt_panic_abort".to_string()],
                vec![DynImportPatch {
                    patch_offset_in_code: p_panic,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::X64Rel32Plt,
                }],
            );
            (alloc_img, panic_img)
        };

        #[cfg(target_arch = "aarch64")]
        let (alloc_img, panic_img) = {
            let mut insts: Vec<u32> = vec![
                0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
                0xF900_0BF3, // str x19, [sp, #16]
                0xD280_0200, // movz x0, #16
                0xD280_0101, // movz x1, #8
            ];
            let p_alloc = insts.len() * 4;
            insts.push(0x9400_0000); // bl alloc_zeroed
            insts.extend_from_slice(&[
                0xAA00_03F3, // mov x19, x0
                0x5280_0549, // movz w9, #42
                0xB900_0269, // str w9, [x19]
                0xAA13_03E0, // mov x0, x19
                0xD280_0201, // movz x1, #16
                0xD280_0102, // movz x2, #8
            ]);
            let p_dealloc = insts.len() * 4;
            insts.push(0x9400_0000); // bl dealloc
            insts.extend_from_slice(&[
                0xB940_0260, // ldr w0, [x19] (wait: freed, load 42 before free!)
            ]);
            // Reload immediate 42 cleanly after dealloc
            insts.pop();
            insts.extend_from_slice(&[
                0x5280_0540, // movz w0, #42
                0xF940_0BF3, // ldr x19, [sp, #16]
                0xA8C2_7BFD, // ldp x29, x30, [sp], #32
                0xD65F_03C0, // ret
            ]);
            let mut code = Vec::with_capacity(insts.len() * 4);
            for i in insts {
                code.extend_from_slice(&i.to_le_bytes());
            }
            let alloc_img = make_std_jit_image(
                code,
                vec![
                    "__rux_rt_alloc_zeroed".to_string(),
                    "__rux_rt_dealloc".to_string(),
                ],
                vec![
                    DynImportPatch {
                        patch_offset_in_code: p_alloc,
                        import_group_idx: 0,
                        sym_idx: 0,
                        kind: DynImportPatchKind::AArch64Bl26,
                    },
                    DynImportPatch {
                        patch_offset_in_code: p_dealloc,
                        import_group_idx: 0,
                        sym_idx: 1,
                        kind: DynImportPatchKind::AArch64Bl26,
                    },
                ],
            );

            let msg = b"boom!";
            let addr = msg.as_ptr() as usize as u64;
            let mut pinsts: Vec<u32> = vec![
                0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
                0xD280_0000 | (((addr as u32) & 0xFFFF) << 5),
                0xF2A0_0000 | ((((addr >> 16) as u32) & 0xFFFF) << 5),
                0xF2C0_0000 | ((((addr >> 32) as u32) & 0xFFFF) << 5),
                0xF2E0_0000 | ((((addr >> 48) as u32) & 0xFFFF) << 5),
                0xD280_00A1, // movz x1, #5
            ];
            let p_panic = pinsts.len() * 4;
            pinsts.push(0x9400_0000);
            pinsts.extend_from_slice(&[0xD280_0000, 0xA8C1_7BFD, 0xD65F_03C0]);
            let mut pcode = Vec::with_capacity(pinsts.len() * 4);
            for i in pinsts {
                pcode.extend_from_slice(&i.to_le_bytes());
            }
            let panic_img = make_std_jit_image(
                pcode,
                vec!["__rux_rt_panic_abort".to_string()],
                vec![DynImportPatch {
                    patch_offset_in_code: p_panic,
                    import_group_idx: 0,
                    sym_idx: 0,
                    kind: DynImportPatchKind::AArch64Bl26,
                }],
            );
            (alloc_img, panic_img)
        };

        let rep = JitExecutor::execute_audited(&alloc_img, 0, 0).unwrap();
        assert_eq!(rep.exit_code, 42);
        assert_eq!(rep.live_allocs, 0);

        let prep = JitExecutor::execute_audited(&panic_img, 0, 0).unwrap();
        assert_eq!(prep.exit_code, 101);
        assert!(prep.stdout.contains("boom!"), "stdout={}", prep.stdout);
    }
}
