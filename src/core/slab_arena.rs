//! # DP1 `core::slab_arena` — Lock-Free Chunked Concurrent POD Arena (`ThreadLocalSlab` Batching & Phase Isolation)

use crate::core::pod_ast::{ExprView, PodExpr};
use crate::core::{ExprId, Span};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};

pub const CHUNK_SIZE: usize = 4096;
const MAX_CHUNKS: usize = 1024;
pub const SLAB_BATCH_SIZE: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArenaPhase {
    WritePhase = 0,
    ReadPhase = 1,
}

#[repr(align(64))]
struct CacheAlignedAtomicU32(AtomicU32);

#[repr(align(64))]
struct PodChunk {
    exprs: [UnsafeCell<PodExpr>; CHUNK_SIZE],
    spans: [UnsafeCell<Span>; CHUNK_SIZE],
}

impl Default for PodChunk {
    fn default() -> Self {
        Self {
            exprs: std::array::from_fn(|_| UnsafeCell::new(PodExpr::default())),
            spans: std::array::from_fn(|_| UnsafeCell::new(Span::default())),
        }
    }
}

const SLOT_EMPTY: u8 = 0;
const SLOT_INIT: u8 = 1;
const SLOT_READY: u8 = 2;

struct OnceChunkSlot {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<Box<PodChunk>>>,
}

impl OnceChunkSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(SLOT_EMPTY),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    #[inline]
    fn get_or_init(&self) -> &PodChunk {
        if self.state.load(Ordering::Acquire) == SLOT_READY {
            return unsafe { &*(*self.value.get()).as_ptr() };
        }
        if self
            .state
            .compare_exchange(SLOT_EMPTY, SLOT_INIT, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let boxed = Box::new(PodChunk::default());
            unsafe {
                (*self.value.get()).write(boxed);
            }
            self.state.store(SLOT_READY, Ordering::Release);
            return unsafe { &*(*self.value.get()).as_ptr() };
        }
        while self.state.load(Ordering::Acquire) != SLOT_READY {
            std::hint::spin_loop();
        }
        unsafe { &*(*self.value.get()).as_ptr() }
    }

    #[inline(always)]
    fn get(&self) -> Option<&PodChunk> {
        if self.state.load(Ordering::Acquire) == SLOT_READY {
            Some(unsafe { &*(*self.value.get()).as_ptr() })
        } else {
            None
        }
    }
}

impl Drop for OnceChunkSlot {
    fn drop(&mut self) {
        if *self.state.get_mut() == SLOT_READY {
            unsafe {
                (*self.value.get()).assume_init_drop();
            }
        }
    }
}

pub struct ConcurrentPodArena {
    next_id: CacheAlignedAtomicU32,
    phase: AtomicU8,
    chunks: Box<[OnceChunkSlot]>,
}

unsafe impl Send for ConcurrentPodArena {}
unsafe impl Sync for ConcurrentPodArena {}

impl Default for ConcurrentPodArena {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl ConcurrentPodArena {
    fn new_empty() -> Self {
        let mut slots = Vec::with_capacity(MAX_CHUNKS);
        for _ in 0..MAX_CHUNKS {
            slots.push(OnceChunkSlot::new());
        }
        Self {
            next_id: CacheAlignedAtomicU32(AtomicU32::new(0)),
            phase: AtomicU8::new(ArenaPhase::WritePhase as u8),
            chunks: slots.into_boxed_slice(),
        }
    }

    pub fn with_prewarmed_chunks(prewarm: usize) -> Self {
        let arena = Self::new_empty();
        for idx in 0..prewarm.min(MAX_CHUNKS) {
            let _ = arena.chunks[idx].get_or_init();
        }
        arena
    }

    #[inline]
    pub fn thread_slab(&self) -> ThreadLocalSlab<'_> {
        ThreadLocalSlab {
            arena: self,
            cur_id: 0,
            end_id: 0,
            cached_chunk: None,
        }
    }

    #[inline(always)]
    fn reserve_batch(&self, count: u32) -> u32 {
        debug_assert_eq!(
            self.phase.load(Ordering::Acquire),
            ArenaPhase::WritePhase as u8
        );
        self.next_id.0.fetch_add(count, Ordering::Relaxed)
    }

    #[inline]
    pub fn seal_for_reading(&self) {
        self.phase
            .store(ArenaPhase::ReadPhase as u8, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    pub fn current_phase(&self) -> ArenaPhase {
        if self.phase.load(Ordering::Acquire) == 0 {
            ArenaPhase::WritePhase
        } else {
            ArenaPhase::ReadPhase
        }
    }

    #[inline(always)]
    pub fn get_expr(&self, id: ExprId) -> ExprView {
        let chunk = self.chunks[(id.0 as usize) / CHUNK_SIZE]
            .get()
            .expect("PodChunk uninitialized");
        let pod = unsafe { *chunk.exprs[(id.0 as usize) & (CHUNK_SIZE - 1)].get() };
        pod.decode()
    }
}

pub struct ThreadLocalSlab<'a> {
    arena: &'a ConcurrentPodArena,
    cur_id: u32,
    end_id: u32,
    cached_chunk: Option<&'a PodChunk>,
}

impl<'a> ThreadLocalSlab<'a> {
    #[inline(always)]
    pub fn alloc_expr(&mut self, view: ExprView, span: Span) -> ExprId {
        if self.cur_id >= self.end_id {
            self.refill();
        }
        let id = self.cur_id;
        self.cur_id += 1;
        let off = (id as usize) & (CHUNK_SIZE - 1);
        let chunk = unsafe { self.cached_chunk.unwrap_unchecked() };
        let pod = PodExpr::encode(view);
        unsafe {
            *chunk.exprs[off].get() = pod;
            *chunk.spans[off].get() = span;
        }
        ExprId(id)
    }

    #[cold]
    #[inline(never)]
    fn refill(&mut self) {
        let base = self.arena.reserve_batch(SLAB_BATCH_SIZE);
        let chunk_idx = (base as usize) / CHUNK_SIZE;
        assert!(chunk_idx < MAX_CHUNKS, "ConcurrentPodArena OOM");
        self.cached_chunk = Some(self.arena.chunks[chunk_idx].get_or_init());
        self.cur_id = base;
        self.end_id = base + SLAB_BATCH_SIZE;
    }
}
