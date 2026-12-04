//! # DP1 `core::types` — Composite Type Arena (`type_arena`) and Raw Classification
//!
//! Pure `u32`-keyed type interning arena and classification internals, keeping
//! zero upward dependencies on `crate::core::TypeId` or `crate::core::layout`.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

pub(super) const STRUCT_BASE: u32 = 1000;
pub(super) const ARRAY_I32_BASE: u32 = 2000;
pub(super) const ENUM_BASE: u32 = 10_000;
pub(super) const UNION_BASE: u32 = 20_000;
pub(super) const VEC_BASE: u32 = 30_000;
pub(super) const MAP_BASE: u32 = 0x0400_0000;
pub(super) const MAP_STRIDE: u32 = 45_000;
pub(super) const MAP_END: u32 = MAP_BASE + MAP_STRIDE * MAP_STRIDE;
pub(super) const INTERNED_TAG: u32 = 0x8000_0000;

pub(super) enum RawTypeKind {
    Primitive(&'static str),
    Struct(usize),
    ArrayI32(usize),
    Array(u32, usize),
    Enum(usize),
    Union(usize),
    Vec(u32),
    Map(u32, u32),
    RawPtr { inner: u32, mutable: bool },
}

pub(super) enum TypePred {
    CopyDefault,
    SizedDefault,
    BorrowIsMut,
    ExplicitRef,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RawEntry {
    kind: u8,
    first: u32,
    second: u32,
}

#[derive(Default)]
struct Arena {
    entries: Vec<RawEntry>,
    index: HashMap<RawEntry, u32>,
}

static ARENA: OnceLock<RwLock<Arena>> = OnceLock::new();

fn arena() -> &'static RwLock<Arena> {
    ARENA.get_or_init(|| RwLock::new(Arena::default()))
}

fn intern(entry: RawEntry) -> u32 {
    let lock = arena();
    if let Ok(guard) = lock.read() {
        if let Some(&idx) = guard.index.get(&entry) {
            return idx;
        }
    }
    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&idx) = guard.index.get(&entry) {
        return idx;
    }
    let idx = u32::try_from(guard.entries.len())
        .expect("Composite type arena exceeded 31-bit index space");
    assert!(idx < 0x8000_0000, "Composite type index overflowed tag bit");
    guard.entries.push(entry);
    guard.index.insert(entry, idx);
    idx
}

fn arena_lookup(idx: usize) -> Option<(u8, u32, u32)> {
    let guard = arena().read().unwrap_or_else(|e| e.into_inner());
    guard
        .entries
        .get(idx)
        .map(|e| (e.kind, e.first, e.second))
}

#[inline]
pub(super) fn intern_tagged(kind: u8, first: u32, second: u32) -> u32 {
    INTERNED_TAG | intern(RawEntry { kind, first, second })
}

#[inline]
pub(super) fn lookup_interned(raw: u32) -> Option<(u8, u32, u32)> {
    if (raw & INTERNED_TAG) != 0 {
        let idx = (raw & !INTERNED_TAG) as usize;
        arena_lookup(idx)
    } else {
        None
    }
}

pub(super) fn atomic_info(raw: u32) -> Option<(u32, u8)> {
    if let Some((7, inner, _)) = lookup_interned(raw) {
        return Some((intern_tagged(6, inner, 0), 8));
    }
    if (raw & INTERNED_TAG) != 0 {
        return None;
    }
    match raw {
        23 => Some((4, 1)),  // ATOMIC_BOOL -> BOOL
        24 => Some((2, 4)),  // ATOMIC_I32 -> I32
        25 => Some((14, 4)), // ATOMIC_U32 -> U32
        26 => Some((3, 8)),  // ATOMIC_I64 -> I64
        27 => Some((15, 8)), // ATOMIC_U64 -> U64
        28 => Some((17, 8)), // ATOMIC_ISIZE -> ISIZE
        29 => Some((16, 8)), // ATOMIC_USIZE -> USIZE
        _ => None,
    }
}

fn borrow_is_mut(raw: u32) -> Option<bool> {
    if let Some((kind, _, _)) = lookup_interned(raw) {
        return match kind {
            3 => Some(false),
            4 => Some(true),
            _ => None,
        };
    }
    match raw {
        5 | 8 | 9 => Some(false),
        6 => Some(true),
        _ => None,
    }
}

fn is_explicit_ref_raw(raw: u32) -> bool {
    if let Some((kind, _, _)) = lookup_interned(raw) {
        return matches!(kind, 3 | 4);
    }
    matches!(raw, 5 | 6)
}

fn is_interned_copy(kind: u8) -> Option<bool> {
    if matches!(kind, 5 | 6 | 8) {
        Some(true)
    } else if matches!(kind, 7 | 9 | 10 | 11 | 12 | 13 | 15 | 16 | 17 | 18) {
        Some(false)
    } else {
        None
    }
}

fn is_primitive_copy(raw: u32) -> bool {
    !matches!(raw, 23..=29 | 31)
        && matches!(
            raw,
            1 | 2 | 3 | 4 | 5 | 8 | 9 | 10 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 30
        )
}

fn is_copy_default(raw: u32) -> bool {
    if let Some((14, inner, _)) = lookup_interned(raw) {
        return is_copy_default(inner);
    }
    if let Some(is_mut) = borrow_is_mut(raw) {
        return !is_mut;
    }
    if let Some((kind, _, _)) = lookup_interned(raw) {
        if let Some(res) = is_interned_copy(kind) {
            return res;
        }
    }
    is_primitive_copy(raw)
}

fn is_sized_default(raw: u32) -> bool {
    if let Some((14, inner, _)) = lookup_interned(raw) {
        return is_sized_default(inner);
    }
    if let Some((kind, _, _)) = lookup_interned(raw) {
        if matches!(kind, 10 | 12 | 13 | 16 | 17 | 18) {
            return false;
        }
    }
    !matches!(raw, 0 | 31)
}

#[inline]
pub(super) fn eval_pred(raw: u32, pred: TypePred) -> Option<bool> {
    match pred {
        TypePred::CopyDefault => Some(is_copy_default(raw)),
        TypePred::SizedDefault => Some(is_sized_default(raw)),
        TypePred::BorrowIsMut => borrow_is_mut(raw),
        TypePred::ExplicitRef => Some(is_explicit_ref_raw(raw)),
    }
}

#[inline]
fn strip_one_ref_raw(raw: u32) -> u32 {
    if raw == 5 || raw == 6 {
        return 2;
    }
    if let Some((3 | 4, inner, _)) = lookup_interned(raw) {
        return inner;
    }
    raw
}

#[inline]
fn strip_ref_raw(raw: u32) -> u32 {
    let mut cur = raw;
    for _ in 0..16 {
        if let Some((3 | 4, inner, _)) = lookup_interned(cur) {
            cur = inner;
            continue;
        }
        break;
    }
    cur
}

#[inline]
pub(super) fn strip_ref_kind(raw: u32, single_step: bool) -> u32 {
    if single_step {
        strip_one_ref_raw(raw)
    } else {
        strip_ref_raw(raw)
    }
}

fn classify_interned(kind: u8, first: u32, second: u32) -> RawTypeKind {
    match kind {
        0 => RawTypeKind::Vec(first),
        1 => RawTypeKind::Map(first, second),
        2 => RawTypeKind::Array(first, second as usize),
        5 => RawTypeKind::RawPtr {
            inner: first,
            mutable: false,
        },
        6 => RawTypeKind::RawPtr {
            inner: first,
            mutable: true,
        },
        7 => RawTypeKind::Primitive("AtomicPtr"),
        8 => RawTypeKind::Primitive("FnPtr"),
        9 => RawTypeKind::Primitive("Tuple"),
        10 => RawTypeKind::Primitive("AssocProj"),
        11 => RawTypeKind::Primitive("ClosureTy"),
        12 => RawTypeKind::Primitive("DynTrait"),
        13 => RawTypeKind::Primitive("ImplTrait"),
        14 => RawTypeKind::Primitive("Pin"),
        15 => RawTypeKind::Primitive("FutureStateMachine"),
        16 => RawTypeKind::Primitive("CVariadic"),
        17 => RawTypeKind::Primitive("Slice"),
        18 => RawTypeKind::Primitive("ExternOpaque"),
        _ => RawTypeKind::Primitive("Custom"),
    }
}

fn classify_primitive(id: u32) -> &'static str {
    match id {
        0 => "?",
        1 => "()",
        2 => "i32",
        3 => "i64",
        4 => "bool",
        5 => "&i32",
        6 => "&mut i32",
        7 => "T",
        8 => "&str",
        9 => "&[u8]",
        10 => "char",
        11 => "String",
        12 => "u8",
        13 => "u16",
        14 => "u32",
        15 => "u64",
        16 => "usize",
        17 => "isize",
        18 => "f32",
        19 => "f64",
        20 => "i8",
        21 => "i16",
        22 => "!",
        23 => "AtomicBool",
        24 => "AtomicI32",
        25 => "AtomicU32",
        26 => "AtomicI64",
        27 => "AtomicU64",
        28 => "AtomicIsize",
        29 => "AtomicUsize",
        30 => "Ordering",
        31 => "Self",
        32 => "Waker",
        _ => "Custom",
    }
}

fn classify_non_interned(target: u32) -> RawTypeKind {
    if target >= MAP_BASE && target < MAP_END {
        let encoded = target - MAP_BASE;
        RawTypeKind::Map(encoded / MAP_STRIDE, encoded % MAP_STRIDE)
    } else if target >= MAP_END {
        RawTypeKind::Primitive("Custom")
    } else if target >= VEC_BASE {
        RawTypeKind::Vec(target - VEC_BASE)
    } else if target >= UNION_BASE {
        RawTypeKind::Union((target - UNION_BASE) as usize)
    } else if target >= ENUM_BASE {
        RawTypeKind::Enum((target - ENUM_BASE) as usize)
    } else if target >= ARRAY_I32_BASE && target < ENUM_BASE {
        RawTypeKind::ArrayI32((target - ARRAY_I32_BASE) as usize)
    } else if target >= STRUCT_BASE && target < ARRAY_I32_BASE {
        RawTypeKind::Struct((target - STRUCT_BASE) as usize)
    } else {
        RawTypeKind::Primitive(classify_primitive(target))
    }
}

#[inline]
pub(super) fn classify(raw: u32) -> RawTypeKind {
    let target = strip_ref_raw(raw);
    if let Some((kind, first, second)) = lookup_interned(target) {
        return classify_interned(kind, first, second);
    }
    classify_non_interned(target)
}

/// Captures a point-in-time snapshot of the composite `TypeId` arena for `.rmeta` serialization.
pub fn snapshot_type_arena() -> Vec<(u8, u32, u32)> {
    let guard = arena().read().unwrap_or_else(|e| e.into_inner());
    guard.entries.iter().map(|e| (e.kind, e.first, e.second)).collect()
}
