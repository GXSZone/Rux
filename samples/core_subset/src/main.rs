#![no_std]
#![allow(unused)]

use core::arch::asm;
use core::hint::black_box;
use core::intrinsics::{likely, unlikely};
use core::mem::{align_of, needs_drop, size_of, transmute};
use core::ptr::{copy, copy_nonoverlapping, write_bytes};
use core::sync::atomic::{AtomicU64, Ordering};

#[lang = "sized"]
trait CoreSized {}

#[lang = "copy"]
trait CoreCopy {}

#[lang = "manually_drop"]
struct CoreManuallyDrop {
    raw: i32,
}

macro_rules! define_tagged_cell {
    ($name:ident, $magic:expr) => {
        #[derive(Copy, Clone)]
        struct $name {
            val: u32,
        }

        impl $name {
            #[inline(always)]
            fn new(v: u32) -> Self {
                Self { val: v ^ $magic }
            }

            #[inline(always)]
            fn eval(&self, delta: u32) -> u32 {
                let acc = (self.val ^ $magic) + delta;
                acc ^ $magic
            }
        }
    };
}

define_tagged_cell!(RingCell, 0x5A5A_1234u32);

#[repr(C, packed(2))]
#[derive(Copy, Clone)]
struct PackedFrame {
    tag: u8,
    seq: u16,
    val: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
union Bits32Union {
    word: u32,
    bytes: [u8; 4],
}

#[inline(always)]
fn fast_mix32(a: u32, b: u32) -> u32 {
    ((a ^ b).rotate_left(5) ^ 0x9E37_79B9u32) + 17u32
}

#[inline(never)]
fn noinline_accum64(a: u64, b: u64) -> u64 {
    (a ^ 0x0102_0304_0506_0708u64) + b
}

#[cold]
#[inline(never)]
fn cold_fallback(code: u32) -> u32 {
    code * 3u32 + 7u32
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn arch_supported_tag() -> u32 {
    0x4B1D
}

#[cfg(target_arch = "riscv64")]
fn arch_supported_tag() -> u32 {
    0xDEAD
}

unsafe fn exercise_mem_and_asm(atomic: &AtomicU64) -> u32 {
    asm!("nop");

    let mut src_buf: [u8; 8] = [10u8, 20u8, 30u8, 40u8, 50u8, 60u8, 70u8, 80u8];
    let mut dst_buf: [u8; 8] = [0u8; 8];

    let dst_ptr: *mut u8 = &raw mut dst_buf[0];
    let src_ptr: *const u8 = &raw const src_buf[0];

    write_bytes(dst_ptr, 0x11u8, 8);
    copy_nonoverlapping(src_ptr, dst_ptr, 4);

    // Overlapping forward shift: [10, 20, 30, 40, ...] -> [10, 20, 10, 20, 30, 40, 70, 80]
    let ov_src: *const u8 = &raw const src_buf[0];
    let ov_dst: *mut u8 = &raw mut src_buf[2];
    copy(ov_src, ov_dst, 4);

    let prev = atomic.fetch_add(0x0000_0001_0000_0002u64, Ordering::SeqCst);
    let cur = atomic.load(Ordering::SeqCst);
    let hi = ((cur >> 32) as u32) + ((prev & 0xFFFF) as u32);

    let sum_dst = (dst_buf[0] as u32)
        + (dst_buf[3] as u32)
        + (dst_buf[4] as u32)
        + (dst_buf[7] as u32);
    let sum_ov = (src_buf[0] as u32)
        + (src_buf[2] as u32)
        + (src_buf[5] as u32)
        + (src_buf[7] as u32);
    sum_dst + sum_ov + hi
}

fn main() {
    let cell = RingCell::new(0x100u32);
    let cell_out = cell.eval(0x25u32);

    let frame = PackedFrame {
        tag: 0xAAu8,
        seq: 0x1234u16,
        val: 0x5566_7788u32,
    };
    let pf_sz = size_of::<PackedFrame>() as u32;
    let pf_al = align_of::<PackedFrame>() as u32;

    let f32_val: f32 = 1.5f32 + 0.75f32;
    let f64_val: f64 = (-2.5f64) * 3.0f64;
    let f32_bits: u32 = unsafe { transmute::<f32, u32>(f32_val) };
    let f32_round: f32 = unsafe { transmute::<u32, f32>(f32_bits) };
    let raw_bytes: [u8; 4] = [0x78u8, 0x56u8, 0x34u8, 0x12u8];
    let packed_u32: u32 = unsafe { transmute::<[u8; 4], u32>(raw_bytes) };
    let unpacked: [u8; 4] = unsafe { transmute::<u32, [u8; 4]>(0x1122_3344u32) };

    let mut u_val = Bits32Union { word: 0xCAFE_BABEu32 };
    let union_b0 = unsafe { u_val.bytes[0] } as u32;
    let union_b3 = unsafe { u_val.bytes[3] } as u32;

    let z32: u32 = black_box(0u32);
    let z64: u64 = black_box(0u64);
    let x32: u32 = black_box(0x00F0_1234u32);
    let x64: u64 = black_box(0x0102_0304_0506_0708u64);

    let lz0_32 = z32.leading_zeros();
    let tz0_32 = z32.trailing_zeros();
    let lz0_64 = z64.leading_zeros();
    let tz0_64 = z64.trailing_zeros();
    let pop0_32 = z32.count_ones();
    let pop_64 = x64.count_ones();
    let bswap32 = x32.swap_bytes();
    let bswap64 = x64.swap_bytes();
    let rol32 = x32.rotate_left(7);
    let ror64 = x64.rotate_right(13);

    let branch_v = if likely(cell_out > 0) && !unlikely(frame.tag == 0) {
        fast_mix32(packed_u32, unpacked[0] as u32)
    } else {
        cold_fallback(9)
    };

    let atomic = AtomicU64::new(0x0000_0010_0000_0005u64);
    let mem_sum = unsafe { exercise_mem_and_asm(&atomic) };
    let acc64 = noinline_accum64(bswap64 ^ ror64, (arch_supported_tag() as u64) + (lz0_64 as u64));

    let nd_prim = if needs_drop::<i32>() { 1u32 } else { 0u32 };
    let nd_str = if needs_drop::<String>() { 1u32 } else { 0u32 };
    let f32_round_bits = unsafe { transmute::<f32, u32>(f32_round) };
    let signed_i64: i64 = -1234567890123i64;
    let mixed_i64 = ((acc64 & 0x0000_FFFF_FFFF_FFFFu64) as i64) + signed_i64;
    let f64_int = f64_val as i32;

    println!(
        "core_subset cell={} pf=({},{}) f32bits=({},{}) u=({},{}) b=({},{},{},{},{},{},{},{}) br={} mem={} nd=({},{}) i64={} f64={}",
        cell_out,
        pf_sz,
        pf_al,
        f32_bits,
        f32_round_bits,
        union_b0,
        union_b3,
        lz0_32,
        tz0_32,
        lz0_64,
        tz0_64,
        pop0_32,
        pop_64,
        bswap32,
        rol32,
        branch_v,
        mem_sum,
        nd_prim,
        nd_str,
        mixed_i64,
        f64_int
    );
}
