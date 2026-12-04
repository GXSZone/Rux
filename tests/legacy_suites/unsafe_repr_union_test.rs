//! # Rux Wave A2 `unsafe`, Raw Pointers, `#[repr(...)]`, and `union` 5-Way + `rustc -O` Golden Parity Suite
//!
//! Compiles complete Rux source programs end-to-end and asserts byte-for-byte
//! stdout and exit-code equivalence across:
//! 1. `MirVm(O0)`
//! 2. `MirVm(O2)`
//! 3. `Arm64VerifierVm(O2)`
//! 4. `HostJit(O2)`
//! 5. Standalone native Win64 PE `.exe` (created in `%TEMP%` and cleaned up)
//! 6. Host `rustc -O` reference binary (when `rustc` is available)
//!
//! Also verifies negative semantic boundaries (`E0133` outside `unsafe` and
//! strict preservation of Polonius NLL borrow checking inside `unsafe` blocks).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rux::core::{OptLevel, TargetTriple};
use rux::emit::{emit_binary, write_binary_to_file, JitExecutor};
use rux::isa::aarch64::Arm64VerifierVm;
use rux::link::StaticLinker;
use rux::mir::{MirLowerer, MirVm};
use rux::sema::{populate_ast_view_masks, SemaAnalyzer};
use rux::syntax::PodParser;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rux_a2_parity_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn assert_a2_five_way_plus_rustc(name: &str, rux_src: &str, expected_exit: i32) {
    let mut table =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);

    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        sema.is_ok(),
        "{name}: sema diagnostics: {:?}",
        sema.diagnostics
    );

    let mir_o0 = MirLowerer::lower_module(&table, OptLevel::O0);
    let mir_o2 = MirLowerer::lower_module(&table, OptLevel::O2);

    // 1. MirVm(O0)
    let (ret_o0, out_o0, audit_o0) = MirVm::execute_audited(&mir_o0, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O0) err: {e}"));
    assert_eq!(audit_o0.live_allocs, 0, "{name}: MirVm(O0) leaked heap");
    assert_eq!(ret_o0, expected_exit, "{name}: MirVm(O0) exit mismatch");

    // 2. MirVm(O2)
    let (ret_o2, out_o2, audit_o2) = MirVm::execute_audited(&mir_o2, &[])
        .unwrap_or_else(|e| panic!("{name}: MirVm(O2) err: {e}"));
    assert_eq!(audit_o2.live_allocs, 0, "{name}: MirVm(O2) leaked heap");
    assert_eq!(ret_o2, ret_o0, "{name}: MirVm(O2) exit mismatch");
    assert_eq!(
        out_o2.as_bytes(),
        out_o0.as_bytes(),
        "{name}: MirVm(O2) stdout mismatch\nO0:\n{out_o0}\nO2:\n{out_o2}"
    );

    // 3. HostJit(O2)
    let jit_img =
        StaticLinker::link_host_jit(&mir_o2, OptLevel::O2, JitExecutor::host_callbacks())
            .unwrap_or_else(|e| panic!("{name}: HostJit link failed: {e}"));
    let jit_rep = JitExecutor::execute_audited(&jit_img, 0, 0)
        .unwrap_or_else(|e| panic!("{name}: HostJit exec failed: {e}"));
    assert_eq!(jit_rep.live_allocs, 0, "{name}: HostJit leaked heap");
    assert_eq!(jit_rep.exit_code, ret_o0, "{name}: HostJit exit mismatch");
    assert_eq!(
        jit_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: HostJit stdout mismatch\nMirVm:\n{out_o0}\nHostJit:\n{}",
        jit_rep.stdout
    );

    // 4. Arm64VerifierVm(O2)
    let arm_img = StaticLinker::link_standalone(&mir_o2, TargetTriple::AArch64Linux, OptLevel::O2)
        .unwrap_or_else(|e| panic!("{name}: AArch64 link failed: {e}"));
    let arm_rep =
        Arm64VerifierVm::execute_with_report(&arm_img.code, arm_img.entry_offset, 0, 0, &[])
            .unwrap_or_else(|e| panic!("{name}: Arm64VerifierVm failed: {e}"));
    assert_eq!(
        arm_rep.live_mmap_allocs, 0,
        "{name}: Arm64VerifierVm leaked heap"
    );
    assert_eq!(arm_rep.exit_code, ret_o0, "{name}: Arm64VerifierVm exit mismatch");
    assert_eq!(
        arm_rep.stdout.as_bytes(),
        out_o0.as_bytes(),
        "{name}: Arm64VerifierVm stdout mismatch\nMirVm:\n{out_o0}\nArm64:\n{}",
        arm_rep.stdout
    );

    let guard = TempDirGuard::new(name);

    // 5. Standalone native Win64 PE .exe
    if cfg!(windows) {
        let pe_img =
            StaticLinker::link_standalone(&mir_o2, TargetTriple::X86_64Windows, OptLevel::O2)
                .unwrap_or_else(|e| panic!("{name}: Win64 PE link failed: {e}"));
        let pe_bin = emit_binary(&pe_img, 0, 0)
            .unwrap_or_else(|e| panic!("{name}: Win64 PE emit failed: {e}"));
        let pe_path = guard.path.join(format!("{name}_rux.exe"));
        write_binary_to_file(&pe_bin, &pe_path)
            .unwrap_or_else(|e| panic!("{name}: write Win64 PE failed: {e}"));

        let pe_run = Command::new(&pe_path)
            .output()
            .unwrap_or_else(|e| panic!("{name}: execute Win64 PE failed: {e}"));
        assert_eq!(
            pe_run.status.code(),
            Some(ret_o0),
            "{name}: Win64 PE exit mismatch (stderr={})",
            String::from_utf8_lossy(&pe_run.stderr)
        );
        assert_eq!(
            pe_run.stdout.as_slice(),
            out_o0.as_bytes(),
            "{name}: Win64 PE stdout mismatch\nMirVm:\n{out_o0}\nPE:\n{}",
            String::from_utf8_lossy(&pe_run.stdout)
        );
    }

    // 6. Host `rustc -O` reference parity (when `rustc` is available)
    if let Ok(ver) = Command::new("rustc").arg("--version").output() {
        if ver.status.success() {
            let rustc_src = format!(
                "#![allow(unused_variables, unused_mut, unused_parens, dead_code, unused_unsafe)]\n{}\nfn main() {{ std::process::exit(__rux_test_entry()); }}\n",
                rux_src.replacen("fn main()", "fn __rux_test_entry()", 1)
            );
            let rs_path = guard.path.join("ref.rs");
            let rc_exe = guard.path.join(if cfg!(windows) { "ref.exe" } else { "ref" });
            fs::write(&rs_path, rustc_src).unwrap();

            let compile = Command::new("rustc")
                .args([
                    "-O",
                    rs_path.to_str().unwrap(),
                    "-o",
                    rc_exe.to_str().unwrap(),
                ])
                .output()
                .unwrap_or_else(|e| panic!("{name}: rustc compile failed: {e}"));
            assert!(
                compile.status.success(),
                "{name}: rustc -O failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );

            let rc_run = Command::new(&rc_exe)
                .output()
                .unwrap_or_else(|e| panic!("{name}: run rustc binary failed: {e}"));
            assert_eq!(
                rc_run.status.code(),
                Some(ret_o0),
                "{name}: rustc -O exit mismatch (rustc={:?}, rux={})",
                rc_run.status.code(),
                ret_o0
            );
            assert_eq!(
                rc_run.stdout.as_slice(),
                out_o0.as_bytes(),
                "{name}: rustc -O stdout mismatch\nMirVm:\n{out_o0}\nrustc:\n{}",
                String::from_utf8_lossy(&rc_run.stdout)
            );
        }
    }
}

fn assert_sema_rejects_with(name: &str, rux_src: &str, expected_code: &str) {
    let mut table =
        PodParser::parse_module(rux_src).unwrap_or_else(|e| panic!("{name}: parse error: {e:?}"));
    populate_ast_view_masks(&mut table);
    let sema = SemaAnalyzer::analyze(&table);
    assert!(
        !sema.is_ok(),
        "{name}: expected sema rejection with {expected_code}, but analysis succeeded"
    );
    assert!(
        sema.diagnostics.iter().any(|d| d.code == expected_code),
        "{name}: expected diagnostic {expected_code}, got {:?}",
        sema.diagnostics
    );
}

#[test]
fn test_e2e_repr_c_packed_transparent_enums_and_sign_ext() {
    let src = r#"
#[repr(C)]
struct ReprCMixed {
    tag: u8,
    neg_b: i8,
    hi: u16,
    neg_s: i16,
    num: i32,
    dbl: f64,
}

#[repr(C, packed(1))]
struct Packed1Mixed {
    a: u8,
    b: i32,
    c: i8,
    d: u16,
    e: i16,
    f: f64,
}

#[repr(C, packed(2))]
struct Packed2Mixed {
    head: u8,
    mid: i32,
    tail: i8,
}

#[repr(transparent)]
struct TransparentNum {
    pad: (),
    val: i64,
}

#[repr(u8)]
enum SmallU8Tag {
    Alpha,
    Beta,
    Gamma,
}

#[repr(i16)]
enum SignedI16Tag {
    Neg,
    Zero,
    Pos,
}

fn main() -> i32 {
    let s_c = core::mem::size_of::<ReprCMixed>();
    let a_c = core::mem::align_of::<ReprCMixed>();
    let s_p1 = core::mem::size_of::<Packed1Mixed>();
    let a_p1 = core::mem::align_of::<Packed1Mixed>();
    let s_p2 = core::mem::size_of::<Packed2Mixed>();
    let a_p2 = core::mem::align_of::<Packed2Mixed>();
    let s_tr = core::mem::size_of::<TransparentNum>();
    let a_tr = core::mem::align_of::<TransparentNum>();
    let s_u8 = core::mem::size_of::<SmallU8Tag>();
    let a_u8 = core::mem::align_of::<SmallU8Tag>();
    let s_i16 = core::mem::size_of::<SignedI16Tag>();
    let a_i16 = core::mem::align_of::<SignedI16Tag>();

    println!(
        "{},{},{},{},{},{},{},{},{},{},{},{}",
        s_c, a_c, s_p1, a_p1, s_p2, a_p2, s_tr, a_tr, s_u8, a_u8, s_i16, a_i16
    );

    let mut mc = ReprCMixed {
        tag: 250u8,
        neg_b: -7i8,
        hi: 50000u16,
        neg_s: -1234i16,
        num: -99999,
        dbl: 3.5,
    };
    mc.neg_b = -128i8;
    mc.neg_s = -321i16;
    println!(
        "{},{},{},{},{},{}",
        mc.tag, mc.neg_b, mc.hi, mc.neg_s, mc.num, mc.dbl
    );

    let mut p1 = Packed1Mixed {
        a: 200u8,
        b: 0x12345678,
        c: -42i8,
        d: 60000u16,
        e: -300i16,
        f: -12.25,
    };
    p1.b = -7777;
    p1.c = -15i8;
    p1.e = -512i16;
    p1.f = 7.75;
    let p1_a = p1.a;
    let p1_b = p1.b;
    let p1_c = p1.c;
    let p1_d = p1.d;
    let p1_e = p1.e;
    let p1_f = p1.f;
    println!(
        "{},{},{},{},{},{}",
        p1_a, p1_b, p1_c, p1_d, p1_e, p1_f
    );

    let mut p2 = Packed2Mixed {
        head: 11u8,
        mid: -8888,
        tail: -9i8,
    };
    p2.mid = 4444;
    let p2_head = p2.head;
    let p2_mid = p2.mid;
    let p2_tail = p2.tail;
    println!("{},{},{}", p2_head, p2_mid, p2_tail);

    let tr = TransparentNum { pad: (), val: -987654321i64 };
    println!("{}", tr.val);

    let _t1 = SmallU8Tag::Beta;
    let _t2 = SignedI16Tag::Pos;

    (s_c + a_c + s_p1 + a_p1 + s_p2 + a_p2 + s_tr + a_tr + s_u8 + a_u8 + s_i16 + a_i16) as i32
}
"#;
    assert_a2_five_way_plus_rustc("repr_c_packed_transparent_enum", src, 83);
}

#[test]
fn test_e2e_union_ieee754_and_little_endian_bytes() {
    let src = r#"
#[repr(C)]
union WordBytes {
    word: u32,
    bytes: [u8; 4],
}

#[repr(C)]
union IntFloatPun {
    i: i32,
    f: f32,
}

fn main() -> i32 {
    let sz_wb = core::mem::size_of::<WordBytes>();
    let al_wb = core::mem::align_of::<WordBytes>();
    let sz_if = core::mem::size_of::<IntFloatPun>();
    let al_if = core::mem::align_of::<IntFloatPun>();
    println!("{},{},{},{}", sz_wb, al_wb, sz_if, al_if);

    let mut wb = WordBytes { word: 0x12345678u32 };
    let b0 = unsafe { wb.bytes[0] };
    let b1 = unsafe { wb.bytes[1] };
    let b2 = unsafe { wb.bytes[2] };
    let b3 = unsafe { wb.bytes[3] };
    println!("{},{},{},{}", b0, b1, b2, b3);

    wb.bytes = [0xEFu8, 0xBEu8, 0xADu8, 0xDEu8];
    let w_after = unsafe { wb.word };
    println!("{}", w_after);

    let mut pun = IntFloatPun { f: 2.5f32 };
    let bits_2_5 = unsafe { pun.i };
    println!("{}", bits_2_5);

    pun.f = -3.25f32;
    let bits_neg = unsafe { pun.i };
    println!("{}", bits_neg);

    pun.i = 0x40200000;
    let f_val = unsafe { pun.f };
    println!("{}", f_val);

    (b0 as i32) + (b3 as i32)
}
"#;
    assert_a2_five_way_plus_rustc("union_ieee754_bytes", src, 0x78 + 0x12);
}

#[test]
fn test_e2e_raw_ptrs_arith_methods_noninline_and_floats() {
    let src = r#"
#[repr(C)]
struct FpPair {
    id: i32,
    tag: i8,
    weight: f64,
    scale: f32,
}

// Intentionally > 36 MIR instructions to verify non-inlined raw pointer ABI params and returns.
unsafe fn noninline_mutate_and_step(
    rec_ptr: *mut FpPair,
    arr_ptr: *const i32,
    f_ptr: *mut f64,
) -> *const i32 {
    let mut acc: i32 = 0;
    let mut k: i32 = 0;
    while k < 6 {
        acc = acc + k;
        k = k + 1;
    }
    (*rec_ptr).id = (*rec_ptr).id + acc;
    (*rec_ptr).tag = -19i8;
    (*rec_ptr).weight = 12.5;
    (*rec_ptr).scale = -1.5f32;
    *f_ptr = *f_ptr + 4.25;
    let extra = (*rec_ptr).id;
    if extra > 0 {
        acc = acc + 1;
    } else {
        acc = acc + 2;
    }
    let q = arr_ptr.add(3);
    let _check = acc;
    q.offset(-1)
}

unsafe fn noninline_forward_mut_ptr(p: *mut i32, delta: i32) -> *mut i32 {
    let mut s: i32 = 1;
    let mut i: i32 = 0;
    while i < 5 {
        s = s + i;
        i = i + 1;
    }
    let next = p.add(1);
    *next = *next + delta + s;
    next
}

fn main() -> i32 {
    let null_c: *const i32 = core::ptr::null();
    let null_m = core::ptr::null_mut::<u8>();
    let null_flags = if null_c.is_null() && null_m.is_null() { 1 } else { 0 };

    let mut rec = FpPair {
        id: 100,
        tag: 5i8,
        weight: 1.0,
        scale: 2.0f32,
    };
    let mut arr: [i32; 5] = [10, 20, 30, 40, 50];
    let mut dbl_box: f64 = 3.5;

    let p_rec: *mut FpPair = &raw mut rec;
    let p_arr0: *const i32 = &raw const arr[0];
    let p_arr_mut: *mut i32 = &raw mut arr[1];
    let p_dbl: *mut f64 = &raw mut dbl_box;

    let is_nn = if p_rec.is_null() { 0 } else { 1 };

    let res_ptr = unsafe {
        let mid_c = noninline_mutate_and_step(p_rec, p_arr0, p_dbl);
        let stepped_m = noninline_forward_mut_ptr(p_arr_mut, 7);
        *stepped_m = *stepped_m + 3;

        let p_end = p_arr0.add(4);
        let p_back = p_end.sub(1);
        let v_back = p_back.read();
        let v_mid = mid_c.read();

        let p_bytes = p_arr0.cast::<u8>();
        let p_b4 = p_bytes.byte_add(4);
        let p_i1 = p_b4.cast::<i32>();
        let v_i1 = p_i1.read();

        let p_m4: *mut i32 = &raw mut arr[4];
        p_m4.write(99);
        let v_m4 = p_m4.read();

        println!(
            "{},{},{},{},{},{},{},{},{},{}",
            null_flags, is_nn, rec.id, rec.tag, rec.weight, rec.scale, dbl_box, v_mid, v_back, v_m4
        );
        println!("{},{}", v_i1, arr[2]);
        v_mid + v_back
    };

    res_ptr
}
"#;
    assert_a2_five_way_plus_rustc("raw_ptrs_noninline_floats", src, 91);
}

#[test]
fn test_e2e_true_noninline_raw_ptr_params_and_return_and_packed_ptr() {
    let src = r#"
#[repr(C, packed(1))]
struct UnalignedF64 {
    tag: i8,
    num: i16,
    val: f64,
}

unsafe fn rec_step_mut_ptr(depth: i32, p: *mut i32, c: *const i32) -> *mut i32 {
    if depth <= 0 {
        let base_v = *c;
        *p = *p + base_v;
        return p;
    }
    let next_p = p.add(1);
    *next_p = *next_p + depth;
    rec_step_mut_ptr(depth - 1, next_p, c)
}

unsafe fn rec_pick_const_ptr(depth: i32, p: *const i32) -> *const i32 {
    if depth <= 0 {
        return p;
    }
    rec_pick_const_ptr(depth - 1, p.add(1))
}

fn main() -> i32 {
    let mut buf: [i32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let c_val: i32 = 100;
    let mut uf = UnalignedF64 {
        tag: -5i8,
        num: -200i16,
        val: 1.25,
    };

    let p_uf: *mut UnalignedF64 = &raw mut uf;
    let p_buf: *mut i32 = &raw mut buf[0];
    let p_c: *const i32 = &raw const c_val;
    let p_ro: *const i32 = &raw const buf[0];

    let out_sum = unsafe {
        (*p_uf).tag = -12i8;
        (*p_uf).num = -345i16;
        (*p_uf).val = 6.5;

        // Depth 9 exceeds MirLowerer's inline limit (8), forcing true non-inline ABI calls
        // passing and returning `*mut i32` and `*const i32`.
        let leaf_mut = rec_step_mut_ptr(9, p_buf, p_c);
        let leaf_const = rec_pick_const_ptr(9, p_ro);
        let v_mut = *leaf_mut;
        let v_const = *leaf_const;
        let uf_tag = uf.tag;
        let uf_num = uf.num;
        let uf_val = uf.val;
        println!(
            "{},{},{},{},{},{},{}",
            v_mut, v_const, buf[1], buf[9], uf_tag, uf_num, uf_val
        );
        v_mut + (uf_tag as i32)
    };

    out_sum
}
"#;
    // buf[9] starts at 10, gets +1 when depth==1 steps to buf[9], then at depth==0 gets +100 => 111
    // v_mut = 111, uf_tag = -12 => 99
    assert_a2_five_way_plus_rustc("true_noninline_raw_ptr_abi", src, 99);
}

#[test]
fn test_neg_sema_unsafe_boundary_e0133_and_nll_inside_unsafe() {
    // 1. Raw pointer deref outside `unsafe` -> E0133
    let deref_outside = r#"
fn main() -> i32 {
    let x: i32 = 42;
    let p: *const i32 = &raw const x;
    *p
}
"#;
    assert_sema_rejects_with("deref_outside_unsafe", deref_outside, "E0133");

    // 2. Raw pointer deref assignment outside `unsafe` -> E0133
    let deref_assign_outside = r#"
fn main() -> i32 {
    let mut x: i32 = 1;
    let p: *mut i32 = &raw mut x;
    *p = 2;
    x
}
"#;
    assert_sema_rejects_with("deref_assign_outside_unsafe", deref_assign_outside, "E0133");

    // 3. Reading union field outside `unsafe` -> E0133
    let union_read_outside = r#"
#[repr(C)]
union U {
    a: i32,
    b: f32,
}

fn main() -> i32 {
    let u = U { a: 7 };
    u.a
}
"#;
    assert_sema_rejects_with("union_read_outside_unsafe", union_read_outside, "E0133");

    // 4. Calling `unsafe fn` outside `unsafe` -> E0133
    let call_unsafe_fn_outside = r#"
unsafe fn danger() -> i32 {
    123
}

fn main() -> i32 {
    danger()
}
"#;
    assert_sema_rejects_with("call_unsafe_fn_outside", call_unsafe_fn_outside, "E0133");

    // 5. Calling unsafe raw ptr method (`add` / `read`) outside `unsafe` -> E0133
    let ptr_method_outside = r#"
fn main() -> i32 {
    let arr: [i32; 2] = [1, 2];
    let p: *const i32 = &raw const arr[0];
    let q = p.add(1);
    let _ = q;
    0
}
"#;
    assert_sema_rejects_with("ptr_method_outside_unsafe", ptr_method_outside, "E0133");

    // 6. Iron rule: double `&mut x` aliasing inside `unsafe { ... }` MUST still fail borrow checking (E0499)!
    let double_mut_inside_unsafe = r#"
fn take_two(a: &mut i32, b: &mut i32) -> i32 {
    *a + *b
}

fn main() -> i32 {
    let mut x: i32 = 10;
    unsafe {
        let r1 = &mut x;
        let r2 = &mut x;
        take_two(r1, r2)
    }
}
"#;
    assert_sema_rejects_with(
        "double_mut_borrow_inside_unsafe",
        double_mut_inside_unsafe,
        "E0499",
    );

    // 7. Iron rule: use-after-move inside `unsafe { ... }` MUST still fail ownership checking (E0382)!
    let use_after_move_inside_unsafe = r#"
fn consume(s: String) -> usize {
    s.len()
}

fn main() -> i32 {
    let s = String::from("hello");
    unsafe {
        let _n = consume(s);
        s.len() as i32
    }
}
"#;
    assert_sema_rejects_with(
        "use_after_move_inside_unsafe",
        use_after_move_inside_unsafe,
        "E0382",
    );
}
