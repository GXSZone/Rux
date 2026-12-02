//! x86_64 zero-CRT native floating-point (`f32`/`f64`) formatting & console output stubs.
//!
//! Synthesized strictly on demand only when an image references `RelocTarget::RuntimePrintFloat`.
//! Uses stack-local formatting buffers only (W^X compliant, zero libc dependencies).

use crate::core::AbiKind;

const F64_1E15: u64 = 1e15_f64.to_bits();
const F64_1E16: u64 = 1e16_f64.to_bits();
const F64_1E_6: u64 = 1e-6_f64.to_bits();
const F64_1E_16: u64 = 1e-16_f64.to_bits();
const F64_10: u64 = 10.0_f64.to_bits();
const F64_1: u64 = 1.0_f64.to_bits();
const F64_0_5: u64 = 0.5_f64.to_bits();
const F64_1E9: u64 = 1_000_000_000.0_f64.to_bits();
const F64_1E6: u64 = 1_000_000.0_f64.to_bits();

/// Result offsets for the synthesized x86_64 float print entry points.
pub(super) struct X64FloatPrintStubs {
    pub(super) print_f32: Option<usize>,
    pub(super) print_f32_ln: Option<usize>,
    pub(super) print_f64: Option<usize>,
    pub(super) print_f64_ln: Option<usize>,
}

/// Emits only the requested `print_f32`/`print_f64` entry stubs sharing one compact `f64` core.
pub(super) fn emit_x86_64_float_prints(
    code: &mut Vec<u8>,
    abi: AbiKind,
    print_str_offset: usize,
    need_f32: bool,
    need_f32_ln: bool,
    need_f64: bool,
    need_f64_ln: bool,
) -> X64FloatPrintStubs {
    let core_off = emit_x86_64_print_f64_core(code, abi, print_str_offset);

    let emit_wrapper = |code: &mut Vec<u8>, cvt_f32: bool, flags: u8| -> usize {
        let start = code.len();
        if cvt_f32 {
            code.extend_from_slice(&[0xF3, 0x0F, 0x5A, 0xC0]); // cvtss2sd xmm0, xmm0
        }
        if flags == 0 {
            code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
        } else {
            code.extend_from_slice(&[0xB8, flags, 0x00, 0x00, 0x00]); // mov eax, flags
        }
        let next_ip = (code.len() + 5) as i64;
        let rel32 = (core_off as i64 - next_ip) as i32;
        code.push(0xE9); // jmp core_off
        code.extend_from_slice(&rel32.to_le_bytes());
        start
    };

    X64FloatPrintStubs {
        print_f32: need_f32.then(|| emit_wrapper(code, true, 0)),
        print_f32_ln: need_f32_ln.then(|| emit_wrapper(code, true, 1)),
        print_f64: need_f64.then(|| emit_wrapper(code, false, 2)),
        print_f64_ln: need_f64_ln.then(|| emit_wrapper(code, false, 3)),
    }
}

struct LocalAsm {
    buf: Vec<u8>,
    labels: [Option<usize>; 32],
    fixups: Vec<(usize, u8)>,
}

impl LocalAsm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(512),
            labels: [None; 32],
            fixups: Vec::new(),
        }
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    fn bind(&mut self, label: u8) {
        self.labels[label as usize] = Some(self.buf.len());
    }

    #[inline]
    fn jcc(&mut self, opcode: u8, label: u8) {
        if opcode == 0xEB {
            self.buf.push(0xE9);
        } else {
            self.buf.extend_from_slice(&[0x0F, opcode + 0x10]);
        }
        self.fixups.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    #[inline]
    fn load_xmm_imm64(&mut self, xmm_reg: u8, bits: u64) {
        self.emit(&[0x48, 0xB8]);
        self.emit(&bits.to_le_bytes());
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0 | ((xmm_reg & 7) << 3)]);
    }

    #[inline]
    fn emit_call_to(&mut self, code_base: usize, target_offset: usize) {
        let call_pos = self.buf.len();
        self.emit(&[0xE8, 0, 0, 0, 0]);
        let next_ip_in_code = (code_base + call_pos + 5) as i64;
        let rel32 = (target_offset as i64 - next_ip_in_code) as i32;
        self.buf[call_pos + 1..call_pos + 5].copy_from_slice(&rel32.to_le_bytes());
    }

    fn finish(mut self, code: &mut Vec<u8>) -> usize {
        for (disp_pos, label) in self.fixups {
            let target = self.labels[label as usize].expect("unbound x64 float label");
            let delta = (target as isize) - ((disp_pos + 4) as isize);
            self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
        }
        let base = code.len();
        code.extend_from_slice(&self.buf);
        base
    }
}

/// Emits core `print_f64_core(xmm0 = val: f64, eax = flags)`:
/// `flags & 1 != 0` appends `\n`; `flags & 2 != 0` selects 9 fractional digits (`f64`), else 6 (`f32`).
fn emit_x86_64_print_f64_core(
    code: &mut Vec<u8>,
    abi: AbiKind,
    print_str_offset: usize,
) -> usize {
    const L_NOT_NAN: u8 = 0;
    const L_NOT_NEG: u8 = 1;
    const L_NOT_INF: u8 = 2;
    const L_FINITE_POS: u8 = 3;
    const L_CHECK_SMALL: u8 = 4;
    const L_LOOP_DIV16: u8 = 5;
    const L_LOOP_DIV10: u8 = 6;
    const L_LOOP_DIV10_HEAD: u8 = 7;
    const L_LOOP_MUL16: u8 = 8;
    const L_LOOP_MUL10: u8 = 9;
    const L_LOOP_MUL10_HEAD: u8 = 10;
    const L_FORMAT_NUM: u8 = 11;
    const L_SCALE_F64: u8 = 12;
    const L_SCALE_DONE: u8 = 13;
    const L_NO_CARRY: u8 = 14;
    const L_INT_DIV_LOOP: u8 = 15;
    const L_INT_COPY_LOOP: u8 = 16;
    const L_AFTER_FRAC: u8 = 17;
    const L_FRAC_DIV_LOOP: u8 = 18;
    const L_FRAC_TRIM_LOOP: u8 = 19;
    const L_FRAC_COPY_LOOP: u8 = 20;
    const L_CHECK_EXP: u8 = 21;
    const L_EXP_POS: u8 = 22;
    const L_EXP_DIV_LOOP: u8 = 23;
    const L_EXP_COPY_LOOP: u8 = 24;
    const L_FLUSH: u8 = 25;
    const L_NO_NEWLINE: u8 = 26;

    let mut a = LocalAsm::new();
    // Frame layout (rsp 16B aligned after call):
    //   [rsp + 0x00 .. 0x20]: Win64 shadow space
    //   [rsp + 0x20 .. 0x60]: output char buffer (64 bytes), r8 = write cursor
    //   [rsp + 0x60 .. 0x74]: temp digit stack (20 bytes)
    //   [rsp + 0x74 .. 0x78]: flags (eax)
    //   r9d = exp10 (i32), r10d = has_exp (0/1)
    a.emit(&[0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00]); // sub rsp, 0x88 (keeps 16B alignment)
    a.emit(&[0x89, 0x44, 0x24, 0x7C]); // mov [rsp+0x7C], eax (flags)
    a.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x20]); // lea r8, [rsp+0x20] (cursor)

    // movq rax, xmm0
    a.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]);
    a.emit(&[0x48, 0xB9, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]); // mov rcx, abs_mask
    a.emit(&[0x48, 0x89, 0xC2, 0x48, 0x21, 0xCA]); // mov rdx, rax; and rdx, rcx
    a.emit(&[0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x7F]); // mov rcx, inf_bits
    a.emit(&[0x48, 0x39, 0xCA]); // cmp rdx, rcx
    a.jcc(0x76, L_NOT_NAN);
    a.emit(&[
        0x41, 0xC6, 0x00, b'N', 0x41, 0xC6, 0x40, 0x01, b'a', 0x41, 0xC6, 0x40, 0x02, b'N',
    ]);
    a.emit(&[0x49, 0x83, 0xC0, 0x03]); // add r8, 3
    a.jcc(0xEB, L_FLUSH);

    a.bind(L_NOT_NAN);
    a.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    a.jcc(0x79, L_NOT_NEG);
    a.emit(&[0x41, 0xC6, 0x00, b'-', 0x49, 0xFF, 0xC0]); // mov byte [r8], '-'; inc r8
    a.bind(L_NOT_NEG);
    a.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC2]); // movq xmm0, rdx (abs)

    a.emit(&[0x48, 0x39, 0xCA]); // cmp rdx, rcx (inf_bits)
    a.jcc(0x75, L_NOT_INF);
    a.emit(&[
        0x41, 0xC6, 0x00, b'i', 0x41, 0xC6, 0x40, 0x01, b'n', 0x41, 0xC6, 0x40, 0x02, b'f',
    ]);
    a.emit(&[0x49, 0x83, 0xC0, 0x03]);
    a.jcc(0xEB, L_FLUSH);

    a.bind(L_NOT_INF);
    a.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    a.jcc(0x75, L_FINITE_POS);
    a.emit(&[0x41, 0xC6, 0x00, b'0', 0x49, 0xFF, 0xC0]);
    a.jcc(0xEB, L_FLUSH);

    a.bind(L_FINITE_POS);
    a.emit(&[0x45, 0x31, 0xC9, 0x45, 0x31, 0xD2]); // xor r9d, r9d; xor r10d, r10d
    a.load_xmm_imm64(1, F64_1E15);
    a.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
    a.jcc(0x72, L_CHECK_SMALL);
    a.emit(&[0x41, 0xBA, 0x01, 0x00, 0x00, 0x00]); // has_exp = 1
    a.load_xmm_imm64(1, F64_1E16);
    a.bind(L_LOOP_DIV16);
    a.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
    a.jcc(0x72, L_LOOP_DIV10);
    a.emit(&[0xF2, 0x0F, 0x5E, 0xC1]); // divsd xmm0, 1e16
    a.emit(&[0x41, 0x83, 0xC1, 16]);
    a.jcc(0xEB, L_LOOP_DIV16);
    a.bind(L_LOOP_DIV10);
    a.load_xmm_imm64(1, F64_10);
    a.bind(L_LOOP_DIV10_HEAD);
    a.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
    a.jcc(0x72, L_FORMAT_NUM);
    a.emit(&[0xF2, 0x0F, 0x5E, 0xC1]); // divsd xmm0, 10.0
    a.emit(&[0x41, 0xFF, 0xC1]); // inc r9d
    a.jcc(0xEB, L_LOOP_DIV10_HEAD);

    a.bind(L_CHECK_SMALL);
    a.load_xmm_imm64(1, F64_1E_6);
    a.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
    a.jcc(0x73, L_FORMAT_NUM);
    a.emit(&[0x41, 0xBA, 0x01, 0x00, 0x00, 0x00]); // has_exp = 1
    a.load_xmm_imm64(1, F64_1E_16);
    a.load_xmm_imm64(2, F64_1E16);
    a.bind(L_LOOP_MUL16);
    a.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
    a.jcc(0x73, L_LOOP_MUL10);
    a.emit(&[0xF2, 0x0F, 0x59, 0xC2]); // mulsd xmm0, 1e16
    a.emit(&[0x41, 0x83, 0xE9, 16]);
    a.jcc(0xEB, L_LOOP_MUL16);
    a.bind(L_LOOP_MUL10);
    a.load_xmm_imm64(1, F64_1);
    a.load_xmm_imm64(2, F64_10);
    a.bind(L_LOOP_MUL10_HEAD);
    a.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
    a.jcc(0x73, L_FORMAT_NUM);
    a.emit(&[0xF2, 0x0F, 0x59, 0xC2]); // mulsd xmm0, 10.0
    a.emit(&[0x41, 0xFF, 0xC9]); // dec r9d
    a.jcc(0xEB, L_LOOP_MUL10_HEAD);

    a.bind(L_FORMAT_NUM);
    // int_part (r11) = trunc(xmm0), frac (xmm0) = xmm0 - (r11 as f64)
    a.emit(&[0xF2, 0x4C, 0x0F, 0x2C, 0xD8]); // cvttsd2si r11, xmm0
    a.emit(&[0xF2, 0x49, 0x0F, 0x2A, 0xCB]); // cvtsi2sd xmm1, r11
    a.emit(&[0xF2, 0x0F, 0x5C, 0xC1]); // subsd xmm0, xmm1

    // Scale selection: 1e6 (6 digits) for f32, 1e9 (9 digits) for f64.
    a.emit(&[0xF6, 0x44, 0x24, 0x7C, 0x02]); // test byte ptr [rsp+0x7C], 2
    a.jcc(0x75, L_SCALE_F64);
    a.load_xmm_imm64(1, F64_1E6);
    a.emit(&[0xB9, 0x40, 0x42, 0x0F, 0x00]); // mov ecx, 1_000_000
    a.emit(&[0xC7, 0x44, 0x24, 0x78, 0x06, 0x00, 0x00, 0x00]); // [rsp+0x78] = 6
    a.jcc(0xEB, L_SCALE_DONE);
    a.bind(L_SCALE_F64);
    a.load_xmm_imm64(1, F64_1E9);
    a.emit(&[0xB9, 0x00, 0xCA, 0x9A, 0x3B]); // mov ecx, 1_000_000_000
    a.emit(&[0xC7, 0x44, 0x24, 0x78, 0x09, 0x00, 0x00, 0x00]); // [rsp+0x78] = 9
    a.bind(L_SCALE_DONE);

    // frac_int (rdx) = cvttsd2si(xmm0 * scale + 0.5)
    a.emit(&[0xF2, 0x0F, 0x59, 0xC1]); // mulsd xmm0, xmm1
    a.load_xmm_imm64(2, F64_0_5);
    a.emit(&[0xF2, 0x0F, 0x58, 0xC2]); // addsd xmm0, xmm2
    a.emit(&[0xF2, 0x48, 0x0F, 0x2C, 0xD0]); // cvttsd2si rdx, xmm0
    // Handle rounding carry: if rdx >= rcx: rdx -= rcx; r11 += 1; if has_exp && r11 >= 10 { r11 = 1; r9d += 1; rdx = 0; }
    a.emit(&[0x48, 0x39, 0xCA]); // cmp rdx, rcx
    a.jcc(0x72, L_NO_CARRY);
    a.emit(&[0x48, 0x29, 0xCA, 0x49, 0xFF, 0xC3]); // sub rdx, rcx; inc r11
    a.emit(&[0x45, 0x85, 0xD2]); // test r10d, r10d
    a.jcc(0x74, L_NO_CARRY);
    a.emit(&[0x49, 0x83, 0xFB, 10]); // cmp r11, 10
    a.jcc(0x72, L_NO_CARRY);
    a.emit(&[0x41, 0xBB, 0x01, 0x00, 0x00, 0x00]); // mov r11d, 1
    a.emit(&[0x41, 0xFF, 0xC1, 0x31, 0xD2]); // inc r9d; xor edx, edx
    a.bind(L_NO_CARRY);
    a.emit(&[0x48, 0x89, 0x54, 0x24, 0x70]); // save frac_int at [rsp+0x70]

    // Format integer part (r11) using [rsp+0x60..0x70] backwards from rcx.
    a.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x70]); // lea rcx, [rsp+0x70]
    a.emit(&[0x4C, 0x89, 0xD8]); // mov rax, r11
    a.emit(&[0x41, 0xBB, 10, 0, 0, 0]); // mov r11d, 10
    a.bind(L_INT_DIV_LOOP);
    a.emit(&[
        0x31, 0xD2, // xor edx, edx
        0x49, 0xF7, 0xF3, // div r11
        0x80, 0xC2, b'0', // add dl, '0'
        0x48, 0xFF, 0xC9, // dec rcx
        0x88, 0x11, // mov [rcx], dl
        0x48, 0x85, 0xC0, // test rax, rax
    ]);
    a.jcc(0x75, L_INT_DIV_LOOP);

    a.emit(&[0x48, 0x8D, 0x54, 0x24, 0x70]); // lea rdx, [rsp+0x70]
    a.bind(L_INT_COPY_LOOP);
    a.emit(&[
        0x8A, 0x01, // mov al, [rcx]
        0x41, 0x88, 0x00, // mov [r8], al
        0x48, 0xFF, 0xC1, // inc rcx
        0x49, 0xFF, 0xC0, // inc r8
        0x48, 0x39, 0xD1, // cmp rcx, rdx
    ]);
    a.jcc(0x72, L_INT_COPY_LOOP);

    // Format fractional part if frac_int != 0.
    a.emit(&[0x48, 0x8B, 0x44, 0x24, 0x70]); // mov rax, [rsp+0x70]
    a.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    a.jcc(0x74, L_AFTER_FRAC);
    a.emit(&[0x41, 0xC6, 0x00, b'.', 0x49, 0xFF, 0xC0]); // '.'

    // Generate fixed `scale_digits` ASCII digits into [rsp+0x60..].
    a.emit(&[0x8B, 0x4C, 0x24, 0x78]); // mov ecx, [rsp+0x78] (digits count)
    a.emit(&[0x4C, 0x8D, 0x5C, 0x24, 0x60]); // lea r11, [rsp+0x60]
    a.emit(&[0x49, 0x01, 0xCB]); // add r11, rcx (end ptr)
    a.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x60]); // lea rcx, [rsp+0x60] (start ptr)
    a.emit(&[0x48, 0xC7, 0x44, 0x24, 0x70, 10, 0, 0, 0]); // mov qword ptr [rsp+0x70], 10
    a.bind(L_FRAC_DIV_LOOP);
    a.emit(&[
        0x31, 0xD2, // xor edx, edx
        0x48, 0xF7, 0x74, 0x24, 0x70, // div qword ptr [rsp+0x70]
        0x80, 0xC2, b'0', // add dl, '0'
        0x49, 0xFF, 0xCB, // dec r11
        0x41, 0x88, 0x13, // mov [r11], dl
        0x49, 0x39, 0xCB, // cmp r11, rcx
    ]);
    a.jcc(0x77, L_FRAC_DIV_LOOP); // ja .frac_div_loop

    // Trim trailing '0' bytes from end = [rsp+0x60 + scale_digits].
    a.emit(&[0x8B, 0x54, 0x24, 0x78]); // mov edx, [rsp+0x78]
    a.emit(&[0x48, 0x01, 0xCA]); // add rdx, rcx (rdx = end ptr)
    a.bind(L_FRAC_TRIM_LOOP);
    a.emit(&[0x80, 0x7A, 0xFF, b'0']); // cmp byte ptr [rdx-1], '0'
    a.jcc(0x75, L_FRAC_COPY_LOOP); // jne .copy
    a.emit(&[0x48, 0xFF, 0xCA]); // dec rdx
    a.jcc(0xEB, L_FRAC_TRIM_LOOP);

    a.bind(L_FRAC_COPY_LOOP);
    a.emit(&[
        0x8A, 0x01, // mov al, [rcx]
        0x41, 0x88, 0x00, // mov [r8], al
        0x48, 0xFF, 0xC1, // inc rcx
        0x49, 0xFF, 0xC0, // inc r8
        0x48, 0x39, 0xD1, // cmp rcx, rdx
    ]);
    a.jcc(0x72, L_FRAC_COPY_LOOP);

    a.bind(L_AFTER_FRAC);
    a.emit(&[0x45, 0x85, 0xD2]); // test r10d, r10d (has_exp)
    a.jcc(0x74, L_CHECK_EXP);
    a.emit(&[0x41, 0xC6, 0x00, b'e', 0x49, 0xFF, 0xC0]); // 'e'
    a.emit(&[0x45, 0x85, 0xC9]); // test r9d, r9d
    a.jcc(0x79, L_EXP_POS);
    a.emit(&[0x41, 0xC6, 0x00, b'-', 0x49, 0xFF, 0xC0]); // '-'
    a.emit(&[0x41, 0xF7, 0xD9]); // neg r9d
    a.bind(L_EXP_POS);
    a.emit(&[0x44, 0x89, 0xC8]); // mov eax, r9d
    a.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x70]); // lea rcx, [rsp+0x70]
    a.emit(&[0x41, 0xBB, 10, 0, 0, 0]); // mov r11d, 10
    a.bind(L_EXP_DIV_LOOP);
    a.emit(&[
        0x31, 0xD2, 0x41, 0xF7, 0xF3, 0x80, 0xC2, b'0', 0x48, 0xFF, 0xC9, 0x88, 0x11, 0x85, 0xC0,
    ]); // div r11d; add dl, '0'; dec rcx; mov [rcx], dl; test eax, eax
    a.jcc(0x75, L_EXP_DIV_LOOP);
    a.emit(&[0x48, 0x8D, 0x54, 0x24, 0x70]); // lea rdx, [rsp+0x70]
    a.bind(L_EXP_COPY_LOOP);
    a.emit(&[
        0x8A, 0x01, 0x41, 0x88, 0x00, 0x48, 0xFF, 0xC1, 0x49, 0xFF, 0xC0, 0x48, 0x39, 0xD1,
    ]);
    a.jcc(0x72, L_EXP_COPY_LOOP);

    a.bind(L_CHECK_EXP);
    a.bind(L_FLUSH);
    a.emit(&[0xF6, 0x44, 0x24, 0x7C, 0x01]); // test byte ptr [rsp+0x7C], 1 (newline)
    a.jcc(0x74, L_NO_NEWLINE);
    a.emit(&[0x41, 0xC6, 0x00, b'\n', 0x49, 0xFF, 0xC0]);
    a.bind(L_NO_NEWLINE);

    match abi {
        AbiKind::Win64 => {
            // rcx = buf_ptr, rdx = len = r8 - rcx; call print_str_offset
            a.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20, 0x4C, 0x89, 0xC2, 0x48, 0x29, 0xCA]);
            a.emit_call_to(code.len(), print_str_offset);
        }
        _ => {
            // Linux x64 SYS_write(1, buf, len)
            a.emit(&[
                0x48, 0x8D, 0x74, 0x24, 0x20, // lea rsi, [rsp+0x20]
                0x4C, 0x89, 0xC2, // mov rdx, r8
                0x48, 0x29, 0xF2, // sub rdx, rsi
                0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
                0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                0x0F, 0x05, // syscall
            ]);
        }
    }

    a.emit(&[0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00, 0xC3]); // add rsp, 0x88; ret
    a.finish(code)
}
