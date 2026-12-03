//! Win64 PE32+ `_start` entry stubs and tiny position-independent x86_64 assembler.

use super::align_up;

/// Synthesizes a minimal 32-byte Win64 `_start` stub when the entry function requires no CLI args.
/// Returns `(stub_bytes, entry_rel32_pos, exit_disp32_pos)`.
pub(super) fn build_win64_minimal_start_stub(arg0: i32, arg1: i32) -> (Vec<u8>, usize, usize) {
    let mut buf = Vec::with_capacity(32);
    // sub rsp, 40 (32B Win64 shadow space + 8B 16-byte stack alignment)
    buf.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    if arg0 == 0 {
        buf.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    } else {
        buf.push(0xB9); // mov ecx, imm32
        buf.extend_from_slice(&arg0.to_le_bytes());
    }
    if arg1 == 0 {
        buf.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    } else {
        buf.push(0xBA); // mov edx, imm32
        buf.extend_from_slice(&arg1.to_le_bytes());
    }
    // call entry
    buf.push(0xE8);
    let entry_rel_pos = buf.len();
    buf.extend_from_slice(&[0, 0, 0, 0]);
    // mov ecx, eax
    buf.extend_from_slice(&[0x89, 0xC1]);
    // call qword ptr [rip + ExitProcess_IAT]
    buf.extend_from_slice(&[0xFF, 0x15]);
    let exit_disp_pos = buf.len();
    buf.extend_from_slice(&[0, 0, 0, 0]);

    let aligned = align_up(buf.len(), 16);
    buf.resize(aligned, 0xCC);
    (buf, entry_rel_pos, exit_disp_pos)
}

/// Synthesizes the Win64 `_start` entry stub with pure-register `GetCommandLineA` parsing.
/// Returns `(stub_bytes, gcl_disp32_pos, entry_rel32_pos, exit_disp32_pos)`.
pub(super) fn build_win64_cli_start_stub(arg0: i32, arg1: i32) -> (Vec<u8>, usize, usize, usize) {
    const L_SKIP_WS0: u8 = 0;
    const L_SCAN_PROG: u8 = 1;
    const L_PROG_QUOTED: u8 = 2;
    const L_PROG_UNQUOTED: u8 = 3;
    const L_PARSE_ARGS: u8 = 4;
    const L_ARG_LOOP: u8 = 5;
    const L_SKIP_WS_ARG: u8 = 6;
    const L_CHECK_SIGN: u8 = 7;
    const L_CHECK_PLUS: u8 = 8;
    const L_DIGITS_INIT: u8 = 9;
    const L_DIGIT_LOOP: u8 = 10;
    const L_SKIP_TAIL: u8 = 11;
    const L_COMMIT_ARG: u8 = 12;
    const L_STORE_ARG: u8 = 13;
    const L_STORE_ARG1: u8 = 14;
    const L_NEXT_ARG: u8 = 15;
    const L_RUN_ENTRY: u8 = 16;

    let mut a = X64StubAsm::new();

    // sub rsp, 40 (32B Win64 shadow space + 8B 16-byte stack alignment)
    a.emit(&[0x48, 0x83, 0xEC, 0x28]);
    // Load compile-time defaults into non-volatile r12d (arg0) and r13d (arg1)
    a.emit(&[0x41, 0xBC]);
    a.emit(&arg0.to_le_bytes());
    a.emit(&[0x41, 0xBD]);
    a.emit(&arg1.to_le_bytes());

    // call qword ptr [rip + GetCommandLineA_IAT]
    a.emit(&[0xFF, 0x15]);
    let gcl_disp_pos = a.pos();
    a.emit(&[0, 0, 0, 0]);

    // test rax, rax; jz L_RUN_ENTRY
    a.emit(&[0x48, 0x85, 0xC0]);
    a.jcc32(0x4, L_RUN_ENTRY);
    // mov rsi, rax (cursor p)
    a.emit(&[0x48, 0x89, 0xC6]);

    // Skip leading whitespace before argv[0]
    a.bind(L_SKIP_WS0);
    a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
    a.emit(&[0x84, 0xC0]); // test al, al
    a.jcc32(0x4, L_RUN_ENTRY); // jz L_RUN_ENTRY
    a.emit(&[0x3C, 0x20]); // cmp al, ' '
    a.jcc8(0x77, L_SCAN_PROG); // ja L_SCAN_PROG
    a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    a.jcc8(0xEB, L_SKIP_WS0);

    // Skip argv[0] (quoted or unquoted)
    a.bind(L_SCAN_PROG);
    a.emit(&[0x3C, b'"']);
    a.jcc8(0x75, L_PROG_UNQUOTED); // jne L_PROG_UNQUOTED
    a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi (skip opening '"')

    a.bind(L_PROG_QUOTED);
    a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
    a.emit(&[0x84, 0xC0]); // test al, al
    a.jcc32(0x4, L_RUN_ENTRY);
    a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi (advance past char / closing '"')
    a.emit(&[0x3C, b'"']);
    a.jcc8(0x75, L_PROG_QUOTED);
    a.jcc8(0xEB, L_PARSE_ARGS);

    a.bind(L_PROG_UNQUOTED);
    a.emit(&[0x0F, 0xB6, 0x06]);
    a.emit(&[0x84, 0xC0]);
    a.jcc32(0x4, L_RUN_ENTRY);
    a.emit(&[0x3C, 0x20]);
    a.jcc8(0x76, L_PARSE_ARGS); // jbe L_PARSE_ARGS
    a.emit(&[0x48, 0xFF, 0xC6]);
    a.jcc8(0xEB, L_PROG_UNQUOTED);

    // Parse up to 2 signed decimal CLI integers (arg_idx in edi = 0..2)
    a.bind(L_PARSE_ARGS);
    a.emit(&[0x31, 0xFF]); // xor edi, edi

    a.bind(L_ARG_LOOP);
    a.emit(&[0x83, 0xFF, 0x02]); // cmp edi, 2
    a.jcc32(0x3, L_RUN_ENTRY); // jae L_RUN_ENTRY

    a.bind(L_SKIP_WS_ARG);
    a.emit(&[0x0F, 0xB6, 0x06]);
    a.emit(&[0x84, 0xC0]);
    a.jcc32(0x4, L_RUN_ENTRY);
    a.emit(&[0x3C, 0x20]);
    a.jcc8(0x77, L_CHECK_SIGN); // ja L_CHECK_SIGN
    a.emit(&[0x48, 0xFF, 0xC6]);
    a.jcc8(0xEB, L_SKIP_WS_ARG);

    a.bind(L_CHECK_SIGN);
    a.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (neg_flag = 0)
    a.emit(&[0x3C, b'-']);
    a.jcc8(0x75, L_CHECK_PLUS);
    a.emit(&[0x41, 0xB8, 1, 0, 0, 0]); // mov r8d, 1
    a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    a.jcc8(0xEB, L_DIGITS_INIT);

    a.bind(L_CHECK_PLUS);
    a.emit(&[0x3C, b'+']);
    a.jcc8(0x75, L_DIGITS_INIT);
    a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi

    a.bind(L_DIGITS_INIT);
    a.emit(&[0x31, 0xC9]); // xor ecx, ecx (acc = 0)
    a.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (digit_count = 0)

    a.bind(L_DIGIT_LOOP);
    a.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
    a.emit(&[0x83, 0xE8, b'0']); // sub eax, '0'
    a.emit(&[0x83, 0xF8, 0x09]); // cmp eax, 9
    a.jcc8(0x77, L_SKIP_TAIL); // ja L_SKIP_TAIL
    a.emit(&[0x6B, 0xC9, 0x0A]); // imul ecx, ecx, 10
    a.emit(&[0x01, 0xC1]); // add ecx, eax
    a.emit(&[0x41, 0xFF, 0xC1]); // inc r9d
    a.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
    a.jcc8(0xEB, L_DIGIT_LOOP);

    // Advance past any remaining non-whitespace characters of the current token
    a.bind(L_SKIP_TAIL);
    a.emit(&[0x0F, 0xB6, 0x06]);
    a.emit(&[0x84, 0xC0]);
    a.jcc8(0x74, L_COMMIT_ARG);
    a.emit(&[0x3C, 0x20]);
    a.jcc8(0x76, L_COMMIT_ARG);
    a.emit(&[0x48, 0xFF, 0xC6]);
    a.jcc8(0xEB, L_SKIP_TAIL);

    a.bind(L_COMMIT_ARG);
    a.emit(&[0x45, 0x85, 0xC9]); // test r9d, r9d
    a.jcc8(0x74, L_NEXT_ARG);
    a.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
    a.jcc8(0x74, L_STORE_ARG);
    a.emit(&[0xF7, 0xD9]); // neg ecx

    a.bind(L_STORE_ARG);
    a.emit(&[0x85, 0xFF]); // test edi, edi
    a.jcc8(0x75, L_STORE_ARG1);
    a.emit(&[0x41, 0x89, 0xCC]); // mov r12d, ecx
    a.jcc8(0xEB, L_NEXT_ARG);

    a.bind(L_STORE_ARG1);
    a.emit(&[0x41, 0x89, 0xCD]); // mov r13d, ecx

    a.bind(L_NEXT_ARG);
    a.emit(&[0xFF, 0xC7]); // inc edi
    a.jmp32(L_ARG_LOOP);

    // Invoke user entry(ecx=r12d, edx=r13d) and terminate via ExitProcess(eax)
    a.bind(L_RUN_ENTRY);
    a.emit(&[0x44, 0x89, 0xE1]); // mov ecx, r12d
    a.emit(&[0x44, 0x89, 0xEA]); // mov edx, r13d
    a.emit(&[0xE8]);
    let entry_rel_pos = a.pos();
    a.emit(&[0, 0, 0, 0]);
    a.emit(&[0x89, 0xC1]); // mov ecx, eax
    a.emit(&[0xFF, 0x15]);
    let exit_disp_pos = a.pos();
    a.emit(&[0, 0, 0, 0]);

    let mut stub = a.finish();
    let aligned = align_up(stub.len(), 16);
    stub.resize(aligned, 0xCC);
    (stub, gcl_disp_pos, entry_rel_pos, exit_disp_pos)
}

struct X64StubAsm {
    buf: Vec<u8>,
    labels: [Option<usize>; 24],
    fix8: Vec<(usize, u8)>,
    fix32: Vec<(usize, u8)>,
}

impl X64StubAsm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(224),
            labels: [None; 24],
            fix8: Vec::new(),
            fix32: Vec::new(),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.buf.len()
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
    fn jcc8(&mut self, opcode: u8, label: u8) {
        self.buf.push(opcode);
        self.fix8.push((self.buf.len(), label));
        self.buf.push(0);
    }

    #[inline]
    fn jcc32(&mut self, cc: u8, label: u8) {
        self.buf.push(0x0F);
        self.buf.push(0x80 | (cc & 0x0F));
        self.fix32.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    #[inline]
    fn jmp32(&mut self, label: u8) {
        self.buf.push(0xE9);
        self.fix32.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    fn finish(mut self) -> Vec<u8> {
        for (disp_pos, label) in self.fix8 {
            let target = self.labels[label as usize].expect("unbound PE stub rel8 label");
            let delta = (target as isize) - ((disp_pos + 1) as isize);
            debug_assert!((-128..=127).contains(&delta), "PE stub rel8 overflow");
            self.buf[disp_pos] = delta as i8 as u8;
        }
        for (disp_pos, label) in self.fix32 {
            let target = self.labels[label as usize].expect("unbound PE stub rel32 label");
            let delta = (target as isize) - ((disp_pos + 4) as isize);
            self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
        }
        self.buf
    }
}
