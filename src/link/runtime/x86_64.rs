//! x86_64 zero-CRT native runtime machine-code synthesizer (Win64 IAT & Linux SysV64 syscalls).

use crate::core::AbiKind;
use crate::link::{IatPatch, Win64Import};

pub(in crate::link) struct X64Stub {
    buf: Vec<u8>,
    labels: [Option<usize>; 12],
    fixups: Vec<(usize, u8)>,
    iat_relocs: Vec<(usize, Win64Import)>,
}

impl X64Stub {
    pub(in crate::link) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
            labels: [None; 12],
            fixups: Vec::new(),
            iat_relocs: Vec::new(),
        }
    }

    #[inline]
    pub(in crate::link) fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub(in crate::link) fn bind(&mut self, label: u8) {
        self.labels[label as usize] = Some(self.buf.len());
    }

    #[inline]
    pub(in crate::link) fn jcc8(&mut self, opcode: u8, label: u8) {
        if opcode == 0xEB {
            self.buf.push(0xE9);
        } else {
            debug_assert!((0x70..=0x7F).contains(&opcode), "unexpected x86 jcc opcode");
            self.buf.push(0x0F);
            self.buf.push(opcode + 0x10);
        }
        self.fixups.push((self.buf.len(), label));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    #[inline]
    pub(in crate::link) fn call_rel32_to_image(&mut self, current_code_base: usize, target_offset_in_code: usize) {
        let next_ip_in_code = (current_code_base + self.buf.len() + 5) as i64;
        let rel32 = (target_offset_in_code as i64 - next_ip_in_code) as i32;
        self.buf.push(0xE8);
        self.buf.extend_from_slice(&rel32.to_le_bytes());
    }

    #[inline]
    pub(in crate::link) fn buf_len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub(in crate::link) fn patch_rel32(&mut self, disp_pos: usize, target: usize) {
        let delta = (target as isize) - ((disp_pos + 4) as isize);
        self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
    }

    #[inline]
    pub(super) fn call_iat(&mut self, import: Win64Import) {
        self.buf.extend_from_slice(&[0xFF, 0x15]);
        self.iat_relocs.push((self.buf.len(), import));
        self.buf.extend_from_slice(&[0, 0, 0, 0]);
    }

    pub(in crate::link) fn append_to(mut self, code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
        for (disp_pos, label) in self.fixups {
            let target = self.labels[label as usize].expect("unbound x86_64 label");
            let delta = (target as isize) - ((disp_pos + 4) as isize);
            self.buf[disp_pos..disp_pos + 4].copy_from_slice(&(delta as i32).to_le_bytes());
        }
        let base = code.len();
        for (disp_rel, import) in self.iat_relocs {
            iat_patches.push(IatPatch {
                disp32_offset_in_code: base + disp_rel,
                import,
            });
        }
        code.extend_from_slice(&self.buf);
        base
    }
}

// ============================================================================
// Console Subroutines (`print_str`, `print_i32`, `print_i32_ln`)
// ============================================================================

pub(super) fn emit_win64_print_str(
    code: &mut Vec<u8>,
    iat_patches: &mut Vec<IatPatch>,
) -> usize {
    let mut s = X64Stub::new();
    // push rsi; push rdi; sub rsp, 0x38 (16B aligned: 8 + 16 + 56 = 80)
    s.emit(&[0x56, 0x57, 0x48, 0x83, 0xEC, 0x38]);
    // test edx, edx; jz .done
    s.emit(&[0x85, 0xD2]);
    s.jcc8(0x74, 0);

    // mov rsi, rcx; mov rdi, rdx
    s.emit(&[0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7]);
    // push -11; pop rcx (STD_OUTPUT_HANDLE)
    s.emit(&[0x6A, 0xF5, 0x59]);
    s.call_iat(Win64Import::GetStdHandle);

    // mov rcx, rax; mov rdx, rsi; mov r8d, edi; lea r9, [rsp + 0x28]
    s.emit(&[
        0x48, 0x89, 0xC1, 0x48, 0x89, 0xF2, 0x41, 0x89, 0xF8, 0x4C, 0x8D, 0x4C, 0x24, 0x28,
    ]);
    // xor eax, eax; mov [rsp+0x20], rax
    s.emit(&[0x31, 0xC0, 0x48, 0x89, 0x44, 0x24, 0x20]);
    s.call_iat(Win64Import::WriteFile);

    s.bind(0);
    // add rsp, 0x38; pop rdi; pop rsi; ret
    s.emit(&[0x48, 0x83, 0xC4, 0x38, 0x5F, 0x5E, 0xC3]);
    s.append_to(code, iat_patches)
}

pub(super) fn emit_linux_x64_print_str(code: &mut Vec<u8>) -> usize {
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // test rsi, rsi; jz .done
    s.emit(&[0x48, 0x85, 0xF6]);
    s.jcc8(0x74, 0);
    s.emit(&[
        0x48, 0x89, 0xF2, // mov rdx, rsi
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1 (SYS_write)
        0x0F, 0x05, // syscall
    ]);
    s.bind(0);
    s.emit(&[0xC3]);
    s.append_to(code, &mut dummy)
}

pub(super) fn emit_x86_64_print_i32(
    code: &mut Vec<u8>,
    abi: AbiKind,
    newline: bool,
    print_str_offset: usize,
) -> usize {
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // sub rsp, 0x48 (stack buffer at [rsp + 0x20..0x40])
    s.emit(&[0x48, 0x83, 0xEC, 0x48]);
    match abi {
        AbiKind::Win64 => s.emit(&[0x48, 0x63, 0xC1]), // movsxd rax, ecx
        _ => s.emit(&[0x48, 0x63, 0xC7]),              // movsxd rax, edi
    }
    // lea r8, [rsp + 0x40]
    s.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x40]);
    if newline {
        s.emit(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'\n']);
    }
    // xor r9d, r9d; test rax, rax; jns .non_neg
    s.emit(&[0x45, 0x31, 0xC9, 0x48, 0x85, 0xC0]);
    s.jcc8(0x79, 0);
    // neg rax; inc r9d
    s.emit(&[0x48, 0xF7, 0xD8, 0x41, 0xFF, 0xC1]);
    s.bind(0);

    // push 10; pop rcx
    s.emit(&[0x6A, 0x0A, 0x59]);
    s.bind(1);
    s.emit(&[
        0x31, 0xD2, // xor edx, edx
        0x48, 0xF7, 0xF1, // div rcx
        0x80, 0xC2, b'0', // add dl, '0'
        0x49, 0xFF, 0xC8, // dec r8
        0x41, 0x88, 0x10, // mov [r8], dl
        0x48, 0x85, 0xC0, // test rax, rax
    ]);
    s.jcc8(0x75, 1);

    // test r9d, r9d; jz .after_sign
    s.emit(&[0x45, 0x85, 0xC9]);
    s.jcc8(0x74, 2);
    s.emit(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'-']);
    s.bind(2);

    // lea rax, [rsp + 0x40]; sub rax, r8
    s.emit(&[0x48, 0x8D, 0x44, 0x24, 0x40, 0x4C, 0x29, 0xC0]);
    match abi {
        AbiKind::Win64 => {
            s.emit(&[0x4C, 0x89, 0xC1, 0x48, 0x89, 0xC2]); // mov rcx, r8; mov rdx, rax
            s.call_rel32_to_image(code.len(), print_str_offset);
        }
        _ => {
            s.emit(&[
                0x48, 0x89, 0xC2, // mov rdx, rax
                0x4C, 0x89, 0xC6, // mov rsi, r8
                0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
                0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                0x0F, 0x05, // syscall
            ]);
        }
    }
    s.emit(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);
    s.append_to(code, &mut dummy)
}

// ============================================================================
// Win64 Standalone OS Primitives (`KERNEL32.dll` IAT)
// ============================================================================

/// Win64 `fs_write(rcx=path_ptr, rdx=content_ptr, r8d=content_len) -> eax`
pub(super) fn emit_win64_fs_write(
    code: &mut Vec<u8>,
    iat_patches: &mut Vec<IatPatch>,
) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; push rsi; push rdi; push r12; sub rsp, 0x48 (8 + 32 + 72 = 112, 16B aligned)
    s.emit(&[0x53, 0x56, 0x57, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x48]);
    // test r8d, r8d; js .fail
    s.emit(&[0x45, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    // mov rsi, rdx (content_ptr); mov edi, r8d (content_len)
    s.emit(&[0x48, 0x89, 0xD6, 0x44, 0x89, 0xC7]);

    // CreateFileA(path_ptr, GENERIC_WRITE=0x40000000, 0, NULL, CREATE_ALWAYS=2, NORMAL=0x80, NULL)
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x40]); // mov edx, 0x40000000
    s.emit(&[0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]); // xor r8d, r8d; xor r9d, r9d
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x02, 0x00, 0x00, 0x00]); // [rsp+0x20] = 2
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]); // [rsp+0x28] = 0x80
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x30] = 0
    s.call_iat(Win64Import::CreateFileA);
    // cmp rax, -1; je .fail
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]);
    s.jcc8(0x74, L_FAIL);
    // mov rbx, rax (hFile)
    s.emit(&[0x48, 0x89, 0xC3]);

    // WriteFile(hFile, content_ptr, content_len, &mut [rsp+0x38], NULL)
    s.emit(&[0xC7, 0x44, 0x24, 0x38, 0x00, 0x00, 0x00, 0x00]); // written = 0 on stack
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // lpOverlapped = NULL
    s.emit(&[
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0x48, 0x89, 0xF2, // mov rdx, rsi
        0x41, 0x89, 0xF8, // mov r8d, edi
        0x4C, 0x8D, 0x4C, 0x24, 0x38, // lea r9, [rsp + 0x38]
    ]);
    s.call_iat(Win64Import::WriteFile);
    // mov r12d, eax (ok); mov edi, [rsp + 0x38] (written)
    s.emit(&[0x41, 0x89, 0xC4, 0x8B, 0x7C, 0x24, 0x38]);

    // CloseHandle(hFile)
    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);

    // test r12d, r12d; jz .fail
    s.emit(&[0x45, 0x85, 0xE4]);
    s.jcc8(0x74, L_FAIL);
    // mov eax, edi; jmp .epilogue
    s.emit(&[0x89, 0xF8]);
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]); // mov eax, -1

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x48, 0x41, 0x5C, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

/// Win64 `fs_size(rcx=path_ptr) -> eax`
pub(super) fn emit_win64_fs_size(code: &mut Vec<u8>, iat_patches: &mut Vec<IatPatch>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; push rsi; sub rsp, 0x38 (8 + 16 + 56 = 80, 16B aligned)
    s.emit(&[0x53, 0x56, 0x48, 0x83, 0xEC, 0x38]);

    // CreateFileA(path_ptr, GENERIC_READ=0x80000000, FILE_SHARE_READ=1, NULL, OPEN_EXISTING=3, 0x80, NULL)
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]); // mov edx, 0x80000000
    s.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]); // mov r8d, 1
    s.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]); // [rsp+0x20] = 3
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]); // [rsp+0x28] = 0x80
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x30] = 0
    s.call_iat(Win64Import::CreateFileA);
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]);
    s.jcc8(0x74, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // GetFileSize(hFile, NULL)
    s.emit(&[0x48, 0x89, 0xD9, 0x31, 0xD2]); // mov rcx, rbx; xor edx, edx
    s.call_iat(Win64Import::GetFileSize);
    s.emit(&[0x89, 0xC6]); // mov esi, eax

    // CloseHandle(hFile)
    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);
    s.emit(&[0x89, 0xF0]); // mov eax, esi
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x38, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

/// Win64 `fs_read_byte(rcx=path_ptr, edx=index_i32) -> eax`
pub(super) fn emit_win64_fs_read_byte(
    code: &mut Vec<u8>,
    iat_patches: &mut Vec<IatPatch>,
) -> usize {
    const L_CLOSE_FAIL: u8 = 0;
    const L_FAIL: u8 = 1;
    const L_EPILOGUE: u8 = 2;
    let mut s = X64Stub::new();
    // push rbx; push rsi; push rdi; sub rsp, 0x40 (8 + 24 + 64 = 96, 16B aligned)
    s.emit(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x40]);
    // test edx, edx; js .fail
    s.emit(&[0x85, 0xD2]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x89, 0xD6]); // mov esi, edx (index_i32)

    // CreateFileA read-only
    s.emit(&[0xBA, 0x00, 0x00, 0x00, 0x80]);
    s.emit(&[0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]);
    s.emit(&[0x45, 0x31, 0xC9]);
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x03, 0x00, 0x00, 0x00]);
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0x80, 0x00, 0x00, 0x00]);
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]);
    s.call_iat(Win64Import::CreateFileA);
    s.emit(&[0x48, 0x83, 0xF8, 0xFF]);
    s.jcc8(0x74, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // SetFilePointer(hFile, index_i32, NULL, FILE_BEGIN=0)
    s.emit(&[
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0x89, 0xF2, // mov edx, esi
        0x45, 0x31, 0xC0, // xor r8d, r8d
        0x45, 0x31, 0xC9, // xor r9d, r9d
    ]);
    s.call_iat(Win64Import::SetFilePointer);
    s.emit(&[0x83, 0xF8, 0xFF]); // cmp eax, -1 (INVALID_SET_FILE_POINTER)
    s.jcc8(0x74, L_CLOSE_FAIL);

    // ReadFile(hFile, &[rsp+0x38], 1, &[rsp+0x3C], NULL)
    s.emit(&[0xC7, 0x44, 0x24, 0x38, 0x00, 0x00, 0x00, 0x00]); // byte_on_stack = 0
    s.emit(&[0xC7, 0x44, 0x24, 0x3C, 0x00, 0x00, 0x00, 0x00]); // read_cnt_on_stack = 0
    s.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // lpOverlapped = NULL
    s.emit(&[
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0x48, 0x8D, 0x54, 0x24, 0x38, // lea rdx, [rsp + 0x38]
        0x41, 0xB8, 0x01, 0x00, 0x00, 0x00, // mov r8d, 1
        0x4C, 0x8D, 0x4C, 0x24, 0x3C, // lea r9, [rsp + 0x3C]
    ]);
    s.call_iat(Win64Import::ReadFile);
    s.emit(&[0x85, 0xC0]); // test eax, eax
    s.jcc8(0x74, L_CLOSE_FAIL);
    s.emit(&[0x83, 0x7C, 0x24, 0x3C, 0x01]); // cmp dword ptr [rsp + 0x3C], 1
    s.jcc8(0x75, L_CLOSE_FAIL);
    s.emit(&[0x0F, 0xB6, 0x7C, 0x24, 0x38]); // movzx edi, byte ptr [rsp + 0x38]

    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);
    s.emit(&[0x89, 0xF8]); // mov eax, edi
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_CLOSE_FAIL);
    s.emit(&[0x48, 0x89, 0xD9]);
    s.call_iat(Win64Import::CloseHandle);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x40, 0x5F, 0x5E, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

/// Win64 `os_alloc_page(ecx=size_i32) -> eax`
pub(super) fn emit_win64_os_alloc_page(
    code: &mut Vec<u8>,
    iat_patches: &mut Vec<IatPatch>,
) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; sub rsp, 0x20 (8 + 8 + 32 = 48, 16B aligned)
    s.emit(&[0x53, 0x48, 0x83, 0xEC, 0x20]);
    s.emit(&[0x48, 0x63, 0xC1]); // movsxd rax, ecx
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x7E, L_FAIL); // jle .fail

    // aligned = (size + 4095) & !4095
    s.emit(&[0x48, 0x05, 0xFF, 0x0F, 0x00, 0x00]); // add rax, 4095
    s.emit(&[0x48, 0x25, 0x00, 0xF0, 0xFF, 0xFF]); // and rax, -4096
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // VirtualAlloc(NULL, aligned, MEM_COMMIT|MEM_RESERVE=0x3000, PAGE_READWRITE=0x04)
    s.emit(&[
        0x31, 0xC9, // xor ecx, ecx
        0x48, 0x89, 0xDA, // mov rdx, rbx
        0x41, 0xB8, 0x00, 0x30, 0x00, 0x00, // mov r8d, 0x3000
        0x41, 0xB9, 0x04, 0x00, 0x00, 0x00, // mov r9d, 0x04
    ]);
    s.call_iat(Win64Import::VirtualAlloc);
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x74, L_FAIL); // jz .fail

    // Touch physical commit page and release
    s.emit(&[0xC7, 0x00, 0x47, 0x50, 0x47, 0x5A]); // mov dword ptr [rax], 0x5A475047
    s.emit(&[
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x31, 0xD2, // xor edx, edx
        0x41, 0xB8, 0x00, 0x80, 0x00, 0x00, // mov r8d, 0x8000 (MEM_RELEASE)
    ]);
    s.call_iat(Win64Import::VirtualFree);
    s.emit(&[0x89, 0xD8]); // mov eax, ebx
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
    s.append_to(code, iat_patches)
}

// ============================================================================
// Linux x86_64 Standalone OS Primitives (SysV64 Direct Syscalls)
// ============================================================================

/// Linux x86_64 `fs_write(rdi=path, rsi=content, edx=len) -> eax`
pub(super) fn emit_linux_x64_fs_write(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x41, 0x55]); // push rbx; push r12; push r13
    s.emit(&[0x85, 0xD2]); // test edx, edx
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x49, 0x89, 0xF4, 0x41, 0x89, 0xD5]); // mov r12, rsi; mov r13d, edx

    // openat(AT_FDCWD=-100, path, O_WRONLY|O_CREAT|O_TRUNC=0x241, 0o644) -> rax=257
    s.emit(&[
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF, // mov rdi, -100
        0xBA, 0x41, 0x02, 0x00, 0x00, // mov edx, 0x241
        0x41, 0xBA, 0xA4, 0x01, 0x00, 0x00, // mov r10d, 0o644
        0xB8, 0x01, 0x01, 0x00, 0x00, // mov eax, 257
        0x0F, 0x05, // syscall
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // write(fd, content, len) -> rax=1
    s.emit(&[
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0x4C, 0x89, 0xE6, // mov rsi, r12
        0x44, 0x89, 0xEA, // mov edx, r13d
        0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x0F, 0x05, // syscall
        0x49, 0x89, 0xC4, // mov r12, rax
    ]);

    // close(fd) -> rax=3
    s.emit(&[
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0xB8, 0x03, 0x00, 0x00, 0x00, // mov eax, 3
        0x0F, 0x05, // syscall
    ]);

    s.emit(&[0x4D, 0x85, 0xE4]); // test r12, r12
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x44, 0x89, 0xE0]); // mov eax, r12d
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

/// Linux x86_64 `fs_size(rdi=path) -> eax`
pub(super) fn emit_linux_x64_fs_size(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x08]); // push rbx; push r12; sub rsp, 8

    // openat(-100, path, O_RDONLY=0, 0) -> rax=257
    s.emit(&[
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF, // mov rdi, -100
        0x31, 0xD2, // xor edx, edx
        0x45, 0x31, 0xD2, // xor r10d, r10d
        0xB8, 0x01, 0x01, 0x00, 0x00, // mov eax, 257
        0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // lseek(fd, 0, SEEK_END=2) -> rax=8
    s.emit(&[
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0x31, 0xF6, // xor esi, esi
        0xBA, 0x02, 0x00, 0x00, 0x00, // mov edx, 2
        0xB8, 0x08, 0x00, 0x00, 0x00, // mov eax, 8
        0x0F, 0x05,
        0x49, 0x89, 0xC4, // mov r12, rax
    ]);

    // close(fd) -> rax=3
    s.emit(&[
        0x48, 0x89, 0xDF, 0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05,
    ]);
    s.emit(&[0x4D, 0x85, 0xE4]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x44, 0x89, 0xE0]);
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x08, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

/// Linux x86_64 `fs_read_byte(rdi=path, esi=index) -> eax`
pub(super) fn emit_linux_x64_fs_read_byte(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x18]); // push rbx; push r12; sub rsp, 0x18
    s.emit(&[0x85, 0xF6]); // test esi, esi
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x41, 0x89, 0xF4]); // mov r12d, esi (zero-extended offset)

    // openat(-100, path, 0, 0)
    s.emit(&[
        0x48, 0x89, 0xFE, 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF, 0x31, 0xD2, 0x45, 0x31, 0xD2,
        0xB8, 0x01, 0x01, 0x00, 0x00, 0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // pread64(fd, &[rsp+8], 1, offset) -> rax=17
    s.emit(&[
        0xC6, 0x44, 0x24, 0x08, 0x00, // mov byte ptr [rsp + 8], 0
        0x48, 0x89, 0xDF, // mov rdi, rbx
        0x48, 0x8D, 0x74, 0x24, 0x08, // lea rsi, [rsp + 8]
        0xBA, 0x01, 0x00, 0x00, 0x00, // mov edx, 1
        0x4D, 0x89, 0xE2, // mov r10, r12
        0xB8, 0x11, 0x00, 0x00, 0x00, // mov eax, 17
        0x0F, 0x05,
        0x49, 0x89, 0xC4, // mov r12, rax
    ]);

    // close(fd) -> rax=3
    s.emit(&[
        0x48, 0x89, 0xDF, 0xB8, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05,
    ]);
    s.emit(&[0x49, 0x83, 0xFC, 0x01]); // cmp r12, 1
    s.jcc8(0x75, L_FAIL);
    s.emit(&[0x0F, 0xB6, 0x44, 0x24, 0x08]); // movzx eax, byte ptr [rsp + 8]
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x48, 0x83, 0xC4, 0x18, 0x41, 0x5C, 0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

/// Linux x86_64 `os_alloc_page(edi=size_i32) -> eax`
pub(super) fn emit_linux_x64_os_alloc_page(code: &mut Vec<u8>) -> usize {
    const L_FAIL: u8 = 0;
    const L_EPILOGUE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[0x53]); // push rbx
    s.emit(&[0x48, 0x63, 0xC7]); // movsxd rax, edi
    s.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    s.jcc8(0x7E, L_FAIL); // jle .fail

    s.emit(&[0x48, 0x05, 0xFF, 0x0F, 0x00, 0x00]); // add rax, 4095
    s.emit(&[0x48, 0x25, 0x00, 0xF0, 0xFF, 0xFF]); // and rax, -4096
    s.emit(&[0x48, 0x89, 0xC3]); // mov rbx, rax

    // mmap(NULL, aligned, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANONYMOUS=0x22, -1, 0) -> rax=9
    s.emit(&[
        0x31, 0xFF, // xor edi, edi
        0x48, 0x89, 0xDE, // mov rsi, rbx
        0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, 3
        0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, 0x22
        0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
        0x45, 0x31, 0xC9, // xor r9d, r9d
        0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9
        0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x3D, 0x00, 0xF0, 0xFF, 0xFF]); // cmp rax, -4096
    s.jcc8(0x73, L_FAIL); // jae .fail (unsigned error range [-4095, -1])

    // Touch mapped page and munmap(addr, aligned) -> rax=11
    s.emit(&[0xC7, 0x00, 0x47, 0x50, 0x47, 0x5A]); // mov dword ptr [rax], 0x5A475047
    s.emit(&[
        0x48, 0x89, 0xC7, // mov rdi, rax
        0x48, 0x89, 0xDE, // mov rsi, rbx
        0xB8, 0x0B, 0x00, 0x00, 0x00, // mov eax, 11
        0x0F, 0x05,
    ]);
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x78, L_FAIL);
    s.emit(&[0x89, 0xD8]); // mov eax, ebx
    s.jcc8(0xEB, L_EPILOGUE);

    s.bind(L_FAIL);
    s.emit(&[0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);

    s.bind(L_EPILOGUE);
    s.emit(&[0x5B, 0xC3]);
    s.append_to(code, &mut dummy)
}

// ============================================================================
// Vector / PageBuffer Runtime Subroutines (`vec_grow`, `vec_free`)
// ============================================================================

/// Win64 `__rux_rt_vec_grow(rcx = desc_ptr, rdx = elem_bytes)`: doubles anonymous OS page capacity via `VirtualAlloc` / `VirtualFree`.
pub(super) fn emit_win64_vec_grow(
    code: &mut Vec<u8>,
    iat_patches: &mut Vec<IatPatch>,
) -> usize {
    const L_ALLOC: u8 = 0;
    const L_UPDATE: u8 = 1;
    let mut s = X64Stub::new();
    // push rbx; push rbp; push rsi; push rdi; push r12; push r13; sub rsp, 0x28 (96B total, 16B aligned + 32B shadow)
    s.emit(&[
        0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x28,
    ]);
    s.emit(&[0x48, 0x89, 0xCB]); // mov rbx, rcx (desc_ptr)
    s.emit(&[0x89, 0xD5]); // mov ebp, edx (elem_bytes, zero-extended)
    s.emit(&[0x48, 0x8B, 0x33]); // mov rsi, [rbx] (old_ptr)
    s.emit(&[0x44, 0x8B, 0x63, 0x0C]); // mov r12d, [rbx + 12] (old_cap)

    s.emit(&[0x41, 0xBD, 0x00, 0x04, 0x00, 0x00]); // mov r13d, 1024
    s.emit(&[0x45, 0x39, 0xEC]); // cmp r12d, r13d
    s.jcc8(0x72, L_ALLOC); // jb .alloc
    s.emit(&[0x45, 0x89, 0xE5, 0x41, 0xD1, 0xE5]); // mov r13d, r12d; shl r13d, 1

    s.bind(L_ALLOC);
    s.emit(&[
        0x31, 0xC9, // xor ecx, ecx (NULL)
        0x44, 0x89, 0xEA, // mov edx, r13d (new_cap)
        0x48, 0x0F, 0xAF, 0xD5, // imul rdx, rbp (new_cap * elem_bytes)
        0x41, 0xB8, 0x00, 0x30, 0x00, 0x00, // mov r8d, MEM_COMMIT | MEM_RESERVE (0x3000)
        0x41, 0xB9, 0x04, 0x00, 0x00, 0x00, // mov r9d, PAGE_READWRITE (0x04)
    ]);
    s.call_iat(Win64Import::VirtualAlloc);
    s.emit(&[0x48, 0x89, 0xC7]); // mov rdi, rax (new_ptr)

    s.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    s.jcc8(0x74, L_UPDATE); // jz .update
    s.emit(&[
        0x48, 0x89, 0xF2, // mov rdx, rsi (save old_ptr)
        0x48, 0x89, 0xF8, // mov rax, rdi (save new_ptr)
        0x8B, 0x4B, 0x08, // mov ecx, [rbx + 8] (len)
        0x48, 0x0F, 0xAF, 0xCD, // imul rcx, rbp (len * elem_bytes)
        0xFC, // cld
        0xF3, 0xA4, // rep movsb
        0x48, 0x89, 0xC7, // mov rdi, rax (restore new_ptr in callee-saved rdi)
        0x48, 0x89, 0xD1, // mov rcx, rdx (lpAddress = old_ptr)
        0x31, 0xD2, // xor edx, edx (dwSize = 0)
        0x41, 0xB8, 0x00, 0x80, 0x00, 0x00, // mov r8d, MEM_RELEASE (0x8000)
    ]);
    s.call_iat(Win64Import::VirtualFree);

    s.bind(L_UPDATE);
    s.emit(&[
        0x48, 0x89, 0x3B, // mov [rbx], rdi
        0x44, 0x89, 0x6B, 0x0C, // mov [rbx + 12], r13d
        0x48, 0x83, 0xC4, 0x28, // add rsp, 0x28
        0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B, 0xC3, // pop r13..rbx; ret
    ]);
    s.append_to(code, iat_patches)
}

/// Linux x86_64 `__rux_rt_vec_grow(rdi = desc_ptr, rsi = elem_bytes)`: doubles anonymous OS page capacity via `mmap` / `munmap`.
pub(super) fn emit_linux_x64_vec_grow(code: &mut Vec<u8>) -> usize {
    const L_ALLOC: u8 = 0;
    const L_UPDATE: u8 = 1;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // push rbp; push rbx; push r12; push r13; push r14; push r15 (48B + 8B ret = 56B)
    s.emit(&[0x55, 0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    s.emit(&[0x48, 0x89, 0xFB]); // mov rbx, rdi (desc_ptr)
    s.emit(&[0x89, 0xF5]); // mov ebp, esi (elem_bytes zero-extended to rbp)
    s.emit(&[0x4C, 0x8B, 0x33]); // mov r14, [rbx] (old_ptr)
    s.emit(&[0x44, 0x8B, 0x63, 0x0C]); // mov r12d, [rbx + 12] (old_cap)

    s.emit(&[0x41, 0xBD, 0x00, 0x04, 0x00, 0x00]); // mov r13d, 1024
    s.emit(&[0x41, 0x81, 0xFC, 0x00, 0x04, 0x00, 0x00]); // cmp r12d, 1024
    s.jcc8(0x72, L_ALLOC); // jb .alloc
    s.emit(&[0x45, 0x89, 0xE5, 0x41, 0xD1, 0xE5]); // mov r13d, r12d; shl r13d, 1

    s.bind(L_ALLOC);
    s.emit(&[
        0x31, 0xFF, // xor edi, edi
        0x44, 0x89, 0xEE, // mov esi, r13d
        0x48, 0x0F, 0xAF, 0xF5, // imul rsi, rbp (new_cap * elem_bytes)
        0xBA, 0x03, 0x00, 0x00, 0x00, // mov edx, PROT_READ | PROT_WRITE
        0x41, 0xBA, 0x22, 0x00, 0x00, 0x00, // mov r10d, MAP_PRIVATE | MAP_ANONYMOUS
        0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF, // mov r8, -1
        0x45, 0x31, 0xC9, // xor r9d, r9d
        0xB8, 0x09, 0x00, 0x00, 0x00, // mov eax, 9 (SYS_mmap)
        0x0F, 0x05, // syscall
        0x49, 0x89, 0xC7, // mov r15, rax (new_ptr)
    ]);

    s.emit(&[0x4D, 0x85, 0xF6]); // test r14, r14
    s.jcc8(0x74, L_UPDATE); // jz .update
    s.emit(&[
        0x4C, 0x89, 0xF6, // mov rsi, r14
        0x4C, 0x89, 0xFF, // mov rdi, r15
        0x8B, 0x4B, 0x08, // mov ecx, [rbx + 8] (len)
        0x48, 0x0F, 0xAF, 0xCD, // imul rcx, rbp (len * elem_bytes)
        0xFC, // cld
        0xF3, 0xA4, // rep movsb
        0x4C, 0x89, 0xF7, // mov rdi, r14 (old_ptr)
        0x44, 0x89, 0xE6, // mov esi, r12d (old_cap)
        0x48, 0x0F, 0xAF, 0xF5, // imul rsi, rbp (old_cap * elem_bytes)
        0xB8, 0x0B, 0x00, 0x00, 0x00, // mov eax, 11 (SYS_munmap)
        0x0F, 0x05, // syscall
    ]);

    s.bind(L_UPDATE);
    s.emit(&[
        0x4C, 0x89, 0x3B, // mov [rbx], r15
        0x44, 0x89, 0x6B, 0x0C, // mov [rbx + 12], r13d
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0x5D, 0xC3, // pop r15..rbp; ret
    ]);
    s.append_to(code, &mut dummy)
}

/// Win64 `__rux_rt_vec_free(rcx = desc_ptr, rdx = elem_bytes)`: releases anonymous page via `VirtualFree` and clears descriptor.
pub(super) fn emit_win64_vec_free(
    code: &mut Vec<u8>,
    iat_patches: &mut Vec<IatPatch>,
) -> usize {
    const L_DONE: u8 = 0;
    let mut s = X64Stub::new();
    s.emit(&[
        0x48, 0x8B, 0x01, // mov rax, [rcx]
        0x44, 0x8B, 0x41, 0x0C, // mov r8d, [rcx + 12] (cap)
        0x31, 0xD2, // xor edx, edx (also serves as VirtualFree dwSize = 0)
        0x48, 0x89, 0x11, // mov [rcx], rdx
        0x48, 0x89, 0x51, 0x08, // mov [rcx + 8], rdx
        0x48, 0x85, 0xC0, // test rax, rax
    ]);
    s.jcc8(0x74, L_DONE); // jz .done
    s.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
    s.jcc8(0x74, L_DONE); // jz .done
    s.emit(&[
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
        0x48, 0x89, 0xC1, // mov rcx, rax
        0x41, 0xB8, 0x00, 0x80, 0x00, 0x00, // mov r8d, MEM_RELEASE
    ]);
    s.call_iat(Win64Import::VirtualFree);
    s.emit(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    s.bind(L_DONE);
    s.emit(&[0xC3]); // ret
    s.append_to(code, iat_patches)
}

/// Linux x86_64 `__rux_rt_vec_free(rdi = desc_ptr, rsi = elem_bytes)`: releases anonymous page via `SYS_munmap` and clears descriptor.
pub(super) fn emit_linux_x64_vec_free(code: &mut Vec<u8>) -> usize {
    const L_DONE: u8 = 0;
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    s.emit(&[
        0x48, 0x8B, 0x0F, // mov rcx, [rdi] (old_ptr)
        0x44, 0x8B, 0x47, 0x0C, // mov r8d, [rdi + 12] (old_cap, zero-ext)
        0x45, 0x31, 0xC9, // xor r9d, r9d
        0x4C, 0x89, 0x0F, // mov [rdi], r9
        0x4C, 0x89, 0x4F, 0x08, // mov [rdi + 8], r9
        0x48, 0x85, 0xC9, // test rcx, rcx
    ]);
    s.jcc8(0x74, L_DONE);
    s.emit(&[0x45, 0x85, 0xC0]); // test r8d, r8d
    s.jcc8(0x74, L_DONE);
    s.emit(&[
        0x48, 0x89, 0xCF, // mov rdi, rcx (addr)
        0x89, 0xF6, // mov esi, esi (zero-extend elem_bytes)
        0x49, 0x0F, 0xAF, 0xF0, // imul rsi, r8 (cap * elem_bytes)
        0xB8, 0x0B, 0x00, 0x00, 0x00, // mov eax, 11 (SYS_munmap)
        0x0F, 0x05, // syscall
    ]);
    s.bind(L_DONE);
    s.emit(&[0xC3]); // ret
    s.append_to(code, &mut dummy)
}

// ============================================================================
// Host JIT Trampolines (Win64 / SysV64)
// ============================================================================

pub(super) struct X64Int64PrintStubs {
    pub(super) print_i64: Option<usize>,
    pub(super) print_i64_ln: Option<usize>,
    pub(super) print_u64: Option<usize>,
    pub(super) print_u64_ln: Option<usize>,
}

/// On-demand 64-bit integer decimal formatter sharing one compact core (`rax = val`, `r10b` flags).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_x86_64_int64_prints(
    code: &mut Vec<u8>,
    abi: AbiKind,
    print_str_offset: usize,
    need_i64: bool,
    need_i64_ln: bool,
    need_u64: bool,
    need_u64_ln: bool,
) -> X64Int64PrintStubs {
    let mut dummy = Vec::new();
    let mut s = X64Stub::new();
    // sub rsp, 0x48; lea r8, [rsp + 0x40]
    s.emit(&[0x48, 0x83, 0xEC, 0x48, 0x4C, 0x8D, 0x44, 0x24, 0x40]);
    // test r10b, 1; jz .no_nl
    s.emit(&[0x41, 0xF6, 0xC2, 0x01]);
    s.jcc8(0x74, 0);
    s.emit(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'\n']);
    s.bind(0);

    // xor r9d, r9d; test r10b, 2; jz .non_neg
    s.emit(&[0x45, 0x31, 0xC9, 0x41, 0xF6, 0xC2, 0x02]);
    s.jcc8(0x74, 1);
    // test rax, rax; jns .non_neg
    s.emit(&[0x48, 0x85, 0xC0]);
    s.jcc8(0x79, 1);
    // neg rax; inc r9d
    s.emit(&[0x48, 0xF7, 0xD8, 0x41, 0xFF, 0xC1]);
    s.bind(1);

    // push 10; pop rcx
    s.emit(&[0x6A, 0x0A, 0x59]);
    s.bind(2);
    s.emit(&[
        0x31, 0xD2, // xor edx, edx
        0x48, 0xF7, 0xF1, // div rcx
        0x80, 0xC2, b'0', // add dl, '0'
        0x49, 0xFF, 0xC8, // dec r8
        0x41, 0x88, 0x10, // mov [r8], dl
        0x48, 0x85, 0xC0, // test rax, rax
    ]);
    s.jcc8(0x75, 2);

    // test r9d, r9d; jz .after_sign
    s.emit(&[0x45, 0x85, 0xC9]);
    s.jcc8(0x74, 3);
    s.emit(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'-']);
    s.bind(3);

    // lea rax, [rsp + 0x40]; sub rax, r8
    s.emit(&[0x48, 0x8D, 0x44, 0x24, 0x40, 0x4C, 0x29, 0xC0]);
    match abi {
        AbiKind::Win64 => {
            s.emit(&[0x4C, 0x89, 0xC1, 0x48, 0x89, 0xC2]); // mov rcx, r8; mov rdx, rax
            s.call_rel32_to_image(code.len(), print_str_offset);
        }
        _ => {
            s.emit(&[
                0x48, 0x89, 0xC2, // mov rdx, rax
                0x4C, 0x89, 0xC6, // mov rsi, r8
                0xBF, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
                0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                0x0F, 0x05, // syscall
            ]);
        }
    }
    s.emit(&[0x48, 0x83, 0xC4, 0x48, 0xC3]);
    let core_off = s.append_to(code, &mut dummy);

    let emit_wrapper = |code: &mut Vec<u8>, flags: u8| -> usize {
        let start = code.len();
        match abi {
            AbiKind::Win64 => code.extend_from_slice(&[0x48, 0x89, 0xC8]), // mov rax, rcx
            _ => code.extend_from_slice(&[0x48, 0x89, 0xF8]),              // mov rax, rdi
        }
        if flags == 0 {
            code.extend_from_slice(&[0x45, 0x31, 0xD2]); // xor r10d, r10d
        } else {
            code.extend_from_slice(&[0x41, 0xBA, flags, 0, 0, 0]); // mov r10d, flags
        }
        let next_ip = (code.len() + 5) as i64;
        let rel32 = (core_off as i64 - next_ip) as i32;
        code.push(0xE9);
        code.extend_from_slice(&rel32.to_le_bytes());
        start
    };

    X64Int64PrintStubs {
        print_u64: need_u64.then(|| emit_wrapper(code, 0)),
        print_u64_ln: need_u64_ln.then(|| emit_wrapper(code, 1)),
        print_i64: need_i64.then(|| emit_wrapper(code, 2)),
        print_i64_ln: need_i64_ln.then(|| emit_wrapper(code, 3)),
    }
}

pub(super) fn emit_x86_64_jit_direct_bridge(code: &mut Vec<u8>, fn_addr: u64) -> usize {
    let start = code.len();
    // sub rsp, 0x28 (16B stack alignment + 32B Win64 shadow space)
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8]);
    code.extend_from_slice(&fn_addr.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    start
}

pub(super) fn emit_x86_64_jit_print_i32_bridge(
    code: &mut Vec<u8>,
    abi: AbiKind,
    newline: bool,
    fn_addr: u64,
) -> usize {
    let start = code.len();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    match (abi, newline) {
        (AbiKind::Win64, false) => code.extend_from_slice(&[0x31, 0xD2]),
        (AbiKind::Win64, true) => code.extend_from_slice(&[0xBA, 1, 0, 0, 0]),
        (_, false) => code.extend_from_slice(&[0x31, 0xF6]),
        (_, true) => code.extend_from_slice(&[0xBE, 1, 0, 0, 0]),
    }
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&fn_addr.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    start
}

/// Host JIT bridge for `(f32|f64 in xmm0, newline: i32 in arg_gp)`:
/// Win64 passes `newline` in `edx` (arg slot 1); SysV64 passes `newline` in `edi` (first GP arg).
pub(super) fn emit_x86_64_jit_print_float_bridge(
    code: &mut Vec<u8>,
    abi: AbiKind,
    newline: bool,
    fn_addr: u64,
) -> usize {
    let start = code.len();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    match (abi, newline) {
        (AbiKind::Win64, false) => code.extend_from_slice(&[0x31, 0xD2]),
        (AbiKind::Win64, true) => code.extend_from_slice(&[0xBA, 1, 0, 0, 0]),
        (_, false) => code.extend_from_slice(&[0x31, 0xFF]),
        (_, true) => code.extend_from_slice(&[0xBF, 1, 0, 0, 0]),
    }
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&fn_addr.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    start
}
