//! # DP2 `syntax::lexer` — 64-bit SWAR Zero-Allocation Lexer
//!
//! Scans keywords (`fn`, `struct`, `enum`, `match`, `mod`, `use`, `let`, `mut`, `return`,
//! `if`, `else`, `while`, `true`, `false`, `move`, `print`, `println`), byte-string literals
//! (`b"..."`), single-byte character literals (`b'x'`), path separators (`::`), and fat arrows (`=>`).

use crate::core::{Span, TypeId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    KwFn,
    KwPub,
    KwImpl,
    KwTrait,
    KwConst,
    KwStruct,
    KwEnum,
    KwMatch,
    KwMod,
    KwUse,
    KwLet,
    KwMut,
    KwReturn,
    KwIf,
    KwElse,
    KwWhile,
    KwFor,
    KwIn,
    KwLoop,
    KwBreak,
    KwContinue,
    KwAs,
    KwTrue,
    KwFalse,
    KwMove,
    KwPrint,
    KwPrintln,
    KwUnsafe,
    KwUnion,

    Ident,
    IntLit(i32),
    TypedIntLit(i32, TypeId),
    /// 64-bit integer literal (`i64`, `u64`, `isize`, `usize`, or unsuffixed value > `i32::MAX`).
    Int64Lit(u64, Option<TypeId>),
    /// IEEE-754 bit pattern (`f64::to_bits`, or zero-extended `f32::to_bits` when `Some(false)`).
    /// Suffix tag: `None` = unsuffixed (defaults to `f64`), `Some(false)` = `f32`, `Some(true)` = `f64`.
    FloatLit(u64, Option<bool>),
    StrLit,
    ByteStrLit,
    Lifetime,

    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Colon,
    ColonColon,
    Semi,
    Comma,
    Dot,
    DotDot,
    DotDotDot,
    DotDotEq,
    Arrow,
    FatArrow,
    Plus,
    PlusEq,
    Minus,
    MinusEq,
    Star,
    StarEq,
    Slash,
    SlashEq,
    Percent,
    PercentEq,
    Amp,
    AmpEq,
    AmpAmp,
    Pipe,
    PipeEq,
    PipePipe,
    Caret,
    CaretEq,
    Shl,
    ShlEq,
    Shr,
    ShrEq,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Bang,
    Question,
    Hash,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

impl Token {
    #[inline(always)]
    pub const fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }

    #[inline(always)]
    pub fn lexeme<'a>(&self, src: &'a str) -> &'a str {
        &src[self.span.start as usize..self.span.end as usize]
    }
}

pub struct SwarLexer<'a> {
    src: &'a [u8],
    pos: usize,
    prev_was_dot: bool,
}

impl<'a> SwarLexer<'a> {
    pub fn tokenize(source: &'a str) -> Vec<Token> {
        let bytes = source.as_bytes();
        let start_pos = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        let mut lx = Self {
            src: bytes,
            pos: start_pos,
            prev_was_dot: false,
        };
        let mut out = Vec::with_capacity(source.len() / 3 + 8);
        loop {
            let tok = lx.next_token();
            let done = tok.kind == TokenKind::Eof;
            out.push(tok);
            if done {
                break;
            }
        }
        out
    }

    #[inline]
    fn skip_ws_and_comments(&mut self) {
        let len = self.src.len();
        loop {
            while self.pos + 8 <= len {
                let mut chunk = [0u8; 8];
                chunk.copy_from_slice(&self.src[self.pos..self.pos + 8]);
                if u64::from_le_bytes(chunk) == 0x2020_2020_2020_2020 {
                    self.pos += 8;
                } else {
                    break;
                }
            }
            while self.pos < len && matches!(self.src[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            }
            if self.pos + 3 <= len && self.src[self.pos..self.pos + 3] == [0xEF, 0xBB, 0xBF] {
                self.pos += 3;
                continue;
            }
            if self.pos + 1 < len && self.src[self.pos] == b'/' && self.src[self.pos + 1] == b'/' {
                self.pos += 2;
                while self.pos < len && self.src[self.pos] != b'\n' {
                    self.pos += 1;
                }
                continue;
            }
            break;
        }
    }

    fn try_scan_raw_string(&mut self, mut cur: usize) -> bool {
        let mut hashes = 0usize;
        while cur < self.src.len() && self.src[cur] == b'#' {
            hashes += 1;
            cur += 1;
        }
        if cur >= self.src.len() || self.src[cur] != b'"' {
            return false;
        }
        cur += 1;
        while cur < self.src.len() {
            if self.src[cur] == b'"' {
                let mut matched = 0usize;
                while matched < hashes && cur + 1 + matched < self.src.len() && self.src[cur + 1 + matched] == b'#' {
                    matched += 1;
                }
                if matched == hashes {
                    self.pos = cur + 1 + hashes;
                    return true;
                }
            }
            cur += 1;
        }
        self.pos = self.src.len();
        true
    }

    fn scan_quoted_string(&mut self) {
        while self.pos < self.src.len() {
            let c = self.src[self.pos];
            self.pos += 1;
            if c == b'\\' && self.pos < self.src.len() {
                self.pos += 1;
            } else if c == b'"' {
                break;
            }
        }
    }

    fn scan_byte_char(&mut self) -> i32 {
        if self.pos >= self.src.len() {
            return 0;
        }
        let c = self.src[self.pos];
        self.pos += 1;
        let val = if c == b'\\' && self.pos < self.src.len() {
            let esc = self.src[self.pos];
            self.pos += 1;
            match esc {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'0' => 0,
                b'\\' => b'\\',
                b'\'' => b'\'',
                b'"' => b'"',
                b'x' if self.pos + 2 <= self.src.len()
                    && self.src[self.pos].is_ascii_hexdigit()
                    && self.src[self.pos + 1].is_ascii_hexdigit() =>
                {
                    let hi = hex_nibble(self.src[self.pos]);
                    let lo = hex_nibble(self.src[self.pos + 1]);
                    self.pos += 2;
                    (hi << 4) | lo
                }
                other => other,
            }
        } else {
            c
        };
        if self.pos < self.src.len() && self.src[self.pos] == b'\'' {
            self.pos += 1;
        }
        val as i32
    }

    fn scan_char_or_lifetime(&mut self) -> TokenKind {
        if self.pos >= self.src.len() {
            return TokenKind::IntLit(0);
        }
        let first = self.src[self.pos];
        if first == b'\\' {
            self.pos += 1;
            if self.pos >= self.src.len() {
                return TokenKind::IntLit(0);
            }
            let esc = self.src[self.pos];
            self.pos += 1;
            let code: i32 = match esc {
                b'n' => b'\n' as i32,
                b'r' => b'\r' as i32,
                b't' => b'\t' as i32,
                b'0' => 0,
                b'\\' => b'\\' as i32,
                b'\'' => b'\'' as i32,
                b'"' => b'"' as i32,
                b'x' if self.pos + 2 <= self.src.len()
                    && self.src[self.pos].is_ascii_hexdigit()
                    && self.src[self.pos + 1].is_ascii_hexdigit() =>
                {
                    let hi = hex_nibble(self.src[self.pos]) as i32;
                    let lo = hex_nibble(self.src[self.pos + 1]) as i32;
                    self.pos += 2;
                    (hi << 4) | lo
                }
                b'u' if self.pos < self.src.len() && self.src[self.pos] == b'{' => {
                    self.pos += 1;
                    let mut cp: u32 = 0;
                    let mut digits = 0usize;
                    while self.pos < self.src.len() {
                        let ch = self.src[self.pos];
                        if ch == b'}' {
                            self.pos += 1;
                            break;
                        }
                        if ch == b'_' {
                            self.pos += 1;
                            continue;
                        }
                        if ch.is_ascii_hexdigit() && digits < 6 {
                            cp = (cp << 4) | (hex_nibble(ch) as u32);
                            digits += 1;
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if char::from_u32(cp).is_some() {
                        cp as i32
                    } else {
                        0
                    }
                }
                other => other as i32,
            };
            if self.pos < self.src.len() && self.src[self.pos] == b'\'' {
                self.pos += 1;
            }
            return TokenKind::IntLit(code);
        }

        if !matches!(first, b'\'' | b'\n' | b'\r') {
            if let Ok(rest) = std::str::from_utf8(&self.src[self.pos..]) {
                if let Some(ch) = rest.chars().next() {
                    let clen = ch.len_utf8();
                    if self.pos + clen < self.src.len() && self.src[self.pos + clen] == b'\'' {
                        self.pos += clen + 1;
                        return TokenKind::IntLit(ch as u32 as i32);
                    }
                }
            }
        }

        if first.is_ascii_alphabetic() || first == b'_' {
            self.pos += 1;
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
            {
                self.pos += 1;
            }
            return TokenKind::Lifetime;
        }

        TokenKind::IntLit(0)
    }

    fn scan_integer_suffix(&mut self) -> Option<TypeId> {
        if self.pos >= self.src.len() || !matches!(self.src[self.pos], b'u' | b'i') {
            return None;
        }
        let suf_start = self.pos;
        let mut suf_end = suf_start + 1;
        while suf_end < self.src.len()
            && (self.src[suf_end].is_ascii_alphanumeric() || self.src[suf_end] == b'_')
        {
            suf_end += 1;
        }
        let ty = match &self.src[suf_start..suf_end] {
            b"u8" => Some(TypeId::U8),
            b"u16" => Some(TypeId::U16),
            b"u32" => Some(TypeId::U32),
            b"u64" => Some(TypeId::U64),
            b"usize" => Some(TypeId::USIZE),
            b"i8" => Some(TypeId::I8),
            b"i16" => Some(TypeId::I16),
            b"i32" => Some(TypeId::I32),
            b"i64" => Some(TypeId::I64),
            b"isize" => Some(TypeId::ISIZE),
            _ => None,
        };
        if ty.is_some() {
            self.pos = suf_end;
        }
        ty
    }

    fn scan_float_suffix(&mut self) -> Option<bool> {
        if self.pos + 3 > self.src.len() || self.src[self.pos] != b'f' {
            return None;
        }
        let boundary_ok = self.pos + 3 == self.src.len()
            || !(self.src[self.pos + 3].is_ascii_alphanumeric()
                || self.src[self.pos + 3] == b'_');
        if !boundary_ok {
            return None;
        }
        let tag = match &self.src[self.pos..self.pos + 3] {
            b"f32" => Some(false),
            b"f64" => Some(true),
            _ => None,
        };
        if tag.is_some() {
            self.pos += 3;
        }
        tag
    }

    fn scan_number_literal(&mut self, start: usize, first_byte: u8) -> TokenKind {
        let mut radix: u64 = 10;
        let mut val: u64 = 0;
        if first_byte == b'0' && self.pos < self.src.len() {
            match self.src[self.pos] {
                b'x' | b'X' => {
                    radix = 16;
                    self.pos += 1;
                }
                b'b' | b'B' => {
                    radix = 2;
                    self.pos += 1;
                }
                b'o' | b'O' => {
                    radix = 8;
                    self.pos += 1;
                }
                _ => {}
            }
        } else {
            val = (first_byte - b'0') as u64;
        }

        while self.pos < self.src.len() {
            let c = self.src[self.pos];
            if c == b'_' {
                self.pos += 1;
                continue;
            }
            let digit = match c {
                b'0'..=b'9' => (c - b'0') as u64,
                b'a'..=b'f' if radix == 16 => (c - b'a' + 10) as u64,
                b'A'..=b'F' if radix == 16 => (c - b'A' + 10) as u64,
                _ => break,
            };
            if digit >= radix {
                break;
            }
            val = val.wrapping_mul(radix).wrapping_add(digit);
            self.pos += 1;
        }

        if radix == 10 && !self.prev_was_dot {
            let mut has_dot = false;
            // Strict disambiguation: only consume `.` as decimal point when immediately followed by an ASCII digit,
            // preserving `0..10` (`DotDot`), `tuple.0`, and `1.abs()` intact.
            if self.pos + 1 < self.src.len()
                && self.src[self.pos] == b'.'
                && self.src[self.pos + 1].is_ascii_digit()
            {
                has_dot = true;
                self.pos += 1;
                while self.pos < self.src.len()
                    && (self.src[self.pos].is_ascii_digit() || self.src[self.pos] == b'_')
                {
                    self.pos += 1;
                }
            }

            let mut has_exp = false;
            if self.pos < self.src.len() && matches!(self.src[self.pos], b'e' | b'E') {
                let mut exp_probe = self.pos + 1;
                if exp_probe < self.src.len() && matches!(self.src[exp_probe], b'+' | b'-') {
                    exp_probe += 1;
                }
                while exp_probe < self.src.len() && self.src[exp_probe] == b'_' {
                    exp_probe += 1;
                }
                if exp_probe < self.src.len() && self.src[exp_probe].is_ascii_digit() {
                    has_exp = true;
                    self.pos = exp_probe;
                    while self.pos < self.src.len()
                        && (self.src[self.pos].is_ascii_digit() || self.src[self.pos] == b'_')
                    {
                        self.pos += 1;
                    }
                }
            }

            let num_end = self.pos;
            let float_suffix = self.scan_float_suffix();
            if has_dot || has_exp || float_suffix.is_some() {
                let bits = parse_float_bits_bytes(&self.src[start..num_end], float_suffix == Some(false));
                return TokenKind::FloatLit(bits, float_suffix);
            }
        }

        match self.scan_integer_suffix() {
            Some(ty)
                if matches!(
                    ty,
                    TypeId::I64 | TypeId::U64 | TypeId::ISIZE | TypeId::USIZE
                ) =>
            {
                TokenKind::Int64Lit(val, Some(ty))
            }
            Some(ty) => TokenKind::TypedIntLit(val as u32 as i32, ty),
            None if val > i32::MAX as u64 => TokenKind::Int64Lit(val, None),
            None => TokenKind::IntLit(val as u32 as i32),
        }
    }

    fn next_token(&mut self) -> Token {
        self.skip_ws_and_comments();
        let start = self.pos;
        if start >= self.src.len() {
            return Token::new(TokenKind::Eof, Span::new(start as u32, start as u32));
        }
        let b = self.src[start];
        self.pos += 1;

        // Detect `b"..."`, `br#*"..."#*`, `b'c'`, and `r#*"..."#*` string/byte literals first.
        if b == b'b' && self.pos < self.src.len() {
            if self.src[self.pos] == b'"' {
                self.pos += 1;
                self.scan_quoted_string();
                return Token::new(TokenKind::ByteStrLit, Span::new(start as u32, self.pos as u32));
            }
            if self.src[self.pos] == b'r' && self.try_scan_raw_string(self.pos + 1) {
                return Token::new(TokenKind::ByteStrLit, Span::new(start as u32, self.pos as u32));
            }
            if self.src[self.pos] == b'\'' {
                self.pos += 1;
                let byte_val = self.scan_byte_char();
                return Token::new(
                    TokenKind::IntLit(byte_val),
                    Span::new(start as u32, self.pos as u32),
                );
            }
        }
        if b == b'r' && self.try_scan_raw_string(self.pos) {
            return Token::new(TokenKind::StrLit, Span::new(start as u32, self.pos as u32));
        }

        let kind = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b':' => {
                if self.pos < self.src.len() && self.src[self.pos] == b':' {
                    self.pos += 1;
                    TokenKind::ColonColon
                } else {
                    TokenKind::Colon
                }
            }
            b';' => TokenKind::Semi,
            b',' => TokenKind::Comma,
            b'.' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'.' {
                    self.pos += 1;
                    if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                        self.pos += 1;
                        TokenKind::DotDotEq
                    } else if self.pos < self.src.len() && self.src[self.pos] == b'.' {
                        self.pos += 1;
                        TokenKind::DotDotDot
                    } else {
                        TokenKind::DotDot
                    }
                } else {
                    TokenKind::Dot
                }
            }
            b'+' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::PlusEq
                } else {
                    TokenKind::Plus
                }
            }
            b'*' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::StarEq
                } else {
                    TokenKind::Star
                }
            }
            b'/' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::SlashEq
                } else {
                    TokenKind::Slash
                }
            }
            b'%' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::PercentEq
                } else {
                    TokenKind::Percent
                }
            }
            b'&' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'&' {
                    self.pos += 1;
                    TokenKind::AmpAmp
                } else if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::AmpEq
                } else {
                    TokenKind::Amp
                }
            }
            b'|' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'|' {
                    self.pos += 1;
                    TokenKind::PipePipe
                } else if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::PipeEq
                } else {
                    TokenKind::Pipe
                }
            }
            b'^' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::CaretEq
                } else {
                    TokenKind::Caret
                }
            }
            b'?' => TokenKind::Question,
            b'#' => TokenKind::Hash,
            b'"' => {
                self.scan_quoted_string();
                TokenKind::StrLit
            }
            b'\'' => self.scan_char_or_lifetime(),
            b'<' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::LtEq
                } else if self.pos < self.src.len() && self.src[self.pos] == b'<' {
                    self.pos += 1;
                    if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                        self.pos += 1;
                        TokenKind::ShlEq
                    } else {
                        TokenKind::Shl
                    }
                } else {
                    TokenKind::Lt
                }
            }
            b'>' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::GtEq
                } else if self.pos < self.src.len() && self.src[self.pos] == b'>' {
                    self.pos += 1;
                    if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                        self.pos += 1;
                        TokenKind::ShrEq
                    } else {
                        TokenKind::Shr
                    }
                } else {
                    TokenKind::Gt
                }
            }
            b'!' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::BangEq
                } else {
                    TokenKind::Bang
                }
            }
            b'-' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'>' {
                    self.pos += 1;
                    TokenKind::Arrow
                } else if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::MinusEq
                } else {
                    TokenKind::Minus
                }
            }
            b'=' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::EqEq
                } else if self.pos < self.src.len() && self.src[self.pos] == b'>' {
                    self.pos += 1;
                    TokenKind::FatArrow
                } else {
                    TokenKind::Eq
                }
            }
            b'0'..=b'9' => self.scan_number_literal(start, b),
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                while self.pos < self.src.len()
                    && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                match &self.src[start..self.pos] {
                    b"fn" => TokenKind::KwFn,
                    b"pub" => TokenKind::KwPub,
                    b"impl" => TokenKind::KwImpl,
                    b"trait" => TokenKind::KwTrait,
                    b"const" => TokenKind::KwConst,
                    b"struct" => TokenKind::KwStruct,
                    b"enum" => TokenKind::KwEnum,
                    b"match" => TokenKind::KwMatch,
                    b"mod" => TokenKind::KwMod,
                    b"use" => TokenKind::KwUse,
                    b"let" => TokenKind::KwLet,
                    b"mut" => TokenKind::KwMut,
                    b"return" => TokenKind::KwReturn,
                    b"if" => TokenKind::KwIf,
                    b"else" => TokenKind::KwElse,
                    b"while" => TokenKind::KwWhile,
                    b"for" => TokenKind::KwFor,
                    b"in" => TokenKind::KwIn,
                    b"loop" => TokenKind::KwLoop,
                    b"break" => TokenKind::KwBreak,
                    b"continue" => TokenKind::KwContinue,
                    b"as" => TokenKind::KwAs,
                    b"true" => TokenKind::KwTrue,
                    b"false" => TokenKind::KwFalse,
                    b"move" => TokenKind::KwMove,
                    b"print" => TokenKind::KwPrint,
                    b"println" => TokenKind::KwPrintln,
                    b"unsafe" => TokenKind::KwUnsafe,
                    b"union" => TokenKind::KwUnion,
                    _ => TokenKind::Ident,
                }
            }
            _ => {
                if b >= 0x80 {
                    while self.pos < self.src.len() && (self.src[self.pos] & 0xC0) == 0x80 {
                        self.pos += 1;
                    }
                }
                TokenKind::Ident
            }
        };
        self.prev_was_dot = kind == TokenKind::Dot;
        Token::new(kind, Span::new(start as u32, self.pos as u32))
    }
}

fn with_stripped_underscores<R>(raw: &[u8], f: impl FnOnce(&str) -> R) -> R {
    let mut stack_buf = [0u8; 64];
    if !raw.contains(&b'_') {
        let s = std::str::from_utf8(raw).unwrap_or("0");
        return f(s);
    }
    let mut len = 0usize;
    let mut overflow: Option<Vec<u8>> = None;
    for &b in raw {
        if b == b'_' {
            continue;
        }
        if let Some(ref mut vec) = overflow {
            vec.push(b);
        } else if len < stack_buf.len() {
            stack_buf[len] = b;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(raw.len());
            vec.extend_from_slice(&stack_buf[..len]);
            vec.push(b);
            overflow = Some(vec);
        }
    }
    match overflow {
        Some(vec) => f(std::str::from_utf8(&vec).unwrap_or("0")),
        None => f(std::str::from_utf8(&stack_buf[..len]).unwrap_or("0")),
    }
}

pub(in crate::syntax) fn parse_float_bits_bytes(raw: &[u8], as_f32: bool) -> u64 {
    with_stripped_underscores(raw, |s| {
        if as_f32 {
            s.parse::<f32>().unwrap_or(0.0).to_bits() as u64
        } else {
            s.parse::<f64>().unwrap_or(0.0).to_bits()
        }
    })
}

pub(in crate::syntax) fn parse_f32_bits_from_lexeme(lexeme: &str) -> u64 {
    let stripped = lexeme
        .strip_suffix("f32")
        .or_else(|| lexeme.strip_suffix("f64"))
        .unwrap_or(lexeme);
    parse_float_bits_bytes(stripped.as_bytes(), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lexer_skips_utf8_bom_without_panic() {
        let bom_src = "\u{feff}fn main() -> i32 {\n    let x: i32 = 42;\n    return x;\n}\n";
        let tokens = SwarLexer::tokenize(bom_src);
        assert_eq!(tokens[0].kind, TokenKind::KwFn);
        assert_eq!(tokens[0].lexeme(bom_src), "fn");
        assert_eq!(tokens[1].kind, TokenKind::Ident);
        assert_eq!(tokens[1].lexeme(bom_src), "main");
        assert_eq!(tokens.last().unwrap().kind, TokenKind::Eof);

        let only_bom = "\u{feff}";
        let eof_tokens = SwarLexer::tokenize(only_bom);
        assert_eq!(eof_tokens.len(), 1);
        assert_eq!(eof_tokens[0].kind, TokenKind::Eof);
        assert_eq!(eof_tokens[0].lexeme(only_bom), "");
    }

    #[test]
    fn test_lexer_radix_and_typed_int_suffixes() {
        let src = "0xFFFF_FFFFu32 0b1010_0101u8 0o755usize 0x8000_0000 42i64 7isize 5_000_000_000";
        let tokens = SwarLexer::tokenize(src);
        assert_eq!(tokens[0].kind, TokenKind::TypedIntLit(-1, TypeId::U32));
        assert_eq!(tokens[1].kind, TokenKind::TypedIntLit(0xA5, TypeId::U8));
        assert_eq!(tokens[2].kind, TokenKind::Int64Lit(0o755, Some(TypeId::USIZE)));
        assert_eq!(tokens[3].kind, TokenKind::Int64Lit(0x8000_0000, None));
        assert_eq!(tokens[4].kind, TokenKind::Int64Lit(42, Some(TypeId::I64)));
        assert_eq!(tokens[5].kind, TokenKind::Int64Lit(7, Some(TypeId::ISIZE)));
        assert_eq!(tokens[6].kind, TokenKind::Int64Lit(5_000_000_000, None));
    }

    #[test]
    fn test_lexer_float_literals_disambiguation_and_compound_ops() {
        let src = "0..10 0..=10 x.0 nested.0.1 1.abs() 1e-5 2.5E+3 1.5e-2 1_000.25_f64 3.14_f32 42f32 42_f64 0x10f32 -0.0 /= %=";
        let tokens = SwarLexer::tokenize(src);
        let kinds: Vec<TokenKind> = tokens.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::IntLit(0),
                TokenKind::DotDot,
                TokenKind::IntLit(10),
                TokenKind::IntLit(0),
                TokenKind::DotDotEq,
                TokenKind::IntLit(10),
                TokenKind::Ident,
                TokenKind::Dot,
                TokenKind::IntLit(0),
                TokenKind::Ident,
                TokenKind::Dot,
                TokenKind::IntLit(0),
                TokenKind::Dot,
                TokenKind::IntLit(1),
                TokenKind::IntLit(1),
                TokenKind::Dot,
                TokenKind::Ident,
                TokenKind::LParen,
                TokenKind::RParen,
                TokenKind::FloatLit(1e-5f64.to_bits(), None),
                TokenKind::FloatLit(2.5e3f64.to_bits(), None),
                TokenKind::FloatLit(1.5e-2f64.to_bits(), None),
                TokenKind::FloatLit(1000.25f64.to_bits(), Some(true)),
                TokenKind::FloatLit(3.14f32.to_bits() as u64, Some(false)),
                TokenKind::FloatLit(42.0f32.to_bits() as u64, Some(false)),
                TokenKind::FloatLit(42.0f64.to_bits(), Some(true)),
                TokenKind::IntLit(0x10f32),
                TokenKind::Minus,
                TokenKind::FloatLit(0.0f64.to_bits(), None),
                TokenKind::SlashEq,
                TokenKind::PercentEq,
                TokenKind::Eof,
            ]
        );
    }
}

/// Unescapes standard Rust string (`"..."`), raw string (`r#"..."#`), and byte-string (`b"..."`/`br#"..."#`) literals.
pub(in crate::syntax) fn unescape_rust_str(raw: &str) -> String {
    let trimmed = raw.strip_prefix('b').unwrap_or(raw);
    if let Some(after_r) = trimmed.strip_prefix('r') {
        let hashes = after_r.bytes().take_while(|&b| b == b'#').count();
        let after_hashes = &after_r[hashes..];
        if after_hashes.starts_with('"') && after_hashes.len() >= 2 + hashes {
            let content_end = after_hashes.len() - 1 - hashes;
            if after_hashes[content_end..].starts_with('"')
                && after_hashes[content_end + 1..].bytes().all(|b| b == b'#')
            {
                return after_hashes[1..content_end].to_string();
            }
        }
    }
    let inner = if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('0') => out.push('\0'),
                Some('x') => {
                    let h1 = chars.next().and_then(|ch| ch.to_digit(16));
                    let h2 = chars.next().and_then(|ch| ch.to_digit(16));
                    if let (Some(a), Some(b)) = (h1, h2) {
                        let byte = ((a << 4) | b) as u8;
                        out.push(byte as char);
                    }
                }
                Some('u') => {
                    if chars.next() == Some('{') {
                        let mut cp: u32 = 0;
                        while let Some(hc) = chars.next() {
                            if hc == '}' {
                                break;
                            }
                            if hc == '_' {
                                continue;
                            }
                            if let Some(d) = hc.to_digit(16) {
                                cp = (cp << 4) | d;
                            } else {
                                break;
                            }
                        }
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    } else {
                        out.push_str("\\u");
                    }
                }
                Some(o) => {
                    out.push('\\');
                    out.push(o);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[inline]
const fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}
