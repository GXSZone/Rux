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

    Ident,
    IntLit(i32),
    TypedIntLit(i32, TypeId),
    StrLit,
    ByteStrLit,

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
    Percent,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Caret,
    Shl,
    Shr,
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

    fn next_token(&mut self) -> Token {
        self.skip_ws_and_comments();
        let start = self.pos;
        if start >= self.src.len() {
            return Token::new(TokenKind::Eof, Span::new(start as u32, start as u32));
        }
        let b = self.src[start];
        self.pos += 1;

        // Detect `b"..."` byte-string literals and `b'c'` single-byte integer literals first.
        if b == b'b' && self.pos < self.src.len() {
            if self.src[self.pos] == b'"' {
                self.pos += 1;
                self.scan_quoted_string();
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
            b'/' => TokenKind::Slash,
            b'%' => TokenKind::Percent,
            b'&' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'&' {
                    self.pos += 1;
                    TokenKind::AmpAmp
                } else {
                    TokenKind::Amp
                }
            }
            b'|' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'|' {
                    self.pos += 1;
                    TokenKind::PipePipe
                } else {
                    TokenKind::Pipe
                }
            }
            b'^' => TokenKind::Caret,
            b'?' => TokenKind::Question,
            b'#' => TokenKind::Hash,
            b'"' => {
                self.scan_quoted_string();
                TokenKind::StrLit
            }
            b'\'' => {
                let byte_val = self.scan_byte_char();
                TokenKind::IntLit(byte_val)
            }
            b'<' => {
                if self.pos < self.src.len() && self.src[self.pos] == b'=' {
                    self.pos += 1;
                    TokenKind::LtEq
                } else if self.pos < self.src.len() && self.src[self.pos] == b'<' {
                    self.pos += 1;
                    TokenKind::Shl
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
                    TokenKind::Shr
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
            b'0'..=b'9' => {
                let mut radix: u64 = 10;
                let mut val: u64 = 0;
                if b == b'0' && self.pos < self.src.len() {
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
                    val = (b - b'0') as u64;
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
                let mut suffix_ty: Option<TypeId> = None;
                if self.pos < self.src.len()
                    && matches!(self.src[self.pos], b'u' | b'i')
                {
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
                        b"i8" | b"i16" | b"i32" => Some(TypeId::I32),
                        b"i64" => Some(TypeId::I64),
                        b"isize" => Some(TypeId::ISIZE),
                        _ => None,
                    };
                    if ty.is_some() {
                        self.pos = suf_end;
                        suffix_ty = ty;
                    }
                }
                match suffix_ty {
                    Some(ty) => TokenKind::TypedIntLit(val as u32 as i32, ty),
                    None => TokenKind::IntLit(val as u32 as i32),
                }
            }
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
        Token::new(kind, Span::new(start as u32, self.pos as u32))
    }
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
        let src = "0xFFFF_FFFFu32 0b1010_0101u8 0o755usize 0x8000_0000 42i64 7isize";
        let tokens = SwarLexer::tokenize(src);
        assert_eq!(tokens[0].kind, TokenKind::TypedIntLit(-1, TypeId::U32));
        assert_eq!(tokens[1].kind, TokenKind::TypedIntLit(0xA5, TypeId::U8));
        assert_eq!(tokens[2].kind, TokenKind::TypedIntLit(0o755, TypeId::USIZE));
        assert_eq!(tokens[3].kind, TokenKind::IntLit(i32::MIN));
        assert_eq!(tokens[4].kind, TokenKind::TypedIntLit(42, TypeId::I64));
        assert_eq!(tokens[5].kind, TokenKind::TypedIntLit(7, TypeId::ISIZE));
    }
}
