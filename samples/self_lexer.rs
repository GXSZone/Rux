// Standard Rust Self-Hosting Lexical Scanner Kernel (`rustc` & `rux` Bit-Exact Equivalent)
//
// Demonstrates tagged algebraic `enum`, exhaustive payload `match`, packed `&[u8]` byte slices,
// short-circuit boolean logic, `else if` chains, `break`, and zero-CRT formatted `println!`.

enum LexToken {
    Ident(i32),
    Number(i32),
    Symbol(i32),
    Arrow,
}

fn is_digit(ch: i32) -> bool {
    ch >= (b'0' as i32) && ch <= (b'9' as i32)
}

fn is_alpha(ch: i32) -> bool {
    (ch >= (b'a' as i32) && ch <= (b'z' as i32))
        || (ch >= (b'A' as i32) && ch <= (b'Z' as i32))
        || ch == (b'_' as i32)
}

fn token_weight(tok: LexToken) -> i32 {
    match tok {
        LexToken::Ident(len) => len * 10,
        LexToken::Number(val) => val,
        LexToken::Symbol(code) => 1 + (code ^ code),
        LexToken::Arrow => 5,
    }
}

fn main() {
    let src: &[u8] = b"fn calc(x) -> x + 42;";
    let n: i32 = src.len() as i32;
    let mut pos: i32 = 0;
    let mut tok_count: i32 = 0;
    let mut checksum: i32 = 0;

    println!("=== Rux Rust Self-Lexer Kernel ===");
    println!("Input length: {}", n);

    while pos < n {
        let ch: i32 = src[pos as usize] as i32;
        if ch == (b' ' as i32) {
            pos += 1;
        } else if is_alpha(ch) {
            let start: i32 = pos;
            while pos < n {
                let cur: i32 = src[pos as usize] as i32;
                if is_alpha(cur) || is_digit(cur) {
                    pos += 1;
                } else {
                    break;
                }
            }
            let ident_tok: LexToken = LexToken::Ident(pos - start);
            checksum += token_weight(ident_tok);
            tok_count += 1;
        } else if is_digit(ch) {
            let mut acc: i32 = 0;
            while pos < n {
                let d: i32 = src[pos as usize] as i32;
                if is_digit(d) {
                    acc = acc * 10 + (d - (b'0' as i32));
                    pos += 1;
                } else {
                    break;
                }
            }
            let num_tok: LexToken = LexToken::Number(acc);
            checksum += token_weight(num_tok);
            tok_count += 1;
        } else if ch == (b'-' as i32) && (src[(pos + 1) as usize] as i32) == (b'>' as i32) {
            let arr_tok: LexToken = LexToken::Arrow;
            checksum += token_weight(arr_tok);
            tok_count += 1;
            pos += 2;
        } else {
            let sym_tok: LexToken = LexToken::Symbol(ch);
            checksum += token_weight(sym_tok);
            tok_count += 1;
            pos += 1;
        }
    }

    println!("Tokens scanned: {}", tok_count);
    println!("Weighted checksum: {}", checksum);
}
