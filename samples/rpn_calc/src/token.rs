// Byte-slice RPN tokenizer and bytecode emitter using subslices (`&src[start..pos]`),
// `Result<i32, i32>`, and zero-unwinding `?` error propagation.
//
// Bytecode stream encoding in `Vec<i32>`:
// - `1, <imm>` : PUSH immediate integer
// - `2`        : ADD (`lhs + rhs`)
// - `3`        : SUB (`lhs - rhs`)
// - `4`        : MUL (`lhs * rhs`)
// - `5`        : DIV (`lhs / rhs`, returns `Err(302)` on division by zero)
// - `6`        : DUP (duplicates top of stack)

pub fn parse_uint_slice(slice: &[u8]) -> Result<i32, i32> {
    if slice.is_empty() {
        return Err(101);
    }
    let mut acc: i32 = 0;
    let mut i: usize = 0;
    while i < slice.len() {
        let b: i32 = slice[i] as i32;
        if b < 48 || b > 57 {
            return Err(102);
        }
        acc = (acc * 10) + (b - 48);
        i += 1;
    }
    Ok(acc)
}

pub fn compile_rpn(src: &[u8], out: &mut Vec<i32>) -> Result<i32, i32> {
    out.clear();
    let n: usize = src.len();
    let mut pos: usize = 0;
    let mut emitted_ops: i32 = 0;

    while pos < n {
        let ch: i32 = src[pos] as i32;
        if ch == 32 || ch == 9 || ch == 10 || ch == 13 {
            pos += 1;
            continue;
        }

        if ch >= 48 && ch <= 57 {
            let start: usize = pos;
            while pos < n {
                let d: i32 = src[pos] as i32;
                if d >= 48 && d <= 57 {
                    pos += 1;
                } else {
                    break;
                }
            }
            let lexeme: &[u8] = &src[start..pos];
            let val: i32 = parse_uint_slice(lexeme)?;
            out.push(1);
            out.push(val);
            emitted_ops += 1;
            continue;
        }

        if ch == 43 {
            out.push(2);
            emitted_ops += 1;
            pos += 1;
        } else if ch == 45 {
            out.push(3);
            emitted_ops += 1;
            pos += 1;
        } else if ch == 42 {
            out.push(4);
            emitted_ops += 1;
            pos += 1;
        } else if ch == 47 {
            out.push(5);
            emitted_ops += 1;
            pos += 1;
        } else if ch == 100 {
            // 'd' shorthand for stack DUP
            out.push(6);
            emitted_ops += 1;
            pos += 1;
        } else {
            return Err(202);
        }
    }

    if emitted_ops == 0 {
        return Err(204);
    }
    Ok(emitted_ops)
}
