// Multi-module standard Rust RPN bytecode calculator & stack VM showcase.
// Compiles identically under both `cargo run` / `rustc -O` and `rux build samples/rpn_calc --opt`.

mod token;
mod vm;

use crate::token::compile_rpn;
use crate::vm::{RpnVm, StackExec};

fn run_rpn_expr(engine: &mut RpnVm, code_buf: &mut Vec<i32>, expr: &[u8]) -> Result<i32, i32> {
    let _ops: i32 = compile_rpn(expr, code_buf)?;
    let ans: i32 = engine.eval_bytecode(code_buf)?;
    Ok(ans)
}

fn main() {
    let mut engine = RpnVm::new();
    let mut code_buf: Vec<i32> = Vec::new();
    let mut history: Vec<i32> = Vec::new();
    let mut err_div: i32 = 0;
    let mut err_under: i32 = 0;
    let mut err_lex: i32 = 0;

    for case_id in 0..6 {
        let expr: &[u8] = match case_id {
            0 => b"12 8 + 5 * 4 - d + 6 /",
            1 => b"100 37 - 4 3 + *",
            2 => b"7 d * 51 + 25 -",
            3 => b"42 0 /",
            4 => b"9 +",
            _ => b"15 @ 3 +",
        };

        let outcome = run_rpn_expr(&mut engine, &mut code_buf, expr);
        if let Ok(val) = outcome {
            println!("[RPN #{}] result = {}", case_id + 1, val);
            history.push(val);
        } else {
            let code: i32 = match outcome {
                Ok(v) => v,
                Err(e) => e,
            };
            if case_id == 3 {
                err_div = code;
            } else if case_id == 4 {
                err_under = code;
            } else {
                err_lex = code;
            }
        }
    }

    println!("[RPN Err] div_zero code = {}", err_div);
    println!("[RPN Err] underflow = {}, invalid_tok = {}", err_under, err_lex);

    let mut total_sum: i32 = 0;
    for item in &history {
        total_sum += item;
    }

    let mut xor_acc: i32 = 0;
    while let Some(top) = history.pop() {
        xor_acc = (xor_acc * 3) ^ top;
    }

    println!(
        "[RPN Summary] sum = {}, xor = {}, vm_ops = {}, peak_stack = {}, last = {}",
        total_sum, xor_acc, engine.ops_executed, engine.peak_depth, engine.last_result
    );
}
