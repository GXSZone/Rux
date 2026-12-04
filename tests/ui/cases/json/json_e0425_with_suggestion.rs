//@ compile-flags: --error-format=json
//@ error-code: E0425
//@ json-check

fn main() -> i32 {
    let alpha = 10;
    alpa + alpha
}
