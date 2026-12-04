//@ compile-flags: -A unused_variables
//@ check-pass
//@ expect-no-warnings

fn main() -> i32 {
    let suppressed_var = 17;
    0
}
