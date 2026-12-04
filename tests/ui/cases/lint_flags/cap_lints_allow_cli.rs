//@ compile-flags: -D warnings --cap-lints allow
//@ check-pass
//@ expect-no-warnings

fn unused_helper() -> i32 {
    1
}

fn main() -> i32 {
    let mut untouched = 5;
    0
}
