//@ check-pass
//@ w1-lint
//@ expect-warning: dead_code

fn never_called(x: i32) -> i32 {
    x + 1
}

fn main() -> i32 {
    0
}
