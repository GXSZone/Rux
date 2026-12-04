//@ compile-flags: -D dead_code
//@ w1-lint
//@ expect-fail-strict
//@ expect-warning: dead_code

fn orphan_fn() -> i32 {
    42
}

fn main() -> i32 {
    0
}
