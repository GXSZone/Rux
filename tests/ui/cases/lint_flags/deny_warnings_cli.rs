//@ compile-flags: -D warnings
//@ w1-lint
//@ expect-fail-strict
//@ expect-warning: unused_variables

fn main() -> i32 {
    let unused_in_deny = 9;
    0
}
