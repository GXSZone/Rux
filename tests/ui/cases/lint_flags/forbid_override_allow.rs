//@ compile-flags: -F unused_mut
//@ w1-lint
//@ expect-fail-strict
//@ expect-warning: unused_mut

#[allow(unused_mut)]
fn main() -> i32 {
    let mut still_forbidden = 3;
    still_forbidden - 3
}
