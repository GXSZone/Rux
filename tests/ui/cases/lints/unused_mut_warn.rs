//@ check-pass
//@ w1-lint
//@ expect-warning: unused_mut

fn main() -> i32 {
    let mut fixed = 10;
    fixed
}
