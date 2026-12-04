//@ check-pass
//@ expect-no-warnings
//@ rustc-crosscheck

#[allow(unused_variables, unused_mut)]
fn main() -> i32 {
    let mut ignored = 123;
    0
}
