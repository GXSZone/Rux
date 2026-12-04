//@ error-code: E0609

fn main() -> i32 {
    let t: (i32, i32) = (1, 2);
    t.5
}
