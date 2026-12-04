//@ error-code: E0004

fn classify(n: i32) -> i32 {
    match n {
        0 => 10,
        1 => 20,
    }
}

fn main() -> i32 {
    classify(0)
}
