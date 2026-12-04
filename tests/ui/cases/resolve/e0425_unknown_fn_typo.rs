//@ error-code: E0425

fn compute_sum(a: i32) -> i32 {
    a + 1
}

fn main() -> i32 {
    comput_sum(5)
}
