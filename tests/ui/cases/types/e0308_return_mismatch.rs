//@ error-code: E0308

fn bad_ret() -> f64 {
    let x: f32 = 3.5f32;
    return x;
}

fn main() {
    let _v = bad_ret();
}
