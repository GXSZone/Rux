//@ error-code: E0308

fn main() {
    let a: f32 = 1.0f32;
    let _b: f64 = a + 2.0f64;
}
