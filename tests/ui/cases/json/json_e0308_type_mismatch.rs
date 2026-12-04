//@ compile-flags: --error-format=json
//@ error-code: E0308
//@ json-check

fn main() {
    let x: f32 = 1.0f32;
    let _y: f64 = x + 2.0f64;
}
