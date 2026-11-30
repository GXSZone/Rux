// Standard Rust Quickstart Sample for Rux & rustc
// Run on host JIT: `cargo run -- run samples/demo.rs --opt`
// Build native binary: `cargo run -- build samples/demo.rs --opt --out target/demo.exe`

const BASE_OFFSET: i32 = 12;

fn identity<T>(x: T) -> T {
    x
}

fn accumulate_squares(limit: i32) -> i32 {
    let mut sum: i32 = 0;
    for i in 1..=limit {
        sum += i * i;
    }
    sum
}

fn main() {
    let sq: i32 = accumulate_squares(5);
    let total: i32 = identity(sq) + BASE_OFFSET;
    println!("squares(1..=5) = {}, total = {}", sq, total);
}
