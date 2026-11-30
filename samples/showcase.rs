// Rux Native Rust Showcase (`rustc` 100% Drop-In Compatible)
//
// Covers: standard `fn main()`, `#[derive(Copy, Clone)]` structs, `impl` methods
// (`Self::new`, `&self`, `&mut self`), Polonius field-disjoint mutable borrows,
// `for` range loops, fixed-size arrays `[i32; 4]`, CTFE, and zero-CRT `println!`.
//
// Rux JIT : `cargo run --release -- run samples/showcase.rs --opt`
// Rux Exe : `cargo run --release -- build samples/showcase.rs --opt --out target/showcase.exe`
// Official  : `rustc -O samples/showcase.rs -o target/showcase_rustc.exe`

#[derive(Copy, Clone)]
struct Vec3 {
    x: i32,
    y: i32,
    z: i32,
}

impl Vec3 {
    fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    fn manhattan(&self) -> i32 {
        self.x + self.y + self.z
    }

    fn boost_z(&mut self, delta: i32) {
        self.z += delta;
    }
}

fn fib_rec(n: i32) -> i32 {
    if n <= 1 {
        n
    } else {
        fib_rec(n - 1) + fib_rec(n - 2)
    }
}

fn main() {
    let mut v: Vec3 = Vec3::new(0, 0, 7);

    // Disjoint field mutable borrows: mutate `v.x` and `v.y` simultaneously while `v.z` stays untouched.
    let rx: &mut i32 = &mut v.x;
    let ry: &mut i32 = &mut v.y;
    *rx = fib_rec(10);
    *ry = 4 * 5;

    v.boost_z(3);

    let weights: [i32; 4] = [2, 4, 6, 8];
    let mut arr_sum: i32 = 0;
    for i in 0..4 {
        arr_sum += weights[i as usize];
    }

    let total: i32 = v.manhattan() + arr_sum;
    println!("[Rux] fib(10) = {}, vec_sum = {}, total = {}", v.x, v.manhattan(), total);
}
