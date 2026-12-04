//@ check-pass
//@ rux-only-pass
// Rux View-Mask intentional divergence: `&self` method reading disjoint field `a` while `&mut self.b` is active.

struct Metrics {
    a: i32,
    b: i32,
}

impl Metrics {
    fn read_a(&self) -> i32 {
        self.a
    }
}

fn main() -> i32 {
    let mut m = Metrics { a: 7, b: 11 };
    let rb: &mut i32 = &mut m.b;
    let a_val = m.read_a();
    *rb += a_val;
    m.b
}
