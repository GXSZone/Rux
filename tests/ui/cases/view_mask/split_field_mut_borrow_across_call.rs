//@ check-pass
//@ rux-only-pass
// Rux View-Mask intentional divergence: field-disjoint `&mut self.x` call while `&mut self.y` is live.
// Standard rustc rejects inter-procedural `&mut self` split borrows across method calls; Rux accepts them safely.

struct Pair {
    x: i32,
    y: i32,
}

impl Pair {
    fn bump_x(&mut self, delta: i32) {
        self.x += delta;
    }
}

fn main() -> i32 {
    let mut p = Pair { x: 10, y: 20 };
    let ry: &mut i32 = &mut p.y;
    p.bump_x(5);
    *ry += 3;
    p.x + p.y
}
