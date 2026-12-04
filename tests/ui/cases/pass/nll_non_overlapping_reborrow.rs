//@ check-pass
//@ rustc-crosscheck

struct Vec2 {
    x: i32,
    y: i32,
}

fn main() -> i32 {
    let mut v = Vec2 { x: 4, y: 8 };
    let rx: &mut i32 = &mut v.x;
    *rx += 6;
    let total = v.x + v.y;
    total - 18
}
