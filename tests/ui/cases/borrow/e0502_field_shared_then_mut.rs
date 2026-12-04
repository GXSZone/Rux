//@ error-code: E0502

struct Vec2 {
    x: i32,
    y: i32,
}

fn main() -> i32 {
    let mut v = Vec2 { x: 1, y: 2 };
    let rx: &i32 = &v.x;
    let mx: &mut i32 = &mut v.x;
    *mx += 3;
    *rx + v.y
}
