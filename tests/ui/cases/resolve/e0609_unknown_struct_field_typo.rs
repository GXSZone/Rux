//@ error-code: E0609

struct Point {
    x_pos: i32,
    y_pos: i32,
}

fn main() -> i32 {
    let p = Point { x_pos: 3, y_pos: 4 };
    p.x_pss + p.y_pos
}
