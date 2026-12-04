//@ error-code: E0004

enum Color {
    Red,
    Green,
    Blue,
}

fn color_code(c: Color) -> i32 {
    match c {
        Color::Red => 1,
        Color::Green => 2,
    }
}

fn main() -> i32 {
    color_code(Color::Red)
}
