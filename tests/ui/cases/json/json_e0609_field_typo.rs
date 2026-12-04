//@ compile-flags: --error-format=json
//@ error-code: E0609
//@ json-check

struct Box2D {
    width: i32,
    height: i32,
}

fn main() -> i32 {
    let b = Box2D { width: 4, height: 5 };
    b.widht + b.height
}
