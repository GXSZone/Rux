//@ error-code: E0277

trait Speak {
    fn speak(&self) -> i32;
}

struct Rock {
    w: i32,
}

fn main() {
    let r = Rock { w: 1 };
    let _d: &dyn Speak = &r;
}
