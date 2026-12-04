//@ error-code: E0277

trait Printable {
    fn code(&self) -> i32;
}

struct Missing {
    v: i32,
}

fn need_print<T: Printable>(_x: &T) -> i32 {
    0
}

fn main() -> i32 {
    let m = Missing { v: 1 };
    need_print(&m)
}
