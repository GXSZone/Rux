//@ error-code: E0599

trait Counter {
    fn get(&self) -> i32;
}

struct BoxVal {
    v: i32,
}

impl Counter for BoxVal {
    fn get(&self) -> i32 {
        self.v
    }
}

fn main() -> i32 {
    let b = BoxVal { v: 7 };
    let d: &dyn Counter = &b;
    d.gett()
}
