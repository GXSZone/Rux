//@ check-pass
//@ rustc-crosscheck

struct Counter {
    value: i32,
}

impl Counter {
    fn new(v: i32) -> Counter {
        Counter { value: v }
    }

    fn inc(&mut self, delta: i32) -> i32 {
        self.value += delta;
        self.value
    }
}

fn main() -> i32 {
    let mut c = Counter::new(5);
    c.inc(7) - 12
}
