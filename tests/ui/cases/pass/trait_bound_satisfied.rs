//@ check-pass
//@ rustc-crosscheck

trait Score {
    fn score(&self) -> i32;
}

struct Item {
    val: i32,
}

impl Score for Item {
    fn score(&self) -> i32 {
        self.val * 2
    }
}

fn read_score<T: Score>(x: &T) -> i32 {
    x.score()
}

fn main() -> i32 {
    let it = Item { val: 21 };
    read_score(&it) - 42
}
