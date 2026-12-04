//@ check-pass
//@ rustc-crosscheck

enum Mode {
    Idle,
    Active(i32),
    Done,
}

fn eval_mode(m: Mode) -> i32 {
    match m {
        Mode::Idle => 0,
        Mode::Active(v) => v + 1,
        Mode::Done => 2,
    }
}

fn main() -> i32 {
    let m = Mode::Active(9);
    eval_mode(m) - 10
}
