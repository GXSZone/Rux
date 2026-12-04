//@ error-code: E0599

enum Status {
    Ready,
    Failed,
}

fn check(s: Status) -> i32 {
    match s {
        Status::Redy => 1,
        _ => 0,
    }
}

fn main() -> i32 {
    check(Status::Ready)
}
