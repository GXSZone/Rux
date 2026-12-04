//@ check-pass
//@ w1-lint
//@ expect-warning: unreachable_code

fn early(flag: bool) -> i32 {
    if flag {
        return 1;
        let _dead_stmt = 99;
    }
    0
}

fn main() -> i32 {
    early(true) - 1
}
