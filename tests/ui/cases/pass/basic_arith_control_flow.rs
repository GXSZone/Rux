//@ check-pass
//@ rustc-crosscheck

fn accumulate(limit: i32) -> i32 {
    let mut sum = 0;
    let mut i = 0;
    while i < limit {
        sum += i;
        i += 1;
    }
    sum
}

fn main() -> i32 {
    let res = accumulate(6);
    if res == 15 { 0 } else { 1 }
}
