//@ error-code: E0502

fn main() -> i32 {
    let mut x = 10;
    let r: &i32 = &x;
    let m: &mut i32 = &mut x;
    *m += 1;
    *r + *m
}
