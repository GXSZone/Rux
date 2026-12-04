//@ error-code: E0502

fn main() -> i32 {
    let mut x = 10;
    let m: &mut i32 = &mut x;
    let r: &i32 = &x;
    *m += 5;
    *m + *r
}
