//@ error-code: E0382

fn drop_text(s: String) -> i32 {
    s.len() as i32
}

fn main() -> i32 {
    let msg = String::from("hello");
    let mut i = 0;
    let mut total = 0;
    while i < 2 {
        total += drop_text(msg);
        i += 1;
    }
    total
}
