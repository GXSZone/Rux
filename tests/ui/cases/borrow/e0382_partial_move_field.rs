//@ error-code: E0382

struct PairBuf {
    left: String,
    right: String,
}

fn take_str(s: String) -> i32 {
    s.len() as i32
}

fn take_pair(p: PairBuf) -> i32 {
    (p.left.len() + p.right.len()) as i32
}

fn main() -> i32 {
    let pair = PairBuf {
        left: String::from("a"),
        right: String::from("b"),
    };
    let _x = take_str(pair.left);
    take_pair(pair)
}
