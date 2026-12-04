//@ error-code: E0382

struct Packet {
    payload: String,
}

fn consume(p: Packet) -> i32 {
    p.payload.len() as i32
}

fn main() -> i32 {
    let pkt = Packet {
        payload: String::from("rux"),
    };
    let a = consume(pkt);
    let b = consume(pkt);
    a + b
}
