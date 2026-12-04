//@ compile-flags: --error-format=json
//@ error-code: E0004
//@ json-check

enum Direction {
    North,
    South,
}

fn dir_id(d: Direction) -> i32 {
    match d {
        Direction::North => 1,
    }
}

fn main() -> i32 {
    dir_id(Direction::North)
}
