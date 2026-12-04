//@ check-pass
//@ w1-lint
//@ expect-warning: unused_imports

mod math_utils {
    pub fn helper() -> i32 {
        7
    }
}

use math_utils::helper;

fn main() -> i32 {
    0
}
