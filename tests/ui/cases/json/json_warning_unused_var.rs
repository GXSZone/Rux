//@ compile-flags: --error-format=json
//@ check-pass
//@ w1-lint
//@ expect-warning: unused_variables
//@ json-check

fn main() -> i32 {
    let unused_json = 77;
    0
}
