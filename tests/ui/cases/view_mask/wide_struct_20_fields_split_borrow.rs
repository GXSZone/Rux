//@ check-pass
//@ rux-only-pass
// Rux View-Mask intentional divergence on wide 20-field struct using FieldAccessFootprint beyond 16-bit mask.

pub struct Wide20 {
    pub f0: i32, pub f1: i32, pub f2: i32, pub f3: i32, pub f4: i32,
    pub f5: i32, pub f6: i32, pub f7: i32, pub f8: i32, pub f9: i32,
    pub f10: i32, pub f11: i32, pub f12: i32, pub f13: i32, pub f14: i32,
    pub f15: i32, pub f16: i32, pub f17: i32, pub f18: i32, pub f19: i32,
}

impl Wide20 {
    pub fn bump_f17(&mut self, d: i32) {
        self.f17 += d;
    }
}

fn main() -> i32 {
    let mut w = Wide20 {
        f0: 0, f1: 1, f2: 2, f3: 3, f4: 4,
        f5: 5, f6: 6, f7: 7, f8: 8, f9: 9,
        f10: 10, f11: 11, f12: 12, f13: 13, f14: 14,
        f15: 15, f16: 16, f17: 17, f18: 18, f19: 19,
    };
    let r16: &mut i32 = &mut w.f16;
    w.bump_f17(5);
    *r16 += 10;
    w.f16 + w.f17
}
