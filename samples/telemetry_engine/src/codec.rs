// Telemetry protocol codec, 8-parameter Win64/SysV64/AAPCS64 ABI digest kernel,
// and 16-field View-Mask SensorCluster with non-overlapping field borrows.

pub fn weighted_telemetry_hash(
    s0: i32,
    s1: i32,
    s2: i32,
    s3: i32,
    s4: i32,
    s5: i32,
    s6: i32,
    s7: i32,
) -> i32 {
    s0 * 3 + s1 * 5 + s2 * 7 + s3 * 11 + s4 * 13 + s5 * 17 + s6 * 19 + s7 * 23
}

pub fn verify_packet_frame(ch: i32, seq: i32, payload: i32, mask: i32) -> Result<i32, i32> {
    if ch < 0 || seq < 0 {
        return Err(401);
    }
    if (payload & mask) == 0 && payload < 0 {
        return Err(402);
    }
    Ok(payload ^ (seq * 7) ^ (ch * 13))
}

#[derive(Copy, Clone)]
pub struct SensorCluster {
    pub f0: i32,
    pub f1: i32,
    pub f2: i32,
    pub f3: i32,
    pub f4: i32,
    pub f5: i32,
    pub f6: i32,
    pub f7: i32,
    pub f8: i32,
    pub f9: i32,
    pub f10: i32,
    pub f11: i32,
    pub f12: i32,
    pub f13: i32,
    pub f14: i32,
    pub f15: i32,
}

impl SensorCluster {
    pub fn zeroed() -> Self {
        SensorCluster {
            f0: 0,
            f1: 0,
            f2: 0,
            f3: 0,
            f4: 0,
            f5: 0,
            f6: 0,
            f7: 0,
            f8: 0,
            f9: 0,
            f10: 0,
            f11: 0,
            f12: 0,
            f13: 0,
            f14: 0,
            f15: 0,
        }
    }

    pub fn update_tail(&mut self, v13: i32, v14: i32, v15: i32) {
        self.f13 += v13;
        self.f14 += v14;
        self.f15 += v15;
    }

    pub fn digest_all(&self) -> i32 {
        weighted_telemetry_hash(
            self.f0 + self.f8,
            self.f1 + self.f9,
            self.f2 + self.f10,
            self.f3 + self.f11,
            self.f4 + self.f12,
            self.f5 + self.f13,
            self.f6 + self.f14,
            self.f7 + self.f15,
        )
    }
}
