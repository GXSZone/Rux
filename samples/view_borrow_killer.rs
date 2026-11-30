// Rux Feature Demo: Inter-Procedural View-Mask Disjoint Method Borrowing
//
// Why `rustc` FAILS to compile this safe Rust code (`E0502` & `E0499`):
// `rustc` treats `&self` and `&mut self` as monolithic whole-struct borrows at method boundaries.
// Holding `let cache_slot = &mut engine.cache;` locks the entire `engine` in `rustc`, rejecting
// both `engine.max_allowed()` (which only reads `self.limit`) and `engine.record_hit(1)` (which
// only writes `self.telemetry_hits`).
//
// How `rux` SOLVES this with zero runtime overhead:
// Rux computes fixed-point `(self_read_mask, self_write_mask)` bitmasks inside each 56-byte
// `FunctionSignature`, proving `cache` (bit 0) is strictly disjoint from `limit` (bit 1) and
// `telemetry_hits` (bit 2), while still catching genuine overlapping mutations on `cache`!

struct EngineState {
    cache: i32,
    limit: i32,
    telemetry_hits: i32,
}

impl EngineState {
    fn new(limit: i32) -> Self {
        Self {
            cache: 10,
            limit,
            telemetry_hits: 0,
        }
    }

    // Read mask = 0b010 (`limit`), Write mask = 0b000
    fn max_allowed(&self) -> i32 {
        self.limit * 2
    }

    // Read mask = 0b100 (`telemetry_hits`), Write mask = 0b100 (`telemetry_hits`)
    fn record_hit(&mut self, weight: i32) {
        self.telemetry_hits += weight;
    }
}

fn main() {
    let mut engine: EngineState = EngineState::new(25);

    // Hold an active mutable borrow to `engine.cache` (field bit 0):
    let cache_slot: &mut i32 = &mut engine.cache;

    // Call `&self` and `&mut self` methods touching strictly disjoint fields (`limit`, `telemetry_hits`):
    let allowed: i32 = engine.max_allowed();
    engine.record_hit(3);

    // Commit through the still-live `cache_slot` mutable reference!
    *cache_slot += allowed;

    println!(
        "[View-Mask Borrow OK] cache = {}, hits = {}",
        engine.cache, engine.telemetry_hits
    );
}
