//@ check-pass
//@ rux-only-pass
// Rux View-Mask intentional divergence: transitive inter-procedural call chain touching only disjoint fields.

struct EngineState {
    speed: i32,
    fuel: i32,
    temp: i32,
}

impl EngineState {
    fn add_fuel(&mut self, amount: i32) {
        self.fuel += amount;
    }

    fn refuel_step(&mut self, amount: i32) {
        self.add_fuel(amount);
    }
}

fn main() -> i32 {
    let mut st = EngineState {
        speed: 30,
        fuel: 50,
        temp: 70,
    };
    let r_speed: &mut i32 = &mut st.speed;
    let r_temp: &mut i32 = &mut st.temp;
    st.refuel_step(15);
    *r_speed += 5;
    *r_temp += 2;
    st.speed + st.fuel + st.temp
}
