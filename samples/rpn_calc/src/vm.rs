// Stack-based RPN bytecode virtual machine demonstrating static `trait` dispatch,
// `Vec<i32>` operand stack manipulation, `Option`/`Result` combinators, and `?` propagation.

pub trait StackExec {
    fn eval_bytecode(&mut self, code: &Vec<i32>) -> Result<i32, i32>;
}

pub struct RpnVm {
    pub ops_executed: i32,
    pub peak_depth: i32,
    pub last_result: i32,
}

impl RpnVm {
    pub fn new() -> RpnVm {
        RpnVm {
            ops_executed: 0,
            peak_depth: 0,
            last_result: 0,
        }
    }

    pub fn record_step(&mut self, depth: i32) {
        self.ops_executed += 1;
        if depth > self.peak_depth {
            self.peak_depth = depth;
        }
    }
}

fn pop_operand(stack: &mut Vec<i32>) -> Result<i32, i32> {
    if let Some(v) = stack.pop() {
        Ok(v)
    } else {
        Err(301)
    }
}

impl StackExec for RpnVm {
    fn eval_bytecode(&mut self, code: &Vec<i32>) -> Result<i32, i32> {
        let mut stack: Vec<i32> = Vec::new();
        let mut ip: usize = 0;
        let len: usize = code.len();

        while ip < len {
            let op: i32 = code[ip];
            ip += 1;

            if op == 1 {
                if ip >= len {
                    return Err(300);
                }
                let imm: i32 = code[ip];
                ip += 1;
                stack.push(imm);
            } else if op == 2 {
                let rhs: i32 = pop_operand(&mut stack)?;
                let lhs: i32 = pop_operand(&mut stack)?;
                stack.push(lhs + rhs);
            } else if op == 3 {
                let rhs: i32 = pop_operand(&mut stack)?;
                let lhs: i32 = pop_operand(&mut stack)?;
                stack.push(lhs - rhs);
            } else if op == 4 {
                let rhs: i32 = pop_operand(&mut stack)?;
                let lhs: i32 = pop_operand(&mut stack)?;
                stack.push(lhs * rhs);
            } else if op == 5 {
                let rhs: i32 = pop_operand(&mut stack)?;
                let lhs: i32 = pop_operand(&mut stack)?;
                if rhs == 0 {
                    return Err(302);
                }
                stack.push(lhs / rhs);
            } else if op == 6 {
                let top: i32 = pop_operand(&mut stack)?;
                stack.push(top);
                stack.push(top);
            } else {
                return Err(399);
            }

            let cur_depth: i32 = stack.len() as i32;
            self.record_step(cur_depth);
        }

        let final_val: i32 = pop_operand(&mut stack)?;
        if !stack.is_empty() {
            return Err(303);
        }
        self.last_result = final_val;
        Ok(final_val)
    }
}
