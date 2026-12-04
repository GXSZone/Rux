//! Auxiliary MIR lowering extensions (Wave D2 debug source mapping & Wave D3 test harness).

pub mod closure_mut;
pub mod debug_map;
pub(in crate::mir::lower) mod match_ext;
pub mod test_harness;
