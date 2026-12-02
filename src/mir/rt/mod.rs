//! Container & String MIR lowering runtime helpers (Vec, String, HashMap).

mod hashmap;
#[cfg(test)]
mod tests_map;
#[cfg(test)]
mod tests_vec;
mod vec_str;

pub(super) use hashmap::{
    map_layout_from_slot_and_ty, resolve_map_layout, HashMapBuilder, MapEmitOp, MapKeyInput,
    MapLayout,
};
pub(super) use vec_str::{MirEmitView, RtEmitOp, StrSource};
