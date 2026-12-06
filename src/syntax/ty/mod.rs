//! Type parsing, generic monomorphization, and closure capture analysis for `rux::syntax`.

pub(in crate::syntax) mod async_liveness;
pub(in crate::syntax) mod async_prim;
pub(in crate::syntax) mod async_sm;
pub(in crate::syntax) mod closure;
mod closure_rewrite;
mod closure_scan;
mod dyn_call;
mod dyn_trait;
pub(in crate::syntax) mod generics;
mod mono_resolve;
mod parse_type;
pub(in crate::syntax) mod trait_bounds;
mod trait_parse;

pub(in crate::syntax) use parse_type::primitive_type_by_name;
pub(in crate::syntax) use trait_parse::extract_fn_trait_bound_srcs;
