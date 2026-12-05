//! Built-in Wave C2 `std` trait solving, auto-trait marker lattice,
//! method return-type inference, and `thread::spawn` / `catch_unwind` closure checks.
//!
//! Boundary invariant: depends solely on `super` (`trait_sys`), `super::super::diagnostic`,
//! and `crate::core`.

use super::super::diagnostic::SemaDiagnostic;
use super::{format_ty, resolve_type_by_name_str, NormalizedImpl};
use crate::core::cold_meta::{AssocBindingSpec, CaptureMode, ColdReprTarget};
use crate::core::ext_meta::StdTierMode;
use crate::core::pod_ast::AstTable;
use crate::core::{ExprId, Span, TypeId, TypeKind};

/// Marker trait kind evaluated by `std_traits` without importing `auto_traits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StdMarkerKind {
    Sized,
    Copy,
    Clone,
    Send,
    Sync,
}

impl StdMarkerKind {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Sized => "Sized",
            Self::Copy => "Copy",
            Self::Clone => "Clone",
            Self::Send => "Send",
            Self::Sync => "Sync",
        }
    }
}

/// Decision returned by `eval_std_marker_trait` so `auto_traits` handles recursive checks.
pub(super) enum StdMarkerDecision {
    Satisfied,
    Unsatisfied(String),
    CheckSame(TypeId),
    CheckSend(TypeId),
    CheckSync(TypeId),
    CheckSendAndSync(TypeId),
}

/// Canonical Wave C2 `std` type families recognized by `sema`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::sema) enum StdTypeKind {
    Box,
    Vec,
    String,
    Rc,
    Weak,
    Arc,
    Mutex,
    MutexGuard,
    RwLock,
    RwLockReadGuard,
    RwLockWriteGuard,
    Condvar,
    OnceLock,
    Barrier,
    Sender,
    Receiver,
    File,
    OpenOptions,
    BufReader,
    BufWriter,
    Command,
    Child,
    Output,
    ExitStatus,
    Stdio,
    JoinHandle,
    TcpListener,
    TcpStream,
    UdpSocket,
    SocketAddr,
    Ipv4Addr,
    Duration,
    Instant,
    SystemTime,
    IoError,
    ErrorKind,
    PanicInfo,
    LocalKey,
    IntoIter,
    Args,
    Lines,
    ReadDir,
}

/// Returns `true` when the crate is not explicitly marked `#![no_std]`.
#[inline]
pub(in crate::sema) fn is_std_rt_enabled(table: &AstTable) -> bool {
    table.cold.pools().ext.view().std_mode != Some(StdTierMode::NoStd)
}

/// Classifies a struct/enum symbol name into a Wave C2 `std` type family, if any.
pub(in crate::sema) fn classify_std_type_name(raw_name: &str) -> Option<StdTypeKind> {
    let short = raw_name.rsplit("::").next().unwrap_or(raw_name);
    let base = if let Some(rest) = short.strip_prefix("__") {
        rest.split('_').next().unwrap_or(short)
    } else if let Some((prefix, _)) = short.split_once("__") {
        prefix
    } else {
        short
    };
    match base {
        "Box" => Some(StdTypeKind::Box),
        "Vec" => Some(StdTypeKind::Vec),
        "String" => Some(StdTypeKind::String),
        "Rc" => Some(StdTypeKind::Rc),
        "Weak" => Some(StdTypeKind::Weak),
        "Arc" => Some(StdTypeKind::Arc),
        "Mutex" => Some(StdTypeKind::Mutex),
        "MutexGuard" => Some(StdTypeKind::MutexGuard),
        "RwLock" => Some(StdTypeKind::RwLock),
        "RwLockReadGuard" => Some(StdTypeKind::RwLockReadGuard),
        "RwLockWriteGuard" => Some(StdTypeKind::RwLockWriteGuard),
        "Condvar" => Some(StdTypeKind::Condvar),
        "OnceLock" => Some(StdTypeKind::OnceLock),
        "Barrier" => Some(StdTypeKind::Barrier),
        "Sender" => Some(StdTypeKind::Sender),
        "Receiver" => Some(StdTypeKind::Receiver),
        "File" => Some(StdTypeKind::File),
        "OpenOptions" => Some(StdTypeKind::OpenOptions),
        "BufReader" => Some(StdTypeKind::BufReader),
        "BufWriter" => Some(StdTypeKind::BufWriter),
        "Command" => Some(StdTypeKind::Command),
        "Child" => Some(StdTypeKind::Child),
        "Output" => Some(StdTypeKind::Output),
        "ExitStatus" => Some(StdTypeKind::ExitStatus),
        "Stdio" => Some(StdTypeKind::Stdio),
        "JoinHandle" => Some(StdTypeKind::JoinHandle),
        "TcpListener" => Some(StdTypeKind::TcpListener),
        "TcpStream" => Some(StdTypeKind::TcpStream),
        "UdpSocket" => Some(StdTypeKind::UdpSocket),
        "SocketAddr" => Some(StdTypeKind::SocketAddr),
        "Ipv4Addr" => Some(StdTypeKind::Ipv4Addr),
        "Duration" => Some(StdTypeKind::Duration),
        "Instant" => Some(StdTypeKind::Instant),
        "SystemTime" => Some(StdTypeKind::SystemTime),
        "Error" if raw_name.contains("io::") || short == "Error" => Some(StdTypeKind::IoError),
        "ErrorKind" => Some(StdTypeKind::ErrorKind),
        "PanicInfo" => Some(StdTypeKind::PanicInfo),
        "LocalKey" => Some(StdTypeKind::LocalKey),
        "IntoIter" => Some(StdTypeKind::IntoIter),
        "Args" => Some(StdTypeKind::Args),
        "Lines" => Some(StdTypeKind::Lines),
        "ReadDir" => Some(StdTypeKind::ReadDir),
        _ => None,
    }
}

fn classify_std_type(table: &AstTable, ty: TypeId) -> Option<(StdTypeKind, Option<usize>)> {
    if ty == TypeId::STRING {
        return Some((StdTypeKind::String, None));
    }
    match ty.classify() {
        TypeKind::Vec(_) => Some((StdTypeKind::Vec, None)),
        TypeKind::Struct(sidx) => {
            let sdef = table.structs.get(sidx)?;
            let kind = classify_std_type_name(table.symbols.resolve(sdef.name))?;
            Some((kind, Some(sidx)))
        }
        TypeKind::Enum(eidx) => {
            let edef = table.enums.get(eidx)?;
            let kind = classify_std_type_name(table.symbols.resolve(edef.name))?;
            Some((kind, None))
        }
        _ => None,
    }
}

/// Extracts the inner element type `T` from a generic `std` wrapper struct (`Box<T>`, `Arc<T>`, etc.).
pub(in crate::sema) fn extract_std_wrapper_inner_ty(
    table: &AstTable,
    ty: TypeId,
    sidx_opt: Option<usize>,
) -> Option<TypeId> {
    if let TypeKind::Vec(elem) = ty.classify() {
        return Some(elem);
    }
    let sidx = sidx_opt?;
    let sdef = table.structs.get(sidx)?;
    for f in &sdef.fields {
        let fname = table.symbols.resolve(f.name);
        if matches!(fname, "val" | "data" | "value" | "inner" | "reader" | "writer") {
            if let Some((pointee, _)) = f.ty.strip_one_raw_ptr() {
                if !matches!(pointee, TypeId::U8 | TypeId::UNIT | TypeId::UNKNOWN) {
                    return Some(pointee);
                }
            }
            if !matches!(f.ty, TypeId::UNKNOWN | TypeId::U64 | TypeId::USIZE) && !f.ty.is_atomic() {
                return Some(f.ty);
            }
        }
    }
    for f in &sdef.fields {
        if let Some((pointee, _)) = f.ty.strip_one_raw_ptr() {
            if !matches!(pointee, TypeId::U8 | TypeId::UNIT | TypeId::UNKNOWN) {
                return Some(pointee);
            }
        }
    }
    let sname = table.symbols.resolve(sdef.name);
    let short = sname.rsplit("::").next().unwrap_or(sname);
    if let Some(rest) = short.strip_prefix("__") {
        if let Some((_, suffix)) = rest.split_once('_') {
            let resolved = resolve_type_by_name_str(table, suffix);
            if resolved != TypeId::UNKNOWN {
                return Some(resolved);
            }
        }
    }
    None
}

/// Evaluates core marker traits (`Sized`, `Copy`, `Clone`, `Send`, `Sync`) for Wave C2 `std` types.
pub(super) fn eval_std_marker_trait(
    table: &AstTable,
    kind: StdMarkerKind,
    ty: TypeId,
) -> Option<StdMarkerDecision> {
    if !is_std_rt_enabled(table) {
        return None;
    }
    let (std_kind, sidx_opt) = classify_std_type(table, ty)?;
    if let Some(sidx) = sidx_opt {
        if std_kind == StdTypeKind::IoError
            && table.cold.repr(ColdReprTarget::Struct(sidx)).packed.is_some()
        {
            return None;
        }
    }
    let label = format_ty(table, ty);
    let inner = extract_std_wrapper_inner_ty(table, ty, sidx_opt);

    let outcome = match std_kind {
        StdTypeKind::Box | StdTypeKind::JoinHandle | StdTypeKind::BufReader | StdTypeKind::BufWriter => {
            match kind {
                StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
                StdMarkerKind::Copy => {
                    StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
                }
                StdMarkerKind::Clone if std_kind != StdTypeKind::Box => {
                    StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Clone`", label))
                }
                StdMarkerKind::Clone | StdMarkerKind::Send | StdMarkerKind::Sync => {
                    inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSame)
                }
            }
        }
        StdTypeKind::Arc => match kind {
            StdMarkerKind::Sized | StdMarkerKind::Clone => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            StdMarkerKind::Send | StdMarkerKind::Sync => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSendAndSync)
            }
        },
        StdTypeKind::Rc => match kind {
            StdMarkerKind::Sized | StdMarkerKind::Clone => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            StdMarkerKind::Send | StdMarkerKind::Sync => StdMarkerDecision::Unsatisfied(format!(
                "`{}` cannot be sent or shared between threads safely (`!{}`)",
                label,
                kind.as_str()
            )),
        },
        StdTypeKind::Weak => {
            let is_rc_weak = sidx_opt
                .and_then(|s| table.structs.get(s))
                .is_some_and(|sd| table.symbols.resolve(sd.name).contains("rc::"));
            match kind {
                StdMarkerKind::Sized | StdMarkerKind::Clone => StdMarkerDecision::Satisfied,
                StdMarkerKind::Copy => {
                    StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
                }
                StdMarkerKind::Send | StdMarkerKind::Sync => {
                    if is_rc_weak {
                        StdMarkerDecision::Unsatisfied(format!(
                            "`{}` cannot be sent or shared between threads safely (`!{}`)",
                            label,
                            kind.as_str()
                        ))
                    } else {
                        inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSendAndSync)
                    }
                }
            }
        }
        StdTypeKind::Mutex => match kind {
            StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy | StdMarkerKind::Clone => StdMarkerDecision::Unsatisfied(format!(
                "`{}` does not implement `{}`",
                label,
                kind.as_str()
            )),
            StdMarkerKind::Send | StdMarkerKind::Sync => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSend)
            }
        },
        StdTypeKind::RwLock | StdTypeKind::OnceLock => match kind {
            StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            StdMarkerKind::Clone if std_kind == StdTypeKind::OnceLock => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSame)
            }
            StdMarkerKind::Clone => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Clone`", label))
            }
            StdMarkerKind::Send => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSend)
            }
            StdMarkerKind::Sync => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSendAndSync)
            }
        },
        StdTypeKind::MutexGuard | StdTypeKind::RwLockReadGuard | StdTypeKind::RwLockWriteGuard => {
            match kind {
                StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
                StdMarkerKind::Copy | StdMarkerKind::Clone => StdMarkerDecision::Unsatisfied(format!(
                    "`{}` does not implement `{}`",
                    label,
                    kind.as_str()
                )),
                StdMarkerKind::Send => StdMarkerDecision::Unsatisfied(format!(
                    "`{}` cannot be sent across threads safely (`!Send`)",
                    label
                )),
                StdMarkerKind::Sync => {
                    inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSync)
                }
            }
        }
        StdTypeKind::LocalKey => match kind {
            StdMarkerKind::Sized | StdMarkerKind::Sync => StdMarkerDecision::Satisfied,
            _ => StdMarkerDecision::Unsatisfied(format!(
                "`{}` does not implement `{}`",
                label,
                kind.as_str()
            )),
        },
        StdTypeKind::Sender => match kind {
            StdMarkerKind::Sized | StdMarkerKind::Clone => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            StdMarkerKind::Send | StdMarkerKind::Sync => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSend)
            }
        },
        StdTypeKind::Receiver => match kind {
            StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy | StdMarkerKind::Clone => StdMarkerDecision::Unsatisfied(format!(
                "`{}` does not implement `{}`",
                label,
                kind.as_str()
            )),
            StdMarkerKind::Send => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSend)
            }
            StdMarkerKind::Sync => StdMarkerDecision::Unsatisfied(format!(
                "`{}` cannot be shared between threads safely (`!Sync`)",
                label
            )),
        },
        StdTypeKind::Duration
        | StdTypeKind::Instant
        | StdTypeKind::SystemTime
        | StdTypeKind::ExitStatus
        | StdTypeKind::SocketAddr
        | StdTypeKind::Ipv4Addr
        | StdTypeKind::ErrorKind => StdMarkerDecision::Satisfied,
        StdTypeKind::OpenOptions | StdTypeKind::Output => match kind {
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            _ => StdMarkerDecision::Satisfied,
        },
        StdTypeKind::File
        | StdTypeKind::Command
        | StdTypeKind::Child
        | StdTypeKind::Stdio
        | StdTypeKind::Condvar
        | StdTypeKind::Barrier
        | StdTypeKind::TcpListener
        | StdTypeKind::TcpStream
        | StdTypeKind::UdpSocket
        | StdTypeKind::IoError
        | StdTypeKind::PanicInfo => match kind {
            StdMarkerKind::Sized | StdMarkerKind::Send | StdMarkerKind::Sync => {
                StdMarkerDecision::Satisfied
            }
            StdMarkerKind::Copy | StdMarkerKind::Clone => StdMarkerDecision::Unsatisfied(format!(
                "`{}` does not implement `{}`",
                label,
                kind.as_str()
            )),
        },
        StdTypeKind::String if sidx_opt.is_some() => match kind {
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            _ => StdMarkerDecision::Satisfied,
        },
        StdTypeKind::Vec if sidx_opt.is_some() => match kind {
            StdMarkerKind::Sized => StdMarkerDecision::Satisfied,
            StdMarkerKind::Copy => {
                StdMarkerDecision::Unsatisfied(format!("`{}` does not implement `Copy`", label))
            }
            StdMarkerKind::Clone | StdMarkerKind::Send | StdMarkerKind::Sync => {
                inner.map_or(StdMarkerDecision::Satisfied, StdMarkerDecision::CheckSame)
            }
        },
        StdTypeKind::Vec | StdTypeKind::String | StdTypeKind::IntoIter | StdTypeKind::Args | StdTypeKind::Lines | StdTypeKind::ReadDir => {
            return None;
        }
    };
    Some(outcome)
}

/// Outcome returned by built-in Wave C2 `std` trait resolution.
pub(super) enum StdTraitOutcome {
    Proven,
    Failed(String),
    CheckInner(TypeId),
}

/// Evaluates built-in `Display`, `Debug`, `Error`, `Iterator`, `Drop`, `PartialEq`, `Eq`,
/// `PartialOrd`, `Ord`, `Hash`, and `Default` obligations for Wave C2 `std` types.
pub(super) fn check_std_trait_goal(
    table: &AstTable,
    impls: &[NormalizedImpl<'_>],
    target_ty: TypeId,
    canon_trait: &str,
    assoc_bindings: &[AssocBindingSpec],
) -> Option<StdTraitOutcome> {
    if !is_std_rt_enabled(table) {
        return None;
    }

    if canon_trait == "Drop" {
        let (std_kind, _) = classify_std_type(table, target_ty)?;
        if super::impl_list_has_drop(table, impls, target_ty) {
            return Some(StdTraitOutcome::Proven);
        }
        let has_drop = matches!(
            std_kind,
            StdTypeKind::Box
                | StdTypeKind::Vec
                | StdTypeKind::String
                | StdTypeKind::Rc
                | StdTypeKind::Weak
                | StdTypeKind::Arc
                | StdTypeKind::Mutex
                | StdTypeKind::MutexGuard
                | StdTypeKind::RwLock
                | StdTypeKind::RwLockReadGuard
                | StdTypeKind::RwLockWriteGuard
                | StdTypeKind::OnceLock
                | StdTypeKind::File
                | StdTypeKind::BufReader
                | StdTypeKind::BufWriter
                | StdTypeKind::Child
                | StdTypeKind::JoinHandle
                | StdTypeKind::TcpListener
                | StdTypeKind::TcpStream
                | StdTypeKind::UdpSocket
                | StdTypeKind::Sender
                | StdTypeKind::Receiver
        );
        return has_drop.then_some(StdTraitOutcome::Proven);
    }

    if canon_trait == "Error" {
        let (std_kind, _) = classify_std_type(table, target_ty)?;
        if std_kind == StdTypeKind::IoError {
            return Some(StdTraitOutcome::Proven);
        }
        return None;
    }

    if canon_trait == "Iterator" {
        let (std_kind, sidx_opt) = classify_std_type(table, target_ty)?;
        let item_ty = match std_kind {
            StdTypeKind::Vec | StdTypeKind::IntoIter => {
                extract_std_wrapper_inner_ty(table, target_ty, sidx_opt).unwrap_or(TypeId::UNKNOWN)
            }
            StdTypeKind::Args | StdTypeKind::Lines => TypeId::STRING,
            StdTypeKind::ReadDir => TypeId::UNKNOWN,
            _ => return None,
        };
        for ab in assoc_bindings {
            if table.symbols.resolve(ab.name) == "Item"
                && ab.ty != item_ty
                && !matches!(ab.ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
                && !matches!(item_ty, TypeId::UNKNOWN | TypeId::GENERIC_T)
            {
                return Some(StdTraitOutcome::Failed(format!(
                    "expected `Iterator::Item = {}`, found `{}`",
                    format_ty(table, ab.ty),
                    format_ty(table, item_ty)
                )));
            }
        }
        return Some(StdTraitOutcome::Proven);
    }

    if !assoc_bindings.is_empty()
        || !matches!(
            canon_trait,
            "PartialEq" | "Eq" | "PartialOrd" | "Ord" | "Default" | "Debug" | "Display" | "Hash"
        )
    {
        return None;
    }

    let (std_kind, sidx_opt) = classify_std_type(table, target_ty)?;
    if matches!(std_kind, StdTypeKind::Vec | StdTypeKind::String) && sidx_opt.is_none() {
        return None;
    }
    let inner = extract_std_wrapper_inner_ty(table, target_ty, sidx_opt);
    let label = format_ty(table, target_ty);

    match std_kind {
        StdTypeKind::String => Some(StdTraitOutcome::Proven),
        StdTypeKind::Vec => {
            if canon_trait == "Default" {
                Some(StdTraitOutcome::Proven)
            } else if canon_trait == "Display" {
                Some(StdTraitOutcome::Failed(
                    "`Vec<T>` does not implement `Display`".to_string(),
                ))
            } else if let Some(it) = inner {
                Some(StdTraitOutcome::CheckInner(it))
            } else {
                Some(StdTraitOutcome::Proven)
            }
        }
        StdTypeKind::Box | StdTypeKind::Arc | StdTypeKind::Rc => {
            if canon_trait == "Default" && std_kind != StdTypeKind::Box {
                return Some(inner.map_or(StdTraitOutcome::Proven, StdTraitOutcome::CheckInner));
            }
            Some(inner.map_or(StdTraitOutcome::Proven, StdTraitOutcome::CheckInner))
        }
        StdTypeKind::Mutex | StdTypeKind::RwLock | StdTypeKind::OnceLock | StdTypeKind::BufReader | StdTypeKind::BufWriter => {
            match canon_trait {
                "Debug" => Some(inner.map_or(StdTraitOutcome::Proven, StdTraitOutcome::CheckInner)),
                "Default" if matches!(std_kind, StdTypeKind::Mutex | StdTypeKind::RwLock | StdTypeKind::OnceLock) => {
                    if std_kind == StdTypeKind::OnceLock {
                        Some(StdTraitOutcome::Proven)
                    } else {
                        Some(inner.map_or(StdTraitOutcome::Proven, StdTraitOutcome::CheckInner))
                    }
                }
                _ => Some(StdTraitOutcome::Failed(format!(
                    "`{}` does not implement `{}`",
                    label, canon_trait
                ))),
            }
        }
        StdTypeKind::Duration
        | StdTypeKind::Instant
        | StdTypeKind::SystemTime
        | StdTypeKind::SocketAddr
        | StdTypeKind::Ipv4Addr
        | StdTypeKind::ExitStatus
        | StdTypeKind::ErrorKind => {
            let ok = match canon_trait {
                "Display" => matches!(
                    std_kind,
                    StdTypeKind::SocketAddr | StdTypeKind::Ipv4Addr | StdTypeKind::ExitStatus
                ),
                "Default" => matches!(std_kind, StdTypeKind::Duration | StdTypeKind::Ipv4Addr),
                _ => true,
            };
            Some(if ok {
                StdTraitOutcome::Proven
            } else {
                StdTraitOutcome::Failed(format!("`{}` does not implement `{}`", label, canon_trait))
            })
        }
        StdTypeKind::IoError | StdTypeKind::PanicInfo => {
            let ok = matches!(canon_trait, "Debug" | "Display");
            Some(if ok {
                StdTraitOutcome::Proven
            } else {
                StdTraitOutcome::Failed(format!("`{}` does not implement `{}`", label, canon_trait))
            })
        }
        StdTypeKind::File
        | StdTypeKind::OpenOptions
        | StdTypeKind::Command
        | StdTypeKind::Child
        | StdTypeKind::Output
        | StdTypeKind::Stdio
        | StdTypeKind::JoinHandle
        | StdTypeKind::Condvar
        | StdTypeKind::Barrier
        | StdTypeKind::TcpListener
        | StdTypeKind::TcpStream
        | StdTypeKind::UdpSocket
        | StdTypeKind::MutexGuard
        | StdTypeKind::RwLockReadGuard
        | StdTypeKind::RwLockWriteGuard
        | StdTypeKind::Weak
        | StdTypeKind::Sender
        | StdTypeKind::Receiver
        | StdTypeKind::LocalKey
        | StdTypeKind::IntoIter
        | StdTypeKind::Args
        | StdTypeKind::Lines
        | StdTypeKind::ReadDir => {
            let ok = canon_trait == "Debug"
                || (canon_trait == "Default"
                    && matches!(std_kind, StdTypeKind::Condvar | StdTypeKind::OpenOptions))
                || (matches!(canon_trait, "PartialEq" | "Eq")
                    && matches!(std_kind, StdTypeKind::Output));
            Some(if ok {
                StdTraitOutcome::Proven
            } else {
                StdTraitOutcome::Failed(format!("`{}` does not implement `{}`", label, canon_trait))
            })
        }
    }
}

/// Validates closure/callable `FnOnce` and `Send + 'static` bounds on `std::thread::spawn`
/// and `std::panic::catch_unwind` call sites.
pub(in crate::sema) fn verify_std_closure_call_bounds_with(
    table: &AstTable,
    cname: &str,
    arg_tys: &[Option<TypeId>],
    call_span: Span,
    check_send: &mut dyn FnMut(TypeId) -> Result<(), String>,
    diags: &mut Vec<SemaDiagnostic>,
) {
    if !is_std_rt_enabled(table) {
        return;
    }
    let short = strip_std_fn_path(cname);
    let is_spawn = short == "thread::spawn" || cname == "std::thread::spawn";
    let is_catch = short == "panic::catch_unwind"
        || cname == "std::panic::catch_unwind"
        || cname == "catch_unwind";
    if !is_spawn && !is_catch {
        return;
    }
    let Some(Some(arg_ty)) = arg_tys.first().copied() else {
        return;
    };
    if arg_tys.len() >= 2 && matches!(arg_ty, TypeId::USIZE) {
        return;
    }
    if matches!(arg_ty, TypeId::UNKNOWN | TypeId::GENERIC_T | TypeId::NEVER) {
        return;
    }

    if let Some(cidx) = arg_ty.closure_idx() {
        if let Some(cmeta) = table.cold.closure_meta(cidx) {
            if !cmeta.param_types.is_empty() {
                diags.push(
                    SemaDiagnostic::error(
                        "E0277",
                        format!(
                            "Expected a `FnOnce()` closure taking 0 arguments for `{}`, found {} parameter(s)",
                            cname,
                            cmeta.param_types.len()
                        ),
                        call_span,
                    )
                    .with_help(Some("pass a zero-argument closure `|| ...`".to_string())),
                );
            }
            if is_spawn {
                for cap in &cmeta.captures {
                    if matches!(cap.mode, CaptureMode::ByRef | CaptureMode::ByMutRef) {
                        let vname = table.symbols.resolve(cap.name);
                        diags.push(
                            SemaDiagnostic::error(
                                "E0597",
                                format!(
                                    "Closure may outlive the current function, but it borrows `{}`, which is owned by the current function (`'static` required for `{}`)",
                                    vname, cname
                                ),
                                call_span,
                            )
                            .with_help(Some(format!("use `move || ...` so the closure takes ownership of `{}`", vname))),
                        );
                    } else if cap.ty.is_explicit_ref()
                        && !matches!(cap.ty, TypeId::STR | TypeId::BYTES)
                    {
                        diags.push(
                            SemaDiagnostic::error(
                                "E0277",
                                format!(
                                    "Captured reference `{}` of type `{}` does not fulfill `'static` requirement for `{}`",
                                    table.symbols.resolve(cap.name),
                                    format_ty(table, cap.ty),
                                    cname
                                ),
                                call_span,
                            )
                            .with_help(Some("pass owned or `'static` data into `thread::spawn`".to_string())),
                        );
                    }
                }
            }
        }
    } else if let Some(sig_idx) = arg_ty.fn_ptr_idx() {
        if let Some(sig) = table.cold.fn_ptr_sig(sig_idx) {
            if !sig.param_types.is_empty() {
                diags.push(SemaDiagnostic::error(
                    "E0277",
                    format!(
                        "Expected a `FnOnce()` function taking 0 arguments for `{}`, found {} parameter(s)",
                        cname,
                        sig.param_types.len()
                    ),
                    call_span,
                ));
            }
        }
    } else {
        diags.push(
            SemaDiagnostic::error(
                "E0277",
                format!(
                    "The trait bound `{}: FnOnce()` is not satisfied for `{}`",
                    format_ty(table, arg_ty),
                    cname
                ),
                call_span,
            )
            .with_help(Some("pass a closure `|| { ... }` or function pointer `fn()`".to_string())),
        );
        return;
    }

    if is_spawn {
        if let Err(reason) = check_send(arg_ty) {
            diags.push(
                SemaDiagnostic::error(
                    "E0277",
                    format!(
                        "The trait bound `{}: Send` is not satisfied in `{}`",
                        format_ty(table, arg_ty),
                        cname
                    ),
                    call_span,
                )
                .with_help(Some(reason)),
            );
        }
    }
}

#[inline]
fn strip_std_fn_path(cname: &str) -> &str {
    cname
        .strip_prefix("std::")
        .or_else(|| cname.strip_prefix("core::"))
        .or_else(|| cname.strip_prefix("alloc::"))
        .unwrap_or(cname)
}

#[inline]
fn strip_std_submod(short: &str) -> &str {
    for pfx in [
        "boxed::", "sync::", "rc::", "fs::", "io::", "env::", "process::", "thread::",
        "panic::", "net::", "time::", "vec::", "string::",
    ] {
        if let Some(rest) = short.strip_prefix(pfx) {
            return rest;
        }
    }
    short
}

/// Returns `true` when `cname` is a Wave C2 `std` method or runtime intrinsic recognized by `sema`.
pub(in crate::sema) fn is_std_builtin_callee(cname: &str) -> bool {
    let short = strip_std_fn_path(cname);
    let canon = strip_std_submod(short);
    let raw_prefix = canon.split("::").next().unwrap_or(canon);
    let prefix = raw_prefix.split("__").next().unwrap_or(raw_prefix);
    if matches!(
        canon,
        "Vec::capacity"
            | "Vec::is_empty"
            | "Vec::as_ptr"
            | "Vec::as_mut_ptr"
            | "Array::as_ptr"
            | "Array::as_mut_ptr"
            | "String::capacity"
            | "String::is_empty"
            | "String::with_capacity"
            | "String::as_ptr"
            | "str::as_ptr"
            | "str::as_mut_ptr"
    ) {
        return true;
    }
    if matches!(
        prefix,
        "Box"
            | "Rc"
            | "Weak"
            | "Arc"
            | "Mutex"
            | "MutexGuard"
            | "RwLock"
            | "RwLockReadGuard"
            | "RwLockWriteGuard"
            | "Condvar"
            | "OnceLock"
            | "Barrier"
            | "Sender"
            | "Receiver"
            | "File"
            | "OpenOptions"
            | "BufReader"
            | "BufWriter"
            | "Command"
            | "Child"
            | "Output"
            | "ExitStatus"
            | "Stdio"
            | "JoinHandle"
            | "TcpListener"
            | "TcpStream"
            | "UdpSocket"
            | "SocketAddr"
            | "Ipv4Addr"
            | "Duration"
            | "Instant"
            | "SystemTime"
            | "LocalKey"
    ) {
        return true;
    }
    matches!(
        short,
        "sync::mpsc::channel"
            | "mpsc::channel"
            | "fs::read_dir"
            | "fs::metadata"
            | "fs::create_dir_all"
            | "fs::remove_file"
            | "fs::remove_dir_all"
            | "io::stdin"
            | "io::stdout"
            | "io::stderr"
            | "env::vars"
            | "env::var"
            | "env::set_var"
            | "env::current_dir"
            | "env::temp_dir"
            | "env::current_exe"
            | "process::abort"
            | "thread::spawn"
            | "thread::sleep"
            | "thread::yield_now"
            | "thread::current"
            | "panic::catch_unwind"
            | "panic::panic_any"
            | "catch_unwind"
            | "mem::drop"
            | "drop"
            | "alloc::alloc"
            | "alloc::alloc_zeroed"
            | "alloc::realloc"
            | "alloc::dealloc"
            | "__rux_panic_msg"
            | "__rux_eprint"
            | "__rux_write_fmt"
            | "__rux_env_args"
    )
}

fn find_struct_ty(table: &AstTable, name: &str) -> Option<TypeId> {
    table
        .structs
        .iter()
        .position(|s| {
            let sn = table.symbols.resolve(s.name);
            sn == name || sn.rsplit("::").next() == Some(name)
        })
        .map(|i| TypeId::struct_type(i as u32))
}

fn find_enum_ty(table: &AstTable, name: &str) -> Option<TypeId> {
    table
        .enums
        .iter()
        .position(|e| table.symbols.resolve(e.name) == name)
        .map(|i| TypeId::enum_type(i as u32))
}

/// Infers return types for Wave C2 `std` method calls and runtime intrinsics.
pub(in crate::sema) fn infer_std_call_ty(
    table: &AstTable,
    cname: &str,
    args: &[ExprId],
    infer_arg: &mut dyn FnMut(ExprId) -> Option<TypeId>,
) -> Option<Option<TypeId>> {
    if !is_std_rt_enabled(table) {
        return None;
    }
    let short = strip_std_fn_path(cname);
    let raw_canon = strip_std_submod(short);
    let canon_owned = raw_canon
        .split_once("::")
        .and_then(|(p, m)| p.split_once("__").map(|(b, _)| format!("{}::{}", b, m)));
    let canon = canon_owned.as_deref().unwrap_or(raw_canon);
    let res = match canon {
        "__rux_rt_alloc"
        | "__rux_rt_alloc_zeroed"
        | "__rux_rt_realloc"
        | "__rux_rt_tls_get"
        | "__rux_tls_get"
        | "LocalKey::get_ptr"
        | "alloc::alloc"
        | "alloc::alloc_zeroed"
        | "alloc::realloc"
        | "Box::as_mut_ptr" => Some(TypeId::raw_ptr_of(TypeId::U8, true)),
        "Box::as_ptr" | "String::as_ptr" | "str::as_ptr" => {
            Some(TypeId::raw_ptr_of(TypeId::U8, false))
        }
        "str::as_mut_ptr" => Some(TypeId::raw_ptr_of(TypeId::U8, true)),
        "Vec::as_ptr" | "Vec::as_mut_ptr" | "Array::as_ptr" | "Array::as_mut_ptr" => {
            let is_mut = canon.ends_with("as_mut_ptr");
            let elem = args
                .first()
                .and_then(|&a| infer_arg(a))
                .map(|t| match t.strip_ref().classify() {
                    TypeKind::Vec(e) | TypeKind::Array(e, _) => e,
                    TypeKind::ArrayI32(_) => TypeId::I32,
                    _ => TypeId::U8,
                })
                .unwrap_or(TypeId::U8);
            Some(TypeId::raw_ptr_of(elem, is_mut))
        }
        "__rux_rt_dealloc"
        | "__rux_rt_unwind_pop"
        | "__rux_eprint"
        | "alloc::dealloc"
        | "mem::drop"
        | "drop"
        | "Box::drop"
        | "Arc::drop"
        | "Rc::drop"
        | "Condvar::notify_one"
        | "Condvar::notify_all"
        | "thread::sleep"
        | "thread::yield_now" => Some(TypeId::UNIT),
        "__rux_rt_panic_abort"
        | "__rux_rt_unwind_raise"
        | "__rux_panic_msg"
        | "process::abort" => Some(TypeId::NEVER),
        "__rux_rt_catch_unwind"
        | "__rux_rt_unwind_push"
        | "Arc::strong_count"
        | "Rc::strong_count"
        | "Vec::capacity"
        | "String::capacity" => Some(TypeId::USIZE),
        "Vec::is_empty" | "String::is_empty" | "Mutex::is_poisoned" => Some(TypeId::BOOL),
        "String::with_capacity" => Some(TypeId::STRING),
        "Box::new" | "Box::from_raw" => find_struct_ty(table, "Box").or_else(|| {
            args.first()
                .and_then(|&a| infer_arg(a))
                .map(|t| TypeId::raw_ptr_of(t, true))
        }),
        "Box::into_raw" => args.first().and_then(|&a| infer_arg(a)).map(|t| {
            if t.is_raw_ptr() {
                t
            } else {
                TypeId::raw_ptr_of(TypeId::UNKNOWN, true)
            }
        }),
        "Arc::new" | "Arc::clone" => {
            find_struct_ty(table, "Arc").or_else(|| args.first().and_then(|&a| infer_arg(a)))
        }
        "Arc::downgrade" => find_struct_ty(table, "Weak"),
        "Weak::upgrade" | "OnceLock::get" | "Duration::checked_add" => find_enum_ty(table, "Option"),
        "Rc::new" | "Rc::clone" => {
            find_struct_ty(table, "Rc").or_else(|| args.first().and_then(|&a| infer_arg(a)))
        }
        "Mutex::new" => find_struct_ty(table, "Mutex"),
        "RwLock::new" => find_struct_ty(table, "RwLock"),
        "Condvar::new" => find_struct_ty(table, "Condvar"),
        "OnceLock::new" => find_struct_ty(table, "OnceLock"),
        "File::options" | "OpenOptions::new" => find_struct_ty(table, "OpenOptions"),
        "OpenOptions::read"
        | "OpenOptions::write"
        | "OpenOptions::create"
        | "OpenOptions::truncate"
        | "OpenOptions::append"
        | "OpenOptions::create_new" => args.first().and_then(|&a| infer_arg(a)).or_else(|| find_struct_ty(table, "OpenOptions")),
        "BufReader::new" | "BufReader::with_capacity" => find_struct_ty(table, "BufReader"),
        "BufWriter::new" | "BufWriter::with_capacity" => find_struct_ty(table, "BufWriter"),
        "Command::new"
        | "Command::arg"
        | "Command::args"
        | "Command::env"
        | "Command::current_dir"
        | "Command::stdout"
        | "Command::stderr"
        | "Command::stdin" => find_struct_ty(table, "Command"),
        "thread::spawn" => {
            let ret_ty = args.first().and_then(|&a| infer_arg(a)).and_then(|t| {
                if let Some(cidx) = t.closure_idx() {
                    table.cold.closure_meta(cidx).map(|m| m.return_ty)
                } else if let Some(sidx) = t.fn_ptr_idx() {
                    table.cold.fn_ptr_sig(sidx).map(|s| s.return_ty)
                } else {
                    None
                }
            });
            ret_ty
                .and_then(|rt| {
                    table
                        .structs
                        .iter()
                        .position(|s| {
                            table.symbols.resolve(s.name).starts_with("JoinHandle__")
                                && s.fields
                                    .get(1)
                                    .and_then(|f| f.ty.strip_one_raw_ptr())
                                    .is_some_and(|(inner, _)| inner == rt)
                        })
                        .map(|i| TypeId::struct_type(i as u32))
                })
                .or_else(|| find_struct_ty(table, "JoinHandle"))
        }
        "JoinHandle::thread" => find_struct_ty(table, "Thread"),
        "Duration::from_secs"
        | "Duration::from_millis"
        | "Duration::from_micros"
        | "Duration::from_nanos"
        | "Duration::new"
        | "Duration::saturating_sub"
        | "Instant::elapsed"
        | "Instant::duration_since" => find_struct_ty(table, "Duration"),
        "Duration::as_secs"
        | "Duration::as_millis"
        | "Duration::as_micros"
        | "Duration::as_nanos" => Some(TypeId::U64),
        "Duration::as_secs_f64" => Some(TypeId::F64),
        "Instant::now" => find_struct_ty(table, "Instant"),
        "SystemTime::now" => find_struct_ty(table, "SystemTime"),
        "catch_unwind"
        | "__rux_write_fmt"
        | "File::open"
        | "File::create"
        | "File::read_raw"
        | "File::write_raw"
        | "File::metadata"
        | "OpenOptions::open"
        | "BufReader::read_line"
        | "BufWriter::flush"
        | "BufWriter::write_all"
        | "Command::output"
        | "Command::status"
        | "Command::spawn"
        | "JoinHandle::join"
        | "Mutex::lock"
        | "RwLock::read"
        | "RwLock::write"
        | "Condvar::wait"
        | "OnceLock::set"
        | "TcpListener::bind"
        | "TcpListener::accept"
        | "TcpListener::local_addr"
        | "TcpStream::connect"
        | "TcpStream::read"
        | "TcpStream::write"
        | "TcpStream::local_addr"
        | "TcpStream::peer_addr"
        | "TcpStream::shutdown"
        | "UdpSocket::bind"
        | "UdpSocket::send_to"
        | "UdpSocket::recv_from"
        | "UdpSocket::local_addr"
        | "SystemTime::duration_since" => find_enum_ty(table, "Result"),
        _ => return None,
    };
    Some(res)
}
