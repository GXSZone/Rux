//! # DP1 `core::rmeta` — Frozen `.rmeta` (`RUXM01`) & Cross-Crate Contracts
//!
//! Defines the compact `64 B` binary header, Strict Version Hash (`SVH`), deterministic
//! symbol mangling, `CrateMetadataBlob` export views, and wire codecs shared across
//! `service`, `syntax`, `sema`, `mir`, and `link`.

use crate::core::cold_meta::{
    abi_from_u8, read_borrow_opt, write_borrow_opt, AstColdMeta, BinR, BinW, InlineHint,
};
use crate::core::ext_meta::{ExternAbi, ExternLinkLib, LinkLibKind};
use crate::core::hash::fnv1a_64;
use crate::core::pod_ast::{
    ConstDef, EnumDef, EnumVariantDef, FnAttrFlags, FunctionDef, ImportDecl, StructDef, TraitDef,
    TraitImplDef,
};
use crate::core::{BorrowKind, StructFieldDef, SymbolId, TypeId};

pub const RUXM01_MAGIC: [u8; 8] = *b"RUXM01\0\0";
pub const RUXM01_VERSION: u32 = 1;
pub const RMETA_FLAG_NO_STD: u8 = 1 << 0;
pub const RMETA_FLAG_HAS_PROC_MACROS: u8 = 1 << 1;
pub const RMETA_FLAG_HAS_GENERICS: u8 = 1 << 2;
pub const RMETA_FLAG_HAS_EXTERN_LIBS: u8 = 1 << 3;

/// Compact `64 B` header at byte offset 0 of every `.rmeta` (`RUXM01`) artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct RmetaHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub target_id: u8,
    pub crate_type: u8,
    pub edition: u8,
    pub flags: u8,
    pub crate_svh: u64,
    pub crate_name_off: u32,
    pub crate_name_len: u32,
    pub exports_off: u32,
    pub exports_len: u32,
    pub ruxast_off: u32,
    pub ruxast_len: u32,
    pub cold_off: u32,
    pub cold_len: u32,
    pub header_checksum: u64,
}

const _: () = assert!(std::mem::size_of::<RmetaHeader>() == 64);

impl RmetaHeader {
    /// Computes FNV-1a 64-bit checksum across header bytes `0..56`.
    pub fn compute_checksum(&self) -> u64 {
        let raw = self.to_raw_array();
        fnv1a_64(&raw[..56])
    }

    fn to_raw_array(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12] = self.target_id;
        out[13] = self.crate_type;
        out[14] = self.edition;
        out[15] = self.flags;
        out[16..24].copy_from_slice(&self.crate_svh.to_le_bytes());
        out[24..28].copy_from_slice(&self.crate_name_off.to_le_bytes());
        out[28..32].copy_from_slice(&self.crate_name_len.to_le_bytes());
        out[32..36].copy_from_slice(&self.exports_off.to_le_bytes());
        out[36..40].copy_from_slice(&self.exports_len.to_le_bytes());
        out[40..44].copy_from_slice(&self.ruxast_off.to_le_bytes());
        out[44..48].copy_from_slice(&self.ruxast_len.to_le_bytes());
        out[48..52].copy_from_slice(&self.cold_off.to_le_bytes());
        out[52..56].copy_from_slice(&self.cold_len.to_le_bytes());
        out[56..64].copy_from_slice(&self.header_checksum.to_le_bytes());
        out
    }

    /// Serializes this header with finalized `header_checksum`.
    pub fn finalize_bytes(mut self) -> [u8; 64] {
        self.header_checksum = self.compute_checksum();
        self.to_raw_array()
    }

    /// Validates magic, version, checksum, and returns the parsed header.
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 64 {
            return Err("Truncated RUXM01 header (< 64 bytes)".into());
        }
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                raw[o],
                raw[o + 1],
                raw[o + 2],
                raw[o + 3],
                raw[o + 4],
                raw[o + 5],
                raw[o + 6],
                raw[o + 7],
            ])
        };
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        if magic != RUXM01_MAGIC {
            return Err("Invalid RUXM01 magic in .rmeta".into());
        }
        let version = u32_at(8);
        if version != RUXM01_VERSION {
            return Err(format!("Unsupported RUXM01 version {}", version));
        }
        let hdr = Self {
            magic,
            version,
            target_id: raw[12],
            crate_type: raw[13],
            edition: raw[14],
            flags: raw[15],
            crate_svh: u64_at(16),
            crate_name_off: u32_at(24),
            crate_name_len: u32_at(28),
            exports_off: u32_at(32),
            exports_len: u32_at(36),
            ruxast_off: u32_at(40),
            ruxast_len: u32_at(44),
            cold_off: u32_at(48),
            cold_len: u32_at(52),
            header_checksum: u64_at(56),
        };
        if hdr.compute_checksum() != hdr.header_checksum {
            return Err("RUXM01 header checksum mismatch".into());
        }
        Ok(hdr)
    }
}

/// Upstream crate dependency recorded inside `.rmeta` for `E0460` SVH verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternCrateRef {
    pub name: String,
    pub svh: u64,
}

/// Discriminator for exported crate items stored inside `.rmeta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExportItemKind {
    Function = 0,
    Struct = 1,
    Enum = 2,
    Union = 3,
    Trait = 4,
    TraitImpl = 5,
    Const = 6,
    Static = 7,
    ReExport = 8,
    ProcMacro = 9,
    MacroRules = 10,
}

impl ExportItemKind {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Function),
            1 => Ok(Self::Struct),
            2 => Ok(Self::Enum),
            3 => Ok(Self::Union),
            4 => Ok(Self::Trait),
            5 => Ok(Self::TraitImpl),
            6 => Ok(Self::Const),
            7 => Ok(Self::Static),
            8 => Ok(Self::ReExport),
            9 => Ok(Self::ProcMacro),
            10 => Ok(Self::MacroRules),
            _ => Err(format!("Unknown ExportItemKind tag {}", v)),
        }
    }
}

/// Exported item descriptor linking an upstream crate index to its mangled symbol name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateExportEntry {
    pub kind: ExportItemKind,
    pub item_idx: u32,
    pub name_sym: SymbolId,
    pub link_name: String,
    pub abi: ExternAbi,
    pub inline_hint: InlineHint,
    pub is_generic: bool,
    pub sig_hash: u64,
}

/// Exported `#[macro_export] macro_rules!` source payload shipped in `.rmeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedMacroRule {
    pub name: String,
    pub raw_source: String,
}

/// Full decoded representation of an upstream `.rmeta` (`RUXM01`) metadata artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateMetadataBlob {
    pub header: RmetaHeader,
    pub crate_name: String,
    pub deps: Vec<ExternCrateRef>,
    pub link_libs: Vec<ExternLinkLib>,
    pub symbols: Vec<String>,
    pub exports: Vec<CrateExportEntry>,
    pub functions: Vec<FunctionDef>,
    pub fn_attrs: Vec<FnAttrFlags>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub traits: Vec<TraitDef>,
    pub trait_impls: Vec<TraitImplDef>,
    pub constants: Vec<ConstDef>,
    pub imports: Vec<ImportDecl>,
    pub macro_rules: Vec<ExportedMacroRule>,
    pub fn_param_borrows: Vec<Vec<Option<BorrowKind>>>,
    pub fn_param_muts: Vec<Vec<bool>>,
    pub fn_ret_borrows: Vec<Option<BorrowKind>>,
    pub struct_has_drop: Vec<bool>,
    pub struct_field_borrows: Vec<Vec<Option<BorrowKind>>>,
    pub ruxast_bytes: Vec<u8>,
    pub cold_bytes: Vec<u8>,
    pub type_arena: Vec<(u8, u32, u32)>,
}

impl CrateMetadataBlob {
    /// Decodes a composite `TypeId` (`INTERNED_TAG`) against this crate's own `type_arena`
    /// snapshot, falling back to the current process arena for in-memory test blobs.
    #[inline]
    pub fn decode_type_entry(&self, ty: TypeId) -> Option<(u8, u32, u32)> {
        if !ty.is_interned() {
            return None;
        }
        if !self.type_arena.is_empty() {
            return self.type_arena.get(ty.interned_idx()).copied();
        }
        ty.lookup_interned_raw()
    }
}

/// Returns `true` when `name` is an implicitly injected `std`/`core`/builtin item or
/// compiler-synthesized instantiation that must not leak across crate metadata boundaries.
pub fn is_implicit_std_item_name(name: &str) -> bool {
    const STD_MONO_PREFIXES: &[&str] = &[
        "Box__",
        "BTreeMap__",
        "BTreeSet__",
        "VecDeque__",
        "Rc__",
        "RcBox__",
        "Arc__",
        "ArcInner__",
        "Mutex__",
        "MutexGuard__",
        "RwLock__",
        "RwLockReadGuard__",
        "RwLockWriteGuard__",
        "OnceLock__",
        "Sender__",
        "Receiver__",
        "ChannelPair__",
        "ChannelShared__",
        "BufReader__",
        "BufWriter__",
        "JoinHandle__",
        "LocalKey__",
        "HashSet__",
        "Reverse__",
        "Cow__",
        "Weak__",
        "Iter__",
        "Enumerate__",
        "Zip__",
    ];
    if name.starts_with("std::")
        || name.starts_with("core::")
        || name.starts_with("proc_macro::")
        || name.starts_with("__Option_")
        || name.starts_with("__Result_")
        || name.starts_with("__Poll_")
        || name.starts_with("__AsyncState_")
        || name.starts_with("__Closure")
        || name.starts_with("__rux_")
    {
        return true;
    }
    name.split("::").any(|seg| {
        matches!(
            seg,
            "Drop"
                | "Copy"
                | "Clone"
                | "Send"
                | "Sync"
                | "Sized"
                | "Unpin"
                | "Future"
                | "Fn"
                | "FnMut"
                | "FnOnce"
                | "Read"
                | "Write"
                | "BufRead"
                | "Seek"
                | "Option"
                | "Result"
                | "Poll"
                | "Pin"
                | "Context"
                | "Waker"
                | "RawWaker"
                | "RawWakerVTable"
                | "Box"
                | "Rc"
                | "RcBox"
                | "Arc"
                | "ArcInner"
                | "Mutex"
                | "MutexGuard"
                | "RwLock"
                | "RwLockReadGuard"
                | "RwLockWriteGuard"
                | "Condvar"
                | "OnceLock"
                | "Sender"
                | "Receiver"
                | "ChannelPair"
                | "ChannelShared"
                | "BufReader"
                | "BufWriter"
                | "File"
                | "OpenOptions"
                | "DirEntry"
                | "ReadDir"
                | "Metadata"
                | "OsString"
                | "JoinHandle"
                | "ThreadState"
                | "TcpListener"
                | "TcpStream"
                | "UdpSocket"
                | "Incoming"
                | "SocketAddr"
                | "Ipv4Addr"
                | "Instant"
                | "Duration"
                | "PanicInfo"
                | "Location"
                | "LocalKey"
                | "TokenStream"
                | "Command"
                | "Output"
                | "ExitStatus"
                | "Stdio"
                | "Stdin"
                | "Stdout"
                | "Stderr"
                | "Args"
                | "Vars"
                | "VarError"
                | "HashSet"
                | "HashMap"
                | "Vec"
                | "SliceParts"
                | "Formatter"
                | "Display"
                | "Debug"
                | "LowerHex"
                | "UpperHex"
                | "Arguments"
                | "PartialEq"
                | "PartialOrd"
                | "Reverse"
                | "Cow"
                | "ErrorKind"
                | "SeekFrom"
                | "ToSocketAddrs"
                | "SystemTime"
                | "Path"
                | "PathBuf"
                | "Iter"
                | "Enumerate"
                | "Zip"
                | "Weak"
                | "BarrierWaitResult"
                | "Barrier"
                | "ChannelState"
                | "Thread"
        ) || STD_MONO_PREFIXES.iter().any(|pfx| seg.starts_with(pfx))
            || seg.starts_with("__Option_")
            || seg.starts_with("__Result_")
            || seg.starts_with("__Poll_")
            || seg.starts_with("__AsyncState_")
            || seg.starts_with("__Closure")
            || seg.starts_with("__rux_")
    })
}

/// Computes deterministic Strict Version Hash (`SVH`) for crate metadata compatibility.
pub fn compute_crate_svh(
    crate_name: &str,
    metadata_flag: Option<&str>,
    interface_bytes: &[u8],
    deps: &[ExternCrateRef],
) -> u64 {
    let mut stream = Vec::with_capacity(64 + interface_bytes.len());
    stream.extend_from_slice(b"SVH1");
    stream.extend_from_slice(crate_name.as_bytes());
    stream.push(0);
    if let Some(meta) = metadata_flag {
        stream.extend_from_slice(meta.as_bytes());
    }
    stream.push(0xff);
    stream.extend_from_slice(interface_bytes);
    for dep in deps {
        stream.extend_from_slice(dep.name.as_bytes());
        stream.extend_from_slice(&dep.svh.to_le_bytes());
    }
    fnv1a_64(&stream)
}

fn sanitize_sym_part(s: &str, out: &mut String) {
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
}

/// Builds deterministic mangled symbol `_R<svh8>_<crate>_<mod_path>_<ident>` for non-generic `pub` items.
pub fn mangle_crate_pub_symbol(svh: u64, crate_name: &str, mod_path: &str, ident: &str) -> String {
    let mut out = format!("_R{:08x}_", svh & 0xffff_ffff);
    sanitize_sym_part(crate_name, &mut out);
    if !mod_path.is_empty() {
        out.push('_');
        sanitize_sym_part(mod_path, &mut out);
    }
    out.push('_');
    sanitize_sym_part(ident, &mut out);
    out
}

/// Builds deterministic COMDAT/Weak-ODR mangled symbol `_RM_<sig_hash16>_<ident>` for monomorphizations.
pub fn mangle_mono_symbol(canonical_sig_hash: u64, ident: &str) -> String {
    let mut out = format!("_RM_{:016x}_", canonical_sig_hash);
    sanitize_sym_part(ident, &mut out);
    out
}

/// Losslessly serializes an [`AstColdMeta`] snapshot for `.rmeta` (`RUXM01`) storage.
#[inline]
pub fn encode_cold_meta_snapshot(cold: &AstColdMeta) -> Vec<u8> {
    cold.encode_snapshot()
}

/// Decodes a binary snapshot created by [`encode_cold_meta_snapshot`] into an [`AstColdMeta`].
#[inline]
pub fn decode_cold_meta_snapshot(raw: &[u8]) -> Result<AstColdMeta, String> {
    AstColdMeta::decode_snapshot(raw)
}

/// Encodes the exports/declarations section inside a `.rmeta` (`RUXM01`) file.
pub fn encode_exports_section(blob: &CrateMetadataBlob) -> Vec<u8> {
    let mut w = BinW::new();
    w.slice(&blob.deps, |w, d| {
        w.str(&d.name);
        w.u64(d.svh);
    });
    w.slice(&blob.link_libs, |w, lib| {
        w.str(&lib.name);
        w.u8(lib.kind as u8);
        w.slice(&lib.modifiers, |w, m| w.str(m));
    });
    w.slice(&blob.symbols, |w, s| w.str(s));
    w.slice(&blob.exports, |w, e| {
        w.u8(e.kind as u8);
        w.u32(e.item_idx);
        w.u32(e.name_sym.0);
        w.str(&e.link_name);
        w.u8(e.abi as u8);
        w.u8(e.inline_hint.as_u8());
        w.bool(e.is_generic);
        w.u64(e.sig_hash);
    });
    w.slice(&blob.functions, |w, f| {
        w.u32(f.name.0);
        w.span(f.name_span);
        w.slice(&f.params, |w, &(s, t)| {
            w.u32(s.0);
            w.u32(t.0);
        });
        w.u32(f.return_ty.0);
        w.bool(f.is_generic);
        w.opt_u32(f.receiver_struct.and_then(|v| u32::try_from(v).ok()));
        write_borrow_opt(w, f.receiver_borrow);
        w.u16(f.self_read_mask);
        w.u16(f.self_write_mask);
        w.u32(f.stmt_start);
        w.u32(f.stmt_len);
        w.span(f.span);
    });
    w.slice(&blob.fn_attrs, |w, a| {
        w.bool(a.is_test);
        w.bool(a.is_cfg_test);
    });
    w.slice(&blob.structs, |w, st| {
        w.u32(st.name.0);
        w.span(st.name_span);
        w.slice(&st.fields, |w, f| {
            w.u32(f.name.0);
            w.u32(f.ty.0);
            w.u32(f.offset_bytes);
            w.u32(f.slot_index);
            w.span(f.span);
        });
        w.u32(st.size_bytes);
        w.u32(st.align_bytes);
        w.u32(st.total_slots);
        w.bool(st.is_copy);
        w.span(st.span);
    });
    w.slice(&blob.enums, |w, en| {
        w.u32(en.name.0);
        w.span(en.name_span);
        w.slice(&en.variants, |w, v| {
            w.u32(v.name.0);
            w.span(v.name_span);
            w.i32(v.discriminant);
            w.slice(&v.payload_types, |w, t| w.u32(t.0));
            w.span(v.span);
        });
        w.u32(en.max_payload_slots);
        w.u32(en.total_slots);
        w.span(en.span);
    });
    w.slice(&blob.traits, |w, tr| {
        w.u32(tr.name.0);
        w.span(tr.name_span);
        w.slice(&tr.required_methods, |w, s| w.u32(s.0));
        w.span(tr.span);
    });
    w.slice(&blob.trait_impls, |w, ti| {
        w.u32(ti.trait_name.0);
        w.u32(ti.struct_name.0);
        w.slice(&ti.implemented_methods, |w, s| w.u32(s.0));
        w.span(ti.span);
    });
    w.slice(&blob.constants, |w, c| {
        w.u32(c.name.0);
        w.i32(c.value);
        w.span(c.span);
    });
    w.slice(&blob.imports, |w, imp| {
        w.u32(imp.module_name.0);
        w.opt_u32(imp.item_name.map(|s| s.0));
        w.span(imp.span);
    });
    w.slice(&blob.macro_rules, |w, mr| {
        w.str(&mr.name);
        w.str(&mr.raw_source);
    });
    w.slice(&blob.fn_param_borrows, |w, bs| {
        w.slice(bs, |w, &b| write_borrow_opt(w, b));
    });
    w.slice(&blob.fn_param_muts, |w, ms| {
        w.slice(ms, |w, &m| w.bool(m));
    });
    w.slice(&blob.fn_ret_borrows, |w, &b| write_borrow_opt(w, b));
    w.slice(&blob.struct_has_drop, |w, &d| w.bool(d));
    w.slice(&blob.struct_field_borrows, |w, fs| {
        w.slice(fs, |w, &b| write_borrow_opt(w, b));
    });
    w.slice(&blob.type_arena, |w, &(k, a, b)| {
        w.u8(k);
        w.u32(a);
        w.u32(b);
    });
    w.buf
}

/// Decodes an entire `.rmeta` (`RUXM01`) binary file into [`CrateMetadataBlob`].
pub fn decode_rmeta_blob(raw: &[u8]) -> Result<CrateMetadataBlob, String> {
    let header = RmetaHeader::decode(raw)?;
    let slice_checked = |off: u32, len: u32, label: &str| -> Result<&[u8], String> {
        let s = off as usize;
        let e = s
            .checked_add(len as usize)
            .ok_or_else(|| format!("Overflow in .rmeta {} bounds", label))?;
        if e > raw.len() {
            return Err(format!("Out-of-bounds .rmeta {} section", label));
        }
        Ok(&raw[s..e])
    };
    let crate_name = String::from_utf8(
        slice_checked(header.crate_name_off, header.crate_name_len, "crate_name")?.to_vec(),
    )
    .map_err(|_| "Invalid UTF-8 crate_name in .rmeta".to_string())?;
    let exports_raw = slice_checked(header.exports_off, header.exports_len, "exports")?;
    let ruxast_bytes = slice_checked(header.ruxast_off, header.ruxast_len, "ruxast")?.to_vec();
    let cold_bytes = slice_checked(header.cold_off, header.cold_len, "cold")?.to_vec();

    let mut r = BinR::new(exports_raw);
    let deps = r.vec(|r| Ok(ExternCrateRef { name: r.str()?, svh: r.u64()? }))?;
    let link_libs = r.vec(|r| {
        Ok(ExternLinkLib {
            name: r.str()?,
            kind: match r.u8()? {
                1 => LinkLibKind::Static,
                2 => LinkLibKind::Framework,
                _ => LinkLibKind::Dylib,
            },
            modifiers: r.vec(|r| r.str())?,
        })
    })?;
    let symbols = r.vec(|r| r.str())?;
    let exports = r.vec(|r| {
        Ok(CrateExportEntry {
            kind: ExportItemKind::from_u8(r.u8()?)?,
            item_idx: r.u32()?,
            name_sym: SymbolId(r.u32()?),
            link_name: r.str()?,
            abi: abi_from_u8(r.u8()?),
            inline_hint: match r.u8()? {
                1 => InlineHint::Always,
                2 => InlineHint::Never,
                _ => InlineHint::None,
            },
            is_generic: r.bool()?,
            sig_hash: r.u64()?,
        })
    })?;
    let functions = r.vec(|r| {
        Ok(FunctionDef {
            name: SymbolId(r.u32()?),
            name_span: r.span()?,
            params: r.vec(|r| Ok((SymbolId(r.u32()?), TypeId(r.u32()?))))?,
            return_ty: TypeId(r.u32()?),
            is_generic: r.bool()?,
            receiver_struct: r.opt_u32()?.map(|v| v as usize),
            receiver_borrow: read_borrow_opt(r)?,
            self_read_mask: r.u16()?,
            self_write_mask: r.u16()?,
            stmt_start: r.u32()?,
            stmt_len: r.u32()?,
            span: r.span()?,
        })
    })?;
    let fn_attrs = r.vec(|r| Ok(FnAttrFlags { is_test: r.bool()?, is_cfg_test: r.bool()? }))?;
    let structs = r.vec(|r| {
        Ok(StructDef {
            name: SymbolId(r.u32()?),
            name_span: r.span()?,
            fields: r.vec(|r| {
                Ok(StructFieldDef {
                    name: SymbolId(r.u32()?),
                    ty: TypeId(r.u32()?),
                    offset_bytes: r.u32()?,
                    slot_index: r.u32()?,
                    span: r.span()?,
                })
            })?,
            size_bytes: r.u32()?,
            align_bytes: r.u32()?,
            total_slots: r.u32()?,
            is_copy: r.bool()?,
            span: r.span()?,
        })
    })?;
    let enums = r.vec(|r| {
        Ok(EnumDef {
            name: SymbolId(r.u32()?),
            name_span: r.span()?,
            variants: r.vec(|r| {
                Ok(EnumVariantDef {
                    name: SymbolId(r.u32()?),
                    name_span: r.span()?,
                    discriminant: r.i32()?,
                    payload_types: r.vec(|r| Ok(TypeId(r.u32()?)))?,
                    span: r.span()?,
                })
            })?,
            max_payload_slots: r.u32()?,
            total_slots: r.u32()?,
            span: r.span()?,
        })
    })?;
    let traits = r.vec(|r| {
        Ok(TraitDef {
            name: SymbolId(r.u32()?),
            name_span: r.span()?,
            required_methods: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
            span: r.span()?,
        })
    })?;
    let trait_impls = r.vec(|r| {
        Ok(TraitImplDef {
            trait_name: SymbolId(r.u32()?),
            struct_name: SymbolId(r.u32()?),
            implemented_methods: r.vec(|r| Ok(SymbolId(r.u32()?)))?,
            span: r.span()?,
        })
    })?;
    let constants = r.vec(|r| {
        Ok(ConstDef {
            name: SymbolId(r.u32()?),
            value: r.i32()?,
            span: r.span()?,
        })
    })?;
    let imports = r.vec(|r| {
        Ok(ImportDecl {
            module_name: SymbolId(r.u32()?),
            item_name: r.opt_u32()?.map(SymbolId),
            span: r.span()?,
        })
    })?;
    let macro_rules = r.vec(|r| {
        Ok(ExportedMacroRule {
            name: r.str()?,
            raw_source: r.str()?,
        })
    })?;
    let fn_param_borrows = r.vec(|r| r.vec(read_borrow_opt))?;
    let fn_param_muts = r.vec(|r| r.vec(|r| r.bool()))?;
    let fn_ret_borrows = r.vec(read_borrow_opt)?;
    let struct_has_drop = r.vec(|r| r.bool())?;
    let struct_field_borrows = r.vec(|r| r.vec(read_borrow_opt))?;
    let type_arena = if r.remaining() > 0 {
        r.vec(|r| Ok((r.u8()?, r.u32()?, r.u32()?)))?
    } else {
        Vec::new()
    };

    Ok(CrateMetadataBlob {
        header,
        crate_name,
        deps,
        link_libs,
        symbols,
        exports,
        functions,
        fn_attrs,
        structs,
        enums,
        traits,
        trait_impls,
        constants,
        imports,
        macro_rules,
        fn_param_borrows,
        fn_param_muts,
        fn_ret_borrows,
        struct_has_drop,
        struct_field_borrows,
        ruxast_bytes,
        cold_bytes,
        type_arena,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::pod_pool::PodPool;
    use crate::core::Span;

    #[test]
    fn rmeta_header_size_svh_mangling_and_cold_roundtrip() {
        assert_eq!(std::mem::size_of::<RmetaHeader>(), 64);
        let deps = vec![ExternCrateRef { name: "dep_a".into(), svh: 0x1234 }];
        let s1 = compute_crate_svh("my_crate", Some("hash1"), b"iface", &deps);
        let s2 = compute_crate_svh("my_crate", Some("hash2"), b"iface", &deps);
        assert_ne!(s1, s2);
        assert!(mangle_crate_pub_symbol(s1, "my-crate", "sub::mod", "foo").starts_with("_R"));
        assert!(mangle_mono_symbol(0xdeadbeefcafebabe, "Vec::push").starts_with("_RM_deadbeefcafebabe"));

        let mut cold = AstColdMeta::new();
        cold.float_consts.push(1.5f64.to_bits());
        cold.ext.register_link_lib(ExternLinkLib {
            name: "m".into(),
            kind: LinkLibKind::Dylib,
            modifiers: vec![],
        });
        let encoded_cold = encode_cold_meta_snapshot(&cold);
        let decoded_cold = decode_cold_meta_snapshot(&encoded_cold).expect("cold decode");
        assert_eq!(decoded_cold, cold);

        let mut pool = PodPool::default();
        let e = pool.push_expr(crate::core::pod_ast::ExprView::IntLit(42), Span::new(1, 3));
        let _ = pool.push_expr_list(&[e]);
        let _ = pool.push_stmts(&[(crate::core::pod_ast::StmtView::Return(e), Span::new(1, 4))]);
        let full = pool.encode_ruxast_full_snapshot();
        let restored = PodPool::decode_ruxast_full_snapshot(&full).expect("pod decode");
        assert_eq!(restored.footprint().0, 1);
        assert_eq!(restored.footprint().1, 1);
        assert_eq!(restored.expr_list(0, 1), &[e]);
    }
}
