//! # DP1 `core` — Foundational Primitives, Target Specifications, and 16B POD Base
//!
//! Boundary invariant: sole zero-dependency leaf module ($DP_1$) in the compiler matrix.
//! Strictly downward-only: scalar primitives here never reference child submodules or upper layers.

pub mod hash;
pub mod mmap;
pub mod pod_ast;
pub mod slab_arena;

use std::collections::HashMap;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ExprId(pub u32);

impl ExprId {
    pub const NONE: ExprId = ExprId(u32::MAX);
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct StmtId(pub u32);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct FnId(pub u32);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct SymbolId(pub u32);

impl SymbolId {
    pub const NONE: SymbolId = SymbolId(u32::MAX);
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct TypeId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeKind {
    Primitive(&'static str),
    Struct(usize),
    ArrayI32(usize),
    Enum(usize),
    Vec(TypeId),
    Map(TypeId, TypeId),
}

impl TypeId {
    pub const UNKNOWN: TypeId = TypeId(0);
    pub const UNIT: TypeId = TypeId(1);
    pub const I32: TypeId = TypeId(2);
    pub const I64: TypeId = TypeId(3);
    pub const BOOL: TypeId = TypeId(4);
    pub const REF_I32: TypeId = TypeId(5);
    pub const MUT_REF_I32: TypeId = TypeId(6);
    pub const GENERIC_T: TypeId = TypeId(7);
    pub const STR: TypeId = TypeId(8);
    pub const BYTES: TypeId = TypeId(9);
    pub const STRING: TypeId = TypeId(11);
    pub const VEC_I32: TypeId = Self::vec_of(Self::I32);

    const STRUCT_BASE: u32 = 1000;
    const ARRAY_I32_BASE: u32 = 2000;
    const ENUM_BASE: u32 = 10_000;
    const VEC_BASE: u32 = 30_000;
    const MAP_FLAG: u32 = 0x4000_0000;

    #[inline(always)]
    pub const fn struct_type(idx: u32) -> TypeId {
        TypeId(Self::STRUCT_BASE + idx)
    }

    #[inline(always)]
    pub const fn array_i32(len: u32) -> TypeId {
        TypeId(Self::ARRAY_I32_BASE + len)
    }

    #[inline(always)]
    pub const fn enum_type(idx: u32) -> TypeId {
        TypeId(Self::ENUM_BASE + idx)
    }

    #[inline(always)]
    pub const fn vec_of(elem: TypeId) -> TypeId {
        TypeId(Self::VEC_BASE + elem.0)
    }

    #[inline(always)]
    pub const fn map_of(key: TypeId, val: TypeId) -> TypeId {
        TypeId(Self::MAP_FLAG | ((key.0 & 0x3FFF) << 16) | (val.0 & 0xFFFF))
    }

    #[inline(always)]
    pub const fn classify(self) -> TypeKind {
        if (self.0 & Self::MAP_FLAG) != 0 {
            TypeKind::Map(
                TypeId((self.0 >> 16) & 0x3FFF),
                TypeId(self.0 & 0xFFFF),
            )
        } else if self.0 >= Self::VEC_BASE {
            TypeKind::Vec(TypeId(self.0 - Self::VEC_BASE))
        } else if self.0 >= Self::ENUM_BASE {
            TypeKind::Enum((self.0 - Self::ENUM_BASE) as usize)
        } else if self.0 >= Self::ARRAY_I32_BASE && self.0 < Self::ENUM_BASE {
            TypeKind::ArrayI32((self.0 - Self::ARRAY_I32_BASE) as usize)
        } else if self.0 >= Self::STRUCT_BASE && self.0 < Self::ARRAY_I32_BASE {
            TypeKind::Struct((self.0 - Self::STRUCT_BASE) as usize)
        } else {
            let label = match self.0 {
                0 => "?",
                1 => "()",
                2 => "i32",
                3 => "i64",
                4 => "bool",
                5 => "&i32",
                6 => "&mut i32",
                7 => "T",
                8 => "&str",
                9 => "&[u8]",
                11 => "String",
                _ => "Custom",
            };
            TypeKind::Primitive(label)
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    #[inline(always)]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BinaryOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Eq = 4,
    Ne = 5,
    Lt = 6,
    Le = 7,
    Gt = 8,
    Ge = 9,
    Rem = 10,
    BitAnd = 11,
    BitOr = 12,
    BitXor = 13,
    Shl = 14,
    Shr = 15,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BorrowKind {
    Shared = 0,
    Mutable = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IsaKind {
    X86_64,
    AArch64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiKind {
    Win64,
    SysV64,
    Aapcs64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetTriple {
    X86_64Windows,
    X86_64Linux,
    AArch64Linux,
    AArch64MacOS,
}

impl TargetTriple {
    pub const ALL: [TargetTriple; 4] = [
        TargetTriple::X86_64Windows,
        TargetTriple::X86_64Linux,
        TargetTriple::AArch64Linux,
        TargetTriple::AArch64MacOS,
    ];

    pub const fn host() -> Self {
        if cfg!(windows) {
            Self::X86_64Windows
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Self::AArch64MacOS
        } else if cfg!(target_arch = "aarch64") {
            Self::AArch64Linux
        } else {
            Self::X86_64Linux
        }
    }

    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.to_ascii_lowercase().as_str() {
            "x86_64-windows" | "win64" | "windows" => Ok(Self::X86_64Windows),
            "x86_64-linux" | "linux-x64" => Ok(Self::X86_64Linux),
            "aarch64-linux" | "arm64-linux" | "aarch64" | "arm64" => Ok(Self::AArch64Linux),
            "aarch64-macos" | "arm64-macos" | "macos" => Ok(Self::AArch64MacOS),
            _ => Err(format!(
                "Unsupported target `{}`. Valid: x86_64-windows, x86_64-linux, aarch64-linux, aarch64-macos",
                spec
            )),
        }
    }

    pub const fn isa(self) -> IsaKind {
        match self {
            Self::X86_64Windows | Self::X86_64Linux => IsaKind::X86_64,
            Self::AArch64Linux | Self::AArch64MacOS => IsaKind::AArch64,
        }
    }

    pub const fn abi(self) -> AbiKind {
        match self {
            Self::X86_64Windows => AbiKind::Win64,
            Self::X86_64Linux => AbiKind::SysV64,
            Self::AArch64Linux | Self::AArch64MacOS => AbiKind::Aapcs64,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64Windows => "x86_64-windows",
            Self::X86_64Linux => "x86_64-linux",
            Self::AArch64Linux => "aarch64-linux",
            Self::AArch64MacOS => "aarch64-macos",
        }
    }

    pub const fn default_ext(self) -> &'static str {
        match self {
            Self::X86_64Windows => ".exe",
            Self::X86_64Linux => ".x64.elf",
            Self::AArch64Linux => ".arm64.elf",
            Self::AArch64MacOS => ".arm64.macho",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptLevel {
    /// Debug fast path: direct MIR emission with stack-slot allocation.
    O0,
    /// Release optimization: multi-pass MIR folding/DCE, linear-scan register allocation, and ICF.
    O2,
}

#[derive(Debug, Default, Clone)]
pub struct SymbolInterner {
    map: HashMap<String, SymbolId>,
    strings: Vec<String>,
}

impl SymbolInterner {
    pub fn intern(&mut self, text: &str) -> SymbolId {
        if let Some(&id) = self.map.get(text) {
            return id;
        }
        let id = SymbolId(self.strings.len() as u32);
        let owned = text.to_string();
        self.strings.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    pub fn resolve(&self, id: SymbolId) -> &str {
        self.strings
            .get(id.0 as usize)
            .map(|s| s.as_str())
            .unwrap_or("<unknown>")
    }
}
