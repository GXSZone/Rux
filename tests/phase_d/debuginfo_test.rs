//! Wave D2 orthogonal debug-information integration test suite.
//!
//! Anchors the shared `core::debug_info` contract and non-debug zero-overhead baseline;
//! W5 expands this file with PE/PDB, ELF/DWARF, Mach-O/dSYM, and CLI end-to-end assertions.

use rux::core::debug_info::{
    DebugImageInfo, DebugInfoLevel, DebugSpanRef, LineCol, SourceFileTable,
};
use rux::core::rmeta::RmetaHeader;
use rux::core::{OptLevel, Span, TargetTriple};
use rux::link::StaticLinker;
use rux::mir::{MirInst, MirLowerer};
use rux::syntax::PodParser;

#[test]
fn t0_debuginfo_contract_size_and_zero_overhead_default() {
    assert_eq!(std::mem::size_of::<Span>(), 8);
    assert!(std::mem::size_of::<MirInst>() <= 16);
    assert_eq!(std::mem::size_of::<RmetaHeader>(), 64);

    let src = "fn main() -> i32 {\n    let x: i32 = 42;\n    x\n}\n";
    let table = PodParser::parse_module(src).expect("parse sample");
    let mir = MirLowerer::lower_module(&table, OptLevel::O2);
    assert!(mir.source_files.is_none());
    assert!(mir.functions.iter().all(|f| f.debug_meta.is_none()));

    let linked = StaticLinker::link_standalone(&mir, TargetTriple::X86_64Windows, OptLevel::O2)
        .expect("link default non-debug image");
    assert!(
        linked.debug_info.is_none(),
        "Default non-debug LinkedImage must keep debug_info == None"
    );
}

#[test]
fn t0_source_file_table_multifile_and_guid_determinism() {
    let mut files = SourceFileTable::new();
    let f0 = files.register_file("src/main.rs", "fn main() {\n    foo();\n}\n");
    let f1 = files.register_file("src/foo.rs", "pub fn foo() -> i32 {\r\n    7\r\n}\r\n");

    assert_eq!(files.resolve_span(DebugSpanRef::new(f0, 16, 22)), LineCol::new(2, 5));
    assert_eq!(files.resolve_span(DebugSpanRef::new(f1, 27, 28)), LineCol::new(2, 5));
    assert_eq!(DebugInfoLevel::from_rustc_arg("2"), Some(DebugInfoLevel::Full));
    assert_eq!(
        DebugImageInfo::derive_guid(&[0xC3], &files),
        DebugImageInfo::derive_guid(&[0xC3], &files)
    );
}
