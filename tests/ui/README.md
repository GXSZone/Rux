# Rux `rustc` UI Diagnostic Parity Fixtures

44 sharded UI parity fixtures under `tests/ui/cases/` (strictly `<= 15` entries per directory):

- `cases/borrow/`: `E0382`, `E0502` borrow & move diagnostics + `.stderr` expectations (6 pairs = 12 files)
- `cases/types/`: `E0308`, `E0277`, `E0004` type, trait bound & match exhaustiveness + `.stderr` (6 pairs = 12 files)
- `cases/resolve/`: `E0425`, `E0599`, `E0609` name/method/field resolution & suggestions + `.stderr` (6 pairs = 12 files)
- `cases/lints/`: `unused_variables`, `unused_mut`, `dead_code`, `unreachable_code`, `unused_imports`, `#[allow]` + `.stderr` (6 pairs = 12 files)
- `cases/lint_flags/`: `-D warnings`, `--cap-lints allow`, `-A`, `-D`, `-F` CLI lint policy + `.stderr` (5 pairs = 10 files)
- `cases/pass/`: standard valid Rust pass programs cross-checked with host `rustc` (6 files)
- `cases/json/`: `--error-format=json` NDJSON diagnostic, span, child help & rendered validation + `.stderr` (5 pairs = 10 files)
- `cases/view_mask/`: `//@ rux-only-pass` intentional divergence fixtures accepted by Rux View-Mask split-field borrows (4 files)

## Directives (`//@ ...`)

- `//@ check-pass`: expects exit status 0
- `//@ error-code: E0xxx`: expects non-zero exit status and diagnostic code `E0xxx`
- `//@ compile-flags: <flags>`: extra `rustc`-compatible flags passed to `rux`
- `//@ json-check`: validates NDJSON records with `JsonVal::parse`
- `//@ expect-warning: <lint_name>`: expects warning emission when `RUX_D3_FULL_STRICT=1`
- `//@ expect-fail-strict`: expects non-zero exit under `RUX_D3_FULL_STRICT=1` (e.g. `-D warnings`)
- `//@ expect-no-warnings`: asserts zero warning diagnostics
- `//@ w1-lint`: marks fixture runtime emission that depends on Wave D3 W1 lint engine (checked strictly when `RUX_D3_FULL_STRICT=1`)
- `//@ rux-only-pass`: documents intentional Rux View-Mask pass divergence (optional host `rustc` cross-check confirms `rustc` rejects it)
- `//@ rustc-crosscheck`: eligible for optional host `rustc` cross-check when `rustc` is available
