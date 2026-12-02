//! Lightweight Sets-of-Scopes hygiene context engine for `macro_rules!` expansion.
//!
//! Each `SyntaxContextId` points into an immutable parent chain of `(parent, scope_id, is_def_site)`
//! frames stored inside `HygieneTable`. Call-site captured fragments (`$x:ident`, `$e:expr`, etc.)
//! keep their original `SyntaxContextId`, while tokens introduced directly by a macro template
//! receive a fresh `is_def_site = true` expansion mark so macro-internal `let` bindings never
//! collide with or capture caller variables of the same name.

#![cfg_attr(not(test), allow(dead_code))]

use std::collections::HashMap;

/// Opaque handle into `HygieneTable` representing a lexical/expansion scope chain.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct SyntaxContextId(pub u32);

impl SyntaxContextId {
    /// Root syntax context representing unexpanded call-site source tokens.
    pub const ROOT: SyntaxContextId = SyntaxContextId(0);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ContextNode {
    parent: SyntaxContextId,
    scope_id: u32,
    is_def_site: bool,
}

/// Immutable-chain storage and visibility resolver for Sets-of-Scopes hygiene contexts.
#[derive(Debug, Clone)]
pub struct HygieneTable {
    nodes: Vec<ContextNode>,
    intern_map: HashMap<(SyntaxContextId, u32, bool), SyntaxContextId>,
    next_scope_id: u32,
}

impl Default for HygieneTable {
    fn default() -> Self {
        Self::new()
    }
}

impl HygieneTable {
    /// Creates a new hygiene table pre-populated with `SyntaxContextId::ROOT`.
    pub fn new() -> Self {
        Self {
            nodes: vec![ContextNode {
                parent: SyntaxContextId::ROOT,
                scope_id: 0,
                is_def_site: false,
            }],
            intern_map: HashMap::new(),
            next_scope_id: 1,
        }
    }

    /// Allocates a globally unique scope identifier for a macro expansion or lexical block.
    pub fn fresh_scope(&mut self) -> u32 {
        let id = self.next_scope_id;
        self.next_scope_id = self
            .next_scope_id
            .checked_add(1)
            .expect("Hygiene scope counter overflow");
        id
    }

    /// Extends `parent` with `(scope_id, is_def_site)` in the immutable context chain.
    ///
    /// Deduplicates identical `(parent, scope_id, is_def_site)` frames so identical
    /// expansion paths always yield identical `SyntaxContextId` values.
    pub fn extend(
        &mut self,
        parent: SyntaxContextId,
        scope_id: u32,
        is_def_site: bool,
    ) -> SyntaxContextId {
        if scope_id == 0 && parent == SyntaxContextId::ROOT && !is_def_site {
            return SyntaxContextId::ROOT;
        }
        let key = (parent, scope_id, is_def_site);
        if let Some(&existing) = self.intern_map.get(&key) {
            return existing;
        }
        let valid_parent = if (parent.0 as usize) < self.nodes.len() {
            parent
        } else {
            SyntaxContextId::ROOT
        };
        let id = SyntaxContextId(
            u32::try_from(self.nodes.len()).expect("SyntaxContextId table exceeded u32::MAX"),
        );
        self.nodes.push(ContextNode {
            parent: valid_parent,
            scope_id,
            is_def_site,
        });
        self.intern_map.insert(key, id);
        id
    }

    /// Convenience helper that enters a fresh `is_def_site` or lexical child scope on `parent`.
    pub fn enter_scope(&mut self, parent: SyntaxContextId, is_def_site: bool) -> SyntaxContextId {
        let scope_id = self.fresh_scope();
        self.extend(parent, scope_id, is_def_site)
    }

    /// Returns the root-to-leaf scope chain `(scope_id, is_def_site)` for `ctx_id`.
    pub fn scope_chain(&self, ctx_id: SyntaxContextId) -> Vec<(u32, bool)> {
        let mut chain = Vec::new();
        let mut cur = ctx_id;
        let mut steps = 0usize;
        while cur != SyntaxContextId::ROOT && steps <= self.nodes.len() {
            let Some(node) = self.nodes.get(cur.0 as usize) else {
                break;
            };
            chain.push((node.scope_id, node.is_def_site));
            if node.parent == cur {
                break;
            }
            cur = node.parent;
            steps += 1;
        }
        chain.reverse();
        chain
    }

    /// Extracts only the macro-expansion (`is_def_site == true`) scope marks from `ctx_id`.
    pub fn def_site_marks(&self, ctx_id: SyntaxContextId) -> Vec<u32> {
        self.scope_chain(ctx_id)
            .into_iter()
            .filter_map(|(scope_id, is_def)| if is_def { Some(scope_id) } else { None })
            .collect()
    }

    /// Returns `true` if a local binding introduced at `def_ctx` is visible and resolves
    /// to the same binding domain at `use_ctx`.
    ///
    /// Two identifiers share a local binding domain when:
    /// 1. They carry the exact same `def_site` macro-expansion mark sequence (preventing
    ///    macro-internal `let tmp` from capturing or being captured by caller `tmp`), and
    /// 2. Every lexical scope frame of `def_ctx` is a prefix of `use_ctx` (allowing inner
    ///    blocks inside the same macro expansion to reference outer macro locals, while
    ///    forbidding outer scopes from seeing inner-block locals).
    pub fn is_binding_visible(&self, def_ctx: SyntaxContextId, use_ctx: SyntaxContextId) -> bool {
        if def_ctx == use_ctx {
            return true;
        }
        let def_chain = self.scope_chain(def_ctx);
        let use_chain = self.scope_chain(use_ctx);
        if def_chain.len() > use_chain.len() {
            return false;
        }
        if !use_chain.starts_with(&def_chain) {
            return false;
        }
        // Any additional frames in `use_ctx` beyond `def_ctx` must be non-def-site lexical blocks.
        use_chain[def_chain.len()..]
            .iter()
            .all(|&(_, is_def)| !is_def)
    }

    /// Returns `true` when two identically named identifiers resolve to the exact same
    /// hygiene domain (symmetrical equivalence: same `def_site` marks).
    pub fn same_hygiene_domain(&self, a: SyntaxContextId, b: SyntaxContextId) -> bool {
        if a == b {
            return true;
        }
        self.def_site_marks(a) == self.def_site_marks(b)
    }

    /// Produces a deterministic, collision-free identifier name for a hygienically isolated
    /// local binding in `ctx_id`.
    ///
    /// Call-site / root tokens (`def_site_marks` empty) keep `base_ident` verbatim so user
    /// identifiers and `$x:ident` arguments passed from the caller remain untouched.
    /// Macro-introduced locals receive a deterministic `__hyg_<marks>` suffix.
    pub fn hygienic_ident_name(&self, base_ident: &str, ctx_id: SyntaxContextId) -> String {
        if ctx_id == SyntaxContextId::ROOT {
            return base_ident.to_string();
        }
        let marks = self.def_site_marks(ctx_id);
        if marks.is_empty() {
            return base_ident.to_string();
        }
        let mut out = String::with_capacity(base_ident.len() + 6 + marks.len() * 4);
        out.push_str(base_ident);
        out.push_str("__hyg");
        for mark in marks {
            out.push('_');
            out.push_str(&mark.to_string());
        }
        out
    }

    /// Returns the total number of interned syntax contexts (including `ROOT`).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if only `SyntaxContextId::ROOT` is present.
    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }
}
