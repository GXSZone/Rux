//! # DP7b `service::db` -- On-Demand Incremental Query Database, Parallel DAG Parsing, and Memory Governance
//!
//! Adheres to MIT Axiomatic Design and Ousterhout's Deep Module principle:
//! - **Independence Axiom**: depends strictly on `core`, `syntax`, `sema`, `mir`, `isa`, and `link`,
//!   remaining orthogonal to physical executable container emission.
//! - **Information Axiom**: keeps a compact 56-byte `FunctionSignature`, 64-bit `interface_hash`, and
//!   dependency edge list resident per module, supporting multi-threaded scoped parsing, intra-module
//!   and cross-module Salsa Early Cutoff, generational LRU watermark eviction, and zero-serde OS `mmap` offload.

use crate::core::hash::fnv1a_64;
use crate::core::mmap::MmapAstView;
use crate::core::pod_ast::{
    AstTable, EnumDef, ExprView, FunctionDef, FunctionSignature, ImportDecl, StmtView, StructDef,
};
use crate::core::{ExprId, OptLevel, StmtId, TargetTriple};
use crate::isa::{CodeReloc, ObjectCode};
use crate::link::{IatPatch, LinkedImage, StaticLinker};
use crate::mir::MirLowerer;
use crate::sema::{populate_ast_view_masks, SemaAnalyzer};
use crate::syntax::{ParseError, PodParser};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

// Compile-time invariant: resident function signature digest fits in 56 bytes (single 64B cache line).
const _: [(); 56] = [(); std::mem::size_of::<FunctionSignature>()];

fn split_budget_unit(trimmed: &str) -> (&str, usize) {
    if let Some(s) = trimmed.strip_suffix("GB").or_else(|| trimmed.strip_suffix('G')) {
        (s, 1024usize * 1024 * 1024)
    } else if let Some(s) = trimmed.strip_suffix("MB").or_else(|| trimmed.strip_suffix('M')) {
        (s, 1024usize * 1024)
    } else if let Some(s) = trimmed.strip_suffix("KB").or_else(|| trimmed.strip_suffix('K')) {
        (s, 1024usize)
    } else if let Some(s) = trimmed.strip_suffix('B') {
        (s, 1usize)
    } else {
        (trimmed, 1usize)
    }
}

/// Parses human-readable byte budget specifications (e.g., `"64KB"`, `"2MB"`, `"4096B"`).
pub fn parse_memory_budget(spec: &str) -> Result<usize, String> {
    let trimmed = spec.trim().to_ascii_uppercase();
    if trimmed.is_empty() {
        return Err("Empty memory budget".into());
    }
    let (num, mult) = split_budget_unit(&trimmed);
    let val = num
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("Invalid memory budget `{}`", spec))?;
    Ok(val.saturating_mul(mult))
}

/// Runtime incremental compilation, early-cutoff, parallelism, and eviction counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DbMetrics {
    pub source_updates: usize,
    pub early_cutoffs: usize,
    pub cross_module_cutoffs: usize,
    pub parallel_parses: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub ast_reloads: usize,
    pub ast_evictions: usize,
    pub image_evictions: usize,
    pub mmap_offloads: usize,
}

/// Snapshot report auditing memory watermark compliance and generational residency tiers.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct GovernanceReport {
    pub budget_bytes: Option<usize>,
    pub total_resident_bytes: usize,
    pub signature_bytes: usize,
    pub hot_ast_bytes: usize,
    pub linked_image_bytes: usize,
    pub mmap_mapped_bytes: usize,
    pub total_modules: usize,
    pub hot_ast_modules: usize,
    pub cold_modules: usize,
    pub mmap_modules: usize,
    pub cached_images: usize,
    pub within_budget: bool,
    pub metrics: DbMetrics,
}

impl fmt::Display for GovernanceReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let budget_desc = match self.budget_bytes {
            Some(b) => format!("{} B", b),
            None => "unlimited".to_string(),
        };
        write!(
            f,
            "GovernanceReport {{ resident: {} B / budget: {} (within_budget: {}), \
             sigs: {} B ({} modules: {} hot, {} cold, {} mmap [{} B]), \
             images: {} B ({} cached), early_cutoffs: {}, cross_cutoffs: {}, \
             parallel_parses: {}, hits: {}, misses: {} }}",
            self.total_resident_bytes,
            budget_desc,
            self.within_budget,
            self.signature_bytes,
            self.total_modules,
            self.hot_ast_modules,
            self.cold_modules,
            self.mmap_modules,
            self.mmap_mapped_bytes,
            self.linked_image_bytes,
            self.cached_images,
            self.metrics.early_cutoffs,
            self.metrics.cross_module_cutoffs,
            self.metrics.parallel_parses,
            self.metrics.cache_hits,
            self.metrics.cache_misses,
        )
    }
}

struct ModuleEntry {
    source: String,
    signature: FunctionSignature,
    interface_hash: u64,
    imports: Vec<String>,
    parse_error: Option<String>,
    ast: Option<AstTable>,
    mmap_view: Option<MmapAstView>,
    last_used_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ImageKey {
    module_name: String,
    target: TargetTriple,
    opt: OptLevel,
}

struct CachedImage {
    image: LinkedImage,
    byte_size: usize,
    last_used_tick: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ModuleObjectKey {
    module_name: String,
    target: TargetTriple,
    opt: OptLevel,
    is_entry: bool,
}

struct CachedModuleObjects {
    semantic_hash: u64,
    deps_interface_hash: u64,
    objects: Vec<ObjectCode>,
    entry_fn_offset_in_objs: usize,
    byte_size: usize,
    last_used_tick: u64,
}

type ParsedModuleBundle = (AstTable, FunctionSignature, u64, Vec<String>);

/// Demand-driven incremental compilation database with parallel DAG parsing and cross-module Salsa Early Cutoff.
pub struct IncrementalDatabase {
    budget_bytes: Option<usize>,
    clock: u64,
    modules: HashMap<String, ModuleEntry>,
    images: HashMap<ImageKey, CachedImage>,
    module_objects: HashMap<ModuleObjectKey, CachedModuleObjects>,
    last_compiled_sem: HashMap<ModuleObjectKey, u64>,
    metrics: DbMetrics,
}

impl Default for IncrementalDatabase {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalDatabase {
    pub fn new() -> Self {
        Self {
            budget_bytes: None,
            clock: 0,
            modules: HashMap::new(),
            images: HashMap::new(),
            module_objects: HashMap::new(),
            last_compiled_sem: HashMap::new(),
            metrics: DbMetrics::default(),
        }
    }

    pub fn with_memory_budget(budget_bytes: usize) -> Self {
        let mut db = Self::new();
        db.budget_bytes = Some(budget_bytes);
        db
    }

    pub fn with_budget_spec(spec: &str) -> Result<Self, String> {
        Ok(Self::with_memory_budget(parse_memory_budget(spec)?))
    }

    pub fn set_memory_budget(&mut self, budget_bytes: Option<usize>) {
        self.budget_bytes = budget_bytes;
        self.enforce_budget();
    }

    #[inline]
    pub fn metrics(&self) -> DbMetrics {
        self.metrics
    }

    /// Returns a copy of the 56-byte resident `FunctionSignature` for `module_name` without leaking internal references.
    #[inline]
    pub fn module_signature(&self, module_name: &str) -> Option<FunctionSignature> {
        self.modules.get(module_name).map(|m| m.signature)
    }

    /// Returns the 64-bit exported declaration `interface_hash` for `module_name`.
    #[inline]
    pub fn module_interface_hash(&self, module_name: &str) -> Option<u64> {
        self.modules.get(module_name).map(|m| m.interface_hash)
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn format_parse_errors(module_name: &str, errs: &[ParseError]) -> String {
        errs.iter()
            .map(|e| format!("[E0001] {} ({}..{}): {}", module_name, e.span.start, e.span.end, e.message))
            .collect::<Vec<_>>()
            .join("; ")
    }

    fn extract_module_imports(module_name: &str, ast: &AstTable) -> Vec<String> {
        let mut deps = Vec::new();
        for imp in &ast.imports {
            let dep = ast.symbols.resolve(imp.module_name);
            if dep != module_name && !deps.iter().any(|d| d == dep) {
                deps.push(dep.to_string());
            }
        }
        deps
    }

    fn parse_bundle(module_name: &str, source: &str) -> Result<ParsedModuleBundle, String> {
        let mut table = PodParser::parse_module(source)
            .map_err(|errs| Self::format_parse_errors(module_name, &errs))?;
        populate_ast_view_masks(&mut table);
        let sig = table.signature(module_name, None);
        let iface_hash = table.interface_hash();
        let imports = Self::extract_module_imports(module_name, &table);
        Ok((table, sig, iface_hash, imports))
    }

    fn merge_parsed_module(&mut self, module_name: &str, source: &str, bundle: ParsedModuleBundle) -> bool {
        let (table, new_sig, iface_hash, imports) = bundle;
        let tick = self.next_tick();

        if let Some(existing) = self.modules.get_mut(module_name) {
            if existing.parse_error.is_none() && existing.signature.semantic_hash == new_sig.semantic_hash {
                self.metrics.early_cutoffs += 1;
                existing.source = source.to_string();
                existing.signature = new_sig;
                existing.interface_hash = iface_hash;
                existing.imports = imports;
                existing.last_used_tick = tick;
                if existing.ast.is_some() {
                    existing.ast = Some(table);
                }
                return false;
            }
        }

        self.images.retain(|k, _| k.module_name != module_name);
        self.modules.insert(
            module_name.to_string(),
            ModuleEntry {
                source: source.to_string(),
                signature: new_sig,
                interface_hash: iface_hash,
                imports,
                parse_error: None,
                ast: Some(table),
                mmap_view: None,
                last_used_tick: tick,
            },
        );
        true
    }

    fn record_failed_parse(&mut self, module_name: &str, source: &str, err_msg: String) {
        let tick = self.next_tick();
        self.images.retain(|k, _| k.module_name != module_name);
        self.module_objects.retain(|k, _| k.module_name != module_name);
        let zero_sig = AstTable::default().signature(module_name, None);
        self.modules.insert(
            module_name.to_string(),
            ModuleEntry {
                source: source.to_string(),
                signature: zero_sig,
                interface_hash: 0,
                imports: Vec::new(),
                parse_error: Some(err_msg),
                ast: None,
                mmap_view: None,
                last_used_tick: tick,
            },
        );
    }

    /// Registers or updates a single module's source text, short-circuiting on matching `semantic_hash`.
    pub fn set_module_source(&mut self, module_name: &str, source: &str) -> Result<bool, String> {
        self.metrics.source_updates += 1;
        if let Some(existing) = self.modules.get_mut(module_name) {
            if existing.parse_error.is_none() && existing.source == source {
                self.metrics.early_cutoffs += 1;
                self.clock = self.clock.wrapping_add(1);
                existing.last_used_tick = self.clock;
                return Ok(false);
            }
        }
        let bundle = Self::parse_bundle(module_name, source)?;
        let changed = self.merge_parsed_module(module_name, source, bundle);
        self.enforce_budget();
        Ok(changed)
    }

    /// Compatibility alias for single-module source updates.
    pub fn set_source(&mut self, module_name: &str, source: &str) -> Result<bool, String> {
        self.set_module_source(module_name, source)
    }

    /// Updates multiple modules concurrently using `std::thread::scope` when more than one module changed.
    pub fn set_sources_parallel(&mut self, sources: &[(&str, &str)]) {
        let mut deduped: Vec<(&str, &str)> = Vec::with_capacity(sources.len());
        for &(name, src) in sources {
            if let Some(slot) = deduped.iter_mut().find(|(n, _)| *n == name) {
                slot.1 = src;
            } else {
                deduped.push((name, src));
            }
        }

        let mut to_parse: Vec<(&str, &str)> = Vec::with_capacity(deduped.len());
        for (name, src) in deduped {
            self.metrics.source_updates += 1;
            let unchanged = self
                .modules
                .get(name)
                .map(|e| e.parse_error.is_none() && e.source == src)
                .unwrap_or(false);
            if unchanged {
                self.metrics.early_cutoffs += 1;
                let tick = self.next_tick();
                if let Some(e) = self.modules.get_mut(name) {
                    e.last_used_tick = tick;
                }
            } else {
                to_parse.push((name, src));
            }
        }

        if to_parse.is_empty() {
            return;
        }

        let parsed_results: Vec<(&str, &str, Result<ParsedModuleBundle, String>)> = if to_parse.len() > 1 {
            let max_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .max(2)
                .min(to_parse.len());
            let chunk_size = (to_parse.len() + max_workers - 1) / max_workers;
            let results = std::thread::scope(|scope| {
                let handles: Vec<_> = to_parse
                    .chunks(chunk_size.max(1))
                    .map(|chunk| {
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|&(name, src)| (name, src, Self::parse_bundle(name, src)))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("Parallel parser worker panicked"))
                    .collect()
            });
            self.metrics.parallel_parses += to_parse.len();
            results
        } else {
            let (name, src) = to_parse[0];
            vec![(name, src, Self::parse_bundle(name, src))]
        };

        for (name, src, res) in parsed_results {
            match res {
                Ok(bundle) => {
                    self.merge_parsed_module(name, src, bundle);
                }
                Err(err_msg) => self.record_failed_parse(name, src, err_msg),
            }
        }
        self.enforce_budget();
    }

    fn ensure_hot_ast_and_sema(&mut self, module_name: &str) -> Result<(), String> {
        let mut reloaded = false;
        {
            let entry = self
                .modules
                .get_mut(module_name)
                .ok_or_else(|| format!("Module `{}` not found", module_name))?;
            if let Some(ref parse_err) = entry.parse_error {
                return Err(parse_err.clone());
            }
            if entry.ast.is_none() {
                let mut ast = PodParser::parse_module(&entry.source)
                    .map_err(|errs| Self::format_parse_errors(module_name, &errs))?;
                populate_ast_view_masks(&mut ast);
                entry.ast = Some(ast);
                reloaded = true;
            }
        }
        if reloaded {
            self.metrics.ast_reloads += 1;
        }

        let ast = self
            .modules
            .get(module_name)
            .and_then(|m| m.ast.as_ref())
            .expect("AstTable loaded");
        let sema_report = SemaAnalyzer::analyze(ast);
        if !sema_report.is_ok() {
            return Err(sema_report
                .diagnostics
                .iter()
                .map(|d| format!("[{}] ({}..{}): {}", d.code, d.span.start, d.span.end, d.message))
                .collect::<Vec<_>>()
                .join("; "));
        }
        Ok(())
    }

    fn compile_module_fresh(
        &mut self,
        module_name: &str,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        self.ensure_hot_ast_and_sema(module_name)?;
        let ast = self
            .modules
            .get(module_name)
            .and_then(|m| m.ast.as_ref())
            .expect("AstTable resident");
        let mir_module = MirLowerer::lower_module(ast, opt);
        StaticLinker::link_standalone(&mir_module, target, opt)
    }

    /// Queries a standalone relocated `LinkedImage` for a single self-contained module.
    pub fn query_linked_image(
        &mut self,
        module_name: &str,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        if !self.modules.contains_key(module_name) {
            return Err(format!("Module `{}` is not registered in IncrementalDatabase", module_name));
        }

        let tick = self.next_tick();
        if let Some(m) = self.modules.get_mut(module_name) {
            m.last_used_tick = tick;
        }

        let key = ImageKey { module_name: module_name.to_string(), target, opt };
        if let Some(cached) = self.images.get_mut(&key) {
            cached.last_used_tick = tick;
            self.metrics.cache_hits += 1;
            return Ok(cached.image.clone());
        }

        self.metrics.cache_misses += 1;
        let image = self.compile_module_fresh(module_name, target, opt)?;

        let store_tick = self.next_tick();
        let byte_size = Self::estimate_image_bytes(&image);
        self.images.insert(key, CachedImage { image: image.clone(), byte_size, last_used_tick: store_tick });
        self.enforce_budget();
        Ok(image)
    }

    fn collect_dag_postorder(&self, entry_module: &str) -> Result<Vec<String>, String> {
        if !self.modules.contains_key(entry_module) {
            return Err(format!("Module `{}` is not registered in IncrementalDatabase", entry_module));
        }
        let (mut visited, mut visiting, mut order) = (HashSet::new(), HashSet::new(), Vec::new());
        self.dfs_dag(entry_module, &mut visited, &mut visiting, &mut order)?;
        Ok(order)
    }

    fn dfs_dag(
        &self,
        mod_name: &str,
        visited: &mut HashSet<String>,
        visiting: &mut HashSet<String>,
        order: &mut Vec<String>,
    ) -> Result<(), String> {
        if visited.contains(mod_name) {
            return Ok(());
        }
        if !visiting.insert(mod_name.to_string()) {
            return Err(format!("Cyclic module dependency detected at `{}`", mod_name));
        }
        if let Some(entry) = self.modules.get(mod_name) {
            if let Some(ref perr) = entry.parse_error {
                return Err(perr.clone());
            }
            for dep in &entry.imports {
                if self.modules.contains_key(dep) {
                    self.dfs_dag(dep, visited, visiting, order)?;
                }
            }
        }
        visiting.remove(mod_name);
        visited.insert(mod_name.to_string());
        order.push(mod_name.to_string());
        Ok(())
    }

    fn compute_deps_interface_hash(&self, imports: &[String]) -> u64 {
        let mut buf = Vec::with_capacity(imports.len() * 16);
        for dep in imports {
            buf.extend_from_slice(dep.as_bytes());
            buf.push(0);
            let iface = self.modules.get(dep).map(|m| m.interface_hash).unwrap_or(0);
            buf.extend_from_slice(&iface.to_le_bytes());
        }
        fnv1a_64(&buf)
    }

    /// Compiles and links a multi-module project DAG rooted at `entry_module` with cross-module `interface_hash` Early Cutoff.
    pub fn query_project_linked_image(
        &mut self,
        entry_module: &str,
        target: TargetTriple,
        opt: OptLevel,
    ) -> Result<LinkedImage, String> {
        let topo_order = self.collect_dag_postorder(entry_module)?;
        let mut recompiled_semantic: HashSet<String> = HashSet::new();
        let mut has_recompiled_upstream: HashSet<String> = HashSet::new();
        let mut all_objects: Vec<ObjectCode> = Vec::new();
        let mut entry_obj_idx: usize = 0;

        for mod_name in &topo_order {
            let is_entry = mod_name == entry_module;
            let tick = self.next_tick();
            let (sem_hash, imports) = {
                let m = self.modules.get_mut(mod_name).ok_or_else(|| format!("Module `{}` not found", mod_name))?;
                m.last_used_tick = tick;
                (m.signature.semantic_hash, m.imports.clone())
            };

            let upstream_recompiled = imports
                .iter()
                .any(|dep| recompiled_semantic.contains(dep) || has_recompiled_upstream.contains(dep));
            if upstream_recompiled {
                has_recompiled_upstream.insert(mod_name.clone());
            }

            let deps_iface_hash = self.compute_deps_interface_hash(&imports);
            let obj_key = ModuleObjectKey { module_name: mod_name.clone(), target, opt, is_entry };
            let cache_hit = self
                .module_objects
                .get(&obj_key)
                .map(|c| c.semantic_hash == sem_hash && c.deps_interface_hash == deps_iface_hash)
                .unwrap_or(false);

            let (mod_objs, fn_offset) = if cache_hit {
                let cached = self.module_objects.get_mut(&obj_key).unwrap();
                cached.last_used_tick = tick;
                self.metrics.cache_hits += 1;
                if upstream_recompiled {
                    self.metrics.cross_module_cutoffs += 1;
                }
                (cached.objects.clone(), cached.entry_fn_offset_in_objs)
            } else {
                if self.last_compiled_sem.get(&obj_key).copied() != Some(sem_hash)
                    && self.last_compiled_sem.contains_key(&obj_key)
                {
                    recompiled_semantic.insert(mod_name.clone());
                }
                self.metrics.cache_misses += 1;
                self.ensure_hot_ast_and_sema(mod_name)?;

                let (objs, entry_fn_off) = {
                    let ast = self.modules.get(mod_name).and_then(|m| m.ast.as_ref()).expect("AstTable loaded");
                    let prefix = if is_entry { None } else { Some(mod_name.as_str()) };
                    let mir = MirLowerer::lower_module_with_prefix(ast, prefix, opt);
                    let objs = StaticLinker::compile_module_objects(&mir, target, opt);
                    (objs, mir.entry_index)
                };

                let store_tick = self.next_tick();
                let byte_size = Self::estimate_objects_bytes(&objs);
                self.last_compiled_sem.insert(obj_key.clone(), sem_hash);
                self.module_objects.insert(
                    obj_key,
                    CachedModuleObjects {
                        semantic_hash: sem_hash,
                        deps_interface_hash: deps_iface_hash,
                        objects: objs.clone(),
                        entry_fn_offset_in_objs: entry_fn_off,
                        byte_size,
                        last_used_tick: store_tick,
                    },
                );
                (objs, entry_fn_off)
            };

            let base_idx = all_objects.len();
            if is_entry {
                entry_obj_idx = base_idx + fn_offset;
            }
            all_objects.extend(mod_objs);
        }

        let linked = StaticLinker::link_standalone_objects(&all_objects, entry_obj_idx, target, opt)?;
        self.enforce_budget();
        Ok(linked)
    }

    fn estimate_image_bytes(img: &LinkedImage) -> usize {
        std::mem::size_of::<LinkedImage>()
            + img.code.capacity()
            + img.win64_iat_patches.capacity() * std::mem::size_of::<IatPatch>()
            + img
                .symbol_offsets
                .iter()
                .map(|(k, _)| k.capacity() + std::mem::size_of::<usize>() + 16)
                .sum::<usize>()
    }

    fn estimate_objects_bytes(objs: &[ObjectCode]) -> usize {
        objs.iter()
            .map(|o| {
                std::mem::size_of::<ObjectCode>()
                    + o.symbol_name.capacity()
                    + o.code.capacity()
                    + o.relocs.capacity() * std::mem::size_of::<CodeReloc>()
                    + o.strings.iter().map(|s| s.capacity() + std::mem::size_of::<String>()).sum::<usize>()
            })
            .sum()
    }

    fn estimate_ast_bytes(ast: &AstTable) -> usize {
        ast.pod.footprint().2
            + ast.imports.capacity() * std::mem::size_of::<ImportDecl>()
            + ast.structs.capacity() * std::mem::size_of::<StructDef>()
            + ast.enums.capacity() * std::mem::size_of::<EnumDef>()
            + ast.functions.capacity() * std::mem::size_of::<FunctionDef>()
    }

    fn current_resident_bytes(&self) -> usize {
        let sig_bytes = self.modules.len() * std::mem::size_of::<FunctionSignature>();
        let ast_bytes: usize = self
            .modules
            .values()
            .filter_map(|m| m.ast.as_ref().map(Self::estimate_ast_bytes))
            .sum();
        let img_bytes: usize = self.images.values().map(|c| c.byte_size).sum::<usize>()
            + self.module_objects.values().map(|c| c.byte_size).sum::<usize>();
        sig_bytes + ast_bytes + img_bytes
    }

    /// Enforces generational LRU memory watermark governance (evicting cold `AstTable`s before cached code).
    pub fn enforce_budget(&mut self) {
        let Some(budget) = self.budget_bytes else { return };
        if self.current_resident_bytes() <= budget {
            return;
        }

        let mut hot_ast_order: Vec<(u64, String)> = self
            .modules
            .iter()
            .filter(|(_, m)| m.ast.is_some())
            .map(|(name, m)| (m.last_used_tick, name.clone()))
            .collect();
        hot_ast_order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, mod_name) in hot_ast_order {
            if self.current_resident_bytes() <= budget {
                return;
            }
            if let Some(m) = self.modules.get_mut(&mod_name) {
                if m.ast.take().is_some() {
                    self.metrics.ast_evictions += 1;
                }
            }
        }

        let mut img_order: Vec<(u64, ImageKey)> = self
            .images
            .iter()
            .map(|(k, v)| (v.last_used_tick, k.clone()))
            .collect();
        img_order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.module_name.cmp(&b.1.module_name)));
        for (_, key) in img_order {
            if self.current_resident_bytes() <= budget {
                return;
            }
            if self.images.remove(&key).is_some() {
                self.metrics.image_evictions += 1;
            }
        }

        let mut obj_order: Vec<(u64, ModuleObjectKey)> = self
            .module_objects
            .iter()
            .map(|(k, v)| (v.last_used_tick, k.clone()))
            .collect();
        obj_order.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.module_name.cmp(&b.1.module_name)));
        for (_, key) in obj_order {
            if self.current_resident_bytes() <= budget {
                break;
            }
            if self.module_objects.remove(&key).is_some() {
                self.metrics.image_evictions += 1;
            }
        }
    }

    /// Offloads a module's contiguous 16B POD pool to disk via zero-serde `mmap` and evicts its heap `AstTable`.
    pub fn offload_to_mmap(&mut self, module_name: &str, path: impl AsRef<Path>) -> Result<usize, String> {
        let entry = self
            .modules
            .get_mut(module_name)
            .ok_or_else(|| format!("Module `{}` not found for mmap offload", module_name))?;
        entry.mmap_view = None;
        let view = if let Some(ref ast) = entry.ast {
            MmapAstView::write_and_map(&ast.pod, path.as_ref())?
        } else {
            let temp_ast = PodParser::parse_module(&entry.source)
                .map_err(|errs| Self::format_parse_errors(module_name, &errs))?;
            MmapAstView::write_and_map(&temp_ast.pod, path.as_ref())?
        };
        let mapped_bytes = view.byte_len();
        if entry.ast.take().is_some() {
            self.metrics.ast_evictions += 1;
        }
        entry.mmap_view = Some(view);
        self.metrics.mmap_offloads += 1;
        Ok(mapped_bytes)
    }

    /// Compatibility alias for `offload_to_mmap`.
    pub fn offload_module_to_mmap(&mut self, module_name: &str, path: impl AsRef<Path>) -> Result<usize, String> {
        self.offload_to_mmap(module_name, path)
    }

    #[inline]
    pub fn read_cold_expr(&self, module_name: &str, id: ExprId) -> Option<ExprView> {
        let entry = self.modules.get(module_name)?;
        if let Some(ref view) = entry.mmap_view {
            return view.get_expr(id).map(|(v, _)| v);
        }
        entry.ast.as_ref().and_then(|ast| ast.pod.expr_node(id).map(|(v, _)| v))
    }

    #[inline]
    pub fn query_expr(&self, module_name: &str, id: ExprId) -> Option<ExprView> {
        self.read_cold_expr(module_name, id)
    }

    #[inline]
    pub fn read_cold_stmt(&self, module_name: &str, id: StmtId) -> Option<StmtView> {
        let entry = self.modules.get(module_name)?;
        if let Some(ref view) = entry.mmap_view {
            return view.get_stmt(id);
        }
        entry.ast.as_ref().and_then(|ast| ast.pod.stmt_node(id).map(|(v, _)| v))
    }

    #[inline]
    pub fn query_stmt(&self, module_name: &str, id: StmtId) -> Option<StmtView> {
        self.read_cold_stmt(module_name, id)
    }

    pub fn memory_report(&self) -> GovernanceReport {
        let total_modules = self.modules.len();
        let signature_bytes = total_modules * std::mem::size_of::<FunctionSignature>();
        let (mut hot_ast_bytes, mut hot_ast_modules, mut mmap_mapped_bytes, mut mmap_modules) = (0, 0, 0, 0);

        for m in self.modules.values() {
            if let Some(ref ast) = m.ast {
                hot_ast_modules += 1;
                hot_ast_bytes += Self::estimate_ast_bytes(ast);
            }
            if let Some(ref view) = m.mmap_view {
                mmap_modules += 1;
                mmap_mapped_bytes += view.byte_len();
            }
        }

        let cold_modules = total_modules.saturating_sub(hot_ast_modules);
        let linked_image_bytes: usize = self.images.values().map(|c| c.byte_size).sum::<usize>()
            + self.module_objects.values().map(|c| c.byte_size).sum::<usize>();
        let total_resident_bytes = signature_bytes + hot_ast_bytes + linked_image_bytes;
        let within_budget = self.budget_bytes.map(|b| total_resident_bytes <= b).unwrap_or(true);

        GovernanceReport {
            budget_bytes: self.budget_bytes,
            total_resident_bytes,
            signature_bytes,
            hot_ast_bytes,
            linked_image_bytes,
            mmap_mapped_bytes,
            total_modules,
            hot_ast_modules,
            cold_modules,
            mmap_modules,
            cached_images: self.images.len() + self.module_objects.len(),
            within_budget,
            metrics: self.metrics,
        }
    }

    /// Compatibility alias for `memory_report`.
    pub fn governance_report(&self) -> GovernanceReport {
        self.memory_report()
    }
}
