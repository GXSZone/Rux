use super::{RuxCacheFile, DEFAULT_MAX_CACHE_BYTES, CacheTocEntry};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CacheStatusReport {
    pub path: String,
    pub exists: bool,
    pub valid: bool,
    pub file_bytes: usize,
    pub max_bytes: usize,
    pub generation_seq: u64,
    pub entries: Vec<CacheTocEntry>,
    pub error: Option<String>,
}

/// Inspects `target/.ruxcache` via read-only `mmap` without modifying disk state.
pub fn inspect_cache(path: &Path) -> CacheStatusReport {
    let disp = path.display().to_string();
    if !path.exists() {
        return CacheStatusReport {
            path: disp,
            exists: false,
            valid: false,
            file_bytes: 0,
            max_bytes: DEFAULT_MAX_CACHE_BYTES,
            generation_seq: 0,
            entries: Vec::new(),
            error: None,
        };
    }
    match RuxCacheFile::open_readonly(path) {
        Ok(file) => {
            let hdr = file.header();
            CacheStatusReport {
                path: disp,
                exists: true,
                valid: true,
                file_bytes: file.file_len(),
                max_bytes: hdr.max_bytes as usize,
                generation_seq: hdr.generation_seq,
                entries: file.entries(),
                error: None,
            }
        }
        Err(e) => {
            let file_bytes = fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
            CacheStatusReport {
                path: disp,
                exists: true,
                valid: false,
                file_bytes,
                max_bytes: DEFAULT_MAX_CACHE_BYTES,
                generation_seq: 0,
                entries: Vec::new(),
                error: Some(e),
            }
        }
    }
}

/// Removes `target/.ruxcache` and build artifacts under `target/`, returning `(files_removed, bytes_reclaimed)`.
pub fn clean_target_dir(target_dir: &Path) -> Result<(usize, u64), String> {
    if !target_dir.exists() {
        return Ok((0, 0));
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    let cache_file = target_dir.join(".ruxcache");
    if cache_file.exists() {
        bytes += fs::metadata(&cache_file).map(|m| m.len()).unwrap_or(0);
        fs::remove_file(&cache_file)
            .map_err(|e| format!("Remove `{}`: {}", cache_file.display(), e))?;
        files += 1;
    }
    if let Ok(entries) = fs::read_dir(target_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                bytes += entry.metadata().map(|m| m.len()).unwrap_or(0);
                fs::remove_file(&p).map_err(|e| format!("Remove `{}`: {}", p.display(), e))?;
                files += 1;
            } else if p.is_dir() {
                let dir_bytes = dir_byte_size(&p);
                fs::remove_dir_all(&p)
                    .map_err(|e| format!("Remove `{}`: {}", p.display(), e))?;
                files += 1;
                bytes += dir_bytes;
            }
        }
    }
    Ok((files, bytes))
}

pub fn dir_byte_size(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                total += entry.metadata().map(|m| m.len()).unwrap_or(0);
            } else if p.is_dir() {
                total += dir_byte_size(&p);
            }
        }
    }
    total
}
