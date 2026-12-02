//! # DP1 `core::cold_meta` — Cold Metadata Pool for `AstTable`
//!
//! Keeps hot 16-byte POD expression/statement nodes and `AstTable` headers compact by
//! storing out-of-line constant pools and future cold extension tables with zero upfront
//! heap allocation (`Vec::new()`).

/// Cold metadata storage attached to `AstTable`.
///
/// All backing vectors initialize empty with zero heap allocation until populated.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AstColdMeta {
    /// Interned IEEE-754 bit patterns (`f64::to_bits`, or zero-extended `f32::to_bits`).
    pub float_consts: Vec<u64>,
    /// Reserved cold attribute payload pool for upcoming syntax/macro waves.
    pub attr_blobs: Vec<u64>,
    /// Reserved cold generic/lifetime span table for upcoming type-system waves.
    pub cold_spans: Vec<u32>,
}

impl AstColdMeta {
    /// Creates an empty cold metadata pool with zero upfront heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            float_consts: Vec::new(),
            attr_blobs: Vec::new(),
            cold_spans: Vec::new(),
        }
    }

    /// Interns an IEEE-754 bit pattern into `float_consts`, preserving exact bit identity
    /// (so `+0.0`, `-0.0`, and distinct NaN payloads never collide).
    pub fn intern_float(&mut self, bits: u64) -> u32 {
        if let Some(pos) = self.float_consts.iter().position(|&existing| existing == bits) {
            return u32::try_from(pos).expect("Float constant pool exceeded u32 index space");
        }
        let idx = u32::try_from(self.float_consts.len())
            .expect("Float constant pool exceeded u32 index space");
        self.float_consts.push(bits);
        idx
    }

    /// Resolves the interned 64-bit IEEE-754 pattern for a `FloatLit` pool index.
    #[inline]
    pub fn float_bits(&self, pool_idx: u32) -> Option<u64> {
        self.float_consts.get(pool_idx as usize).copied()
    }

    /// Appends canonical cold metadata bytes into a semantic hash stream.
    pub fn append_semantic_stream(&self, out: &mut Vec<u8>) {
        if self.float_consts.is_empty() && self.attr_blobs.is_empty() && self.cold_spans.is_empty()
        {
            return;
        }
        out.push(b'M');
        out.extend_from_slice(&(self.float_consts.len() as u32).to_le_bytes());
        for &bits in &self.float_consts {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out.extend_from_slice(&(self.attr_blobs.len() as u32).to_le_bytes());
        for &blob in &self.attr_blobs {
            out.extend_from_slice(&blob.to_le_bytes());
        }
        out.extend_from_slice(&(self.cold_spans.len() as u32).to_le_bytes());
        for &sp in &self.cold_spans {
            out.extend_from_slice(&sp.to_le_bytes());
        }
    }

    /// Returns total allocated heap capacity in bytes across all cold metadata vectors.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.float_consts.capacity() * std::mem::size_of::<u64>()
            + self.attr_blobs.capacity() * std::mem::size_of::<u64>()
            + self.cold_spans.capacity() * std::mem::size_of::<u32>()
    }

    /// Releases all cold backing allocations and returns the reclaimed byte count.
    pub fn reclaim(&mut self) -> usize {
        let before = self.heap_bytes();
        self.float_consts.clear();
        self.float_consts.shrink_to_fit();
        self.attr_blobs.clear();
        self.attr_blobs.shrink_to_fit();
        self.cold_spans.clear();
        self.cold_spans.shrink_to_fit();
        let after = self.heap_bytes();
        before.saturating_sub(after)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cold_meta_zero_alloc_default_and_exact_bit_interning() {
        let mut cold = AstColdMeta::default();
        assert_eq!(cold.heap_bytes(), 0);
        assert_eq!(cold.float_consts.capacity(), 0);

        let pos_zero = 0.0f64.to_bits();
        let neg_zero = (-0.0f64).to_bits();
        let pi = std::f64::consts::PI.to_bits();

        let idx0 = cold.intern_float(pos_zero);
        let idx1 = cold.intern_float(neg_zero);
        let idx2 = cold.intern_float(pi);
        let idx0_dup = cold.intern_float(pos_zero);
        let idx1_dup = cold.intern_float(neg_zero);

        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(idx2, 2);
        assert_eq!(idx0_dup, idx0);
        assert_eq!(idx1_dup, idx1);
        assert_eq!(cold.float_bits(idx1), Some(neg_zero));
        assert_eq!(cold.float_bits(99), None);

        let mut stream_a = Vec::new();
        let mut stream_b = Vec::new();
        cold.append_semantic_stream(&mut stream_a);
        assert!(!stream_a.is_empty());

        let mut cold_reordered = AstColdMeta::new();
        cold_reordered.intern_float(neg_zero);
        cold_reordered.intern_float(pos_zero);
        cold_reordered.append_semantic_stream(&mut stream_b);
        assert_ne!(stream_a, stream_b);

        assert!(cold.reclaim() > 0);
        assert_eq!(cold.heap_bytes(), 0);
    }
}
