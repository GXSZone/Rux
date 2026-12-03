//! Preallocated flat epoch-stamped tables for allocation-free MIR optimization passes.

/// Generation-stamped flat lookup table keyed by dense `u16` IDs (VRegs, stack slots, or labels).
/// Clearing resets the generation counter in O(1) time without zeroing the backing buffers.
pub(super) struct FlatEpochTable<T: Copy + Default> {
    gens: Vec<u32>,
    vals: Vec<T>,
    active: Vec<u16>,
    cur_gen: u32,
}

impl<T: Copy + Default> FlatEpochTable<T> {
    pub(super) fn with_capacity(cap: usize) -> Self {
        let len = cap.max(16);
        Self {
            gens: vec![0; len],
            vals: vec![T::default(); len],
            active: Vec::with_capacity(64),
            cur_gen: 1,
        }
    }

    #[inline(always)]
    pub(super) fn clear(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.gens.fill(0);
            self.cur_gen = 1;
        }
        self.active.clear();
    }

    #[inline(always)]
    fn ensure(&mut self, idx: usize) {
        if idx >= self.gens.len() {
            let new_len = (idx + 1).next_power_of_two().max(16);
            self.gens.resize(new_len, 0);
            self.vals.resize(new_len, T::default());
        }
    }

    #[inline(always)]
    pub(super) fn get(&self, key: u16) -> Option<T> {
        let idx = key as usize;
        if idx < self.gens.len() && self.gens[idx] == self.cur_gen {
            Some(self.vals[idx])
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn insert(&mut self, key: u16, val: T) {
        let idx = key as usize;
        self.ensure(idx);
        if self.gens[idx] != self.cur_gen {
            self.gens[idx] = self.cur_gen;
            self.active.push(key);
        }
        self.vals[idx] = val;
    }

    #[inline(always)]
    pub(super) fn remove(&mut self, key: u16) {
        let idx = key as usize;
        if idx < self.gens.len() {
            self.gens[idx] = 0;
        }
    }

    #[inline]
    pub(super) fn remove_if_val_eq(&mut self, target: T)
    where
        T: PartialEq,
    {
        for &k in &self.active {
            let idx = k as usize;
            if self.gens[idx] == self.cur_gen && self.vals[idx] == target {
                self.gens[idx] = 0;
            }
        }
    }

    #[inline]
    pub(super) fn remove_range(&mut self, base: u16, len: u16) {
        let end = base.saturating_add(len);
        if (len as usize) <= self.active.len() {
            for k in base..end {
                self.remove(k);
            }
        } else {
            for &k in &self.active {
                if k >= base && k < end {
                    self.gens[k as usize] = 0;
                }
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct RegBitSet {
    pub(super) words: Vec<u64>,
}

impl RegBitSet {
    pub(super) fn new(word_len: usize) -> Self {
        Self {
            words: vec![0u64; word_len],
        }
    }

    #[inline(always)]
    pub(super) fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline(always)]
    pub(super) fn insert(&mut self, r: u16) {
        let w = (r >> 6) as usize;
        if w < self.words.len() {
            self.words[w] |= 1u64 << (r & 63);
        }
    }

    #[inline(always)]
    pub(super) fn remove(&mut self, r: u16) {
        let w = (r >> 6) as usize;
        if w < self.words.len() {
            self.words[w] &= !(1u64 << (r & 63));
        }
    }

    #[inline(always)]
    pub(super) fn contains(&self, r: u16) -> bool {
        let w = (r >> 6) as usize;
        w < self.words.len() && (self.words[w] & (1u64 << (r & 63))) != 0
    }

    #[inline(always)]
    pub(super) fn or_from(&mut self, rhs: &Self) {
        for (a, &b) in self.words.iter_mut().zip(rhs.words.iter()) {
            *a |= b;
        }
    }
}
