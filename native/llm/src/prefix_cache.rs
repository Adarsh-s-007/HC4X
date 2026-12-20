//! Automatic Prefix KV-Cache Reuse (`ActiveVram` $O(1)$ truncation + bounded Host-RAM
//! LRU multi-slot `KvPrefixSnapshot` cache) for `hc4x-llm`.

use hc4rs::{DType, Hc4jResult};

use crate::UnifiedLlmRunner;

/// Tightly packed host-RAM snapshot of a populated KV-cache prefix `[0..tokens.len()]`.
///
/// Each layer stores `[num_kv_heads, prefix_len, head_dim]` packed without `max_seq_len`
/// trailing slack, using exact native bytes (`2 B/elem` for `F16`/`BF16`, `4 B/elem` for `F32`).
#[derive(Clone, Debug)]
pub struct KvPrefixSnapshot {
    pub tokens: Vec<i32>,
    pub kv_dtype: DType,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Per-layer packed K prefix bytes (`[num_kv_heads, tokens.len(), head_dim]`).
    pub k_layers: Vec<Vec<u8>>,
    /// Per-layer packed V prefix bytes (`[num_kv_heads, tokens.len(), head_dim]`).
    pub v_layers: Vec<Vec<u8>>,
}

impl KvPrefixSnapshot {
    /// Total heap bytes held by this snapshot (`k_layers + v_layers + tokens`).
    pub fn byte_size(&self) -> usize {
        let k_bytes: usize = self.k_layers.iter().map(Vec::len).sum();
        let v_bytes: usize = self.v_layers.iter().map(Vec::len).sum();
        k_bytes + v_bytes + self.tokens.len() * std::mem::size_of::<i32>()
    }
}

/// Source selected by [`PrefixCache::prepare_prompt`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrefixSource {
    /// Zero-copy $O(1)$ truncation of the active VRAM KV cache.
    ActiveVram,
    /// Restored from a bounded host-RAM LRU snapshot slot.
    HostSlot,
    /// Cold prefill from token 0.
    None,
}

/// Result returned by [`PrefixCache::prepare_prompt`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    pub reused_tokens: usize,
    pub new_tokens_start: usize,
    pub source: PrefixSource,
}

/// Computes the longest common token prefix length between `a` and `b`.
pub fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

struct CachedSlot {
    snap: KvPrefixSnapshot,
    bytes: usize,
    last_used: u64,
}

/// Bounded host-RAM LRU multi-slot KV prefix cache paired with zero-copy active VRAM reuse.
pub struct PrefixCache {
    active_reuse_enabled: bool,
    max_slots: usize,
    max_bytes: usize,
    min_host_restore_tokens: usize,
    min_save_tokens: usize,
    used_bytes: usize,
    clock: u64,
    slots: Vec<CachedSlot>,
}

impl PrefixCache {
    /// Creates an enabled prefix cache allowing active VRAM reuse plus up to `max_slots`
    /// host-RAM LRU snapshots capped at `max_bytes` total bytes.
    pub fn new(max_slots: usize, max_bytes: usize) -> Self {
        Self {
            active_reuse_enabled: true,
            max_slots,
            max_bytes,
            min_host_restore_tokens: 16,
            min_save_tokens: 32,
            used_bytes: 0,
            clock: 0,
            slots: Vec::new(),
        }
    }

    /// Creates a completely disabled prefix cache (always cold-prefills every prompt).
    pub fn disabled() -> Self {
        Self {
            active_reuse_enabled: false,
            max_slots: 0,
            max_bytes: 0,
            min_host_restore_tokens: usize::MAX,
            min_save_tokens: usize::MAX,
            used_bytes: 0,
            clock: 0,
            slots: Vec::new(),
        }
    }

    /// Overrides the minimum token savings threshold for host-RAM restore & snapshot save.
    pub fn with_thresholds(mut self, min_host_restore_tokens: usize, min_save_tokens: usize) -> Self {
        self.min_host_restore_tokens = min_host_restore_tokens;
        self.min_save_tokens = min_save_tokens;
        self
    }

    pub fn is_active_reuse_enabled(&self) -> bool {
        self.active_reuse_enabled
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.used_bytes = 0;
    }

    /// Prepares `runner`'s KV cache for `prompt_tokens`, preferring zero-copy active VRAM
    /// truncation before restoring the best host-RAM LRU slot.
    pub fn prepare_prompt(
        &mut self,
        runner: &mut UnifiedLlmRunner,
        prompt_tokens: &[u32],
    ) -> Hc4jResult<PrefixMatch> {
        if !self.active_reuse_enabled || runner.has_distributed() || prompt_tokens.len() <= 1 {
            runner.reset_kv_cache();
            return Ok(PrefixMatch {
                reused_tokens: 0,
                new_tokens_start: 0,
                source: PrefixSource::None,
            });
        }

        let prompt_i32: Vec<i32> = prompt_tokens.iter().map(|&t| t as i32).collect();
        let max_reusable = prompt_i32.len().saturating_sub(1);

        let active_lcp = longest_common_prefix(runner.cached_tokens(), &prompt_i32).min(max_reusable);

        let mut best_slot_idx: Option<usize> = None;
        let mut best_slot_lcp: usize = 0;
        for (idx, slot) in self.slots.iter().enumerate() {
            let lcp = longest_common_prefix(&slot.snap.tokens, &prompt_i32).min(max_reusable);
            if lcp > best_slot_lcp {
                best_slot_lcp = lcp;
                best_slot_idx = Some(idx);
            }
        }

        if active_lcp >= best_slot_lcp && active_lcp > 0 {
            runner.truncate_kv_cache(active_lcp);
            return Ok(PrefixMatch {
                reused_tokens: active_lcp,
                new_tokens_start: active_lcp,
                source: PrefixSource::ActiveVram,
            });
        }

        if let Some(idx) = best_slot_idx
            && best_slot_lcp > active_lcp
            && best_slot_lcp >= self.min_host_restore_tokens
        {
            self.clock += 1;
            let tick = self.clock;
            self.slots[idx].last_used = tick;
            let snap = self.slots[idx].snap.clone();
            runner.restore_kv_snapshot(&snap)?;
            runner.truncate_kv_cache(best_slot_lcp);
            return Ok(PrefixMatch {
                reused_tokens: best_slot_lcp,
                new_tokens_start: best_slot_lcp,
                source: PrefixSource::HostSlot,
            });
        }

        runner.reset_kv_cache();
        Ok(PrefixMatch {
            reused_tokens: 0,
            new_tokens_start: 0,
            source: PrefixSource::None,
        })
    }

    /// Exports and caches the active prompt prefix `[0..prompt_tokens.len()]` in a host-RAM LRU
    /// slot if eligible (`max_slots > 0`, `max_bytes > 0`, not already cached, and fits in budget).
    pub fn save_prompt_prefix(&mut self, runner: &UnifiedLlmRunner, prompt_tokens: &[u32]) {
        if self.max_slots == 0
            || self.max_bytes == 0
            || runner.has_distributed()
            || prompt_tokens.len() < self.min_save_tokens
            || prompt_tokens.len() > runner.current_pos()
        {
            return;
        }
        let target_i32: Vec<i32> = prompt_tokens.iter().map(|&t| t as i32).collect();
        if runner.cached_tokens().len() < target_i32.len()
            || runner.cached_tokens()[..target_i32.len()] != target_i32[..]
        {
            return;
        }
        if let Some(pos) = self.slots.iter().position(|s| s.snap.tokens == target_i32) {
            self.clock += 1;
            self.slots[pos].last_used = self.clock;
            return;
        }

        let Ok(snap) = runner.export_kv_snapshot(target_i32.len()) else {
            return;
        };
        self.insert_snapshot(snap);
    }

    /// Inserts a pre-exported [`KvPrefixSnapshot`], evicting least-recently-used slots to enforce
    /// `max_slots` and `max_bytes`.
    pub fn insert_snapshot(&mut self, snap: KvPrefixSnapshot) {
        if self.max_slots == 0 || self.max_bytes == 0 {
            return;
        }
        let bytes = snap.byte_size();
        if bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.slots.iter().position(|s| s.snap.tokens == snap.tokens) {
            self.clock += 1;
            self.slots[pos].last_used = self.clock;
            return;
        }
        while !self.slots.is_empty()
            && (self.slots.len() >= self.max_slots || self.used_bytes + bytes > self.max_bytes)
        {
            let lru_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
                .expect("non-empty slots");
            let evicted = self.slots.swap_remove(lru_idx);
            self.used_bytes = self.used_bytes.saturating_sub(evicted.bytes);
        }
        self.clock += 1;
        self.used_bytes += bytes;
        self.slots.push(CachedSlot {
            snap,
            bytes,
            last_used: self.clock,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_snap(tokens: &[i32], payload_bytes: usize) -> KvPrefixSnapshot {
        KvPrefixSnapshot {
            tokens: tokens.to_vec(),
            kv_dtype: DType::F16,
            num_kv_heads: 1,
            head_dim: 2,
            k_layers: vec![vec![1u8; payload_bytes]],
            v_layers: vec![vec![2u8; payload_bytes]],
        }
    }

    #[test]
    fn lcp_and_lru_eviction_enforce_slots_and_bytes() {
        assert_eq!(longest_common_prefix(&[1, 2, 3, 4], &[1, 2, 9, 4]), 2);
        assert_eq!(longest_common_prefix(&[], &[1, 2]), 0);

        let s1 = fake_snap(&[1, 2, 3], 100);
        let s2 = fake_snap(&[4, 5, 6], 100);
        let s3 = fake_snap(&[7, 8, 9], 100);
        let slot_bytes = s1.byte_size();

        let mut cache = PrefixCache::new(2, slot_bytes * 2);
        cache.insert_snapshot(s1);
        cache.insert_snapshot(s2);
        assert_eq!(cache.slot_count(), 2);
        assert_eq!(cache.used_bytes(), slot_bytes * 2);

        // Touch s1 so s2 becomes LRU.
        cache.insert_snapshot(fake_snap(&[1, 2, 3], 100));
        cache.insert_snapshot(s3);
        assert_eq!(cache.slot_count(), 2);
        assert!(cache.slots.iter().any(|s| s.snap.tokens == [1, 2, 3]));
        assert!(cache.slots.iter().any(|s| s.snap.tokens == [7, 8, 9]));
        assert!(!cache.slots.iter().any(|s| s.snap.tokens == [4, 5, 6]));

        // Single snapshot exceeding max_bytes is skipped cleanly without panicking.
        let mut tiny = PrefixCache::new(4, 16);
        tiny.insert_snapshot(fake_snap(&[1], 32));
        assert_eq!(tiny.slot_count(), 0);
        assert_eq!(tiny.used_bytes(), 0);
    }
}
