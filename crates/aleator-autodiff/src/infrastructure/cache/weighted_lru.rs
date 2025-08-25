//! Weighted LRU cache for intelligent eviction.
//!
//! This module provides a LRU cache that considers item "weight" (compilation cost)
//! when making eviction decisions, keeping expensive compilations cached longer.

use fxhash::FxHashMap;
use std::collections::VecDeque;
use std::hash::Hash;
use std::time::{Duration, Instant};

/// Eviction policy for weighted LRU cache.
#[allow(dead_code)] // Reserved for future memory optimization features in production deployments
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Pure LRU - evict least recently used regardless of weight
    LeastRecentlyUsed,
    /// Weighted LRU - consider both recency and weight
    WeightedLeastRecentlyUsed,
    /// Weight priority - prefer to keep high-weight items
    WeightPriority,
}

impl Default for EvictionPolicy {
    fn default() -> Self {
        Self::WeightedLeastRecentlyUsed
    }
}

/// Node in the doubly-linked list for LRU tracking.
#[derive(Debug)]
struct LruNode<K, V> {
    #[allow(dead_code)] // Kept for future use and debugging
    key: K,
    value: V,
    weight: f64,
    prev: Option<K>,
    next: Option<K>,
    /// Number of times this item has been accessed
    access_count: usize,
    /// When this item was created
    created_at: Instant,
    /// Last access time
    last_accessed: Instant,
    /// Compilation time in microseconds
    compilation_time_us: u64,
}

/// Statistics for cache performance monitoring.
#[derive(Debug, Clone, Default)]
pub struct CacheStatistics {
    /// Total hits
    pub hits: usize,
    /// Total misses
    pub misses: usize,
    /// Total evictions
    pub evictions: usize,
    /// Total insertions
    pub insertions: usize,
    /// Total compilation time saved (microseconds)
    pub compilation_time_saved_us: u64,
    /// Average access frequency per item
    pub avg_access_frequency: f64,
    /// Cache efficiency (hit rate)
    pub hit_rate: f64,
    /// Total weight evicted
    pub total_weight_evicted: f64,
    /// Current memory pressure (0.0 - 1.0)
    pub memory_pressure: f64,
}

/// Usage pattern for adaptive caching.
#[derive(Debug, Clone)]
struct UsagePattern {
    /// Recent access patterns (sliding window)
    recent_accesses: VecDeque<AccessRecord>,
    /// Maximum window size
    window_size: usize,
    /// Compilation cost history
    compilation_costs: VecDeque<f64>,
    /// Predicted hot keys
    hot_keys: FxHashMap<String, f64>, // key_repr -> heat_score
}

impl UsagePattern {
    fn new(window_size: usize) -> Self {
        Self {
            recent_accesses: VecDeque::with_capacity(window_size),
            window_size,
            compilation_costs: VecDeque::with_capacity(100),
            hot_keys: FxHashMap::default(),
        }
    }

    fn record_access(&mut self, key_repr: String, cost: f64) {
        let record = AccessRecord {
            key_repr: key_repr.clone(),
            timestamp: Instant::now(),
            cost,
        };

        self.recent_accesses.push_back(record);
        if self.recent_accesses.len() > self.window_size {
            self.recent_accesses.pop_front();
        }

        // Update hot key tracking
        let heat = self.hot_keys.entry(key_repr).or_insert(0.0);
        *heat = (*heat).mul_add(0.9, cost * 0.1); // Exponential moving average
    }

    fn is_likely_hot(&self, key_repr: &str) -> bool {
        self.hot_keys.get(key_repr).is_some_and(|&heat| heat > 50.0)
    }

    fn average_compilation_cost(&self) -> f64 {
        if self.compilation_costs.is_empty() {
            0.0
        } else {
            self.compilation_costs.iter().sum::<f64>() / self.compilation_costs.len() as f64
        }
    }
}

#[derive(Debug, Clone)]
struct AccessRecord {
    #[allow(dead_code)] // Used for pattern analysis
    key_repr: String,
    #[allow(dead_code)] // Used for time-based analysis
    timestamp: Instant,
    #[allow(dead_code)] // Used for cost tracking
    cost: f64,
}

/// Weighted LRU cache that considers item weight for eviction decisions.
///
/// This cache is designed for compilation graphs where some items are much
/// more expensive to recreate than others. By considering weight (compilation cost)
/// in eviction decisions, we can improve overall cache efficiency.
#[allow(dead_code)] // Reserved for future memory optimization features in production deployments
#[derive(Debug)]
pub struct WeightedLruCache<K, V>
where
    K: Hash + Eq + Clone,
{
    /// Map from key to node
    nodes: FxHashMap<K, LruNode<K, V>>,
    /// Key of the most recently used item (head of list)
    head: Option<K>,
    /// Key of the least recently used item (tail of list)
    tail: Option<K>,
    /// Maximum number of items to cache
    capacity: usize,
    /// Current total weight of cached items
    current_weight: f64,
    /// Maximum total weight allowed
    max_weight: f64,
    /// Eviction policy to use
    eviction_policy: EvictionPolicy,
    /// Cache statistics
    statistics: CacheStatistics,
    /// Usage pattern tracking
    usage_pattern: UsagePattern,
    /// Adaptive weight multiplier based on memory pressure
    adaptive_weight_multiplier: f64,
}

#[allow(dead_code)] // Implementation reserved for future memory optimization features
impl<K, V> WeightedLruCache<K, V>
where
    K: Hash + Eq + Clone,
{
    /// Create a new weighted LRU cache.
    ///
    /// # Arguments
    /// * `capacity` - Maximum number of items to cache
    /// * `max_weight` - Maximum total weight of cached items
    pub fn new(capacity: usize, max_weight: f64) -> Self {
        Self {
            nodes: FxHashMap::with_capacity_and_hasher(capacity, fxhash::FxBuildHasher::default()),
            head: None,
            tail: None,
            capacity,
            current_weight: 0.0,
            max_weight,
            eviction_policy: EvictionPolicy::default(),
            statistics: CacheStatistics::default(),
            usage_pattern: UsagePattern::new(1000),
            adaptive_weight_multiplier: 1.0,
        }
    }

    /// Create a cache with a specific eviction policy.
    pub fn with_policy(capacity: usize, max_weight: f64, policy: EvictionPolicy) -> Self {
        let mut cache = Self::new(capacity, max_weight);
        cache.eviction_policy = policy;
        cache
    }

    /// Insert an item with compilation time tracking.
    ///
    /// # Arguments
    /// * `key` - Key for the item
    /// * `value` - Value to cache
    /// * `weight` - Weight of the item (compilation cost)
    /// * `compilation_time_us` - Time taken to compile in microseconds
    ///
    /// # Returns
    /// * `Some(old_value)` if the key already existed
    /// * `None` if this is a new key
    pub fn insert_with_cost(&mut self, key: K, value: V, weight: f64, compilation_time_us: u64) -> Option<V>
    where
        K: std::fmt::Display,
    {
        self.statistics.insertions += 1;

        // Track compilation cost
        self.usage_pattern.compilation_costs.push_back(weight);
        if self.usage_pattern.compilation_costs.len() > 100 {
            self.usage_pattern.compilation_costs.pop_front();
        }

        // Record access pattern
        self.usage_pattern.record_access(key.to_string(), weight);

        // Adjust weight based on memory pressure
        let adjusted_weight = weight * self.adaptive_weight_multiplier;

        // Check if key already exists - this is an update, not a new insertion
        if let Some(old_node) = self.nodes.get(&key) {
            let old_weight = old_node.weight;
            let old_value = self.remove_node(&key);

            // Update weight tracking for the replacement
            self.current_weight = self.current_weight - old_weight + adjusted_weight;

            // Insert updated node at head (most recently used)
            self.insert_at_head_with_metadata(key, value, adjusted_weight, compilation_time_us);

            old_value
        } else {
            // New key - use look-ahead to determine minimum eviction set
            if !self.make_room_for(adjusted_weight) {
                // Item cannot fit even with maximum eviction
                return None;
            }

            // Room has been made, now insert the new item
            self.current_weight += adjusted_weight;
            self.insert_at_head_with_metadata(key, value, adjusted_weight, compilation_time_us);
            None
        }
    }

    /// Insert or update an item in the cache.
    ///
    /// # Why This Algorithm
    ///
    /// We use a look-ahead eviction strategy to avoid over-eviction. Rather than
    /// adding weight first and then evicting (which can cascade), we calculate
    /// exactly what needs to be evicted before modifying state. This ensures we
    /// evict the minimum necessary items while respecting both capacity and weight
    /// constraints.
    ///
    /// # Arguments
    /// * `key` - Key for the item
    /// * `value` - Value to cache
    /// * `weight` - Weight of the item (compilation cost)
    ///
    /// # Returns
    /// * `Some(old_value)` if the key already existed
    /// * `None` if this is a new key
    pub fn insert(&mut self, key: K, value: V, weight: f64) -> Option<V> {
        self.statistics.insertions += 1;

        // Track compilation cost
        self.usage_pattern.compilation_costs.push_back(weight);
        if self.usage_pattern.compilation_costs.len() > 100 {
            self.usage_pattern.compilation_costs.pop_front();
        }

        // Adjust weight based on memory pressure
        let adjusted_weight = weight * self.adaptive_weight_multiplier;

        // Check if key already exists - this is an update, not a new insertion
        if let Some(old_node) = self.nodes.get(&key) {
            let old_weight = old_node.weight;
            let old_value = self.remove_node(&key);

            // Update weight tracking for the replacement
            self.current_weight = self.current_weight - old_weight + adjusted_weight;

            // Insert updated node at head (most recently used)
            self.insert_at_head(key, value, adjusted_weight);

            old_value
        } else {
            // New key - use look-ahead to determine minimum eviction set
            if !self.make_room_for(adjusted_weight) {
                // Item cannot fit even with maximum eviction
                return None;
            }

            // Room has been made, now insert the new item
            self.current_weight += adjusted_weight;
            self.insert_at_head(key, value, adjusted_weight);
            None
        }
    }

    /// Get an item from the cache, updating its recency.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        if let Some(node) = self.nodes.get_mut(key) {
            self.statistics.hits += 1;

            // Update access tracking
            node.access_count += 1;
            node.last_accessed = Instant::now();

            // Track compilation time saved
            self.statistics.compilation_time_saved_us += node.compilation_time_us;

            // Store the weight before removing the node
            let weight = node.weight;
            let compilation_time = node.compilation_time_us;
            let access_count = node.access_count;
            let created_at = node.created_at;
            let key_clone = key.clone();

            // Move to head (most recently used)
            if let Some(value) = self.remove_node(key) {
                let new_node = LruNode {
                    key: key_clone.clone(),
                    value,
                    weight,
                    prev: None,
                    next: self.head.clone(),
                    access_count,
                    created_at,
                    last_accessed: Instant::now(),
                    compilation_time_us: compilation_time,
                };

                // Re-insert at head with updated metadata
                if let Some(old_head_key) = &self.head {
                    if let Some(old_head) = self.nodes.get_mut(old_head_key) {
                        old_head.prev = Some(key_clone.clone());
                    }
                } else {
                    self.tail = Some(key_clone.clone());
                }

                self.nodes.insert(key_clone.clone(), new_node);
                self.head = Some(key_clone);
            }

            self.nodes.get(key).map(|node| &node.value)
        } else {
            self.statistics.misses += 1;
            None
        }
    }

    /// Peek at an item without updating recency.
    pub fn peek(&self, key: &K) -> Option<&V> {
        self.nodes.get(key).map(|node| &node.value)
    }

    /// Remove an item from the cache.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        if let Some(node) = self.nodes.get(key) {
            let weight = node.weight;
            let value = self.remove_node(key);
            self.current_weight -= weight;
            value
        } else {
            None
        }
    }

    /// Get the current number of items in the cache.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Check if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Get the current total weight of cached items.
    pub fn current_weight(&self) -> f64 {
        self.current_weight
    }

    /// Get the maximum capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Get the maximum weight.
    pub fn max_weight(&self) -> f64 {
        self.max_weight
    }

    /// Clear all items from the cache.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.head = None;
        self.tail = None;
        self.current_weight = 0.0;
        // Keep statistics for analysis
    }

    /// Get current cache statistics.
    pub fn statistics(&self) -> CacheStatistics {
        let mut stats = self.statistics.clone();

        // Calculate derived metrics
        if self.statistics.hits + self.statistics.misses > 0 {
            stats.hit_rate = self.statistics.hits as f64 / (self.statistics.hits + self.statistics.misses) as f64;
        }

        if !self.nodes.is_empty() {
            let total_accesses: usize = self.nodes.values().map(|n| n.access_count).sum();
            stats.avg_access_frequency = total_accesses as f64 / self.nodes.len() as f64;
        }

        stats.memory_pressure = self.current_weight / self.max_weight;

        stats
    }

    /// Reset statistics counters.
    pub fn reset_statistics(&mut self) {
        self.statistics = CacheStatistics::default();
    }

    /// Adapt to memory pressure by adjusting weight multiplier.
    ///
    /// # Arguments
    /// * `pressure` - Memory pressure from 0.0 (low) to 1.0 (high)
    ///
    /// # Why This Design
    ///
    /// Under high memory pressure, we increase the effective weight of items,
    /// causing more aggressive eviction. This helps prevent out-of-memory
    /// conditions while maintaining cache effectiveness.
    pub fn adapt_to_memory_pressure(&mut self, pressure: f64) {
        let clamped_pressure = pressure.clamp(0.0, 1.0);

        // Scale weight multiplier: 0.8x at low pressure, 1.5x at high pressure
        self.adaptive_weight_multiplier = 0.7f64.mul_add(clamped_pressure, 0.8);

        // Update statistics
        self.statistics.memory_pressure = clamped_pressure;

        // If pressure is very high, consider proactive eviction
        if clamped_pressure > 0.9 {
            self.proactive_eviction();
        }
    }

    /// Perform proactive eviction of cold items.
    fn proactive_eviction(&mut self) {
        let threshold = Instant::now().checked_sub(Duration::from_secs(300)).unwrap(); // 5 minutes

        let cold_keys: Vec<K> = self
            .nodes
            .iter()
            .filter(|(_, node)| node.last_accessed < threshold && node.access_count < 2)
            .map(|(k, _)| k.clone())
            .collect();

        for key in cold_keys {
            self.remove(&key);
        }
    }

    /// Check if a key is likely to be hot based on usage patterns.
    pub fn is_likely_hot(&self, key: &K) -> bool
    where
        K: std::fmt::Display,
    {
        self.usage_pattern.is_likely_hot(&key.to_string())
    }

    /// Get the average compilation cost from historical data.
    pub fn average_compilation_cost(&self) -> f64 {
        self.usage_pattern.average_compilation_cost()
    }

    /// Set a new eviction policy.
    pub fn set_eviction_policy(&mut self, policy: EvictionPolicy) {
        self.eviction_policy = policy;
    }

    /// Determine and evict minimum set of items to make room for a new item.
    ///
    /// # Why This Design
    ///
    /// This implements a look-ahead algorithm that calculates the minimum eviction
    /// set before modifying state. This avoids cascading evictions that can occur
    /// when we modify weight first and then check constraints.
    ///
    /// The algorithm respects both capacity and weight constraints while preferring
    /// to evict least-recently-used items when multiple valid eviction sets exist.
    ///
    /// # Returns
    /// * `true` if room can be made (or already exists)
    /// * `false` if the item is too large to ever fit
    fn make_room_for(&mut self, new_weight: f64) -> bool {
        // Item too heavy to ever fit in cache
        if new_weight > self.max_weight {
            return false;
        }

        // Calculate what needs to be freed
        let needs_capacity_eviction = self.nodes.len() >= self.capacity;
        let weight_after_insert = self.current_weight + new_weight;
        let needs_weight_eviction = weight_after_insert > self.max_weight;

        // If no eviction needed, we're done
        if !needs_capacity_eviction && !needs_weight_eviction {
            return true;
        }

        // Collect candidates based on eviction policy
        let candidates = self.collect_eviction_candidates();

        // Calculate minimum eviction set
        let mut evicted_count = 0;
        let mut evicted_weight = 0.0;
        let mut to_evict = Vec::new();

        for (key, weight) in &candidates {
            // Check if we've freed enough
            let count_satisfied = !needs_capacity_eviction || evicted_count > 0;
            let weight_satisfied =
                !needs_weight_eviction || (self.current_weight - evicted_weight + new_weight <= self.max_weight);

            if count_satisfied && weight_satisfied {
                break;
            }

            to_evict.push(key.clone());
            evicted_weight += weight;
            evicted_count += 1;
        }

        // Check if evicting everything would be enough
        if evicted_count == self.nodes.len() && new_weight <= self.max_weight {
            // Clear everything - new item will be the only item
            for key in to_evict {
                self.remove(&key);
            }
            return true;
        }

        // Check if we can satisfy constraints
        let final_count = self.nodes.len() - evicted_count;
        let final_weight = self.current_weight - evicted_weight + new_weight;

        if final_count >= self.capacity || final_weight > self.max_weight {
            // Cannot make enough room
            return false;
        }

        // Perform the evictions
        for key in to_evict {
            if let Some(node) = self.nodes.get(&key) {
                self.statistics.evictions += 1;
                self.statistics.total_weight_evicted += node.weight;
            }
            self.remove(&key);
        }

        true
    }

    /// Collect eviction candidates in order based on the eviction policy.
    ///
    /// # Returns
    /// A vector of (key, weight) pairs in eviction priority order
    fn collect_eviction_candidates(&self) -> Vec<(K, f64)> {
        match self.eviction_policy {
            EvictionPolicy::LeastRecentlyUsed | EvictionPolicy::WeightedLeastRecentlyUsed => {
                // Collect in LRU order (tail to head)
                let mut candidates = Vec::new();
                let mut current = self.tail.clone();
                while let Some(ref key) = current {
                    if let Some(node) = self.nodes.get(key) {
                        candidates.push((key.clone(), node.weight));
                        current.clone_from(&node.prev);
                    } else {
                        break;
                    }
                }

                // For weighted LRU, sort by weight/position score
                if self.eviction_policy == EvictionPolicy::WeightedLeastRecentlyUsed {
                    // Lower score = more likely to evict
                    // Score = weight * (distance_from_tail + 1)
                    let mut scored_candidates: Vec<(K, f64, f64)> = candidates
                        .into_iter()
                        .enumerate()
                        .map(|(idx, (k, w))| {
                            let position = (idx + 1) as f64;
                            let score = w * position;
                            (k, w, score)
                        })
                        .collect();

                    scored_candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

                    scored_candidates.into_iter().map(|(k, w, _)| (k, w)).collect()
                } else {
                    candidates
                }
            }
            EvictionPolicy::WeightPriority => {
                // Sort by weight (lowest first)
                let mut candidates: Vec<(K, f64)> = self.nodes.iter().map(|(k, n)| (k.clone(), n.weight)).collect();

                candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

                candidates
            }
        }
    }

    /// Insert a new node at the head of the list.
    fn insert_at_head(&mut self, key: K, value: V, weight: f64) {
        self.insert_at_head_with_metadata(key, value, weight, 0);
    }

    /// Insert a new node at the head of the list with full metadata.
    fn insert_at_head_with_metadata(&mut self, key: K, value: V, weight: f64, compilation_time_us: u64) {
        let old_head = self.head.clone();
        let now = Instant::now();

        let new_node = LruNode {
            key: key.clone(),
            value,
            weight,
            prev: None,
            next: old_head.clone(),
            access_count: 1,
            created_at: now,
            last_accessed: now,
            compilation_time_us,
        };

        self.nodes.insert(key.clone(), new_node);

        if let Some(old_head_key) = old_head {
            if let Some(old_head_node) = self.nodes.get_mut(&old_head_key) {
                old_head_node.prev = Some(key.clone());
            }
        } else {
            // First item - also set as tail
            self.tail = Some(key.clone());
        }

        self.head = Some(key);
    }

    /// Remove a node from the list and return its value.
    fn remove_node(&mut self, key: &K) -> Option<V> {
        if let Some(node) = self.nodes.remove(key) {
            // Update prev node's next pointer
            if let Some(prev_key) = &node.prev {
                if let Some(prev_node) = self.nodes.get_mut(prev_key) {
                    prev_node.next.clone_from(&node.next);
                }
            } else {
                // This was the head
                self.head.clone_from(&node.next);
            }

            // Update next node's prev pointer
            if let Some(next_key) = &node.next {
                if let Some(next_node) = self.nodes.get_mut(next_key) {
                    next_node.prev.clone_from(&node.prev);
                }
            } else {
                // This was the tail
                self.tail.clone_from(&node.prev);
            }

            Some(node.value)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_insertion_and_retrieval() {
        let mut cache = WeightedLruCache::new(3, 100.0);

        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 20.0);
        cache.insert("c", 3, 30.0);

        assert_eq!(cache.len(), 3);
        assert_eq!(cache.current_weight(), 60.0);
        assert_eq!(cache.get(&"a"), Some(&1));
        assert_eq!(cache.get(&"b"), Some(&2));
        assert_eq!(cache.get(&"c"), Some(&3));
    }

    #[test]
    fn test_capacity_eviction() {
        let mut cache = WeightedLruCache::new(2, 1000.0);

        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 20.0);

        // This should evict one item due to capacity
        cache.insert("c", 3, 30.0);

        assert_eq!(cache.len(), 2);
        // Should have evicted the LRU item
        assert_eq!(cache.get(&"a"), None);
        assert_eq!(cache.get(&"b"), Some(&2));
        assert_eq!(cache.get(&"c"), Some(&3));
    }

    #[test]
    fn test_weight_eviction() {
        let mut cache = WeightedLruCache::new(10, 50.0);

        cache.insert("a", 1, 20.0);
        cache.insert("b", 2, 20.0);

        // This should evict items due to weight limit
        cache.insert("c", 3, 20.0);

        assert!(cache.current_weight() <= 50.0);
        assert!(cache.len() <= 2);
    }

    #[test]
    fn test_lru_ordering() {
        let mut cache = WeightedLruCache::new(3, 1000.0);

        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 10.0);
        cache.insert("c", 3, 10.0);

        // Access 'a' to make it most recently used
        cache.get(&"a");

        // Insert new item, should evict 'b' (least recently used)
        cache.insert("d", 4, 10.0);

        assert_eq!(cache.get(&"a"), Some(&1));
        assert_eq!(cache.get(&"b"), None);
        assert_eq!(cache.get(&"c"), Some(&3));
        assert_eq!(cache.get(&"d"), Some(&4));
    }

    #[test]
    fn test_update_existing_key() {
        let mut cache = WeightedLruCache::new(3, 1000.0);

        cache.insert("a", 1, 10.0);
        let old_value = cache.insert("a", 10, 20.0);

        assert_eq!(old_value, Some(1));
        assert_eq!(cache.get(&"a"), Some(&10));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.current_weight(), 20.0);
    }

    #[test]
    fn test_peek_does_not_update_recency() {
        let mut cache = WeightedLruCache::new(2, 1000.0);

        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 10.0);

        // Peek at 'a' - should not update recency
        assert_eq!(cache.peek(&"a"), Some(&1));

        // Insert new item - should still evict 'a' since peek didn't update recency
        cache.insert("c", 3, 10.0);

        assert_eq!(cache.get(&"a"), None);
        assert_eq!(cache.get(&"b"), Some(&2));
        assert_eq!(cache.get(&"c"), Some(&3));
    }

    #[test]
    fn test_clear() {
        let mut cache = WeightedLruCache::new(3, 1000.0);

        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 20.0);

        cache.clear();

        assert_eq!(cache.len(), 0);
        assert_eq!(cache.current_weight(), 0.0);
        assert_eq!(cache.get(&"a"), None);
        assert_eq!(cache.get(&"b"), None);
    }

    #[test]
    fn test_weight_priority_policy() {
        let mut cache = WeightedLruCache::with_policy(2, 1000.0, EvictionPolicy::WeightPriority);

        cache.insert("high", 1, 100.0);
        cache.insert("low", 2, 10.0);

        // Insert new item - should evict low weight item regardless of recency
        cache.insert("medium", 3, 50.0);

        assert_eq!(cache.get(&"high"), Some(&1));
        assert_eq!(cache.get(&"low"), None); // Evicted due to low weight
        assert_eq!(cache.get(&"medium"), Some(&3));
    }

    #[test]
    fn test_look_ahead_eviction_algorithm() {
        // Test that look-ahead prevents over-eviction
        let mut cache = WeightedLruCache::new(3, 100.0);

        // Insert items with total weight 90
        cache.insert("a", 1, 30.0);
        cache.insert("b", 2, 30.0);
        cache.insert("c", 3, 30.0);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.current_weight(), 90.0);

        // Insert item that requires evicting exactly one item
        cache.insert("d", 4, 25.0);

        // Should have evicted only one item (the LRU one)
        assert_eq!(cache.len(), 3);
        assert!(cache.current_weight() <= 100.0);
        assert_eq!(cache.get(&"a"), None); // LRU item evicted
        assert_eq!(cache.get(&"b"), Some(&2));
        assert_eq!(cache.get(&"c"), Some(&3));
        assert_eq!(cache.get(&"d"), Some(&4));
    }

    #[test]
    fn test_item_too_large_to_fit() {
        let mut cache = WeightedLruCache::new(3, 100.0);

        // Insert an item that's larger than max_weight
        let result = cache.insert("huge", 1, 150.0);

        // Should not insert the item
        assert_eq!(result, None);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.current_weight(), 0.0);
    }

    #[test]
    fn test_statistics_tracking() {
        let mut cache = WeightedLruCache::new(3, 100.0);

        // Insert some items
        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 20.0);

        // Test hits and misses
        assert!(cache.get(&"a").is_some()); // Hit
        assert!(cache.get(&"c").is_none()); // Miss
        assert!(cache.get(&"b").is_some()); // Hit

        let stats = cache.statistics();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.insertions, 2);
        assert!(stats.hit_rate > 0.6 && stats.hit_rate < 0.7);
    }

    #[test]
    fn test_memory_pressure_adaptation() {
        let mut cache = WeightedLruCache::new(3, 100.0);

        // Insert items with normal weight
        cache.insert("a", 1, 30.0);
        cache.insert("b", 2, 30.0);

        // Adapt to high memory pressure
        cache.adapt_to_memory_pressure(0.9);

        // New items should be weighted more heavily
        cache.insert("c", 3, 30.0); // With multiplier ~1.33, effective weight ~40

        // Should have evicted more aggressively due to increased weight multiplier
        assert!(cache.len() <= 3);

        // Check that adaptive weight multiplier was increased
        assert!(cache.adaptive_weight_multiplier > 1.0);

        // The actual memory pressure is based on current_weight/max_weight
        let stats = cache.statistics();
        assert!(stats.memory_pressure <= 1.0); // Should not exceed max
    }

    #[test]
    fn test_insert_with_cost() {
        let mut cache: WeightedLruCache<String, i32> = WeightedLruCache::new(3, 100.0);

        // Insert with compilation time tracking
        cache.insert_with_cost("a".to_string(), 1, 10.0, 1000);
        cache.insert_with_cost("b".to_string(), 2, 20.0, 2000);

        // Access items to track saved compilation time
        cache.get(&"a".to_string());
        cache.get(&"b".to_string());

        let stats = cache.statistics();
        assert_eq!(stats.compilation_time_saved_us, 3000);
    }

    #[test]
    fn test_eviction_statistics() {
        let mut cache = WeightedLruCache::new(2, 50.0);

        cache.insert("a", 1, 20.0);
        cache.insert("b", 2, 20.0);
        cache.insert("c", 3, 20.0); // Should evict 'a'

        let stats = cache.statistics();
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.total_weight_evicted, 20.0);
    }

    #[test]
    fn test_average_compilation_cost() {
        let mut cache = WeightedLruCache::new(5, 500.0);

        // Insert items with varying costs
        cache.insert("a", 1, 10.0);
        cache.insert("b", 2, 20.0);
        cache.insert("c", 3, 30.0);
        cache.insert("d", 4, 40.0);

        // Average should be tracked
        let avg = cache.average_compilation_cost();
        assert!(avg > 0.0);
    }

    #[test]
    fn test_hot_key_detection() {
        let mut cache: WeightedLruCache<String, i32> = WeightedLruCache::new(3, 100.0);

        // Access pattern to make 'hot_key' hot
        for _ in 0..10 {
            cache.insert_with_cost("hot_key".to_string(), 1, 100.0, 5000);
            cache.get(&"hot_key".to_string());
        }

        // Check if key is detected as hot
        assert!(cache.is_likely_hot(&"hot_key".to_string()));
        assert!(!cache.is_likely_hot(&"cold_key".to_string()));
    }

    #[test]
    fn test_cascade_eviction_prevention() {
        // Test that we don't evict everything when not necessary
        let mut cache = WeightedLruCache::new(4, 100.0);

        cache.insert("a", 1, 20.0);
        cache.insert("b", 2, 20.0);
        cache.insert("c", 3, 20.0);
        cache.insert("d", 4, 20.0);
        assert_eq!(cache.len(), 4);

        // Insert item that needs exactly 2 evictions
        cache.insert("e", 5, 45.0);

        // Should have evicted exactly 2 items, not all 4
        assert_eq!(cache.len(), 3);
        assert!(cache.current_weight() <= 100.0);
        // The two LRU items should be gone
        assert_eq!(cache.get(&"a"), None);
        assert_eq!(cache.get(&"b"), None);
        // The more recent items should remain
        assert_eq!(cache.get(&"c"), Some(&3));
        assert_eq!(cache.get(&"d"), Some(&4));
        assert_eq!(cache.get(&"e"), Some(&5));
    }
}
