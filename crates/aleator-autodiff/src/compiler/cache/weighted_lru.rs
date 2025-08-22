//! Weighted LRU cache for intelligent eviction.
//!
//! This module provides a LRU cache that considers item "weight" (compilation cost)
//! when making eviction decisions, keeping expensive compilations cached longer.

use fxhash::FxHashMap;
use std::hash::Hash;

/// Eviction policy for weighted LRU cache.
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
}

/// Weighted LRU cache that considers item weight for eviction decisions.
///
/// This cache is designed for compilation graphs where some items are much
/// more expensive to recreate than others. By considering weight (compilation cost)
/// in eviction decisions, we can improve overall cache efficiency.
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
}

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
        }
    }

    /// Create a cache with a specific eviction policy.
    pub fn with_policy(capacity: usize, max_weight: f64, policy: EvictionPolicy) -> Self {
        let mut cache = Self::new(capacity, max_weight);
        cache.eviction_policy = policy;
        cache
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
        // Check if key already exists - this is an update, not a new insertion
        if let Some(old_node) = self.nodes.get(&key) {
            let old_weight = old_node.weight;
            let old_value = self.remove_node(&key);

            // Update weight tracking for the replacement
            self.current_weight = self.current_weight - old_weight + weight;

            // Insert updated node at head (most recently used)
            self.insert_at_head(key, value, weight);

            old_value
        } else {
            // New key - use look-ahead to determine minimum eviction set
            if !self.make_room_for(weight) {
                // Item cannot fit even with maximum eviction
                return None;
            }

            // Room has been made, now insert the new item
            self.current_weight += weight;
            self.insert_at_head(key, value, weight);
            None
        }
    }

    /// Get an item from the cache, updating its recency.
    pub fn get(&mut self, key: &K) -> Option<&V> {
        if let Some(node) = self.nodes.get(key) {
            // Store the weight before removing the node
            let weight = node.weight;
            let key_clone = key.clone();

            // Move to head (most recently used)
            if let Some(value) = self.remove_node(key) {
                self.insert_at_head(key_clone, value, weight);
            }

            self.nodes.get(key).map(|node| &node.value)
        } else {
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
                while let Some(key) = current {
                    if let Some(node) = self.nodes.get(&key) {
                        candidates.push((key.clone(), node.weight));
                        current = node.prev.clone();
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
        let old_head = self.head.clone();

        let new_node = LruNode {
            key: key.clone(),
            value,
            weight,
            prev: None,
            next: old_head.clone(),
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
