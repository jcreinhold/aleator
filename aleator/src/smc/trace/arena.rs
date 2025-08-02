//! Generational arena for efficient trace memory management in SMC.
//!
//! This module implements a generational arena allocator optimized for particle
//! trace storage. The arena provides O(1) allocation and deallocation with
//! generation tracking to prevent use-after-free bugs.
//!
//! # Design Rationale
//!
//! During SMC resampling, particles are frequently cloned, leading to massive
//! allocation overhead (34.15% of execution time). This arena eliminates that
//! overhead by:
//!
//! 1. Pre-allocating memory for traces
//! 2. Reusing freed slots via a free list
//! 3. Using generation counters for memory safety
//! 4. Providing O(1) allocation/deallocation
//!
//! The design is inspired by game engine entity-component systems where similar
//! patterns of allocation, cloning, and bulk updates occur.

use std::sync::atomic::{AtomicU32, Ordering};
use tracing::{debug, trace};

/// Handle to an object in the arena.
///
/// Handles are 64-bit values containing:
/// - 32-bit index into the arena
/// - 32-bit generation counter
///
/// This prevents use-after-free by ensuring handles become invalid
/// when their slot is reused.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArenaRef {
    /// Index into the arena's slot array
    index: u32,
    /// Generation counter for this slot
    generation: u32,
}

impl ArenaRef {
    /// Create a new arena reference.
    ///
    /// # Safety
    /// This is marked unsafe because creating an invalid reference
    /// could lead to panics or incorrect behavior. Only the arena
    /// should create these.
    #[inline]
    pub(crate) const unsafe fn new_unchecked(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Get the index component.
    #[inline]
    pub const fn index(&self) -> u32 {
        self.index
    }

    /// Get the generation component.
    #[inline]
    pub const fn generation(&self) -> u32 {
        self.generation
    }
}

/// Slot in the arena containing value and generation.
#[derive(Debug)]
struct Slot<T> {
    /// The stored value, None if slot is free
    value: Option<T>,
    /// Generation counter for this slot
    generation: u32,
}

/// Generational arena for efficient allocation and deallocation.
///
/// # Type Parameters
///
/// - `T`: The type of values stored in the arena
///
/// # Thread Safety
///
/// The arena is not thread-safe. For concurrent access, wrap in
/// `Arc<RwLock<GenerationalArena<T>>>` or similar.
#[derive(Debug)]
pub struct GenerationalArena<T> {
    /// Storage slots
    slots: Vec<Slot<T>>,
    /// Free list for O(1) allocation
    free_list: Vec<u32>,
    /// Global generation counter
    generation: AtomicU32,
    /// Statistics for monitoring
    stats: ArenaStats,
}

/// Statistics for arena performance monitoring.
#[derive(Debug, Default, Clone)]
pub struct ArenaStats {
    /// Total allocations performed
    pub allocations: u64,
    /// Total deallocations performed
    pub deallocations: u64,
    /// Current number of live objects
    pub live_objects: usize,
    /// High water mark of live objects
    pub max_live_objects: usize,
    /// Number of slots in arena
    pub capacity: usize,
}

impl<T> GenerationalArena<T> {
    /// Create a new arena with default capacity.
    pub fn new() -> Self {
        Self::with_capacity(1024)
    }

    /// Create a new arena with specified initial capacity.
    ///
    /// The arena will pre-allocate space for `capacity` objects.
    /// It can grow beyond this, but pre-allocation avoids
    /// reallocation during the critical path.
    pub fn with_capacity(capacity: usize) -> Self {
        debug!("Creating generational arena with capacity {}", capacity);

        let mut slots = Vec::with_capacity(capacity);
        let mut free_list = Vec::with_capacity(capacity);

        // Initialize free list in reverse order for better cache locality
        // (most recently freed slots are reused first)
        for i in (0..capacity).rev() {
            slots.push(Slot {
                value: None,
                generation: 0,
            });
            free_list.push(i as u32);
        }

        Self {
            slots,
            free_list,
            generation: AtomicU32::new(1), // Start at 1 to avoid 0 generation
            stats: ArenaStats {
                capacity,
                ..Default::default()
            },
        }
    }

    /// Insert a value into the arena, returning a handle.
    ///
    /// # Performance
    ///
    /// O(1) when free slots are available, O(n) when growth is needed.
    ///
    /// # Panics
    ///
    /// Panics if more than 2^32 objects are allocated (extremely unlikely).
    pub fn insert(&mut self, value: T) -> ArenaRef {
        trace!("Inserting value into arena");

        // Get a free slot or allocate a new one
        let index = if let Some(idx) = self.free_list.pop() {
            trace!("Reusing freed slot {}", idx);
            idx
        } else {
            // Need to grow the arena
            let idx = self.slots.len() as u32;
            assert!(idx != u32::MAX, "Arena index overflow - too many allocations");

            trace!(
                "Growing arena from {} to {}",
                self.slots.len(),
                self.slots.len().saturating_add(1)
            );
            self.slots.push(Slot {
                value: None,
                generation: 0,
            });
            self.stats.capacity = self.slots.len();
            idx
        };

        // Get next generation, handling overflow gracefully
        let generation = self.generation.fetch_add(1, Ordering::Relaxed);
        if generation == u32::MAX {
            // Reset to 1, accepting that some handles might become valid again
            self.generation.store(1, Ordering::Relaxed);
            debug!("Generation counter overflow, resetting to 1");
        }

        // Store the value
        // SAFETY: index was just validated to be in bounds either from free_list or by growing the slots vector
        debug_assert!(
            index < self.slots.len() as u32,
            "Index {index} should be valid after allocation"
        );

        // Use safe indexing to avoid panic
        if let Some(slot) = self.slots.get_mut(index as usize) {
            *slot = Slot {
                value: Some(value),
                generation,
            };
        } else {
            debug_assert!(false, "Index {index} should be valid after allocation");
        }

        // Update statistics
        self.stats.allocations = self.stats.allocations.saturating_add(1);
        self.stats.live_objects = self.stats.live_objects.saturating_add(1);
        if self.stats.live_objects > self.stats.max_live_objects {
            self.stats.max_live_objects = self.stats.live_objects;
        }

        trace!(
            "Allocated at index {} with generation {}, {} live objects",
            index, generation, self.stats.live_objects
        );

        // SAFETY: We just created this reference with valid index and generation
        unsafe { ArenaRef::new_unchecked(index, generation) }
    }

    /// Get an immutable reference to a value in the arena.
    ///
    /// Returns None if the handle is invalid (wrong generation or out of bounds).
    ///
    /// # Performance
    ///
    /// O(1) with good cache locality.
    #[inline]
    pub fn get(&self, handle: ArenaRef) -> Option<&T> {
        self.slots
            .get(handle.index as usize)
            .filter(|slot| slot.generation == handle.generation)
            .and_then(|slot| slot.value.as_ref())
    }

    /// Get a mutable reference to a value in the arena.
    ///
    /// Returns None if the handle is invalid (wrong generation or out of bounds).
    #[inline]
    pub fn get_mut(&mut self, handle: ArenaRef) -> Option<&mut T> {
        self.slots
            .get_mut(handle.index as usize)
            .filter(|slot| slot.generation == handle.generation)
            .and_then(|slot| slot.value.as_mut())
    }

    /// Remove a value from the arena.
    ///
    /// Returns the value if the handle was valid, None otherwise.
    /// The slot is added to the free list for reuse.
    ///
    /// # Performance
    ///
    /// O(1) operation.
    pub fn remove(&mut self, handle: ArenaRef) -> Option<T> {
        if let Some(slot) = self.slots.get_mut(handle.index as usize) {
            if slot.generation == handle.generation {
                trace!(
                    "Removing value at index {} generation {}",
                    handle.index, handle.generation
                );

                // Take the value and increment generation
                let value = slot.value.take()?;
                slot.generation = slot.generation.wrapping_add(1);

                // Add to free list
                self.free_list.push(handle.index);

                // Update statistics
                self.stats.deallocations = self.stats.deallocations.saturating_add(1);
                self.stats.live_objects = self.stats.live_objects.saturating_sub(1);

                return Some(value);
            }
        }
        None
    }

    /// Check if a handle is valid.
    #[inline]
    pub fn contains(&self, handle: ArenaRef) -> bool {
        self.slots
            .get(handle.index as usize)
            .is_some_and(|slot| slot.generation == handle.generation && slot.value.is_some())
    }

    /// Get current statistics.
    pub const fn stats(&self) -> &ArenaStats {
        &self.stats
    }

    /// Clear all values from the arena.
    ///
    /// This invalidates all existing handles but maintains allocated capacity.
    pub fn clear(&mut self) {
        trace!("Clearing arena with {} live objects", self.stats.live_objects);

        // Clear all slots and rebuild free list
        self.free_list.clear();
        for (i, slot) in self.slots.iter_mut().enumerate().rev() {
            if slot.value.is_some() {
                slot.value = None;
                slot.generation = slot.generation.wrapping_add(1);
            }
            self.free_list.push(i as u32);
        }

        // Reset statistics
        self.stats.deallocations = self.stats.deallocations.saturating_add(self.stats.live_objects as u64);
        self.stats.live_objects = 0;
    }

    /// Get the current capacity of the arena.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Get the number of live objects in the arena.
    #[inline]
    pub const fn len(&self) -> usize {
        self.stats.live_objects
    }

    /// Check if the arena is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.stats.live_objects == 0
    }

    /// Iterate over all valid (handle, value) pairs.
    ///
    /// This is useful for bulk operations or debugging.
    pub fn iter(&self) -> impl Iterator<Item = (ArenaRef, &T)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.value.as_ref().map(|value| {
                // SAFETY: If value exists, the slot is valid
                let handle = unsafe { ArenaRef::new_unchecked(i as u32, slot.generation) };
                (handle, value)
            })
        })
    }

    /// Reserve capacity for at least `additional` more elements.
    pub fn reserve(&mut self, additional: usize) {
        let new_capacity = self.slots.len().saturating_add(additional);
        self.slots.reserve(additional);
        self.free_list.reserve(additional);

        // Pre-allocate the new slots
        for i in self.slots.len()..new_capacity {
            self.slots.push(Slot {
                value: None,
                generation: 0,
            });
            self.free_list.push(i as u32);
        }

        self.stats.capacity = self.slots.capacity();
        debug!("Reserved arena capacity to {}", self.stats.capacity);
    }
}

impl<T> Default for GenerationalArena<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_basic_operations() {
        let mut arena = GenerationalArena::new();

        // Insert and retrieve
        let handle1 = arena.insert(42);
        assert_eq!(arena.get(handle1), Some(&42));
        assert_eq!(arena.len(), 1);

        // Insert another
        let handle2 = arena.insert(99);
        assert_eq!(arena.get(handle2), Some(&99));
        assert_eq!(arena.len(), 2);

        // Remove first
        let removed = arena.remove(handle1);
        assert_eq!(removed, Some(42));
        assert_eq!(arena.get(handle1), None);
        assert_eq!(arena.len(), 1);

        // Reuse slot
        let handle3 = arena.insert(123);
        assert_eq!(handle3.index(), handle1.index()); // Same slot
        assert_ne!(handle3.generation(), handle1.generation()); // Different generation
        assert_eq!(arena.get(handle3), Some(&123));
        assert_eq!(arena.get(handle1), None); // Old handle invalid
    }

    #[test]
    fn test_arena_growth() {
        let mut arena = GenerationalArena::with_capacity(2);

        let h1 = arena.insert(1);
        let h2 = arena.insert(2);
        let h3 = arena.insert(3); // Should trigger growth

        assert_eq!(arena.get(h1), Some(&1));
        assert_eq!(arena.get(h2), Some(&2));
        assert_eq!(arena.get(h3), Some(&3));
        assert!(arena.capacity() >= 3);
    }

    #[test]
    fn test_arena_clear() {
        let mut arena = GenerationalArena::new();

        let handles: Vec<_> = (0..10).map(|i| arena.insert(i)).collect();
        assert_eq!(arena.len(), 10);

        arena.clear();
        assert_eq!(arena.len(), 0);

        // All handles should be invalid
        for handle in handles {
            assert_eq!(arena.get(handle), None);
        }
    }

    #[test]
    fn test_arena_statistics() {
        let mut arena = GenerationalArena::new();

        let h1 = arena.insert(1);
        let h2 = arena.insert(2);
        let _h3 = arena.insert(3);

        let stats = arena.stats();
        assert_eq!(stats.allocations, 3);
        assert_eq!(stats.live_objects, 3);
        assert_eq!(stats.max_live_objects, 3);

        arena.remove(h1);
        arena.remove(h2);

        let stats = arena.stats();
        assert_eq!(stats.deallocations, 2);
        assert_eq!(stats.live_objects, 1);
        assert_eq!(stats.max_live_objects, 3);
    }

    #[test]
    fn test_arena_iteration() {
        let mut arena = GenerationalArena::new();

        let h1 = arena.insert("first");
        let _h2 = arena.insert("second");
        let _removed = arena.remove(h1);
        let _h3 = arena.insert("third");

        let items: Vec<_> = arena.iter().collect();
        assert_eq!(items.len(), 2);

        // Check that we get the right values
        let values: Vec<_> = items.iter().map(|(_, v)| v).collect();
        assert!(values.contains(&&&"second"));
        assert!(values.contains(&&&"third"));
        assert!(!values.contains(&&&"first"));

        // Check that handles are valid
        for (handle, _) in items {
            assert!(arena.contains(handle));
        }
    }
}
