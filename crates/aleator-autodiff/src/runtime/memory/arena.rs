//! Thread-local arena allocator for Value temporaries.
//!
//! Inspired by game engine frame allocators that reset each frame,
//! this arena provides extremely fast allocation for temporary values
//! during gradient computation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::inline_always)]
#![allow(clippy::undocumented_unsafe_blocks)] // Arena allocator requires careful unsafe usage

use std::cell::RefCell;
use std::mem::MaybeUninit;

use crate::compiler::graphs::nodes::NodeId;

/// Thread-local arena for Value temporaries.
///
/// This arena uses a bump allocator pattern for O(1) allocation
/// and bulk deallocation. It's designed specifically for the
/// allocation patterns of autodiff Value operations.
pub struct ValueArena {
    /// Storage for `NodeId` values
    nodes: Vec<MaybeUninit<NodeId>>,
    /// Current allocation position
    cursor: usize,
    /// Generation counter for detecting use-after-reset
    generation: u32,
    /// Statistics for tuning
    #[cfg(debug_assertions)]
    stats: ArenaStats,
}

#[cfg(debug_assertions)]
#[derive(Debug, Default)]
struct ArenaStats {
    allocations: usize,
    resets: usize,
    peak_usage: usize,
    total_allocated: usize,
}

impl ValueArena {
    /// Initial capacity - tuned for typical gradient computations
    const INITIAL_CAPACITY: usize = 1024;
    /// Maximum capacity to prevent runaway growth
    const MAX_CAPACITY: usize = 65536;
    /// Growth factor when expanding
    const GROWTH_FACTOR: usize = 2;

    /// Create a new arena with default capacity.
    pub fn new() -> Self {
        Self::with_capacity(Self::INITIAL_CAPACITY)
    }

    /// Create a new arena with specified capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.min(Self::MAX_CAPACITY);
        let mut nodes = Vec::with_capacity(capacity);
        // SAFETY: MaybeUninit doesn't require initialization
        unsafe {
            nodes.set_len(capacity);
        }

        Self {
            nodes,
            cursor: 0,
            generation: 1, // Start at 1 to make 0 an invalid generation
            #[cfg(debug_assertions)]
            stats: ArenaStats::default(),
        }
    }

    /// Allocate space for a `NodeId`.
    ///
    /// Returns a reference to the allocated `NodeId` that lives as long
    /// as the arena isn't reset.
    ///
    /// # Performance
    ///
    /// This is designed to be inlined and compile to just a few instructions:
    /// 1. Bounds check (predicted true)
    /// 2. Write value
    /// 3. Increment cursor
    /// 4. Return reference
    #[inline(always)]
    pub fn alloc_node(&mut self, id: NodeId) -> (&NodeId, u32) {
        #[cfg(debug_assertions)]
        {
            self.stats.allocations += 1;
            self.stats.total_allocated += 1;
            self.stats.peak_usage = self.stats.peak_usage.max(self.cursor + 1);
        }

        // Fast path: space available
        if self.cursor < self.nodes.len() {
            unsafe {
                // SAFETY: cursor is within bounds, checked above
                let ptr = self.nodes.as_mut_ptr().add(self.cursor);
                (*ptr).write(id);
                self.cursor += 1;
                (&*ptr.cast::<NodeId>(), self.generation)
            }
        } else {
            // Slow path: need to grow
            self.grow_and_alloc(id)
        }
    }

    /// Slow path for allocation when growth is needed.
    #[cold]
    #[inline(never)]
    fn grow_and_alloc(&mut self, id: NodeId) -> (&NodeId, u32) {
        let old_capacity = self.nodes.capacity();
        let new_capacity = (old_capacity * Self::GROWTH_FACTOR).min(Self::MAX_CAPACITY);

        assert!(
            (new_capacity != old_capacity),
            "ValueArena: exceeded maximum capacity of {} nodes",
            Self::MAX_CAPACITY
        );

        // Grow the storage
        self.nodes.reserve(new_capacity - old_capacity);
        unsafe {
            self.nodes.set_len(new_capacity);
        }

        // Now allocate (will succeed due to growth)
        self.alloc_node(id)
    }

    /// Reset the arena for reuse.
    ///
    /// This is O(1) - just resets the cursor and increments generation.
    /// The allocated memory is retained for reuse.
    #[inline]
    pub fn reset(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.stats.resets += 1;
            if self.stats.resets % 1000 == 0 {
                tracing::debug!(
                    "Arena stats: {} allocations, {} resets, peak usage: {}/{}, total: {}",
                    self.stats.allocations,
                    self.stats.resets,
                    self.stats.peak_usage,
                    self.nodes.capacity(),
                    self.stats.total_allocated
                );
            }
        }

        self.cursor = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1; // Skip 0 as it's used for invalid
        }
    }

    /// Get current generation for validation.
    #[inline(always)]
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Get current memory usage statistics.
    #[cfg(debug_assertions)]
    pub fn stats(&self) -> String {
        format!(
            "Arena: {}/{} used, {} allocations, {} resets, peak: {}",
            self.cursor,
            self.nodes.capacity(),
            self.stats.allocations,
            self.stats.resets,
            self.stats.peak_usage
        )
    }
}

impl Default for ValueArena {
    fn default() -> Self {
        Self::new()
    }
}

// Thread-local arena instance.
thread_local! {
    static VALUE_ARENA: RefCell<ValueArena> = RefCell::new(ValueArena::new());
}

/// RAII guard for arena scope.
///
/// Creating this guard marks the beginning of an arena scope.
/// When the guard is dropped, the arena is reset, making all
/// allocations from this scope invalid.
///
/// # Example
///
/// ```rust,ignore
/// {
///     let _scope = ArenaScope::new();
///     // ... perform gradient computation with arena allocations ...
/// } // Arena automatically reset here
/// ```
pub struct ArenaScope {
    /// We don't store anything, just use RAII for reset
    _private: (),
}

impl Default for ArenaScope {
    fn default() -> Self {
        Self::new()
    }
}

impl ArenaScope {
    /// Begin a new arena scope.
    ///
    /// The arena will be reset when this scope is dropped.
    #[inline]
    pub fn new() -> Self {
        Self { _private: () }
    }

    /// Allocate a node in the current scope.
    ///
    /// This is a convenience method that accesses the thread-local arena.
    /// Returns the `NodeId` value (not a reference) and the generation.
    #[inline(always)]
    pub fn alloc_node(id: NodeId) -> (NodeId, u32) {
        VALUE_ARENA.with(|arena| {
            let mut arena_ref = arena.borrow_mut();
            let (node_ref, generation) = arena_ref.alloc_node(id);
            (*node_ref, generation)
        })
    }

    /// Get the current generation.
    #[inline(always)]
    pub fn generation() -> u32 {
        VALUE_ARENA.with(|arena| arena.borrow().generation())
    }
}

impl Drop for ArenaScope {
    fn drop(&mut self) {
        VALUE_ARENA.with(|arena| {
            arena.borrow_mut().reset();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_basic_allocation() {
        let mut arena = ValueArena::with_capacity(10);
        let generation = arena.generation();

        // Allocate some nodes
        let (node1_ref, gen1) = arena.alloc_node(NodeId(1));
        let node1 = *node1_ref;
        let (node2_ref, gen2) = arena.alloc_node(NodeId(2));
        let node2 = *node2_ref;
        let (node3_ref, gen3) = arena.alloc_node(NodeId(3));
        let node3 = *node3_ref;

        assert_eq!(node1.0, 1);
        assert_eq!(node2.0, 2);
        assert_eq!(node3.0, 3);
        assert_eq!(gen1, generation);
        assert_eq!(gen2, generation);
        assert_eq!(gen3, generation);
    }

    #[test]
    fn test_arena_reset() {
        let mut arena = ValueArena::with_capacity(10);
        let gen1 = arena.generation();

        // Allocate and reset
        let (_node1, _) = arena.alloc_node(NodeId(1));
        arena.reset();
        let gen2 = arena.generation();

        assert_ne!(gen1, gen2);

        // Can allocate again after reset
        let (node2, generation) = arena.alloc_node(NodeId(2));
        assert_eq!(node2.0, 2);
        assert_eq!(generation, gen2);
    }

    #[test]
    fn test_arena_growth() {
        let mut arena = ValueArena::with_capacity(2);

        // Allocate more than initial capacity
        for i in 0..10 {
            let (node, _) = arena.alloc_node(NodeId(i));
            assert_eq!(node.0, i);
        }
    }

    #[test]
    fn test_arena_scope() {
        {
            let _scope = ArenaScope::new();
            let gen1 = ArenaScope::generation();

            // Allocate in scope
            let (node1, generation) = ArenaScope::alloc_node(NodeId(1));
            assert_eq!(generation, gen1);
            assert_eq!(node1.0, 1);
        } // Arena reset here

        // New scope has different generation
        {
            let _scope = ArenaScope::new();
            let gen2 = ArenaScope::generation();
            assert_ne!(gen2, 1);
        }
    }

    #[test]
    #[should_panic(expected = "exceeded maximum capacity")]
    fn test_arena_max_capacity() {
        let mut arena = ValueArena::with_capacity(ValueArena::MAX_CAPACITY);

        // Try to allocate beyond max capacity
        for i in 0..=ValueArena::MAX_CAPACITY {
            arena.alloc_node(NodeId(i));
        }
    }
}
