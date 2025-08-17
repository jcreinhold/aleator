//! Stack slot pooling for native function calls.
//!
//! Design rationale: Native transform functions require stack slots for output
//! parameters. Creating new slots for each call causes fragmentation. Pooling
//! reuses slots, improving cache locality and reducing allocation overhead.

use cranelift::prelude::*;
use cranelift_codegen::ir::StackSlot;

/// Pool for reusing stack slots in JIT compilation.
///
/// Stack slots are used for passing output parameters to native functions
/// that return multiple values (e.g., value + jacobian). Pooling avoids
/// repeated allocation and improves memory locality.
pub struct StackSlotPool {
    /// Available slot pairs for functions returning (value, jacobian)
    free_pairs: Vec<(StackSlot, StackSlot)>,
    /// Single slots for simpler operations
    free_singles: Vec<StackSlot>,
    /// Maximum pool size to prevent unbounded growth
    max_pairs: usize,
    max_singles: usize,
    /// Statistics for optimization tuning
    #[cfg(debug_assertions)]
    stats: PoolStats,
}

#[cfg(debug_assertions)]
#[derive(Debug, Default)]
struct PoolStats {
    pair_hits: usize,
    pair_misses: usize,
    single_hits: usize,
    single_misses: usize,
    peak_pairs: usize,
    peak_singles: usize,
}

impl StackSlotPool {
    /// Create a new pool with default limits.
    ///
    /// Default limits based on typical NUTS models:
    /// - 32 slot pairs (for transform operations)
    /// - 64 single slots (for temporaries)
    pub fn new() -> Self {
        Self::with_limits(32, 64)
    }

    /// Create pool with custom limits.
    pub fn with_limits(max_pairs: usize, max_singles: usize) -> Self {
        Self {
            free_pairs: Vec::with_capacity(max_pairs / 4), // Start small
            free_singles: Vec::with_capacity(max_singles / 4),
            max_pairs,
            max_singles,
            #[cfg(debug_assertions)]
            stats: PoolStats::default(),
        }
    }

    /// Acquire a pair of slots for native function outputs.
    ///
    /// Used for functions like `exp_with_jacobian` that return two values.
    pub fn acquire_pair(&mut self, builder: &mut FunctionBuilder) -> (StackSlot, StackSlot) {
        #[cfg(debug_assertions)]
        {
            if self.free_pairs.is_empty() {
                self.stats.pair_misses += 1;
            } else {
                self.stats.pair_hits += 1;
            }
        }

        if let Some(pair) = self.free_pairs.pop() {
            pair
        } else {
            // Allocate new pair
            let slot1 = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                8, // Size in bytes (f64)
                8, // Alignment (must be power of 2)
            ));
            let slot2 = builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 8));
            (slot1, slot2)
        }
    }

    /// Acquire a single slot for temporaries.
    pub fn acquire_single(&mut self, builder: &mut FunctionBuilder) -> StackSlot {
        #[cfg(debug_assertions)]
        {
            if self.free_singles.is_empty() {
                self.stats.single_misses += 1;
            } else {
                self.stats.single_hits += 1;
            }
        }

        if let Some(slot) = self.free_singles.pop() {
            slot
        } else {
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 8))
        }
    }

    /// Release a pair of slots back to the pool.
    ///
    /// Slots are kept in the pool for reuse if under the limit.
    pub fn release_pair(&mut self, pair: (StackSlot, StackSlot)) {
        if self.free_pairs.len() < self.max_pairs {
            self.free_pairs.push(pair);

            #[cfg(debug_assertions)]
            {
                self.stats.peak_pairs = self.stats.peak_pairs.max(self.free_pairs.len());
            }
        }
        // Otherwise let them be freed with the function
    }

    /// Release a single slot back to the pool.
    pub fn release_single(&mut self, slot: StackSlot) {
        if self.free_singles.len() < self.max_singles {
            self.free_singles.push(slot);

            #[cfg(debug_assertions)]
            {
                self.stats.peak_singles = self.stats.peak_singles.max(self.free_singles.len());
            }
        }
    }

    /// Clear the pool, releasing all cached slots.
    ///
    /// Call this between compilations to reset state.
    pub fn clear(&mut self) {
        self.free_pairs.clear();
        self.free_singles.clear();

        #[cfg(debug_assertions)]
        self.report_stats();
    }

    #[cfg(debug_assertions)]
    fn report_stats(&self) {
        if self.stats.pair_hits + self.stats.pair_misses > 0 {
            let pair_hit_rate = self.stats.pair_hits as f64 / (self.stats.pair_hits + self.stats.pair_misses) as f64;
            tracing::debug!(
                "StackSlotPool pairs: {:.1}% hit rate, peak size: {}",
                pair_hit_rate * 100.0,
                self.stats.peak_pairs
            );
        }

        if self.stats.single_hits + self.stats.single_misses > 0 {
            let single_hit_rate =
                self.stats.single_hits as f64 / (self.stats.single_hits + self.stats.single_misses) as f64;
            tracing::debug!(
                "StackSlotPool singles: {:.1}% hit rate, peak size: {}",
                single_hit_rate * 100.0,
                self.stats.peak_singles
            );
        }
    }
}

impl Default for StackSlotPool {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard that returns slots to pool on drop.
///
/// Ensures slots are always returned even if compilation fails.
pub struct SlotPairGuard<'a> {
    pool: &'a mut StackSlotPool,
    slots: Option<(StackSlot, StackSlot)>,
}

impl<'a> SlotPairGuard<'a> {
    /// Create guard that will return slots on drop.
    pub fn new(pool: &'a mut StackSlotPool, slots: (StackSlot, StackSlot)) -> Self {
        Self {
            pool,
            slots: Some(slots),
        }
    }

    /// Get the slots for use.
    ///
    /// # Panics
    /// Panics if the slots have already been taken via `take()`.
    pub fn slots(&self) -> (StackSlot, StackSlot) {
        self.slots.expect("Slots already taken")
    }

    /// Take ownership of slots (prevents automatic return).
    ///
    /// # Panics
    /// Panics if the slots have already been taken.
    pub fn take(mut self) -> (StackSlot, StackSlot) {
        self.slots.take().expect("Slots already taken")
    }
}

impl Drop for SlotPairGuard<'_> {
    fn drop(&mut self) {
        if let Some(slots) = self.slots {
            self.pool.release_pair(slots);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;
    use cranelift_codegen::Context;
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::Module;

    fn create_test_builder() -> (JITModule, Context, FunctionBuilderContext) {
        let mut flag_builder = settings::builder();
        flag_builder.set("use_colocated_libcalls", "false").unwrap();
        flag_builder.set("is_pic", "false").unwrap();
        let isa_builder = cranelift_native::builder().unwrap();
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let module = JITModule::new(builder);

        let mut ctx = module.make_context();
        ctx.func.signature.params.push(AbiParam::new(types::F64));
        ctx.func.signature.returns.push(AbiParam::new(types::F64));

        let func_ctx = FunctionBuilderContext::new();

        (module, ctx, func_ctx)
    }

    #[test]
    fn test_slot_pool_reuse() {
        let (_module, mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry = builder.create_block();
        builder.switch_to_block(entry);

        let mut pool = StackSlotPool::new();

        // Acquire and release a pair
        let pair1 = pool.acquire_pair(&mut builder);
        pool.release_pair(pair1);

        // Should reuse the same slots
        let pair2 = pool.acquire_pair(&mut builder);
        assert_eq!(pair1, pair2);
    }

    #[test]
    fn test_pool_limits() {
        let (_module, mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry = builder.create_block();
        builder.switch_to_block(entry);

        let mut pool = StackSlotPool::with_limits(2, 2);

        // Acquire some slots
        let pair1 = pool.acquire_pair(&mut builder);
        let pair2 = pool.acquire_pair(&mut builder);
        let pair3 = pool.acquire_pair(&mut builder);

        // Release all
        pool.release_pair(pair1);
        pool.release_pair(pair2);
        pool.release_pair(pair3);

        // Pool should only keep 2 pairs (the limit)
        assert_eq!(pool.free_pairs.len(), 2);
    }

    #[test]
    fn test_guard_auto_return() {
        let (_module, mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry = builder.create_block();
        builder.switch_to_block(entry);

        let mut pool = StackSlotPool::new();
        let initial_len = pool.free_pairs.len();

        {
            let slots = pool.acquire_pair(&mut builder);
            let _guard = SlotPairGuard::new(&mut pool, slots);
            // Guard drops here, returning slots
        }

        // Slots should be returned
        assert_eq!(pool.free_pairs.len(), initial_len + 1);
    }
}
