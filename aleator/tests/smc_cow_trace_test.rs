//! Simple tests for the optimized SMC trace implementation.

#![allow(clippy::unwrap_used)]

#[test]
fn test_cow_trace_basic() {
    use aleator::smc::cow_trace::{CowTrace, TraceArena};
    use aleator_core::IntoAddress;
    use std::sync::Arc;

    // Create a shared arena
    let arena = Arc::new(TraceArena::new());

    // Create initial trace and add some data
    let mut trace1 = CowTrace::new_with_arena(arena);
    trace1.add_sample("x".into_address(), 1.0, -0.5).unwrap();
    trace1.add_sample("y".into_address(), 2.0, -1.0).unwrap();

    // Clone the trace - this should be O(1)
    let trace2 = trace1.clone();

    // Verify clone has the same data
    assert_eq!(trace2.get(&"x".into_address()), Some(1.0));
    assert_eq!(trace2.get(&"y".into_address()), Some(2.0));
    assert_eq!(trace2.len(), 2);
    assert!((trace2.total_log_prob() - -1.5).abs() <= f64::EPSILON);

    // Modify the original
    trace1.add_sample("z".into_address(), 3.0, -1.5).unwrap();

    // Clone should still have original data
    assert_eq!(trace2.len(), 2);
    assert_eq!(trace1.len(), 3);
    assert!((trace1.total_log_prob() - -3.0).abs() <= f64::EPSILON);
    assert!((trace2.total_log_prob() - -1.5).abs() <= f64::EPSILON);
}

#[test]
fn test_cow_trace_consolidation() {
    use aleator::smc::cow_trace::{CowTrace, TraceArena};
    use aleator_core::auto_indexed;
    use std::sync::Arc;

    let arena = Arc::new(TraceArena::new());
    let mut trace = CowTrace::new_with_arena(arena);

    // Add multiple samples
    for i in 0..10 {
        trace.add_sample(auto_indexed(i), i as f64, -0.1).unwrap();
    }

    // Consolidate the trace
    let consolidated = trace.consolidate();

    // Verify data is preserved
    assert_eq!(consolidated.len(), 10);
    for i in 0..10 {
        assert_eq!(consolidated.get(&auto_indexed(i)), Some(i as f64));
    }
}

#[test]
fn test_arena_memory_management() {
    use aleator::smc::arena::GenerationalArena;

    let mut arena = GenerationalArena::with_capacity(10);

    // Insert items
    let ref1 = arena.insert("first");
    let ref2 = arena.insert("second");
    let ref3 = arena.insert("third");

    // Verify we can retrieve them
    assert_eq!(arena.get(ref1), Some(&"first"));
    assert_eq!(arena.get(ref2), Some(&"second"));
    assert_eq!(arena.get(ref3), Some(&"third"));

    // Remove one and verify it's gone
    let removed = arena.remove(ref2);
    assert_eq!(removed, Some("second"));
    assert_eq!(arena.get(ref2), None);

    // Insert new item - should reuse the slot
    let ref4 = arena.insert("fourth");
    assert_eq!(ref4.index(), ref2.index());
    assert_ne!(ref4.generation(), ref2.generation());

    // Old reference should not work
    assert_eq!(arena.get(ref2), None);
    assert_eq!(arena.get(ref4), Some(&"fourth"));
}

#[test]
fn test_immutable_trace_auto_indexing() {
    use aleator::smc::immutable_trace::ImmutableTraceBuilder;
    use aleator_core::auto_indexed;

    let mut builder = ImmutableTraceBuilder::with_capacity(10);

    // Add auto-indexed samples
    for i in 0..10 {
        builder.add_sample(auto_indexed(i), i as f64, -0.1);
    }

    let trace = builder.build();

    // Verify auto-index optimization works
    for i in 0..10 {
        assert_eq!(trace.get(&auto_indexed(i)), Some(i as f64));
    }
}
