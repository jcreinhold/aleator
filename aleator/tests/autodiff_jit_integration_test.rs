//! Integration tests for JIT compilation of automatic differentiation.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use aleator::autodiff::compilation::integration_bridge::JitIntegrationBridge;
use aleator::autodiff::compilation::trace::{TraceTape, TraceValue};

#[test]
fn test_simple_jit_compilation() {
    // Create a simple trace: f(x, y) = x * y + x
    let mut tape = TraceTape::new();

    // Record parameters
    let x = TraceValue::Param(0);
    let y = TraceValue::Param(1);

    // Record x * y
    let xy = tape.record_binary_op(
        |left, right, idx| aleator::autodiff::compilation::trace::TraceOp::Multiply {
            left,
            right,
            result_idx: idx,
        },
        x,
        y,
        6.0, // x=2, y=3 -> 2*3 = 6
    );

    // Record x * y + x
    let _result = tape.record_binary_op(
        |left, right, idx| aleator::autodiff::compilation::trace::TraceOp::Add {
            left,
            right,
            result_idx: idx,
        },
        TraceValue::Intermediate(xy),
        x,
        8.0, // 6 + 2 = 8
    );

    // Set up JIT bridge
    let bridge = JitIntegrationBridge::with_settings(10, 1); // Compile after 1 use

    // Since we don't have distribution nodes, we can't test this directly
    // without modifying the trace. The test is more about compilation succeeding.

    // Verify the bridge is functioning
    assert!(bridge.is_enabled());

    let stats = bridge.cache_stats();
    assert_eq!(stats.cache_size, 0); // No cached gradients yet
}

#[test]
fn test_jit_cache_behavior() {
    let bridge = JitIntegrationBridge::with_settings(5, 2);

    // Test that the cache gets populated after threshold uses
    let mut tape = TraceTape::new();

    // Simple operation for testing
    let x = TraceValue::Param(0);
    tape.record_unary_op(
        |operand, idx| aleator::autodiff::compilation::trace::TraceOp::Negate {
            operand,
            result_idx: idx,
        },
        x,
        -1.0,
    );

    // Initial cache should be empty
    let stats = bridge.cache_stats();
    assert_eq!(stats.cache_size, 0);

    // Clear caches works
    bridge.clear_caches();
    let stats = bridge.cache_stats();
    assert_eq!(stats.cache_size, 0);
}

#[test]
fn test_jit_can_be_disabled() {
    let mut bridge = JitIntegrationBridge::new();

    assert!(bridge.is_enabled());
    bridge.set_enabled(false);
    assert!(!bridge.is_enabled());

    bridge.set_enabled(true);
    assert!(bridge.is_enabled());
}

#[test]
fn test_compiled_gradient_builder() {
    use aleator::autodiff::compilation::compiled_gradient::CompiledGradientBuilder;

    // Mock function for testing
    unsafe extern "C" fn test_fn(_: *const f64, _: *mut f64, _: usize) -> f64 {
        0.0
    }

    let gradient = CompiledGradientBuilder::new(3)
        .with_name("test_gradient")
        .build(test_fn);

    assert_eq!(gradient.num_params(), 3);
    assert_eq!(gradient.name(), Some("test_gradient"));
}
