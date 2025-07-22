//! Demonstration of trace cloning performance improvements

#![allow(clippy::cast_sign_loss)]

use aleator::address::Address;
use aleator::context::{Context, MCMCContext};
use aleator::{beta, normal};
use aleator_core::backend::NativeBackend;
use std::time::Instant;

fn main() {
    let backend = NativeBackend::<f64>::new();

    println!("=== Trace Cloning Performance Comparison ===\n");

    // Test with different trace sizes
    for size in &[10, 50, 100, 500] {
        println!("Testing with {size} sample sites:");

        // Regular trace cloning
        let mut regular_ctx = Context::new(backend.clone());
        for i in 0..*size {
            let _ = regular_ctx
                .sample(
                    Address::indexed(Address::static_addr("param"), i as u32),
                    &normal(&backend, 0.0, 1.0),
                )
                .unwrap();
        }

        let regular_trace = regular_ctx.trace();

        let start = Instant::now();
        for _ in 0..1000 {
            let _ = regular_trace.read().unwrap().propose_copy();
        }
        let regular_time = start.elapsed();

        // COW trace cloning
        let mut cow_ctx = MCMCContext::new(backend.clone());
        for i in 0..*size {
            let _ = cow_ctx
                .sample(
                    Address::indexed(Address::static_addr("param"), i as u32),
                    &normal(&backend, 0.0, 1.0),
                )
                .unwrap();
        }

        let cow_trace = cow_ctx.trace();

        let start = Instant::now();
        for _ in 0..1000 {
            let _ = cow_trace.propose_copy();
        }
        let cow_time = start.elapsed();

        println!("  Regular trace cloning: {regular_time:?}");
        println!("  COW trace cloning:     {cow_time:?}");
        println!(
            "  Speedup: {:.1}x\n",
            regular_time.as_secs_f64() / cow_time.as_secs_f64()
        );
    }

    // Show COW behavior
    println!("=== COW Trace Sharing Behavior ===\n");

    let mut ctx = MCMCContext::new(backend.clone());
    for i in 0..20 {
        let _ = ctx
            .sample(
                Address::indexed(Address::static_addr("param"), i),
                &beta(&backend, 2.0, 2.0),
            )
            .unwrap();
    }

    let trace = ctx.trace();
    let (shared, owned) = trace.sharing_stats();
    println!("Original trace: {shared} shared, {owned} owned");

    let copy1 = trace.propose_copy();
    let (shared, owned) = copy1.sharing_stats();
    println!("After first copy: {shared} shared, {owned} owned");

    // Modify one site
    let mut copy2 = copy1.propose_copy();
    copy2
        .update_site(
            &Address::static_addr("param_5"),
            backend.scalar(0.5),
            backend.scalar(-1.0),
            &backend,
        )
        .unwrap();
    let (shared, owned) = copy2.sharing_stats();
    println!("After modifying one site: {shared} shared, {owned} owned");

    println!("\n=== Summary ===");
    println!("COW traces provide significant performance improvements for MCMC:");
    println!("- Cloning is O(1) instead of O(n)");
    println!("- Only modified sites are copied");
    println!("- Memory usage is reduced through sharing");
}
