//! Performance test for the new address system.

#![allow(clippy::inline_always)]

use aleator::context::MCMCContext;
use aleator_core::distributions::normal;

/// Mac-specific high-precision performance tests
#[cfg(all(not(debug_assertions), target_arch = "aarch64", target_os = "macos"))]
mod mac_address_performance_tests {
    use super::*;
    use std::hint::black_box;

    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut mach_timebase_info_t) -> i32;
    }

    #[repr(C)]
    pub struct mach_timebase_info_t {
        numer: u32,
        denom: u32,
    }

    /// Get the timebase for converting mach time to nanoseconds
    fn get_timebase() -> (u32, u32) {
        let mut info = mach_timebase_info_t { numer: 0, denom: 0 };
        unsafe {
            mach_timebase_info(&raw mut info);
        }
        (info.numer, info.denom)
    }

    /// High-resolution timer using `mach_absolute_time`.
    /// Returns time in nanoseconds with ~1ns precision.
    #[inline(always)]
    pub fn precise_time_ns() -> u64 {
        unsafe {
            let (numer, denom) = get_timebase();
            // Convert mach time units to nanoseconds
            mach_absolute_time() * u64::from(numer) / u64::from(denom)
        }
    }

    /// Measure the overhead of the timing function itself
    #[inline(never)]
    pub fn measure_overhead() -> u64 {
        let mut min_overhead = u64::MAX;

        // Take many measurements and use the minimum to reduce noise
        for _ in 0..1000 {
            let start = precise_time_ns();
            let end = precise_time_ns();
            let overhead = end.saturating_sub(start);
            min_overhead = min_overhead.min(overhead);
        }

        min_overhead
    }

    /// Helper to run a benchmark with proper warmup and statistics
    pub fn bench_with_stats<F>(name: &str, iterations: usize, mut f: F) -> u64
    where
        F: FnMut() -> f64,
    {
        // Warmup phase - let CPU caches and branch predictors stabilize
        for _ in 0..1000 {
            black_box(f());
        }

        // Measure timing overhead
        let overhead = measure_overhead();

        // Collect samples for statistical analysis
        let samples = 100;
        let mut timings = Vec::with_capacity(samples);

        for _ in 0..samples {
            let start = precise_time_ns();

            let mut sum = 0.0;
            for _ in 0..iterations {
                sum += f();
            }
            black_box(sum); // Prevent optimization

            let end = precise_time_ns();
            let total_time = end.saturating_sub(start).saturating_sub(overhead);
            timings.push(total_time / iterations as u64);
        }

        // Sort for percentile analysis
        timings.sort_unstable();

        // Calculate statistics
        let median = timings[samples / 2];
        let p99 = timings[(samples * 99) / 100];
        let min = timings[0];

        println!("{name} performance:");
        println!("  Minimum: {min}ns per operation");
        println!("  Median:  {median}ns per operation");
        println!("  P99:     {p99}ns per operation");
        println!("  Timing overhead: {overhead}ns");

        median
    }

    #[test]
    fn test_indexed_address_performance() {
        // Clear intern pool for consistent results
        aleator::address::clear_intern_pool();

        let mut ctx = MCMCContext::new();

        // Warmup - intern the base string
        ctx.sample(("theta", 0), &normal(0.0, 1.0)).unwrap();

        let ns_per_sample = bench_with_stats("Indexed address", 100, || {
            // Use a fixed index to avoid any index calculation overhead
            ctx.sample(("theta", 42), &normal(0.0, 1.0)).unwrap()
        });

        // Should be fast - under 200ns per sample (accounting for variance)
        assert!(ns_per_sample < 200, "Indexed addresses too slow: {ns_per_sample}ns");
    }

    #[test]
    fn test_static_address_performance() {
        use aleator::address::THETA;

        // Clear intern pool for consistent results
        aleator::address::clear_intern_pool();

        let mut ctx = MCMCContext::new();

        let ns_per_sample = bench_with_stats("Const address", 100, || ctx.sample(THETA, &normal(0.0, 1.0)).unwrap());

        // Should be very fast - under 50ns per sample
        assert!(ns_per_sample < 50, "Const addresses too slow: {ns_per_sample}ns");
    }

    #[test]
    fn test_timing_precision() {
        // Verify our timing is working correctly
        let overhead = measure_overhead();
        println!("Timing overhead: {overhead}ns");

        // Overhead should be very small on ARM64
        assert!(overhead < 50, "Timing overhead too high: {overhead}ns");

        // Test that we can measure small time differences
        let mut differences = Vec::new();
        for _ in 0..100 {
            let t1 = precise_time_ns();
            // Small busy work - prevent optimization
            let x = black_box(42);
            let y = black_box(x * 2);
            black_box(y);
            let t2 = precise_time_ns();
            if t2 > t1 {
                differences.push(t2 - t1);
            }
        }

        differences.sort_unstable();
        if !differences.is_empty() {
            let avg_min_diff = differences.iter().sum::<u64>() / differences.len() as u64;
            println!("Avg. minimum measurable time difference: {avg_min_diff}ns");
            assert!(avg_min_diff < 100, "Timer resolution too low");
        }
    }

    #[test]
    fn test_performance_comparison() {
        use aleator::address::THETA;

        // Clear intern pool for consistent results
        aleator::address::clear_intern_pool();

        let mut ctx = MCMCContext::new();

        // Measure different address types
        let const_time = bench_with_stats("Const THETA", 100, || ctx.sample(THETA, &normal(0.0, 1.0)).unwrap());

        let string_time = bench_with_stats("String literal", 100, || {
            ctx.sample("alpha", &normal(0.0, 1.0)).unwrap()
        });

        let indexed_time = bench_with_stats("Indexed (\"beta\", 5)", 100, || {
            ctx.sample(("beta", 5), &normal(0.0, 1.0)).unwrap()
        });

        println!("\nPerformance comparison:");
        println!("  Const address:   {const_time}ns");
        println!("  String literal:  {string_time}ns");
        println!("  Indexed address: {indexed_time}ns");

        // Const should be fastest
        assert!(
            const_time <= string_time,
            "Const addresses should be as fast or faster than strings"
        );
    }
}

/// Cross-platform performance tests with relaxed requirements
#[cfg(not(all(not(debug_assertions))))]
mod cross_platform_address_performance_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    /// Standard timer using Instant for cross-platform compatibility
    #[inline(always)]
    pub fn standard_time_ns() -> u128 {
        static START: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);
        START.elapsed().as_nanos()
    }

    /// Helper to run a benchmark with relaxed requirements
    pub fn bench_with_relaxed_stats<F>(name: &str, iterations: usize, mut f: F) -> u128
    where
        F: FnMut() -> f64,
    {
        // Shorter warmup for debug builds
        for _ in 0..100 {
            black_box(f());
        }

        // Collect fewer samples for faster tests
        let samples = 10;
        let mut timings = Vec::with_capacity(samples);

        for _ in 0..samples {
            let start = standard_time_ns();

            let mut sum = 0.0;
            for _ in 0..iterations {
                sum += f();
            }
            black_box(sum); // Prevent optimization

            let end = standard_time_ns();
            let total_time = end.saturating_sub(start);
            timings.push(total_time / iterations as u128);
        }

        // Sort for percentile analysis
        timings.sort_unstable();

        // Calculate statistics
        let median = timings[samples / 2];
        let max = timings[samples - 1];
        let min = timings[0];

        println!("{name} performance (relaxed):");
        println!("  Minimum: {min}ns per operation");
        println!("  Median:  {median}ns per operation");
        println!("  Maximum: {max}ns per operation");

        median
    }

    #[test]
    fn test_indexed_address_basic_performance() {
        // Clear intern pool for consistent results
        aleator::address::clear_intern_pool();

        let mut ctx = MCMCContext::new();

        // Warmup - intern the base string
        ctx.sample(("theta", 0), &normal(0.0, 1.0)).unwrap();

        let ns_per_sample = bench_with_relaxed_stats("Indexed address", 10, || {
            ctx.sample(("theta", 42), &normal(0.0, 1.0)).unwrap()
        });

        // Much more relaxed requirement - under 10,000ns (10μs) per sample
        assert!(ns_per_sample < 10_000, "Indexed addresses too slow: {ns_per_sample}ns");
    }

    #[test]
    fn test_static_address_basic_performance() {
        use aleator::address::THETA;

        // Clear intern pool for consistent results
        aleator::address::clear_intern_pool();

        let mut ctx = MCMCContext::new();

        let ns_per_sample =
            bench_with_relaxed_stats("Const address", 10, || ctx.sample(THETA, &normal(0.0, 1.0)).unwrap());

        // Relaxed requirement - under 5,000ns (5μs) per sample
        assert!(ns_per_sample < 5_000, "Const addresses too slow: {ns_per_sample}ns");
    }

    #[test]
    fn test_basic_performance_comparison() {
        use aleator::address::THETA;

        // Clear intern pool for consistent results
        aleator::address::clear_intern_pool();

        let mut ctx = MCMCContext::new();

        // Measure different address types with fewer iterations
        let const_time = bench_with_relaxed_stats("Const THETA", 10, || ctx.sample(THETA, &normal(0.0, 1.0)).unwrap());

        let string_time =
            bench_with_relaxed_stats("String literal", 10, || ctx.sample("alpha", &normal(0.0, 1.0)).unwrap());

        let indexed_time = bench_with_relaxed_stats("Indexed (\"beta\", 5)", 10, || {
            ctx.sample(("beta", 5), &normal(0.0, 1.0)).unwrap()
        });

        println!("\nPerformance comparison (relaxed):");
        println!("  Const address:   {const_time}ns");
        println!("  String literal:  {string_time}ns");
        println!("  Indexed address: {indexed_time}ns");

        // Just verify they're all reasonably fast
        assert!(const_time < 10_000, "Performance regression detected");
        assert!(string_time < 10_000, "Performance regression detected");
        assert!(indexed_time < 10_000, "Performance regression detected");
    }
}

// Always-available test for string interning effectiveness
#[test]
fn test_string_interning_effectiveness() {
    use aleator::address::intern_stats;

    // Clear intern pool for consistent results
    aleator::address::clear_intern_pool();

    let mut ctx = MCMCContext::new();

    // Sample with many different indexed addresses
    for i in 0..100 {
        ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
    }

    // Check interning stats
    let stats = intern_stats();
    println!("Intern stats after 100 indexed addresses:");
    println!("  Total interned: {}", stats.total_interned);
    println!("  Memory usage: {} bytes", stats.memory_bytes);

    // Should have interned only the base string "param"
    // Plus any other strings from test initialization
    assert!(
        stats.total_interned < 10,
        "Too many strings interned: {}",
        stats.total_interned
    );
}
