//! Test to verify if random number generation is the parallelization bottleneck

#![allow(clippy::cast_sign_loss)]

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::thread;
use std::time::Instant;

#[test]
#[ignore = "Performance test - run manually"]
fn test_rng_bottleneck() {
    println!("\n🎲 Random Number Generation Bottleneck Test");
    println!("==========================================\n");

    let iterations = 1_000_000;
    let threads = 4;

    // Test 1: Sequential RNG usage
    println!("1️⃣  Sequential RNG generation ({iterations} iterations)");
    let sequential_start = Instant::now();

    for _ in 0..threads {
        let mut rng = StdRng::from_os_rng();
        let mut _total = 0.0;
        for _ in 0..iterations {
            _total += rng.random::<f64>();
        }
    }

    let sequential_time = sequential_start.elapsed();
    println!("   Sequential time: {:.2}s\n", sequential_time.as_secs_f64());

    // Test 2: Parallel with OsRng initialization (potential contention)
    println!("2️⃣  Parallel with OsRng initialization");
    let parallel_os_start = Instant::now();

    thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut rng = StdRng::from_os_rng();
                    let mut total = 0.0;
                    for _ in 0..iterations {
                        total += rng.random::<f64>();
                    }
                    total
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
    });

    let parallel_os_time = parallel_os_start.elapsed();
    println!("   Parallel OsRng time: {:.2}s", parallel_os_time.as_secs_f64());
    let os_speedup = sequential_time.as_secs_f64() / parallel_os_time.as_secs_f64();
    println!("   Speedup: {os_speedup:.2}x\n");

    // Test 3: Parallel with seeded RNG (no OS contention)
    println!("3️⃣  Parallel with seeded RNG (no OS contention)");
    let parallel_seed_start = Instant::now();

    thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|thread_id| {
                s.spawn(move || {
                    let mut rng = StdRng::seed_from_u64(thread_id as u64);
                    let mut total = 0.0;
                    for _ in 0..iterations {
                        total += rng.random::<f64>();
                    }
                    total
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
    });

    let parallel_seed_time = parallel_seed_start.elapsed();
    println!("   Parallel seeded time: {:.2}s", parallel_seed_time.as_secs_f64());
    let seed_speedup = sequential_time.as_secs_f64() / parallel_seed_time.as_secs_f64();
    println!("   Speedup: {seed_speedup:.2}x\n");

    // Test 4: Creating new RNG from OsRng in loop (worst case)
    println!("4️⃣  Parallel with RNG creation in loop (worst case)");
    let parallel_create_start = Instant::now();

    thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut total = 0.0;
                    for _ in 0..iterations / 1000 {
                        // Fewer iterations as creation is expensive
                        let mut rng = StdRng::from_os_rng();
                        for _ in 0..1000 {
                            total += rng.random::<f64>();
                        }
                    }
                    total
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
    });

    let parallel_create_time = parallel_create_start.elapsed();
    println!(
        "   Parallel RNG creation time: {:.2}s",
        parallel_create_time.as_secs_f64()
    );
    let create_speedup = sequential_time.as_secs_f64() / parallel_create_time.as_secs_f64();
    println!("   Speedup: {create_speedup:.2}x\n");

    // Analysis
    println!("📊 ANALYSIS");
    println!("===========");

    if os_speedup < 2.0 && seed_speedup > 3.0 {
        println!("✅ Confirmed: OsRng initialization is the bottleneck!");
        println!("   - OsRng speedup: {os_speedup:.2}x (poor)");
        println!("   - Seeded speedup: {seed_speedup:.2}x (good)");
        println!("\n💡 Solution: Use seeded RNGs or pre-initialize RNGs per thread");
    } else if create_speedup < 1.5 {
        println!("✅ Confirmed: Creating RNGs from OsRng has severe contention!");
        println!("   - RNG creation speedup: {create_speedup:.2}x");
        println!("\n💡 Solution: Pre-create RNGs with seeds, avoid from_os_rng() in hot paths");
    } else {
        println!("❌ RNG doesn't appear to be the bottleneck");
        println!("   All approaches show similar performance");
    }
}
