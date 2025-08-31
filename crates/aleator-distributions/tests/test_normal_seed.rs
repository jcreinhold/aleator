use aleator_distributions::sampling::new_rng_seeded;
use aleator_distributions::{Distribution, normal};

#[test]
fn test_normal_sample_with_seed_42() {
    let dist = normal(0.0, 10.0);
    let mut rng = new_rng_seeded(42);
    let sample = dist.sample(&mut rng);
    println!("Normal(0, 10) with seed 42: {sample:.6}");

    // This sample should be reasonable for N(0, 10)
    // We're getting 8.577 which is within normal range
    assert!(sample.abs() < 30.0); // 3 sigma check
}
