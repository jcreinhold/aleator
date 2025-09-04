//! Test that generic distributions work without needless conversions.

use aleator_distributions::{Normal, Uniform, Distribution};
use aleator_distributions::sampling::new_rng_seeded;

#[test]
fn test_f32_normal_native() {
    // Create f32 normal - should use rng.f32() internally
    let dist: Normal<f32> = Normal::new(0.0_f32, 1.0_f32);
    let mut rng = new_rng_seeded(42);
    
    // Sample should return f32 without conversions
    let sample: f32 = dist.sample(&mut rng);
    assert!(sample.is_finite());
    
    // log_prob should return f32 without conversions
    let log_p: f32 = dist.log_prob(0.5_f32);
    assert!(log_p.is_finite());
}

#[test]
fn test_f64_normal_native() {
    // Create f64 normal - should use rng.f64() internally
    let dist: Normal<f64> = Normal::new(0.0_f64, 1.0_f64);
    let mut rng = new_rng_seeded(42);
    
    // Sample should return f64 without conversions
    let sample: f64 = dist.sample(&mut rng);
    assert!(sample.is_finite());
    
    // log_prob should return f64 without conversions
    let log_p: f64 = dist.log_prob(0.5_f64);
    assert!(log_p.is_finite());
}

#[test]
fn test_f32_uniform_native() {
    // Create f32 uniform - should use rng.f32() internally
    let dist: Uniform<f32> = Uniform::new(0.0_f32, 1.0_f32);
    let mut rng = new_rng_seeded(42);
    
    // Sample should return f32 without conversions
    let sample: f32 = dist.sample(&mut rng);
    assert!((0.0..1.0).contains(&sample));
    
    // log_prob should return f32 without conversions
    let log_p: f32 = dist.log_prob(0.5_f32);
    assert_eq!(log_p, 0.0_f32); // -ln(1) = 0
}

#[test]
fn test_memory_efficiency() {
    // f32 distributions should use half the memory
    let size_f32 = std::mem::size_of::<Normal<f32>>();
    let size_f64 = std::mem::size_of::<Normal<f64>>();
    
    assert_eq!(size_f32, size_f64 / 2, 
        "f32 Normal should be half the size of f64 Normal");
    
    let size_f32 = std::mem::size_of::<Uniform<f32>>();
    let size_f64 = std::mem::size_of::<Uniform<f64>>();
    
    assert_eq!(size_f32, size_f64 / 2,
        "f32 Uniform should be half the size of f64 Uniform");
}