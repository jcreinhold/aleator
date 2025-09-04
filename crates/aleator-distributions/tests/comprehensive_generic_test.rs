//! Comprehensive test for generic distributions without needless conversions.

use aleator_distributions::{Normal, Uniform, Beta, Gamma, Bernoulli, Distribution};
use aleator_distributions::sampling::new_rng_seeded;

#[test]
fn test_f32_distributions_native() {
    let mut rng = new_rng_seeded(42);
    
    // Normal f32
    let normal: Normal<f32> = Normal::new(10.0_f32, 2.0_f32);
    let sample: f32 = normal.sample(&mut rng);
    let log_p: f32 = normal.log_prob(10.0_f32);
    assert!(sample.is_finite());
    assert!(log_p.is_finite());
    
    // Uniform f32
    let uniform: Uniform<f32> = Uniform::new(0.0_f32, 10.0_f32);
    let sample: f32 = uniform.sample(&mut rng);
    let log_p: f32 = uniform.log_prob(5.0_f32);
    assert!((0.0..10.0).contains(&sample));
    assert!(log_p.is_finite());
    
    // Beta f32
    let beta: Beta<f32> = Beta::new(2.0_f32, 3.0_f32);
    let sample: f32 = beta.sample(&mut rng);
    let log_p: f32 = beta.log_prob(0.5_f32);
    assert!((0.0..=1.0).contains(&sample));
    assert!(log_p.is_finite());
    
    // Gamma f32 (exponential case)
    let gamma: Gamma<f32> = Gamma::exponential(2.0_f32);
    let sample: f32 = gamma.sample(&mut rng);
    let log_p: f32 = gamma.log_prob(1.0_f32);
    assert!(sample > 0.0);
    assert!(log_p.is_finite());
    
    // Bernoulli f32
    let bernoulli: Bernoulli<f32> = Bernoulli::new(0.7_f32);
    let sample: f32 = bernoulli.sample(&mut rng);
    assert!(sample == 0.0_f32 || sample == 1.0_f32);
}

#[test]
fn test_f64_distributions_native() {
    let mut rng = new_rng_seeded(42);
    
    // Normal f64
    let normal: Normal<f64> = Normal::new(10.0_f64, 2.0_f64);
    let sample: f64 = normal.sample(&mut rng);
    let log_p: f64 = normal.log_prob(10.0_f64);
    assert!(sample.is_finite());
    assert!(log_p.is_finite());
    
    // Uniform f64
    let uniform: Uniform<f64> = Uniform::new(0.0_f64, 10.0_f64);
    let sample: f64 = uniform.sample(&mut rng);
    let log_p: f64 = uniform.log_prob(5.0_f64);
    assert!((0.0..10.0).contains(&sample));
    assert!(log_p.is_finite());
    
    // Beta f64
    let beta: Beta<f64> = Beta::new(2.0_f64, 3.0_f64);
    let sample: f64 = beta.sample(&mut rng);
    let log_p: f64 = beta.log_prob(0.5_f64);
    assert!((0.0..=1.0).contains(&sample));
    assert!(log_p.is_finite());
    
    // Gamma f64 (exponential case)
    let gamma: Gamma<f64> = Gamma::exponential(2.0_f64);
    let sample: f64 = gamma.sample(&mut rng);
    let log_p: f64 = gamma.log_prob(1.0_f64);
    assert!(sample > 0.0);
    assert!(log_p.is_finite());
    
    // Bernoulli f64
    let bernoulli: Bernoulli<f64> = Bernoulli::new(0.7_f64);
    let sample: f64 = bernoulli.sample(&mut rng);
    assert!(sample == 0.0_f64 || sample == 1.0_f64);
}

#[test]
fn test_memory_efficiency_comprehensive() {
    // Continuous distributions
    assert_eq!(
        std::mem::size_of::<Normal<f32>>(),
        std::mem::size_of::<Normal<f64>>() / 2,
        "f32 Normal should be half the size of f64 Normal"
    );
    
    assert_eq!(
        std::mem::size_of::<Uniform<f32>>(),
        std::mem::size_of::<Uniform<f64>>() / 2,
        "f32 Uniform should be half the size of f64 Uniform"
    );
    
    assert_eq!(
        std::mem::size_of::<Beta<f32>>(),
        std::mem::size_of::<Beta<f64>>() / 2,
        "f32 Beta should be half the size of f64 Beta"
    );
    
    assert_eq!(
        std::mem::size_of::<Gamma<f32>>(),
        std::mem::size_of::<Gamma<f64>>() / 2,
        "f32 Gamma should be half the size of f64 Gamma"
    );
    
    // Discrete distribution
    assert_eq!(
        std::mem::size_of::<Bernoulli<f32>>(),
        std::mem::size_of::<Bernoulli<f64>>() / 2,
        "f32 Bernoulli should be half the size of f64 Bernoulli"
    );
}

#[test]
fn test_type_inference() {
    let mut rng = new_rng_seeded(42);
    
    // Type inference from literal suffix
    let normal = Normal::new(0.0_f32, 1.0_f32);
    let _: f32 = normal.sample(&mut rng);
    
    let normal = Normal::new(0.0_f64, 1.0_f64);
    let _: f64 = normal.sample(&mut rng);
    
    // Type inference from variable
    let mean: f32 = 5.0;
    let std: f32 = 2.0;
    let normal = Normal::new(mean, std);
    let _: f32 = normal.sample(&mut rng);
}