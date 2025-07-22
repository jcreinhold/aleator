//! Demonstration of the improved ergonomic API for creating distributions.
//!
//! This example shows how the new `IntoScalar` trait enables more natural
//! syntax when creating distributions with generic backends.

use aleator_core::backend::{ComputeBackend, IntoScalar, NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, beta, gamma, normal, uniform};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    println!("=== Aleator Ergonomic API Demo ===\n");

    // Create a backend - can be f32 or f64
    let backend = NativeBackend::<f64>::new();

    demo_simple_usage(&backend);
    demo_generic_function(&backend);
    demo_f32_backend();
}

fn demo_simple_usage(backend: &NativeBackend<f64>) {
    println!("Simple Usage - Natural Syntax");
    println!("================================");

    // OLD way (still works but verbose):
    // let dist = normal(backend, B::Scalar::zero(), B::Scalar::one());

    // NEW way - just use literals!
    let dist = normal(backend, 0.0, 1.0);

    let mut rng = StdRng::seed_from_u64(42);
    let sample = dist.sample(&mut rng);
    println!("Standard normal sample: {:.4}", sample.as_scalar());

    // Works with all distributions
    let uniform_dist = uniform(backend, -5.0, 5.0);
    let beta_dist = beta(backend, 2.0, 5.0);
    let gamma_dist = gamma(backend, 3.0, 2.0);

    println!(
        "Uniform[-5, 5] sample: {:.4}",
        uniform_dist.sample(&mut rng).as_scalar()
    );
    println!("Beta(2, 5) sample: {:.4}", beta_dist.sample(&mut rng).as_scalar());
    println!("Gamma(3, 2) sample: {:.4}", gamma_dist.sample(&mut rng).as_scalar());
    println!();
}

fn demo_generic_function(backend: &NativeBackend<f64>) {
    println!("Generic Functions");
    println!("=================");

    // We can write generic functions that work with any backend
    fn create_prior<B: ComputeBackend + Clone>(backend: &B) -> (impl Distribution<B>, impl Distribution<B>)
    where
        f64: IntoScalar<B>,
    {
        // Prior for mean: Normal(100, 10)
        let mean_prior = normal(backend, 100.0, 10.0);

        // Prior for precision: Gamma(2, 0.1)
        let precision_prior = gamma(backend, 2.0, 0.1);

        (mean_prior, precision_prior)
    }

    let (mean_dist, precision_dist) = create_prior(backend);
    let mut rng = StdRng::seed_from_u64(123);

    println!("Prior samples:");
    println!(
        "  Mean ~ Normal(100, 10): {:.2}",
        mean_dist.sample(&mut rng).as_scalar()
    );
    println!(
        "  Precision ~ Gamma(2, 0.1): {:.4}",
        precision_dist.sample(&mut rng).as_scalar()
    );
    println!();
}

fn demo_f32_backend() {
    println!("F32 Backend Support");
    println!("===================");

    // The same ergonomic API works with f32 backends
    let backend = NativeBackend::<f32>::new();

    // Use f32 literals for type clarity
    let dist = normal(&backend, 0.0f32, 1.0f32);

    let mut rng = StdRng::seed_from_u64(456);
    let sample = dist.sample(&mut rng).as_scalar();

    println!("Standard normal (f32) sample: {sample:.4}");

    // Can also use f64 literals if the backend supports conversion
    let uniform_dist = uniform(&backend, -1.0f32, 1.0f32);
    println!(
        "Uniform[-1, 1] (f32) sample: {:.4}",
        uniform_dist.sample(&mut rng).as_scalar()
    );
}
