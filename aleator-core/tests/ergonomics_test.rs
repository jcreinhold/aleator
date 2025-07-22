//! Test the improved ergonomics for generic float types

use aleator_core::backend::{ComputeBackend, IntoScalar, IntoTensor, NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, bernoulli, beta, gamma, normal, uniform};
use rand::SeedableRng;
use rand::rngs::StdRng;

#[test]
fn test_ergonomic_distribution_creation() {
    let backend = NativeBackend::<f64>::new();

    // Old way (still works):
    // let dist = normal(&backend, backend.scalar(0.0), backend.scalar(1.0));

    // New ergonomic way - just use literals!
    let dist = normal(&backend, 0.0, 1.0);
    let mut rng = StdRng::seed_from_u64(42);
    let sample = dist.sample(&mut rng);
    let sample_value = sample.as_scalar();
    assert!(sample_value.is_finite());

    // Works with all distribution types
    let _uniform_dist = uniform(&backend, -1.0, 1.0);
    let _beta_dist = beta(&backend, 2.0, 5.0);
    let _gamma_dist = gamma(&backend, 1.0, 2.0);
    let _bernoulli_dist = bernoulli(&backend, 0.7);
}

#[test]
fn test_ergonomic_tensor_creation() {
    let backend = NativeBackend::<f64>::new();

    // IntoTensor allows ergonomic tensor creation
    let x = IntoTensor::<NativeBackend<f64>>::into_tensor(3.24);
    let y = IntoTensor::<NativeBackend<f64>>::into_tensor(2.71);

    let sum = backend.add(&x, &y);
    assert!((sum.as_scalar() - 5.95).abs() < 1e-10);
}

#[test]
fn test_f32_backend() {
    let backend = NativeBackend::<f32>::new();

    // Works with f32 backend too!
    let dist = normal(&backend, 0.0f32, 1.0f32);
    let mut rng = StdRng::seed_from_u64(42);
    let sample = dist.sample(&mut rng);
    let sample_value = sample.as_scalar();
    assert!(sample_value.is_finite());

    // Can mix f32 literals
    let _uniform_dist = uniform(&backend, -1.0f32, 1.0f32);
}

#[test]
fn test_generic_function() {
    fn create_distributions<B>(backend: &B) -> (impl Distribution<B>, impl Distribution<B>)
    where
        B: ComputeBackend + Clone,
        f64: IntoScalar<B>,
    {
        let normal_dist = normal(backend, 0.0, 1.0);
        let uniform_dist = uniform(backend, 0.0, 1.0);
        (normal_dist, uniform_dist)
    }

    let backend = NativeBackend::<f64>::new();
    let (normal_dist, uniform_dist) = create_distributions(&backend);

    let mut rng = StdRng::seed_from_u64(42);
    let _n_sample = normal_dist.sample(&mut rng);
    let u_sample = uniform_dist.sample(&mut rng);
    let u_value = u_sample.as_scalar();
    assert!((0.0..1.0).contains(&u_value));
}
