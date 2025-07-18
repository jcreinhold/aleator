#![allow(clippy::indexing_slicing)]

#[cfg(test)]
mod tests {
    use aleator_core::backend::ComputationBackend;
    use aleator_core::backend::SimpleBackend;
    use aleator_core::distributions::shape_aware::Normal;
    use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
    use aleator_core::distributions::shape_aware::Uniform;
    use aleator_core::value::Value;
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;

    fn test_rng() -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(42)
    }

    #[test]
    fn test_normal_scalar() {
        let mean = Value::<SimpleBackend>::scalar(SimpleBackend::from_f64(0.0));
        let std = Value::scalar(SimpleBackend::from_f64(1.0));
        let dist = Normal::new(mean, std).unwrap();

        let mut rng = test_rng();
        let sample = dist.sample(&mut rng);

        assert!(sample.is_scalar());
    }

    #[test]
    fn test_uniform_scalar() {
        let low = Value::<SimpleBackend>::scalar(SimpleBackend::from_f64(0.0));
        let high = Value::scalar(SimpleBackend::from_f64(1.0));
        let dist = Uniform::new(low, high).unwrap();

        let mut rng = test_rng();
        let sample = dist.sample(&mut rng);

        assert!(sample.is_scalar());
        if let Value::Scalar(s) = sample {
            let val = SimpleBackend::to_f64(&s);
            assert!((0.0..=1.0).contains(&val));
        }
    }
}
