//! Configuration for forward sampling.

/// Configuration for forward sampling algorithm.
#[derive(Debug, Clone, Copy)]
pub struct ForwardConfig {
    /// Number of samples to generate.
    pub num_samples: usize,
    /// Random seed for reproducibility.
    pub seed: Option<u64>,
}

impl ForwardConfig {
    /// Create new configuration with specified number of samples.
    pub const fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            seed: None,
        }
    }

    /// Set the random seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

impl Default for ForwardConfig {
    fn default() -> Self {
        Self {
            num_samples: 1000,
            seed: None,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_new_config() {
        let config = ForwardConfig::new(5000);
        assert_eq!(config.num_samples, 5000);
        assert_eq!(config.seed, None);
    }

    #[test]
    fn test_config_with_seed() {
        let config = ForwardConfig::new(100).with_seed(42);
        assert_eq!(config.num_samples, 100);
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn test_default_config() {
        let config = ForwardConfig::default();
        assert_eq!(config.num_samples, 1000);
        assert_eq!(config.seed, None);
    }

    #[test]
    fn test_config_is_copy() {
        let config1 = ForwardConfig::new(500).with_seed(123);
        let config2 = config1; // Copy happens here, no clone needed

        // Both configs are still usable since Copy was performed
        assert_eq!(config1.num_samples, config2.num_samples);
        assert_eq!(config1.seed, config2.seed);
    }

    #[test]
    fn test_config_builder_pattern() {
        // Builder pattern should work fluently
        let config = ForwardConfig::new(2000).with_seed(999);

        assert_eq!(config.num_samples, 2000);
        assert_eq!(config.seed, Some(999));
    }

    #[test]
    fn test_config_debug_trait() {
        let config = ForwardConfig::new(100).with_seed(42);
        let debug_str = format!("{config:?}");

        // Should contain key fields in debug output
        assert!(debug_str.contains("num_samples"));
        assert!(debug_str.contains("100"));
        assert!(debug_str.contains("seed"));
        assert!(debug_str.contains("42"));
    }

    #[test]
    fn test_zero_samples_config() {
        // Should allow zero samples (edge case)
        let config = ForwardConfig::new(0);
        assert_eq!(config.num_samples, 0);
    }

    #[test]
    fn test_large_sample_count() {
        // Should handle large sample counts
        let config = ForwardConfig::new(1_000_000);
        assert_eq!(config.num_samples, 1_000_000);
    }

    #[test]
    fn test_multiple_seed_calls() {
        // Later seed should override earlier one
        let config = ForwardConfig::new(100).with_seed(1).with_seed(2).with_seed(3);

        assert_eq!(config.seed, Some(3));
    }

    #[test]
    fn test_const_functions() {
        // Verify const functions can be used in const contexts
        const CONFIG: ForwardConfig = ForwardConfig::new(100);
        assert_eq!(CONFIG.num_samples, 100);
        assert!(CONFIG.seed.is_none());

        const CONFIG_WITH_SEED: ForwardConfig = ForwardConfig::new(200).with_seed(42);
        assert_eq!(CONFIG_WITH_SEED.num_samples, 200);
        assert_eq!(CONFIG_WITH_SEED.seed, Some(42));
    }
}
