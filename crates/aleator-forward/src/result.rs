//! Result types for forward sampling.

/// Result of forward sampling containing samples and metadata.
#[derive(Debug, Clone)]
pub struct ForwardResult<T> {
    /// Collected samples from the program.
    pub samples: Vec<T>,

    /// Elapsed time in seconds.
    pub elapsed_secs: f64,

    /// Number of effective samples (same as `samples.len()` for forward sampling).
    pub effective_samples: usize,

    /// Algorithm-specific diagnostics.
    pub diagnostics: ForwardDiagnostics,
}

impl<T> ForwardResult<T> {
    /// Returns the number of samples.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Diagnostics information for forward sampling.
#[derive(Debug, Clone, Default)]
pub struct ForwardDiagnostics {
    /// Mean log probability of samples.
    pub mean_log_prob: Option<f64>,

    /// Samples per second achieved.
    pub samples_per_sec: f64,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::float_cmp)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_result_creation() {
        let samples = vec![1.0, 2.0, 3.0];
        let result = ForwardResult {
            samples: samples.clone(),
            elapsed_secs: 1.5,
            effective_samples: 3,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert_eq!(result.samples, samples);
        assert_eq!(result.elapsed_secs, 1.5);
        assert_eq!(result.effective_samples, 3);
    }

    #[test]
    fn test_result_len() {
        let result = ForwardResult {
            samples: vec![1.0; 100],
            elapsed_secs: 0.1,
            effective_samples: 100,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert_eq!(result.len(), 100);
    }

    #[test]
    fn test_result_is_empty() {
        let empty_result = ForwardResult::<f64> {
            samples: vec![],
            elapsed_secs: 0.0,
            effective_samples: 0,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert!(empty_result.is_empty());
        assert_eq!(empty_result.len(), 0);

        let non_empty_result = ForwardResult {
            samples: vec![1.0],
            elapsed_secs: 0.1,
            effective_samples: 1,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert!(!non_empty_result.is_empty());
    }

    #[test]
    fn test_result_clone() {
        let result = ForwardResult {
            samples: vec![1.0, 2.0],
            elapsed_secs: 0.5,
            effective_samples: 2,
            diagnostics: ForwardDiagnostics {
                mean_log_prob: Some(-2.5),
                samples_per_sec: 4.0,
            },
        };

        let cloned = result.clone();

        assert_eq!(cloned.samples, result.samples);
        assert_eq!(cloned.elapsed_secs, result.elapsed_secs);
        assert_eq!(cloned.effective_samples, result.effective_samples);
        assert_eq!(cloned.diagnostics.mean_log_prob, result.diagnostics.mean_log_prob);
        assert_eq!(cloned.diagnostics.samples_per_sec, result.diagnostics.samples_per_sec);
    }

    #[test]
    fn test_result_debug() {
        let result = ForwardResult {
            samples: vec![1.5, 2.5],
            elapsed_secs: 1.0,
            effective_samples: 2,
            diagnostics: ForwardDiagnostics::default(),
        };

        let debug_str = format!("{result:?}");

        // Should contain key fields
        assert!(debug_str.contains("samples"));
        assert!(debug_str.contains("elapsed_secs"));
        assert!(debug_str.contains("effective_samples"));
        assert!(debug_str.contains("diagnostics"));
    }

    #[test]
    fn test_diagnostics_default() {
        let diag = ForwardDiagnostics::default();

        assert_eq!(diag.mean_log_prob, None);
        assert_eq!(diag.samples_per_sec, 0.0);
    }

    #[test]
    fn test_diagnostics_with_values() {
        let diag = ForwardDiagnostics {
            mean_log_prob: Some(-3.1),
            samples_per_sec: 1000.0,
        };

        assert_eq!(diag.mean_log_prob, Some(-3.1));
        assert_eq!(diag.samples_per_sec, 1000.0);
    }

    #[test]
    fn test_diagnostics_clone() {
        let diag = ForwardDiagnostics {
            mean_log_prob: Some(-5.0),
            samples_per_sec: 500.0,
        };

        let cloned = diag.clone();

        assert_eq!(cloned.mean_log_prob, diag.mean_log_prob);
        assert_eq!(cloned.samples_per_sec, diag.samples_per_sec);
    }

    #[test]
    fn test_diagnostics_debug() {
        let diag = ForwardDiagnostics {
            mean_log_prob: Some(-2.7),
            samples_per_sec: 12345.67,
        };

        let debug_str = format!("{diag:?}");

        assert!(debug_str.contains("mean_log_prob"));
        assert!(debug_str.contains("samples_per_sec"));
    }

    #[test]
    fn test_result_with_different_types() {
        // Test with integer samples
        let int_result = ForwardResult {
            samples: vec![1, 2, 3, 4, 5],
            elapsed_secs: 0.01,
            effective_samples: 5,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert_eq!(int_result.len(), 5);
        assert!(!int_result.is_empty());

        // Test with string samples
        let string_result = ForwardResult {
            samples: vec!["a".to_string(), "b".to_string()],
            elapsed_secs: 0.02,
            effective_samples: 2,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert_eq!(string_result.len(), 2);
        assert!(!string_result.is_empty());

        // Test with tuple samples
        let tuple_result = ForwardResult {
            samples: vec![(1.0, 2.0), (3.0, 4.0)],
            elapsed_secs: 0.03,
            effective_samples: 2,
            diagnostics: ForwardDiagnostics::default(),
        };

        assert_eq!(tuple_result.len(), 2);
    }

    #[test]
    fn test_const_functions() {
        // Test that is_empty and len are const functions
        // We can't actually use them in const context with non-trivial types,
        // but we can verify they work correctly at runtime
        let result = ForwardResult::<f64> {
            samples: Vec::new(),
            elapsed_secs: 0.0,
            effective_samples: 0,
            diagnostics: ForwardDiagnostics {
                mean_log_prob: None,
                samples_per_sec: 0.0,
            },
        };

        assert!(result.is_empty());
        assert_eq!(result.len(), 0);

        // The functions being const allows for optimization opportunities
        // even if we can't always use them in const contexts
    }

    #[test]
    fn test_large_result() {
        let large_samples = vec![0.0; 1_000_000];
        let result = ForwardResult {
            samples: large_samples,
            elapsed_secs: 10.0,
            effective_samples: 1_000_000,
            diagnostics: ForwardDiagnostics {
                mean_log_prob: Some(-1.0),
                samples_per_sec: 100_000.0,
            },
        };

        assert_eq!(result.len(), 1_000_000);
        assert!(!result.is_empty());
        assert_eq!(result.effective_samples, 1_000_000);
    }

    #[test]
    fn test_negative_log_prob_diagnostics() {
        let diag = ForwardDiagnostics {
            mean_log_prob: Some(-100.0),
            samples_per_sec: 1.0,
        };

        assert_eq!(diag.mean_log_prob, Some(-100.0));
    }

    #[test]
    fn test_high_throughput_diagnostics() {
        let diag = ForwardDiagnostics {
            mean_log_prob: None,
            samples_per_sec: 1_000_000.0,
        };

        assert_eq!(diag.samples_per_sec, 1_000_000.0);
        assert!(diag.mean_log_prob.is_none());
    }
}
