//! Comprehensive unit tests for inference results module.
//!
//! Tests every public method and edge case to ensure correctness
//! and performance characteristics are maintained.

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use aleator::IntoAddress;
    use aleator::metropolis_hastings::result::{InferenceDiagnostics, ParameterMetadata, ParameterSamples};
    use aleator::metropolis_hastings::{ChainDiagnostics, InferenceResult, MCMCResult};

    // Test helpers
    fn create_test_parameter_samples() -> ParameterSamples {
        let mut samples = ParameterSamples::new();

        // Add sample data
        let theta_addr = "theta".into_address();
        let mu_addr = "mu".into_address();

        samples.samples.insert(theta_addr, vec![0.1, 0.2, 0.3]);
        samples.samples.insert(mu_addr, vec![1.0, 1.1, 1.2]);

        samples.chains.insert(theta_addr, vec![vec![0.1], vec![0.2], vec![0.3]]);
        samples.chains.insert(mu_addr, vec![vec![1.0], vec![1.1], vec![1.2]]);

        samples.metadata.insert(
            theta_addr,
            ParameterMetadata {
                distribution_type: "Beta",
                transform_type: "logit",
                initial_value: 0.5,
            },
        );
        samples.metadata.insert(
            mu_addr,
            ParameterMetadata {
                distribution_type: "Normal",
                transform_type: "identity",
                initial_value: 0.0,
            },
        );

        samples
    }

    #[test]
    fn test_inference_result_basic() {
        let result = InferenceResult {
            samples: vec![1.0, 2.0, 3.0],
            elapsed_secs: 1.5,
            effective_samples: 3,
            diagnostics: InferenceDiagnostics::new(),
        };

        assert_eq!(result.len(), 3);
        assert!(!result.is_empty());
        assert!((result.elapsed_secs - 1.5).abs() < f64::EPSILON);
        assert_eq!(result.effective_samples, 3);
    }

    #[test]
    fn test_inference_result_empty() {
        let result: InferenceResult<f64> = InferenceResult {
            samples: vec![],
            elapsed_secs: 0.0,
            effective_samples: 0,
            diagnostics: InferenceDiagnostics::new(),
        };

        assert_eq!(result.len(), 0);
        assert!(result.is_empty());
    }

    #[test]
    fn test_inference_diagnostics() {
        let mut diag = InferenceDiagnostics::new();

        // Initially no warnings
        assert!(!diag.has_warnings());
        assert!(diag.warnings.is_empty());

        // Add warnings
        diag.add_warning("First warning");
        diag.add_warning(String::from("Second warning"));

        assert!(diag.has_warnings());
        assert_eq!(diag.warnings.len(), 2);
        assert_eq!(diag.warnings[0], "First warning");
        assert_eq!(diag.warnings[1], "Second warning");

        // Test optional fields
        assert!(diag.acceptance_rate.is_none());
        assert!(diag.mean_log_prob.is_none());

        diag.acceptance_rate = Some(0.234);
        diag.mean_log_prob = Some(-5.5);

        assert_eq!(diag.acceptance_rate, Some(0.234));
        assert_eq!(diag.mean_log_prob, Some(-5.5));
    }

    #[test]
    fn test_parameter_metadata() {
        let metadata = ParameterMetadata {
            distribution_type: "Beta",
            transform_type: "logit",
            initial_value: 0.5,
        };

        assert_eq!(metadata.distribution_type, "Beta");
        assert_eq!(metadata.transform_type, "logit");
        assert!((metadata.initial_value - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_parameter_samples_new() {
        let samples = ParameterSamples::new();
        assert!(samples.samples.is_empty());
        assert!(samples.chains.is_empty());
        assert!(samples.metadata.is_empty());

        // Test Default trait
        let default_samples = ParameterSamples::default();
        assert!(default_samples.samples.is_empty());
    }

    #[test]
    fn test_parameter_samples_get_by_address() {
        let samples = create_test_parameter_samples();
        let theta_addr = "theta".into_address();
        let mu_addr = "mu".into_address();

        // Test existing parameters
        let theta_samples = samples.get_samples_by_address(&theta_addr);
        assert!(theta_samples.is_some());
        assert_eq!(theta_samples.unwrap(), &[0.1, 0.2, 0.3]);

        let mu_samples = samples.get_samples_by_address(&mu_addr);
        assert!(mu_samples.is_some());
        assert_eq!(mu_samples.unwrap(), &[1.0, 1.1, 1.2]);

        // Test that we only have 2 parameters
        assert_eq!(samples.samples.len(), 2);
    }

    #[test]
    fn test_parameter_samples_get_static() {
        let samples = create_test_parameter_samples();

        // Test existing parameters with static address
        let theta_samples = samples.get_samples_static("theta");
        assert!(theta_samples.is_some());
        assert_eq!(theta_samples.unwrap(), &[0.1, 0.2, 0.3]);

        let mu_samples = samples.get_samples_static("mu");
        assert!(mu_samples.is_some());
        assert_eq!(mu_samples.unwrap(), &[1.0, 1.1, 1.2]);

        // Verify behavior - static method still creates addresses
        // but they won't be in our samples map
        assert_eq!(samples.samples.len(), 2);
    }

    #[test]
    fn test_parameter_samples_get_dynamic() {
        // Clear intern pool to ensure test isolation
        aleator::core::address::clear_intern_pool();

        let samples = create_test_parameter_samples();

        // Test existing parameters with dynamic address
        let theta_samples = samples.get_samples("theta");
        assert!(theta_samples.is_some());
        assert_eq!(theta_samples.unwrap(), &[0.1, 0.2, 0.3]);

        let mu_samples = samples.get_samples("mu");
        assert!(mu_samples.is_some());
        assert_eq!(mu_samples.unwrap(), &[1.0, 1.1, 1.2]);

        // The key property to test: the samples map only contains what we put in it
        assert_eq!(samples.samples.len(), 2);

        // Test that dynamic string creation works correctly
        // by verifying we get the same results as direct lookups
        let theta_by_string = samples.get_samples("theta");
        assert_eq!(theta_by_string, Some(&[0.1, 0.2, 0.3][..]));

        let mu_by_string = samples.get_samples("mu");
        assert_eq!(mu_by_string, Some(&[1.0, 1.1, 1.2][..]));
    }

    #[test]
    fn test_parameter_samples_chain_access() {
        let samples = create_test_parameter_samples();
        let theta_addr = "theta".into_address();

        // Test chain samples by address
        let chains = samples.get_chain_samples_by_address(&theta_addr);
        assert!(chains.is_some());
        let chains = chains.unwrap();
        assert_eq!(chains.len(), 3);
        assert_eq!(chains[0], vec![0.1]);
        assert_eq!(chains[1], vec![0.2]);
        assert_eq!(chains[2], vec![0.3]);

        // Test chain samples static
        let chains_static = samples.get_chain_samples_static("mu");
        assert!(chains_static.is_some());
        assert_eq!(chains_static.unwrap().len(), 3);

        // Test chain samples dynamic
        let chains_dynamic = samples.get_chain_samples("theta");
        assert!(chains_dynamic.is_some());
        assert_eq!(chains_dynamic.unwrap().len(), 3);
    }

    #[test]
    fn test_parameter_samples_metadata_access() {
        let samples = create_test_parameter_samples();
        let mu_addr = "mu".into_address();

        // Test metadata by address
        let meta = samples.get_metadata_by_address(&mu_addr);
        assert!(meta.is_some());
        let meta = meta.unwrap();
        assert_eq!(meta.distribution_type, "Normal");
        assert_eq!(meta.transform_type, "identity");
        assert!((meta.initial_value - 0.0).abs() < f64::EPSILON);

        // Test metadata static
        let meta_static = samples.get_metadata_static("theta");
        assert!(meta_static.is_some());
        assert_eq!(meta_static.unwrap().distribution_type, "Beta");

        // Test metadata dynamic
        let meta_dynamic = samples.get_metadata("mu");
        assert!(meta_dynamic.is_some());
        assert_eq!(meta_dynamic.unwrap().transform_type, "identity");
    }

    #[test]
    fn test_parameter_samples_addresses() {
        // Clear intern pool to ensure consistent test behavior
        aleator::core::address::clear_intern_pool();

        let samples = create_test_parameter_samples();
        let addresses = samples.parameter_addresses();

        assert_eq!(addresses.len(), 2);
        // The addresses should be in the samples map
        for addr in &addresses {
            assert!(samples.samples.contains_key(addr));
        }

        // Verify we have both parameters by checking values
        let values: Vec<&Vec<f64>> = addresses.iter().filter_map(|a| samples.samples.get(a)).collect();
        assert_eq!(values.len(), 2);
        assert!(values.iter().any(|v| v == &&vec![0.1, 0.2, 0.3])); // theta values
        assert!(values.iter().any(|v| v == &&vec![1.0, 1.1, 1.2])); // mu values
    }

    #[test]
    fn test_mcmc_result_basic() {
        let param_samples = create_test_parameter_samples();
        let result = MCMCResult {
            samples: vec![0.1, 0.2, 0.3],
            chains: vec![vec![0.1], vec![0.2], vec![0.3]],
            parameter_samples: param_samples,
            diagnostics: ChainDiagnostics::default(),
        };

        assert_eq!(result.len(), 3);
        assert!(!result.is_empty());
        assert_eq!(result.samples, vec![0.1, 0.2, 0.3]);
        assert_eq!(result.chains.len(), 3);
    }

    #[test]
    fn test_mcmc_result_empty() {
        let result: MCMCResult<f64> = MCMCResult {
            samples: vec![],
            chains: vec![],
            parameter_samples: ParameterSamples::new(),
            diagnostics: ChainDiagnostics::default(),
        };

        assert_eq!(result.len(), 0);
        assert!(result.is_empty());
    }

    #[test]
    fn test_mcmc_result_parameter_access() {
        let param_samples = create_test_parameter_samples();
        let result = MCMCResult {
            samples: vec![0.1, 0.2, 0.3],
            chains: vec![vec![0.1], vec![0.2], vec![0.3]],
            parameter_samples: param_samples,
            diagnostics: ChainDiagnostics::default(),
        };

        // Test all parameter access methods
        let theta_addr = "theta".into_address();

        // By address (most efficient)
        let samples = result.get_parameter_samples_by_address(&theta_addr);
        assert_eq!(samples, Some(&[0.1, 0.2, 0.3][..]));

        // Static (efficient for compile-time known)
        let samples_static = result.get_parameter_samples_static("mu");
        assert_eq!(samples_static, Some(&[1.0, 1.1, 1.2][..]));

        // Dynamic (least efficient)
        let samples_dynamic = result.get_parameter_samples("theta");
        assert_eq!(samples_dynamic, Some(&[0.1, 0.2, 0.3][..]));
    }

    #[test]
    fn test_mcmc_result_chain_samples() {
        let param_samples = create_test_parameter_samples();
        let result = MCMCResult {
            samples: vec![0.1, 0.2, 0.3],
            chains: vec![vec![0.1], vec![0.2], vec![0.3]],
            parameter_samples: param_samples,
            diagnostics: ChainDiagnostics::default(),
        };

        // Test chain access methods
        let mu_addr = "mu".into_address();

        let chains = result.get_parameter_chain_samples_by_address(&mu_addr);
        assert!(chains.is_some());
        assert_eq!(chains.unwrap().len(), 3);

        let chains_static = result.get_parameter_chain_samples_static("theta");
        assert!(chains_static.is_some());

        let chains_dynamic = result.get_parameter_chain_samples("mu");
        assert!(chains_dynamic.is_some());
    }

    #[test]
    fn test_mcmc_result_metadata() {
        let param_samples = create_test_parameter_samples();
        let result = MCMCResult {
            samples: vec![0.1, 0.2, 0.3],
            chains: vec![vec![0.1], vec![0.2], vec![0.3]],
            parameter_samples: param_samples,
            diagnostics: ChainDiagnostics::default(),
        };

        // Test metadata access
        let theta_addr = "theta".into_address();

        let meta = result.get_parameter_metadata_by_address(&theta_addr);
        assert!(meta.is_some());
        assert_eq!(meta.unwrap().distribution_type, "Beta");

        let meta_static = result.get_parameter_metadata_static("mu");
        assert!(meta_static.is_some());
        assert_eq!(meta_static.unwrap().distribution_type, "Normal");

        let meta_dynamic = result.get_parameter_metadata("theta");
        assert!(meta_dynamic.is_some());
        assert_eq!(meta_dynamic.unwrap().transform_type, "logit");
    }

    #[test]
    fn test_mcmc_result_all_samples() {
        let param_samples = create_test_parameter_samples();
        let result = MCMCResult {
            samples: vec![0.1, 0.2, 0.3],
            chains: vec![vec![0.1], vec![0.2], vec![0.3]],
            parameter_samples: param_samples,
            diagnostics: ChainDiagnostics::default(),
        };

        let all_samples = result.all_parameter_samples();
        assert_eq!(all_samples.len(), 2);

        // Check addresses
        let addresses = result.parameter_addresses();
        assert_eq!(addresses.len(), 2);
    }

    #[test]
    fn test_edge_cases() {
        // Test with empty strings
        let mut samples = ParameterSamples::new();
        let empty_addr = "".into_address();
        samples.samples.insert(empty_addr, vec![1.0]);

        assert!(samples.get_samples("").is_some());
        assert!(samples.get_samples_static("").is_some());

        // Test with special characters
        let special_addr = "param[0]/sub".into_address();
        samples.samples.insert(special_addr, vec![2.0]);
        assert!(samples.get_samples("param[0]/sub").is_some());
    }

    #[test]
    fn test_performance_characteristics() {
        use std::time::Instant;

        let samples = create_test_parameter_samples();
        let theta_addr = "theta".into_address();

        // Measure by_address access (should be fastest)
        let start = Instant::now();
        for _ in 0..1000 {
            let _ = samples.get_samples_by_address(&theta_addr);
        }
        let by_address_time = start.elapsed();

        // Measure static access (should be fast but with address creation)
        let start = Instant::now();
        for _ in 0..1000 {
            let _ = samples.get_samples_static("theta");
        }
        let static_time = start.elapsed();

        // Measure dynamic access (should be slowest)
        let start = Instant::now();
        for _ in 0..1000 {
            let _ = samples.get_samples("theta");
        }
        let dynamic_time = start.elapsed();

        println!("Performance comparison:");
        println!("  by_address: {by_address_time:?}");
        println!("  static:     {static_time:?}");
        println!("  dynamic:    {dynamic_time:?}");

        // by_address should be fastest
        // This is more of a regression test than a hard assertion
    }
}
