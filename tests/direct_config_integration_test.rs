use aleator::autodiff::direct::{
    DirectCompiler, DirectTrace, CompilerConfig, ConfigBuilder,
    MathematicalPrecision, MemoryStrategy, ConfigErrorHandling
};
use aleator_core::auto;

#[test]
fn test_unified_config_system() {
    // Test different configuration presets
    let configs = vec![
        CompilerConfig::development(),
        CompilerConfig::production(),
        CompilerConfig::balanced(),
        CompilerConfig::unsafe_fast(),
    ];

    for config in configs {
        // Create a simple trace
        let mut trace = DirectTrace::new();
        let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
        trace.observe(auto(), "Normal", vec![mu_idx], 2.5);

        // Compile with each configuration
        let mut compiler = DirectCompiler::with_compiler_config(config.clone());
        let compiled = compiler.compile(&trace);

        // Test execution
        let params = vec![1.0];
        let (log_prob, gradients) = compiled.compute(&params);

        // Verify results are reasonable
        assert!(log_prob.is_finite(), "Log prob should be finite with config: {}", config.description());
        assert_eq!(gradients.len(), 1);
        assert!(gradients[0].is_finite(), "Gradient should be finite with config: {}", config.description());
    }
}

#[test]
fn test_config_builder_pattern() {
    // Test the fluent builder interface
    let config = ConfigBuilder::new()
        .optimization_level(1)
        .safety_checks(true)
        .math_precision(MathematicalPrecision::High)
        .memory_strategy(MemoryStrategy::CacheOptimized)
        .error_handling(ConfigErrorHandling::NanPropagation)
        .build()
        .expect("Config should be valid");

    // Use the configuration
    let mut trace = DirectTrace::new();
    let alpha_idx = trace.sample(auto(), "Gamma", vec![2.0, 1.0], Some("exp".to_string()));
    trace.observe(auto(), "Gamma", vec![alpha_idx], 3.0);

    let mut compiler = DirectCompiler::with_compiler_config(config);
    let compiled = compiler.compile(&trace);

    let params = vec![0.5]; // Will be exp-transformed to ~1.65
    let (log_prob, gradients) = compiled.compute(&params);

    assert!(log_prob.is_finite());
    assert_eq!(gradients.len(), 1);
    assert!(gradients[0].is_finite());
}

#[test]
fn test_config_validation() {
    // Test configuration validation
    let invalid_config = CompilerConfig::new()
        .with_optimization_level(0) // Debug mode
        .with_safety_checks(false); // But no safety checks

    // This should be detected as inconsistent (but currently allowed)
    // In a future version, we might want to make this stricter
    
    // Test valid configurations
    let valid_configs = vec![
        CompilerConfig::development().with_mathematical_precision(MathematicalPrecision::High),
        CompilerConfig::production().with_safety_checks(false),
        CompilerConfig::balanced().with_optimization_level(1),
    ];

    for config in valid_configs {
        let result = config.validate();
        assert!(result.is_ok(), "Config should be valid: {:?}", config);
    }
}

#[test]
fn test_batch_processing_with_config() {
    use aleator::autodiff::direct::SufficientStats;

    // Test batch processing with different configurations
    let observations = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let sufficient_stats = SufficientStats::from_normal_observations(&observations);

    let mut trace = DirectTrace::new();
    let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
    trace.observe_batch(auto(), "Normal", vec![mu_idx], sufficient_stats);

    // Test with different configurations
    let configs = vec![
        CompilerConfig::development(),
        CompilerConfig::production(),
    ];

    for config in configs {
        let mut compiler = DirectCompiler::with_compiler_config(config.clone());
        let compiled = compiler.compile(&trace);

        let params = vec![3.0]; // Close to sample mean
        let (log_prob, gradients) = compiled.compute(&params);

        assert!(log_prob.is_finite(), "Batch processing should work with config: {}", config.description());
        assert_eq!(gradients.len(), 1);
        assert!(gradients[0].is_finite());
    }
}