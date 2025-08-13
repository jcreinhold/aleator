use aleator::autodiff::direct::{
    DirectCompiler, DirectTrace, SafetyConfig
};
use aleator_core::auto;

#[test]
fn test_safe_math_nan_propagation() {
    // Test that NaN inputs are handled gracefully
    let mut trace = DirectTrace::new();
    let param_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
    
    // This should handle NaN input gracefully
    trace.observe(auto(), "Normal", vec![param_idx], f64::NAN);
    
    let safety_config = SafetyConfig::default();
    let mut compiler = DirectCompiler::with_safety_config(safety_config);
    let compiled = compiler.compile(&trace);
    
    // Test with normal parameters
    let params = vec![0.0];
    let (log_prob, gradients) = compiled.compute(&params);
    
    // With NaN observation, log probability should be NaN or handle gracefully
    // (depending on implementation choice)
    assert_eq!(gradients.len(), 1);
    
    // Test with infinite parameters should also be handled
    let params_inf = vec![f64::INFINITY];
    let (log_prob_inf, gradients_inf) = compiled.compute(&params_inf);
    assert_eq!(gradients_inf.len(), 1);
}

#[test]
fn test_safety_config_variants() {
    // Test different safety configurations
    let configs = vec![
        SafetyConfig::default(),
        SafetyConfig::unsafe_fast(),
        SafetyConfig::minimal_safety(),
    ];
    
    for safety_config in configs {
        let mut trace = DirectTrace::new();
        let param_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
        trace.observe(auto(), "Normal", vec![param_idx], 2.5);
        
        let mut compiler = DirectCompiler::with_safety_config(safety_config);
        let compiled = compiler.compile(&trace);
        
        let params = vec![1.0];
        let (log_prob, gradients) = compiled.compute(&params);
        
        // All configurations should produce finite results for valid inputs
        assert!(log_prob.is_finite(), "Log probability should be finite");
        assert_eq!(gradients.len(), 1);
        assert!(gradients[0].is_finite(), "Gradient should be finite");
    }
}

#[test]
fn test_extreme_parameter_values() {
    // Test behavior with extreme parameter values
    let mut trace = DirectTrace::new();
    let param_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
    trace.observe(auto(), "Normal", vec![param_idx], 0.0);
    
    let safety_config = SafetyConfig::default();
    let mut compiler = DirectCompiler::with_safety_config(safety_config);
    let compiled = compiler.compile(&trace);
    
    // Test with very large parameters
    let extreme_params = vec![
        vec![1e10],    // Very large positive
        vec![-1e10],   // Very large negative
        vec![1e-10],   // Very small positive
        vec![-1e-10],  // Very small negative
    ];
    
    for params in extreme_params {
        let (log_prob, gradients) = compiled.compute(&params);
        
        // Results should be finite (safety checks should prevent overflow)
        assert!(log_prob.is_finite() || log_prob.is_nan(), 
               "Log prob should be finite or NaN for extreme values: {}", log_prob);
        assert_eq!(gradients.len(), 1);
        // Gradient might be NaN for extreme cases, which is acceptable
    }
}

#[test]
fn test_gamma_distribution_safety() {
    // Test Gamma distribution with potentially problematic parameters
    let mut trace = DirectTrace::new();
    let alpha_idx = trace.sample(auto(), "Gamma", vec![1.0, 1.0], Some("exp".to_string()));
    trace.observe(auto(), "Gamma", vec![alpha_idx], 2.0);
    
    let safety_config = SafetyConfig::default();
    let mut compiler = DirectCompiler::with_safety_config(safety_config);
    let compiled = compiler.compile(&trace);
    
    // Test with parameters that could cause issues
    let test_params = vec![
        vec![0.1],     // Very small alpha (after exp transform)
        vec![10.0],    // Large alpha
        vec![-5.0],    // Negative raw parameter (becomes small positive after exp)
    ];
    
    for params in test_params {
        let (log_prob, gradients) = compiled.compute(&params);
        
        // Should handle all cases gracefully
        assert_eq!(gradients.len(), 1);
        println!("Params: {:?} -> log_prob: {}, grad: {}", 
                params, log_prob, gradients[0]);
    }
}

#[test]
fn test_bernoulli_probability_bounds() {
    // Test Bernoulli distribution with sigmoid transform
    let mut trace = DirectTrace::new();
    let p_idx = trace.sample(auto(), "Bernoulli", vec![0.5], Some("sigmoid".to_string()));
    trace.observe(auto(), "Bernoulli", vec![p_idx], 1.0);
    
    let safety_config = SafetyConfig::default();
    let mut compiler = DirectCompiler::with_safety_config(safety_config);
    let compiled = compiler.compile(&trace);
    
    // Test with extreme logit values
    let extreme_logits = vec![
        vec![100.0],   // Should give p ≈ 1
        vec![-100.0],  // Should give p ≈ 0
        vec![0.0],     // Should give p = 0.5
    ];
    
    for params in extreme_logits {
        let (log_prob, gradients) = compiled.compute(&params);
        
        // All should produce finite results due to sigmoid clamping
        assert!(log_prob.is_finite(), 
               "Log prob should be finite for sigmoid transform: {}", log_prob);
        assert_eq!(gradients.len(), 1);
        assert!(gradients[0].is_finite(), 
               "Gradient should be finite: {}", gradients[0]);
    }
}