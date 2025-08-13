use aleator::autodiff::direct::{
    DirectCompiler, DirectTrace, SufficientStats
};
use aleator_core::auto;

#[test]
fn test_normal_sufficient_stats_batch_processing() {
    // Create observations that would be processed in batch
    let observations = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let sufficient_stats = SufficientStats::from_normal_observations(&observations);
    
    // Verify the sufficient statistics are computed correctly
    if let SufficientStats::Normal { count, sum, sum_of_squares } = &sufficient_stats {
        assert_eq!(*count, 5);
        assert_eq!(*sum, 15.0); // 1+2+3+4+5
        assert_eq!(*sum_of_squares, 55.0); // 1²+2²+3²+4²+5² = 1+4+9+16+25
    } else {
        panic!("Expected Normal sufficient statistics");
    }
    
    // Create a trace with batch observation
    let mut trace = DirectTrace::new();
    let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
    trace.observe_batch(auto(), "Normal", vec![mu_idx], sufficient_stats);
    
    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);
    
    // Test with some parameters
    let params = vec![2.5]; // Mean parameter
    let (log_prob, gradients) = compiled.compute(&params);
    
    // The log probability should be finite (not NaN or infinite)
    assert!(log_prob.is_finite(), "Log probability should be finite: {}", log_prob);
    assert_eq!(gradients.len(), 1);
    assert!(gradients[0].is_finite(), "Gradient should be finite: {}", gradients[0]);
    
    // The gradient should be negative (since the mean is above the sample mean of 3.0)
    // For Normal distribution, gradient w.r.t. mean is (sample_mean - param_mean) / sigma²
    // Sample mean = 15/5 = 3.0, param_mean = 2.5, so gradient should be positive
    // But we also have a prior N(0,1) which contributes -param_mean = -2.5
    // Total should be (3.0 - 2.5)/1² + (-2.5) = 0.5 - 2.5 = -2.0
    let expected_grad = (3.0 - 2.5) / 1.0 - 2.5; // data likelihood + prior
    assert!((gradients[0] - expected_grad).abs() < 1e-10, 
            "Expected gradient {}, got {}", expected_grad, gradients[0]);
}

#[test]
fn test_bernoulli_sufficient_stats_batch_processing() {
    // Create Bernoulli observations (0s and 1s)
    let observations = vec![0.0, 1.0, 1.0, 0.0, 1.0]; // 3 successes out of 5
    let sufficient_stats = SufficientStats::from_bernoulli_observations(&observations);
    
    // Verify the sufficient statistics
    if let SufficientStats::Bernoulli { count, successes } = &sufficient_stats {
        assert_eq!(*count, 5);
        assert_eq!(*successes, 3);
    } else {
        panic!("Expected Bernoulli sufficient statistics");
    }
    
    // Create a trace with batch observation
    let mut trace = DirectTrace::new();
    let p_idx = trace.sample(auto(), "Bernoulli", vec![0.5], Some("sigmoid".to_string()));
    trace.observe_batch(auto(), "Bernoulli", vec![p_idx], sufficient_stats);
    
    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);
    
    // Test with some parameters (logit space, will be sigmoid transformed)
    let params = vec![0.0]; // logit(0.5) ≈ 0
    let (log_prob, gradients) = compiled.compute(&params);
    
    // Verify results are finite
    assert!(log_prob.is_finite(), "Log probability should be finite: {}", log_prob);
    assert_eq!(gradients.len(), 1);
    assert!(gradients[0].is_finite(), "Gradient should be finite: {}", gradients[0]);
}

#[test]
fn test_combining_sufficient_stats() {
    // Test that we can combine sufficient statistics
    let batch1 = vec![1.0, 2.0, 3.0];
    let batch2 = vec![4.0, 5.0];
    
    let stats1 = SufficientStats::from_normal_observations(&batch1);
    let stats2 = SufficientStats::from_normal_observations(&batch2);
    
    let combined = stats1.combine(stats2).expect("Should combine successfully");
    
    // Verify combined statistics match processing all observations together
    let all_observations = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let expected = SufficientStats::from_normal_observations(&all_observations);
    
    if let (SufficientStats::Normal { count: c1, sum: s1, sum_of_squares: ss1 },
            SufficientStats::Normal { count: c2, sum: s2, sum_of_squares: ss2 }) = (&combined, &expected) {
        assert_eq!(c1, c2);
        assert_eq!(s1, s2);
        assert_eq!(ss1, ss2);
    } else {
        panic!("Expected Normal sufficient statistics");
    }
}

#[test]
fn test_batch_vs_individual_observations_equivalence() {
    // Test that batch processing gives the same result as individual observations
    let observations = vec![1.5, 2.0, 2.5];
    
    // Create trace with individual observations
    let mut trace_individual = DirectTrace::new();
    let mu_idx1 = trace_individual.sample(auto(), "Normal", vec![0.0, 1.0], None);
    for &obs in &observations {
        trace_individual.observe(auto(), "Normal", vec![mu_idx1], obs);
    }
    
    // Create trace with batch observation
    let mut trace_batch = DirectTrace::new();
    let mu_idx2 = trace_batch.sample(auto(), "Normal", vec![0.0, 1.0], None);
    let sufficient_stats = SufficientStats::from_normal_observations(&observations);
    trace_batch.observe_batch(auto(), "Normal", vec![mu_idx2], sufficient_stats);
    
    // Compile both traces
    let mut compiler = DirectCompiler::new();
    let compiled_individual = compiler.compile(&trace_individual);
    let compiled_batch = compiler.compile(&trace_batch);
    
    // Test with the same parameters
    let params = vec![2.0];
    let (log_prob_individual, grad_individual) = compiled_individual.compute(&params);
    let (log_prob_batch, grad_batch) = compiled_batch.compute(&params);
    
    // Results should be very close (allowing for small numerical differences)
    assert!((log_prob_individual - log_prob_batch).abs() < 1e-10,
            "Log probabilities should match: individual={}, batch={}", 
            log_prob_individual, log_prob_batch);
    assert!((grad_individual[0] - grad_batch[0]).abs() < 1e-10,
            "Gradients should match: individual={}, batch={}", 
            grad_individual[0], grad_batch[0]);
}