//! Tests for underscore handling in variable names.
//!
//! Verifies that:
//! - Single underscore `_` is not transformed (Rust's "ignore" pattern)
//! - Underscore-prefixed names like `_theta` ARE transformed and accessible
//! - This applies to both sample() and observe() calls

use aleator_macros::model;

// Mock types for testing
#[allow(dead_code)]
struct MockContext {
    captured_sample_names: Vec<String>,
    captured_observe_names: Vec<String>,
}

#[allow(dead_code)]
struct Normal(f64, f64);

fn normal(mu: f64, sigma: f64) -> Normal {
    Normal(mu, sigma)
}

impl MockContext {
    fn new() -> Self {
        Self {
            captured_sample_names: Vec::new(),
            captured_observe_names: Vec::new(),
        }
    }
    
    fn sample_named(&mut self, name: &str, _dist: &Normal) -> Result<f64, ()> {
        self.captured_sample_names.push(name.to_string());
        Ok(1.0)
    }
    
    fn observe_named(&mut self, name: &str, _dist: &Normal, _value: f64) -> Result<(), ()> {
        self.captured_observe_names.push(name.to_string());
        Ok(())
    }
    
    fn observe(&mut self, _dist: &Normal, _value: f64) -> Result<(), ()> {
        // Called for single underscore case
        Ok(())
    }
}

#[test]
fn test_underscore_prefixed_names_are_captured() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        // These should be accessible as "_theta" and "_mu" in results
        let _theta = ctx.sample(&normal(0.0, 1.0))?;
        let _mu = ctx.sample(&normal(1.0, 1.0))?;
        
        // For observations too
        let _likelihood = ctx.observe(&normal(_mu, 1.0), 2.0)?;
        
        Ok(())
    }
    
    let mut ctx = MockContext::new();
    test_model(&mut ctx).unwrap();
    
    // Verify underscore-prefixed names were captured
    assert_eq!(ctx.captured_sample_names, vec!["_theta", "_mu"]);
    assert_eq!(ctx.captured_observe_names, vec!["_likelihood"]);
}

#[test]
fn test_single_underscore_is_not_transformed() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        let mu = ctx.sample(&normal(0.0, 1.0))?;
        
        // Single underscore should NOT be transformed
        let _ = ctx.observe(&normal(mu, 1.0), 2.0)?;
        
        // But underscore-prefixed names should be
        let _obs = ctx.observe(&normal(mu, 1.0), 3.0)?;
        
        Ok(())
    }
    
    let mut ctx = MockContext::new();
    test_model(&mut ctx).unwrap();
    
    assert_eq!(ctx.captured_sample_names, vec!["mu"]);
    // Only "_obs" should be captured, not "_"
    assert_eq!(ctx.captured_observe_names, vec!["_obs"]);
}

#[test]
fn test_underscore_prefix_suppresses_warnings() {
    // This test verifies that underscore-prefixed names can be used
    // to suppress unused variable warnings while still being accessible
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        // No warning because of underscore prefix
        let _unused_param = ctx.sample(&normal(0.0, 1.0))?;
        
        // Would warn without underscore or explicit use
        let used_param = ctx.sample(&normal(1.0, 1.0))?;
        let _ = used_param; // Explicit use to avoid warning
        
        Ok(())
    }
    
    let mut ctx = MockContext::new();
    test_model(&mut ctx).unwrap();
    
    // Both are captured despite different usage patterns
    assert_eq!(ctx.captured_sample_names, vec!["_unused_param", "used_param"]);
}