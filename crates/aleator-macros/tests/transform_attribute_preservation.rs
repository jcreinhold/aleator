//! Tests that user attributes are preserved by the macro transformation.
//!
//! Verifies that attributes like #[allow(unused_variables)] work correctly
//! when applied to transformed let bindings.

use aleator_macros::model;

// Mock types for testing
#[allow(dead_code)]
struct MockContext;

#[allow(dead_code)]
struct Normal(f64, f64);

fn normal(mu: f64, sigma: f64) -> Normal {
    Normal(mu, sigma)
}

impl MockContext {
    fn sample_named(&mut self, name: &str, _dist: &Normal) -> Result<f64, ()> {
        assert!(!name.is_empty(), "Name should not be empty");
        Ok(1.0)
    }
}

#[test]
fn test_allow_attribute_is_preserved() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        // User's allow attribute should be preserved through transformation
        #[allow(unused_variables)]
        let theta = ctx.sample(&normal(0.0, 1.0))?;
        
        // This would normally warn about being unused
        let mu = ctx.sample(&normal(1.0, 1.0))?;
        let _ = mu; // Explicit use to avoid warning
        
        Ok(())
    }
    
    let mut ctx = MockContext;
    test_model(&mut ctx).unwrap();
}

#[test]
fn test_multiple_attributes_preserved() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        // Multiple attributes should all be preserved
        #[allow(unused_variables)]
        #[allow(clippy::unnecessary_cast)]
        let param = ctx.sample(&normal(0.0 as f64, 1.0))?;
        
        Ok(())
    }
    
    let mut ctx = MockContext;
    test_model(&mut ctx).unwrap();
}