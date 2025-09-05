//! Integration tests for models using the named Context API.
//!
//! Verifies that the #[model] macro works correctly with the new
//! `sample_named` and `observe_named` methods.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::distribution::{gamma, normal};
use aleator_macros::model;
use aleator_mcmc::{MCMCContext, MCMCError};
use aleator_model::Context;

#[test]
fn test_model_with_named_context() {
    #[model]
    fn regression(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        // These will be transformed to sample_named by the macro
        let slope = ctx.sample(&normal(0.0, 10.0))?;
        let intercept = ctx.sample(&normal(0.0, 10.0))?;
        let noise_std = ctx.sample(&gamma(2.0, 2.0))?;

        // Simulate some data observations
        let data = vec![(1.0, 2.3), (2.0, 4.1), (3.0, 5.9)];

        for &(x, y) in &data {
            // This will be transformed to observe_named if it has a name,
            // or just observe if it's assigned to _
            let () = ctx.observe(&normal(slope.mul_add(x, intercept), noise_std), y)?;
        }

        Ok(())
    }

    let mut ctx = MCMCContext::new();
    regression(&mut ctx).unwrap();

    // Verify names were captured
    let name_map = ctx.name_to_addresses();
    assert!(name_map.contains_key("slope"));
    assert!(name_map.contains_key("intercept"));
    assert!(name_map.contains_key("noise_std"));

    // Each parameter should have exactly one address
    assert_eq!(name_map.get("slope").unwrap().len(), 1);
    assert_eq!(name_map.get("intercept").unwrap().len(), 1);
    assert_eq!(name_map.get("noise_std").unwrap().len(), 1);
}

#[test]
fn test_model_with_loops() {
    #[model]
    fn hierarchical(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        // Global parameters
        let mu_global = ctx.sample(&normal(0.0, 10.0))?;
        let sigma_global = ctx.sample(&gamma(2.0, 2.0))?;

        // Group-level parameters (loop)
        let n_groups = 3;
        for _i in 0..n_groups {
            let group_mean = ctx.sample(&normal(mu_global, sigma_global))?;
            let group_std = ctx.sample(&gamma(2.0, 2.0))?;

            // Individual observations within group
            for _j in 0..5 {
                let observation = ctx.sample(&normal(group_mean, group_std))?;
                // Observe some data
                ctx.observe(&normal(observation, 0.1), 1.0)?;
            }
        }

        Ok(())
    }

    let mut ctx = MCMCContext::new();
    hierarchical(&mut ctx).unwrap();

    let name_map = ctx.name_to_addresses();

    // Global parameters appear once
    assert_eq!(name_map.get("mu_global").unwrap().len(), 1);
    assert_eq!(name_map.get("sigma_global").unwrap().len(), 1);

    // Group parameters appear n_groups times
    assert_eq!(name_map.get("group_mean").unwrap().len(), 3);
    assert_eq!(name_map.get("group_std").unwrap().len(), 3);

    // Individual observations appear n_groups * 5 times
    assert_eq!(name_map.get("observation").unwrap().len(), 15);
}

#[test]
fn test_clear_trace_resets_names() {
    #[model]
    fn simple_model(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        let theta = ctx.sample(&normal(0.0, 1.0))?;
        ctx.observe(&normal(theta, 1.0), 2.0)?;
        Ok(())
    }

    let mut ctx = MCMCContext::new();

    // First run
    simple_model(&mut ctx).unwrap();
    assert_eq!(ctx.name_to_addresses().len(), 1);
    assert!(ctx.name_to_addresses().contains_key("theta"));

    // Clear and run again
    ctx.clear_trace();
    assert_eq!(ctx.name_to_addresses().len(), 0);

    simple_model(&mut ctx).unwrap();
    assert_eq!(ctx.name_to_addresses().len(), 1);
    assert!(ctx.name_to_addresses().contains_key("theta"));
}

#[test]
fn test_underscore_handling() {
    #[model]
    fn model_with_underscores(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        // Regular parameter
        let alpha = ctx.sample(&normal(0.0, 1.0))?;

        // Underscore-prefixed (warning suppression, but still named)
        let _beta = ctx.sample(&normal(0.0, 1.0))?;

        // Single underscore (not transformed to named)
        let _ = ctx.sample(&normal(0.0, 1.0))?;

        // Use alpha to avoid warning
        ctx.observe(&normal(alpha, 1.0), 0.5)?;

        Ok(())
    }

    let mut ctx = MCMCContext::new();
    model_with_underscores(&mut ctx).unwrap();

    let name_map = ctx.name_to_addresses();

    // Should have alpha and _beta, but not the single underscore
    assert!(name_map.contains_key("alpha"));
    assert!(name_map.contains_key("_beta"));
    assert_eq!(name_map.len(), 2); // Only 2, not 3
}

#[test]
fn test_nested_loops() {
    #[model]
    fn nested_model(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        for _i in 0..2 {
            for _j in 0..3 {
                let theta = ctx.sample(&normal(0.0, 1.0))?;
                ctx.observe(&normal(theta, 1.0), 0.5)?;
            }
        }
        Ok(())
    }

    let mut ctx = MCMCContext::new();
    nested_model(&mut ctx).unwrap();

    let name_map = ctx.name_to_addresses();

    // theta appears 2 * 3 = 6 times
    assert_eq!(name_map.get("theta").unwrap().len(), 6);
}

#[test]
fn test_conditional_sampling() {
    #[model]
    fn conditional_model(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        let switch = ctx.sample(&aleator_distributions::bernoulli(0.5))?;

        if switch > 0.5 {
            let option_a = ctx.sample(&normal(1.0, 1.0))?;
            ctx.observe(&normal(option_a, 0.1), 1.5)?;
        } else {
            let option_b = ctx.sample(&normal(-1.0, 1.0))?;
            ctx.observe(&normal(option_b, 0.1), -0.5)?;
        }

        Ok(())
    }

    let mut ctx = MCMCContext::new();
    conditional_model(&mut ctx).unwrap();

    let name_map = ctx.name_to_addresses();

    // Should always have switch
    assert!(name_map.contains_key("switch"));

    // Should have either option_a OR option_b, not both
    let has_a = name_map.contains_key("option_a");
    let has_b = name_map.contains_key("option_b");
    assert!(has_a ^ has_b); // XOR - exactly one should be true
}

#[test]
fn test_addresses_are_deterministic() {
    #[model]
    fn deterministic_model(ctx: &mut MCMCContext) -> Result<(), MCMCError> {
        let mu = ctx.sample(&normal(0.0, 1.0))?;
        for _i in 0..3 {
            let theta = ctx.sample(&normal(mu, 1.0))?;
            ctx.observe(&normal(theta, 0.1), 1.0)?;
        }
        Ok(())
    }

    // Run with same seed twice
    let mut ctx1 = MCMCContext::with_seed(42);
    deterministic_model(&mut ctx1).unwrap();
    let addresses1: Vec<_> = ctx1.name_to_addresses().get("theta").unwrap().clone();

    let mut ctx2 = MCMCContext::with_seed(42);
    deterministic_model(&mut ctx2).unwrap();
    let addresses2: Vec<_> = ctx2.name_to_addresses().get("theta").unwrap().clone();

    // Addresses should be identical
    assert_eq!(addresses1, addresses2);
}
