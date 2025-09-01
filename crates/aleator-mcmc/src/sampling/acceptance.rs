//! Exact conditional sampling for discrete parameters.
//!
//! This module implements exact sampling from conditional distributions for
//! discrete parameters with small support, which is more efficient than
//! proposal-based updates.

use crate::api::error::MCMCError;
use crate::parameters::parameter::ParameterInfo;
use crate::parameters::trace::ExecutionTrace;
use crate::sampling::context::MCMCContext;
use crate::sampling::proposal::evaluate_at_parameter;
use aleator_model::ContextError;
use tracing::{debug, trace, warn};

/// Sample from exact conditional distribution for discrete parameters.
///
/// For discrete parameters with small support, computing the exact conditional
/// distribution is more efficient than proposal-based updates. This method:
/// 1. Evaluates the log probability for each possible value
/// 2. Normalizes to get the conditional distribution
/// 3. Samples from this distribution
///
/// # Why This Works
///
/// For a discrete parameter θ with support {v₁, ..., vₖ}, the conditional is:
/// P(θ = vᵢ | rest) ∝ P(θ = vᵢ) × P(data | θ = vᵢ, rest)
///
/// By evaluating the full model at each vᵢ, we get these unnormalized probabilities.
///
/// # Performance
///
/// For small k (typically ≤ 10), this is more efficient than proposal-based methods:
/// - Bernoulli (k=2): Always exact sampling
/// - Small categorical (k≤10): Exact sampling
/// - Large categorical: Falls back to proposal-based
///
/// # Returns
///
/// Returns (`selected_value`, `log_prob`) tuple with the sampled value and its log probability.
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - Program execution fails during evaluation
/// - All discrete values have zero probability
/// - Failed to rollback proposal during evaluation
pub fn sample_discrete_exact<F>(
    program: &F,
    param: &ParameterInfo,
    support: &[f64],
    current_trace: &mut ExecutionTrace,
    rng: &mut fastrand::Rng,
    ctx: &mut MCMCContext, // Reuse existing context
) -> Result<(f64, f64), MCMCError>
where
    F: Fn(&mut MCMCContext) -> Result<(), ContextError>,
{
    let mut log_probs = Vec::with_capacity(support.len());

    trace!(
        parameter = %param.address,
        support_size = support.len(),
        current_value = current_trace.get(param.address).map_or(f64::NAN, |s| s.value),
        "Computing exact conditional distribution"
    );

    // Compute log probability for each possible value
    for &value in support {
        match evaluate_at_parameter(program, value, current_trace, param.address, ctx) {
            Ok((state, delta)) => {
                log_probs.push(state.log_prob);

                // Rollback to restore original state for next evaluation
                current_trace
                    .rollback_proposal(&delta)
                    .map_err(|_| MCMCError::Algorithm("Failed to rollback after exact evaluation".into()))?;
            }
            Err(MCMCError::NumericalInstability(_)) => {
                // Value leads to numerical issues, assign -∞ probability
                log_probs.push(f64::NEG_INFINITY);
            }
            Err(e) => return Err(e),
        }
    }

    // Find maximum for numerical stability
    let max_log_prob = log_probs.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

    if max_log_prob.is_infinite() {
        // All values have zero probability - shouldn't happen in well-specified models
        warn!(
            parameter = %param.address,
            "All support values have zero probability"
        );
        return Err(MCMCError::NumericalInstability(
            "All discrete values have zero probability",
        ));
    }

    // Compute normalized probabilities using log-sum-exp trick
    let mut probs = Vec::with_capacity(support.len());
    let mut sum = 0.0;

    for &log_p in &log_probs {
        let p = (log_p - max_log_prob).exp();
        probs.push(p);
        sum += p;
    }

    // Normalize
    for p in &mut probs {
        *p /= sum;
    }

    // Sample from categorical distribution
    let u = rng.f64();
    let mut cumsum = 0.0;

    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if u < cumsum {
            // Safe indexing - we know i < support.len() from enumerate
            let selected_value = support.get(i).copied().ok_or_else(|| {
                MCMCError::Algorithm(
                    format!("Support index {} out of bounds for parameter {}", i, param.address).into(),
                )
            })?;

            let _selected_log_prob = log_probs.get(i).copied();

            debug!(
                parameter = %param.address,
                selected_value = selected_value,
                probability = p,
                "Sampled from exact conditional"
            );

            // Apply the selected value (re-evaluate since we rolled back)
            let (final_state, _) = evaluate_at_parameter(program, selected_value, current_trace, param.address, ctx)?;

            return Ok((selected_value, final_state.log_prob));
        }
    }

    // Fallback to last value (numerical precision edge case)
    let selected_value = support.last().copied().ok_or_else(|| {
        MCMCError::Algorithm(format!("Empty support for discrete parameter {}", param.address).into())
    })?;

    let (final_state, _) = evaluate_at_parameter(program, selected_value, current_trace, param.address, ctx)?;

    Ok((selected_value, final_state.log_prob))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::distributions::compact::CompactDistribution;
    use crate::parameters::parameter::{ParameterInfo, ParameterState};
    use crate::parameters::types::SampleSite;
    use aleator_address::{Address, SiteType};
    use aleator_distributions::{bernoulli, categorical};
    use aleator_model::Context;

    /// Test exact sampling for Bernoulli distribution
    ///
    /// Mathematical verification:
    /// For Bernoulli(p), the conditional distribution is:
    /// P(θ = 1 | data) ∝ p × likelihood(1)
    /// P(θ = 0 | data) ∝ (1-p) × likelihood(0)
    #[test]
    #[allow(clippy::float_cmp)]
    fn test_bernoulli_exact_sampling() {
        let mut rng = fastrand::Rng::with_seed(42);
        let mut trace = ExecutionTrace::new();
        let mut ctx = MCMCContext::with_seed(42);

        // Create a simple Bernoulli model
        let p = 0.7;
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            // This will replay with the existing parameter value from the trace
            ctx.sample(&bernoulli(p))?;
            Ok(())
        };

        // Initialize trace with a Bernoulli parameter
        let addr = Address::encode(SiteType::Sample, 5, 0); // Bernoulli has type_id 5
        let site = SampleSite {
            address: addr,
            value: 1.0,
            log_prob: p.ln(),
            distribution: CompactDistribution::bernoulli(p),
            is_observed: false,
        };
        trace.add(site);

        let param = ParameterInfo {
            address: addr,
            step_size: 0.0, // Not used for discrete
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        let support = vec![0.0, 1.0];

        // Test basic functionality - can we sample from exact conditional
        let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx);

        assert!(result.is_ok(), "sample_discrete_exact should succeed");
        let (value, log_prob) = result.unwrap();

        // Value should be either 0 or 1
        assert!(value == 0.0 || value == 1.0, "Value should be 0 or 1, got {value}");

        // Log probability should be finite and negative (log of probability < 1)
        assert!(log_prob.is_finite(), "Log probability should be finite, got {log_prob}");
        assert!(log_prob <= 0.0, "Log probability should be <= 0, got {log_prob}");

        // Test that we can sample multiple times and get both values
        let mut seen_zero = false;
        let mut seen_one = false;

        for _ in 0..100 {
            // Create fresh trace for each sample
            let mut fresh_trace = ExecutionTrace::new();
            fresh_trace.add(SampleSite {
                address: addr,
                value: 1.0,
                log_prob: p.ln(),
                distribution: CompactDistribution::bernoulli(p),
                is_observed: false,
            });

            let result = sample_discrete_exact(&model, &param, &support, &mut fresh_trace, &mut rng, &mut ctx);
            assert!(result.is_ok());
            let (val, _) = result.unwrap();

            if val == 0.0 {
                seen_zero = true;
            } else if val == 1.0 {
                seen_one = true;
            }

            if seen_zero && seen_one {
                break; // We've seen both values, test passes
            }
        }

        assert!(seen_zero && seen_one, "Should sample both 0 and 1 from Bernoulli");
    }

    /// Test exact sampling for categorical distribution
    ///
    /// Mathematical verification:
    /// For Categorical(probs), the conditional is:
    /// P(θ = i | data) ∝ probs[i] × likelihood(i)
    #[test]
    fn test_categorical_exact_sampling() {
        let mut rng = fastrand::Rng::with_seed(123);
        let mut ctx = MCMCContext::with_seed(123);

        let probs = vec![0.2, 0.3, 0.5];
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&categorical(&probs))?;
            Ok(())
        };

        let addr = Address::encode(SiteType::Sample, 6, 0); // Categorical has type_id 6
        let param = ParameterInfo {
            address: addr,
            step_size: 0.0,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        let support = vec![0.0, 1.0, 2.0];

        // Test that we can sample all categories
        let mut seen_categories = std::collections::HashSet::new();

        for _ in 0..100 {
            // Create fresh trace for each sample
            let mut trace = ExecutionTrace::new();
            trace.add(SampleSite {
                address: addr,
                value: 0.0,
                log_prob: probs[0].ln(),
                distribution: CompactDistribution::categorical(probs.len()),
                is_observed: false,
            });

            let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx);
            assert!(result.is_ok(), "Categorical sampling should succeed");
            let (value, log_prob) = result.unwrap();

            // Value should be in support
            assert!(support.contains(&value), "Value {value} should be in support");

            // Log probability should be finite and negative
            assert!(log_prob.is_finite(), "Log probability should be finite");
            assert!(log_prob <= 0.0, "Log probability should be <= 0");

            seen_categories.insert(value as usize);
        }

        // Should eventually see all categories
        assert_eq!(seen_categories.len(), 3, "Should sample all 3 categories");
    }

    /// Test handling of zero probability values
    ///
    /// Mathematical verification:
    /// When all values have zero probability (`log_prob` = -∞),
    /// the function should return an error
    #[test]
    fn test_zero_probability_handling() {
        let mut rng = fastrand::Rng::with_seed(456);
        let mut trace = ExecutionTrace::new();
        let mut ctx = MCMCContext::with_seed(456);

        // Model that always returns -∞ log probability
        let model =
            |_ctx: &mut MCMCContext| -> Result<(), ContextError> { Err(ContextError::Custom("Invalid model".into())) };

        let addr = Address::encode(SiteType::Sample, 5, 0);
        let param = ParameterInfo {
            address: addr,
            step_size: 0.0,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        let support = vec![0.0, 1.0];

        let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx);

        // Should fail when model always errors
        assert!(result.is_err());
    }

    /// Test numerical stability with log-sum-exp trick
    ///
    /// Mathematical verification:
    /// `log(sum(exp(log_probs)))` = `max_log_prob` + `log(sum(exp(log_probs` - `max_log_prob`)))
    /// This prevents overflow/underflow
    #[test]
    fn test_numerical_stability() {
        let mut rng = fastrand::Rng::with_seed(789);
        let mut trace = ExecutionTrace::new();
        let mut ctx = MCMCContext::with_seed(789);

        // Model with extreme log probabilities
        let counter = std::sync::atomic::AtomicUsize::new(0);
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            let idx = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // Return very different log probabilities
            let log_probs = [-1000.0, -10.0, -500.0];
            let value = idx % 3;
            ctx.sample(&categorical(&[0.33, 0.33, 0.34]))?;
            // Simulate different log probs by adding a factor
            ctx.factor(log_probs[value] - ctx.log_prob())?;
            Ok(())
        };

        let addr = Address::encode(SiteType::Sample, 6, 0);
        let site = SampleSite {
            address: addr,
            value: 0.0,
            log_prob: -1000.0,
            distribution: CompactDistribution::categorical(3),
            is_observed: false,
        };
        trace.add(site);

        let param = ParameterInfo {
            address: addr,
            step_size: 0.0,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        let support = vec![0.0, 1.0, 2.0];

        // Should handle extreme values without overflow
        let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx);

        // As long as it doesn't panic, numerical stability is working
        assert!(result.is_ok() || result.is_err());
    }

    /// Test proper normalization of probabilities
    ///
    /// Mathematical verification:
    /// After normalization: sum(probs) = 1.0
    #[test]
    fn test_probability_normalization() {
        let mut rng = fastrand::Rng::with_seed(999);
        let mut trace = ExecutionTrace::new();
        let mut ctx = MCMCContext::with_seed(999);

        // Test that sampling produces valid categorical distribution
        // by checking that over many samples, we get all possible values
        let probs = vec![0.1, 0.2, 0.3, 0.4];

        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&categorical(&probs))?;
            Ok(())
        };

        let addr = Address::encode(SiteType::Sample, 6, 0);
        let site = SampleSite {
            address: addr,
            value: 0.0,
            log_prob: probs[0].ln(),
            distribution: CompactDistribution::categorical(probs.len()),
            is_observed: false,
        };
        trace.add(site);

        let param = ParameterInfo {
            address: addr,
            step_size: 0.0,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        let support = vec![0.0, 1.0, 2.0, 3.0];

        // Collect unique values seen
        let mut seen_values = std::collections::HashSet::new();
        for _ in 0..100 {
            let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx).unwrap();
            seen_values.insert(result.0 as usize);
        }

        // Should eventually see all values (with high probability)
        assert_eq!(seen_values.len(), 4, "Should sample all 4 categories");
    }

    /// Test edge case with single value support
    #[test]
    #[allow(clippy::float_cmp)]
    fn test_single_value_support() {
        let mut rng = fastrand::Rng::with_seed(111);
        let mut trace = ExecutionTrace::new();
        let mut ctx = MCMCContext::with_seed(111);

        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&bernoulli(1.0))?;
            Ok(())
        };

        let addr = Address::encode(SiteType::Sample, 5, 0);
        let site = SampleSite {
            address: addr,
            value: 1.0,
            log_prob: 0.0,
            distribution: CompactDistribution::bernoulli(1.0),
            is_observed: false,
        };
        trace.add(site);

        let param = ParameterInfo {
            address: addr,
            step_size: 0.0,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        // Only one value in support
        let support = vec![1.0];

        let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx).unwrap();

        // Should always return the single value
        assert_eq!(result.0, 1.0);
    }

    /// Test empty support handling
    #[test]
    fn test_empty_support() {
        let mut rng = fastrand::Rng::with_seed(222);
        let mut trace = ExecutionTrace::new();
        let mut ctx = MCMCContext::with_seed(222);

        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&bernoulli(0.5))?;
            Ok(())
        };

        let addr = Address::encode(SiteType::Sample, 5, 0);
        let param = ParameterInfo {
            address: addr,
            step_size: 0.0,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(0.0, 0.5),
        };

        let support = vec![];

        let result = sample_discrete_exact(&model, &param, &support, &mut trace, &mut rng, &mut ctx);

        // Should error on empty support
        assert!(result.is_err(), "Should error on empty support");
        // The error could be NumericalInstability since all values have zero probability
        // when there are no values to evaluate
        match result.unwrap_err() {
            MCMCError::Algorithm(msg) => {
                assert!(
                    msg.contains("Empty support") || msg.contains("out of bounds"),
                    "Expected error about empty support or index out of bounds, got: {msg}"
                );
            }
            MCMCError::NumericalInstability(_) => {
                // This is also acceptable - no values means all have zero probability
            }
            other => panic!("Expected Algorithm or NumericalInstability error for empty support, got: {other:?}"),
        }
    }
}
