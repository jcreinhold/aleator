//! Exact conditional sampling for discrete parameters.
//!
//! This module implements exact sampling from conditional distributions for
//! discrete parameters with small support, which is more efficient than
//! proposal-based updates.

use crate::api::error::InferenceError;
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
) -> Result<(f64, f64), InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
{
    let mut log_probs = Vec::with_capacity(support.len());

    trace!(
        parameter = %param.address,
        support_size = support.len(),
        current_value = current_trace.get(&param.address).map_or(f64::NAN, |s| s.value),
        "Computing exact conditional distribution"
    );

    // Compute log probability for each possible value
    for &value in support {
        match evaluate_at_parameter(program, value, current_trace, &param.address) {
            Ok((state, delta)) => {
                log_probs.push(state.log_prob);

                // Rollback to restore original state for next evaluation
                current_trace
                    .rollback_proposal(&delta)
                    .map_err(|_| InferenceError::Algorithm("Failed to rollback after exact evaluation".into()))?;
            }
            Err(InferenceError::NumericalInstability(_)) => {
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
        return Err(InferenceError::NumericalInstability(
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
                InferenceError::Algorithm(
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
            let (final_state, _) = evaluate_at_parameter(program, selected_value, current_trace, &param.address)?;

            return Ok((selected_value, final_state.log_prob));
        }
    }

    // Fallback to last value (numerical precision edge case)
    let selected_value = support.last().copied().ok_or_else(|| {
        InferenceError::Algorithm(format!("Empty support for discrete parameter {}", param.address).into())
    })?;

    let (final_state, _) = evaluate_at_parameter(program, selected_value, current_trace, &param.address)?;

    Ok((selected_value, final_state.log_prob))
}
