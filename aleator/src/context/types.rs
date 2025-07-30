//! Common types used across the context module.

use crate::address::Address;

/// A single sample site in the execution trace.
///
/// Represents either a sampled parameter or an observed data point.
///
/// # Why This Design
///
/// We store the `CompactDistribution` directly because:
/// 1. MCMC needs distribution parameters for optimal proposals
/// 2. The 24-byte overhead is worth mathematical correctness
/// 3. It eliminates string lookups and default parameters
#[derive(Clone, Debug)]
pub struct SampleSite {
    /// The address of this sample site.
    pub address: Address,

    /// The sampled or observed value.
    pub value: f64,

    /// Log probability of the value under its distribution.
    pub log_prob: f64,

    /// The distribution for this site.
    /// For parameters: enables optimal MCMC proposals
    /// For observations: could be used for posterior predictive checks
    pub distribution: crate::inference::mcmc::compact_distribution::CompactDistribution,

    /// Whether this site was observed (vs sampled).
    pub is_observed: bool,
}

/// Delta object for transaction-based trace modifications in MCMC proposals.
///
/// This structure captures the minimal state needed to rollback a parameter change,
/// enabling O(1) in-place modifications instead of O(N) trace cloning.
///
/// # Why This Design
/// MCMC proposal evaluation requires changing one parameter, evaluating the program,
/// then either keeping or discarding the change. The delta approach modifies the
/// original trace in-place and can rollback if needed.
#[derive(Debug, Clone)]
pub struct ProposalDelta {
    /// Address of the parameter being modified
    pub address: Address,
    /// Original parameter value before proposal
    pub old_value: f64,
    /// Original log probability of the parameter before proposal
    pub old_log_prob: f64,
    /// Total log probability of the trace before proposal
    pub old_total_log_prob: f64,
}
