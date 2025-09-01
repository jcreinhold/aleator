//! Common types used across the parameters module.

use crate::distributions::compact::CompactDistribution;
use aleator_address::Address;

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
    pub distribution: CompactDistribution,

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

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::float_cmp)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::distributions::compact::{CompactDistribution, DistributionTag};

    #[test]
    fn test_sample_site_creation() {
        use aleator_address::SiteType;
        let address = Address::encode(SiteType::Sample, 0, 42);
        let dist = CompactDistribution::normal(0.0, 1.0);

        let site = SampleSite {
            address,
            value: 1.5,
            log_prob: -2.0,
            distribution: dist,
            is_observed: false,
        };

        assert_eq!(site.address, address);
        assert_eq!(site.value, 1.5);
        assert_eq!(site.log_prob, -2.0);
        assert!(!site.is_observed);
        assert_eq!(site.distribution.tag(), DistributionTag::Normal);
    }

    #[test]
    fn test_sample_site_observed() {
        use aleator_address::SiteType;
        let address = Address::encode(SiteType::Observe, 0, 100);
        let dist = CompactDistribution::bernoulli(0.7);

        let site = SampleSite {
            address,
            value: 1.0,
            log_prob: 0.7_f64.ln(),
            distribution: dist,
            is_observed: true,
        };

        assert!(site.is_observed);
        assert_eq!(site.value, 1.0);
    }

    #[test]
    fn test_sample_site_clone() {
        use aleator_address::SiteType;
        let site = SampleSite {
            address: Address::encode(SiteType::Sample, 0, 5),
            value: 3.1,
            log_prob: -1.0,
            distribution: CompactDistribution::beta(2.0, 3.0),
            is_observed: false,
        };

        let cloned = site.clone();
        assert_eq!(cloned.address, site.address);
        assert_eq!(cloned.value, site.value);
        assert_eq!(cloned.log_prob, site.log_prob);
        assert_eq!(cloned.is_observed, site.is_observed);
    }

    #[test]
    fn test_proposal_delta_creation() {
        use aleator_address::SiteType;
        let delta = ProposalDelta {
            address: Address::encode(SiteType::Sample, 0, 10),
            old_value: 2.5,
            old_log_prob: -3.0,
            old_total_log_prob: -10.0,
        };

        assert_eq!(delta.address, Address::encode(SiteType::Sample, 0, 10));
        assert_eq!(delta.old_value, 2.5);
        assert_eq!(delta.old_log_prob, -3.0);
        assert_eq!(delta.old_total_log_prob, -10.0);
    }

    #[test]
    fn test_proposal_delta_clone() {
        use aleator_address::SiteType;
        let delta = ProposalDelta {
            address: Address::encode(SiteType::Sample, 0, 20),
            old_value: 1.0,
            old_log_prob: -2.0,
            old_total_log_prob: -5.0,
        };

        let cloned = delta.clone();
        assert_eq!(cloned.address, delta.address);
        assert_eq!(cloned.old_value, delta.old_value);
        assert_eq!(cloned.old_log_prob, delta.old_log_prob);
        assert_eq!(cloned.old_total_log_prob, delta.old_total_log_prob);
    }

    #[test]
    fn test_sample_site_with_different_distributions() {
        use aleator_address::SiteType;
        // Test with various distribution types
        let distributions = [
            CompactDistribution::normal(0.0, 1.0),
            CompactDistribution::uniform(0.0, 1.0),
            CompactDistribution::gamma(2.0, 1.0),
            CompactDistribution::categorical(2), // 2 categories
        ];

        for (i, dist) in distributions.iter().enumerate() {
            let site = SampleSite {
                address: Address::encode(SiteType::Sample, 0, i),
                value: 0.5,
                log_prob: -1.0,
                distribution: *dist,
                is_observed: false,
            };

            assert_eq!(site.address, Address::encode(SiteType::Sample, 0, i));
            assert_eq!(site.value, 0.5);
        }
    }
}
