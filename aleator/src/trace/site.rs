use crate::program::Address;
use serde::{Deserialize, Serialize};

/// Represents a single sample site in a program trace.
///
/// A sample site records where a random choice was made in a probabilistic program,
/// along with the sampled value and its log probability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleSite {
    /// The hierarchical address of this sample site.
    pub address: Address,

    /// The sampled value, stored as f64 for simplicity.
    /// In a full implementation, this might be a more flexible type.
    pub value: f64,

    /// The log probability of the sampled value under the distribution.
    pub log_prob: f64,

    /// Optional observed value for conditioning.
    pub observed: Option<f64>,

    /// Distribution type information for replay.
    pub dist_type: String,

    /// Distribution parameters for replay.
    pub dist_params: Vec<f64>,
}

impl SampleSite {
    /// Creates a new sample site.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::SampleSite;
    /// use aleator::program::Address;
    ///
    /// let site = SampleSite::new(
    ///     Address::new("x"),
    ///     1.5,
    ///     -2.3,
    ///     "normal",
    ///     vec![0.0, 1.0],
    /// );
    /// ```
    #[must_use]
    pub fn new(
        address: Address,
        value: f64,
        log_prob: f64,
        dist_type: impl Into<String>,
        dist_params: Vec<f64>,
    ) -> Self {
        Self {
            address,
            value,
            log_prob,
            observed: None,
            dist_type: dist_type.into(),
            dist_params,
        }
    }

    /// Creates a new observed sample site.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::SampleSite;
    /// use aleator::program::Address;
    ///
    /// let site = SampleSite::observed(
    ///     Address::new("obs"),
    ///     2.5,
    ///     -3.1,
    ///     "normal",
    ///     vec![2.0, 1.0],
    /// );
    /// assert!(site.is_observed());
    /// ```
    #[must_use]
    pub fn observed(
        address: Address,
        observed_value: f64,
        log_prob: f64,
        dist_type: impl Into<String>,
        dist_params: Vec<f64>,
    ) -> Self {
        Self {
            address,
            value: observed_value,
            log_prob,
            observed: Some(observed_value),
            dist_type: dist_type.into(),
            dist_params,
        }
    }

    /// Returns whether this site represents an observation.
    #[must_use]
    pub const fn is_observed(&self) -> bool {
        self.observed.is_some()
    }

    /// Updates the value and log probability of this site.
    pub const fn update(&mut self, value: f64, log_prob: f64) {
        if self.observed.is_none() {
            self.value = value;
            self.log_prob = log_prob;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_sample_site_creation() {
        let site = SampleSite::new(Address::new("test"), 1.0, -0.5, "normal", vec![0.0, 1.0]);

        assert_relative_eq!(site.value, 1.0);
        assert_relative_eq!(site.log_prob, -0.5);
        assert!(!site.is_observed());
    }

    #[test]
    fn test_observed_site() {
        let site = SampleSite::observed(Address::new("obs"), 2.5, -1.0, "normal", vec![2.0, 1.0]);

        assert!(site.is_observed());
        assert_relative_eq!(site.observed.unwrap(), 2.5);
    }

    #[test]
    fn test_site_update() {
        let mut site = SampleSite::new(Address::new("x"), 1.0, -0.5, "normal", vec![0.0, 1.0]);

        site.update(2.0, -1.5);
        assert_relative_eq!(site.value, 2.0);
        assert_relative_eq!(site.log_prob, -1.5);
    }
}
