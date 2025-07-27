//! Execution trace for probabilistic programs using scalar values.

use crate::address::Address;
use std::collections::HashMap;

/// A single sample site in the execution trace.
#[derive(Clone, Debug)]
pub struct SampleSite {
    /// The address of this sample site.
    pub address: Address,

    /// The sampled or observed value.
    pub value: f64,

    /// Log probability of the value under its distribution.
    pub log_prob: f64,

    /// Name of the distribution type.
    pub distribution_type: String,

    /// Whether this site was observed (vs sampled).
    pub is_observed: bool,
}

/// Execution trace containing all sample sites from a program run.
///
/// The trace uses a flat vector for sites and a `HashMap` for fast lookup,
/// optimizing for cache locality during inference.
#[derive(Clone, Debug)]
pub struct ExecutionTrace {
    /// All sample sites in order of execution.
    sites: Vec<SampleSite>,

    /// Index from address to position in sites vector.
    index: HashMap<Address, usize>,

    /// Cached total log probability.
    total_log_prob: f64,
}

impl ExecutionTrace {
    /// Create a new empty trace.
    pub fn new() -> Self {
        Self {
            sites: Vec::new(),
            index: HashMap::new(),
            total_log_prob: 0.0,
        }
    }

    /// Add a sample site to the trace.
    pub fn add(&mut self, site: SampleSite) {
        // Update total log probability
        self.total_log_prob += site.log_prob;

        // Check if address already exists
        if let Some(&idx) = self.index.get(&site.address) {
            // Update existing site
            self.total_log_prob -= self.sites[idx].log_prob;
            self.sites[idx] = site;
        } else {
            // Add new site
            let idx = self.sites.len();
            self.index.insert(site.address.clone(), idx);
            self.sites.push(site);
        }
    }

    /// Get a sample site by address.
    pub fn get(&self, address: &Address) -> Option<&SampleSite> {
        self.index.get(address).map(|&idx| &self.sites[idx])
    }

    /// Get all sample sites.
    pub fn sites(&self) -> &[SampleSite] {
        &self.sites
    }

    /// Get mutable reference to all sample sites.
    pub fn sites_mut(&mut self) -> &mut [SampleSite] {
        &mut self.sites
    }

    /// Iterator over sample sites.
    pub fn iter(&self) -> std::slice::Iter<'_, SampleSite> {
        self.sites.iter()
    }

    /// Get total log probability of the trace.
    pub const fn total_log_prob(&self) -> f64 {
        self.total_log_prob
    }

    /// Number of sample sites in the trace.
    pub const fn len(&self) -> usize {
        self.sites.len()
    }

    /// Check if the trace is empty.
    pub const fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Create a copy-on-write clone for proposals.
    ///
    /// This is optimized for the common case where most sites don't change.
    #[must_use]
    pub fn cow_clone(&self) -> Self {
        // For now, just clone. Can optimize later with actual COW.
        self.clone()
    }

    /// Update a single site value (for MCMC proposals).
    pub fn update_value(&mut self, address: &Address, new_value: f64, new_log_prob: f64) -> bool {
        if let Some(&idx) = self.index.get(address) {
            let site = &mut self.sites[idx];
            self.total_log_prob = self.total_log_prob - site.log_prob + new_log_prob;
            site.value = new_value;
            site.log_prob = new_log_prob;
            true
        } else {
            false
        }
    }

    /// Get all sampled (non-observed) sites.
    pub fn sampled_sites(&self) -> Vec<&SampleSite> {
        self.sites.iter().filter(|site| !site.is_observed).collect()
    }

    /// Get all observed sites.
    pub fn observed_sites(&self) -> Vec<&SampleSite> {
        self.sites.iter().filter(|site| site.is_observed).collect()
    }

    /// Extract all values as a vector (for analysis).
    pub fn values(&self) -> Vec<f64> {
        self.sites.iter().map(|site| site.value).collect()
    }

    /// Extract values for sampled sites only.
    pub fn sampled_values(&self) -> Vec<f64> {
        self.sites
            .iter()
            .filter(|site| !site.is_observed)
            .map(|site| site.value)
            .collect()
    }
}

impl Default for ExecutionTrace {
    fn default() -> Self {
        Self::new()
    }
}

/// Iterator over sample sites in a trace.
impl IntoIterator for ExecutionTrace {
    type Item = SampleSite;
    type IntoIter = std::vec::IntoIter<SampleSite>;

    fn into_iter(self) -> Self::IntoIter {
        self.sites.into_iter()
    }
}

impl<'a> IntoIterator for &'a ExecutionTrace {
    type Item = &'a SampleSite;
    type IntoIter = std::slice::Iter<'a, SampleSite>;

    fn into_iter(self) -> Self::IntoIter {
        self.sites.iter()
    }
}
