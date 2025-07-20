//! Execution traces for probabilistic programs.

use aleator_core::backend::ComputeBackend;
use indexmap::IndexMap;

/// A single sample site in the execution trace.
#[derive(Debug, Clone)]
pub struct SampleSite<B: ComputeBackend> {
    /// The hierarchical address of this site.
    pub address: String,
    
    /// The sampled value (as a tensor - typically 0D/scalar).
    pub value: B::Tensor,
    
    /// The distribution type name (for debugging).
    pub distribution_type: String,
}

/// An execution trace of a probabilistic program.
#[derive(Debug, Clone)]
pub struct ExecutionTrace<B: ComputeBackend> {
    /// Sample sites indexed by address.
    sites: IndexMap<String, SampleSite<B>>,
}

impl<B: ComputeBackend> ExecutionTrace<B> {
    /// Create a new empty trace.
    pub fn new() -> Self {
        Self {
            sites: IndexMap::new(),
        }
    }
    
    /// Add a sample site to the trace.
    pub fn add(&mut self, site: SampleSite<B>) {
        self.sites.insert(site.address.clone(), site);
    }
    
    /// Get a sample site by address.
    pub fn get(&self, address: &str) -> Option<&SampleSite<B>> {
        self.sites.get(address)
    }
    
    /// Get all sites.
    pub fn sites(&self) -> &IndexMap<String, SampleSite<B>> {
        &self.sites
    }
    
    /// Get mutable access to sites.
    pub fn sites_mut(&mut self) -> &mut IndexMap<String, SampleSite<B>> {
        &mut self.sites
    }
    
    /// Clear the trace.
    pub fn clear(&mut self) {
        self.sites.clear();
    }
    
    /// Number of sites.
    pub fn len(&self) -> usize {
        self.sites.len()
    }
    
    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }
}

impl<B: ComputeBackend> Default for ExecutionTrace<B> {
    fn default() -> Self {
        Self::new()
    }
}