//! Execution traces for probabilistic programs.

use crate::address::{Address, AddressInterner};
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::float_type::AleatorFloat;
use std::collections::HashMap;

/// A single sample site in the execution trace.
#[derive(Debug, Clone)]
pub struct SampleSite<B: ComputeBackend> {
    /// The hierarchical address of this site.
    pub address: Address,

    /// The sampled value (as a tensor - typically 0D/scalar).
    pub value: B::Tensor,

    /// The log probability of the value.
    pub log_prob: B::Tensor,

    /// The distribution type name (for debugging).
    pub distribution_type: String,

    /// Whether this is an observed value.
    pub is_observed: bool,
}

/// An execution trace of a probabilistic program.
#[derive(Debug, Clone)]
pub struct ExecutionTrace<B: ComputeBackend> {
    /// Sample sites indexed by address.
    sites: HashMap<Address, SampleSite<B>>,

    /// Total log probability.
    total_log_prob: B::Tensor,

    /// Optional address interner for dynamic addresses.
    interner: Option<AddressInterner>,
}

impl<B: ComputeBackend + Clone> ExecutionTrace<B> {
    /// Create a new empty trace.
    pub fn new(backend: &B) -> Self {
        Self {
            sites: HashMap::new(),
            total_log_prob: backend.scalar(B::Scalar::zero()),
            interner: None,
        }
    }

    /// Add a sample site to the trace.
    pub fn add(&mut self, site: SampleSite<B>, backend: &B) {
        // Update total log prob
        self.total_log_prob = backend.add(&self.total_log_prob, &site.log_prob);

        // Insert site
        let address = site.address.clone();
        self.sites.insert(address, site);
    }

    /// Get a sample site by address.
    pub fn get(&self, address: &Address) -> Option<&SampleSite<B>> {
        self.sites.get(address)
    }

    /// Get a sample site by static string address (convenience method).
    pub fn get_static(&self, address: &'static str) -> Option<&SampleSite<B>> {
        let addr = Address::static_addr(address);
        self.sites.get(&addr)
    }

    /// Get a sample site by string address (backward compatibility).
    /// This method creates a temporary Address and may not find dynamically created addresses.
    pub fn get_by_string(&self, address: &str) -> Option<&SampleSite<B>> {
        // For backward compatibility, we could try to match static strings
        // but this is inefficient. Users should migrate to Address-based APIs.

        // For dynamic strings, we need to search through all addresses
        // This is inefficient but provides backward compatibility
        self.sites
            .iter()
            .find(|(k, _)| format!("{k}") == address)
            .map(|(_, v)| v)
    }

    /// Update a site's value and log probability.
    ///
    /// # Errors
    ///
    /// Returns an error if the site with the given address is not found in the trace.
    pub fn update_site(
        &mut self,
        address: &Address,
        value: B::Tensor,
        log_prob: B::Tensor,
        backend: &B,
    ) -> Result<(), String> {
        if let Some(site) = self.sites.get_mut(address) {
            // Update total log prob: subtract old, add new
            self.total_log_prob = backend.sub(&self.total_log_prob, &site.log_prob);
            self.total_log_prob = backend.add(&self.total_log_prob, &log_prob);

            // Update site
            site.value = value;
            site.log_prob = log_prob;
            Ok(())
        } else {
            Err(format!("Site '{address}' not found"))
        }
    }

    /// Get the total log probability.
    pub const fn total_log_prob(&self) -> &B::Tensor {
        &self.total_log_prob
    }

    /// Create a copy for proposing new states.
    #[must_use]
    pub fn propose_copy(&self) -> Self {
        self.clone()
    }

    /// Get all sites.
    pub const fn sites(&self) -> &HashMap<Address, SampleSite<B>> {
        &self.sites
    }

    /// Get mutable access to sites.
    pub const fn sites_mut(&mut self) -> &mut HashMap<Address, SampleSite<B>> {
        &mut self.sites
    }

    /// Clear the trace.
    pub fn clear(&mut self, backend: &B) {
        self.sites.clear();
        self.total_log_prob = backend.scalar(B::Scalar::zero());
        if let Some(interner) = &mut self.interner {
            interner.clear();
        }
    }

    /// Number of sites.
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Returns an iterator over the sample sites.
    pub fn iter(&self) -> impl Iterator<Item = &SampleSite<B>> {
        self.sites.values()
    }

    /// Returns an iterator over (address, site) pairs.
    pub fn iter_sites(&self) -> impl Iterator<Item = (&Address, &SampleSite<B>)> {
        self.sites.iter()
    }

    /// Validates that all values in the trace are numerically stable.
    ///
    /// # Errors
    ///
    /// Returns an error if any value or log probability is NaN or infinite.
    pub fn validate_numerical_stability<Backend: ComputeBackend>(&self, backend: &Backend) -> Result<(), String>
    where
        B: ComputeBackend<Tensor = Backend::Tensor>,
    {
        for (address, site) in &self.sites {
            if !backend.is_finite(&site.value) {
                return Err(format!("Value at '{address}' is not finite"));
            }

            if !backend.is_finite(&site.log_prob) {
                return Err(format!("Log probability at '{address}' is not finite"));
            }
        }

        if !backend.is_finite(&self.total_log_prob) {
            return Err("Total log probability is not finite".to_string());
        }

        Ok(())
    }

    /// Get the address interner for resolving dynamic addresses.
    pub const fn interner(&self) -> Option<&AddressInterner> {
        self.interner.as_ref()
    }

    /// Get mutable access to the address interner.
    pub const fn interner_mut(&mut self) -> Option<&mut AddressInterner> {
        self.interner.as_mut()
    }
}
