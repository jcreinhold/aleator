//! Copy-on-Write execution trace for efficient MCMC sampling.
//!
//! This module provides `CowExecutionTrace`, an optimized trace implementation
//! that uses copy-on-write semantics to minimize cloning overhead during MCMC.

use super::trace::{ExecutionTrace, SampleSite};
use crate::address::Address;
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::float_type::AleatorFloat;
use std::collections::HashMap;
use std::sync::Arc;

/// A copy-on-write wrapper around a sample site.
#[derive(Debug, Clone)]
pub enum CowSite<B: ComputeBackend> {
    /// Shared reference to an immutable site
    Shared(Arc<SampleSite<B>>),
    /// Owned mutable site (after modification)
    Owned(SampleSite<B>),
}

impl<B: ComputeBackend> CowSite<B> {
    /// Get a reference to the site
    pub fn as_ref(&self) -> &SampleSite<B> {
        match self {
            Self::Shared(arc) => arc,
            Self::Owned(site) => site,
        }
    }

    /// Get a mutable reference, cloning if necessary
    fn make_mut(&mut self) -> &mut SampleSite<B>
    where
        B: Clone,
    {
        match self {
            Self::Shared(arc) => {
                *self = Self::Owned((**arc).clone());
                match self {
                    Self::Owned(site) => site,
                    Self::Shared(_) => unreachable!(),
                }
            }
            Self::Owned(site) => site,
        }
    }

    /// Check if this site is shared
    const fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }
}

/// Copy-on-Write execution trace optimized for MCMC.
///
/// This trace implementation minimizes cloning overhead by sharing immutable
/// sample sites between trace copies and only cloning when a site is modified.
#[derive(Debug, Clone)]
pub struct CowExecutionTrace<B: ComputeBackend> {
    /// Sample sites indexed by address
    sites: HashMap<Address, CowSite<B>>,

    /// Total log probability (always owned)
    total_log_prob: B::Tensor,

    /// Generation counter to track trace lineage
    generation: usize,
}

impl<B: ComputeBackend + Clone> CowExecutionTrace<B> {
    /// Create a new empty trace
    pub fn new(backend: &B) -> Self {
        Self {
            sites: HashMap::new(),
            total_log_prob: backend.scalar(B::Scalar::zero()),
            generation: 0,
        }
    }

    /// Create from an existing execution trace
    pub fn from_trace(trace: &ExecutionTrace<B>) -> Self {
        let sites = trace
            .sites()
            .iter()
            .map(|(k, v)| (k.clone(), CowSite::Shared(Arc::new(v.clone()))))
            .collect();

        Self {
            sites,
            total_log_prob: trace.total_log_prob().clone(),
            generation: 0,
        }
    }

    /// Convert back to a regular execution trace
    pub fn to_trace(&self, backend: &B) -> ExecutionTrace<B> {
        let mut trace = ExecutionTrace::new(backend);

        // Rebuild trace with all sites
        for cow_site in self.sites.values() {
            let site = cow_site.as_ref();
            trace.add(site.clone(), backend);
        }

        trace
    }

    /// Add a sample site to the trace
    pub fn add(&mut self, site: SampleSite<B>, backend: &B) {
        // Update total log prob
        self.total_log_prob = backend.add(&self.total_log_prob, &site.log_prob);

        // Insert as shared from the start for better COW performance
        self.sites.insert(site.address.clone(), CowSite::Shared(Arc::new(site)));
    }

    /// Get a sample site by address
    pub fn get(&self, address: &Address) -> Option<&SampleSite<B>> {
        self.sites.get(address).map(CowSite::as_ref)
    }

    /// Update a site's value and log probability (copy-on-write)
    ///
    /// This is the key optimization: only the modified site is cloned,
    /// not the entire trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the site with the given address is not found.
    pub fn update_site(
        &mut self,
        address: &Address,
        value: B::Tensor,
        log_prob: B::Tensor,
        backend: &B,
    ) -> Result<(), String>
    where
        B: Clone,
    {
        if let Some(cow_site) = self.sites.get_mut(address) {
            let old_log_prob = cow_site.as_ref().log_prob.clone();

            // Update total log prob: subtract old, add new
            self.total_log_prob = backend.sub(&self.total_log_prob, &old_log_prob);
            self.total_log_prob = backend.add(&self.total_log_prob, &log_prob);

            // Make the site mutable (triggers COW if shared)
            let site = cow_site.make_mut();
            site.value = value;
            site.log_prob = log_prob;

            Ok(())
        } else {
            Err(format!("Site '{address}' not found"))
        }
    }

    /// Get the total log probability
    pub const fn total_log_prob(&self) -> &B::Tensor {
        &self.total_log_prob
    }

    /// Create a copy for proposing new states (efficient COW)
    ///
    /// This is where the major optimization happens: instead of cloning
    /// all sites, we just increment Arc references.
    #[must_use]
    pub fn propose_copy(&self) -> Self {
        // Simply clone the HashMap - this is cheap because we're only cloning Arc references
        Self {
            sites: self.sites.clone(),
            total_log_prob: self.total_log_prob.clone(),
            generation: self.generation + 1,
        }
    }

    /// Get generation number (for debugging/monitoring)
    pub const fn generation(&self) -> usize {
        self.generation
    }

    /// Count how many sites are shared vs owned (for performance monitoring)
    pub fn sharing_stats(&self) -> (usize, usize) {
        let shared = self.sites.values().filter(|s| s.is_shared()).count();
        let owned = self.sites.len() - shared;
        (shared, owned)
    }

    /// Get access to all sites
    pub const fn sites(&self) -> &HashMap<Address, CowSite<B>> {
        &self.sites
    }

    /// Returns an iterator over the sample sites
    pub fn iter(&self) -> impl Iterator<Item = &SampleSite<B>> {
        self.sites.values().map(CowSite::as_ref)
    }

    /// Returns an iterator over (address, site) pairs
    pub fn iter_sites(&self) -> impl Iterator<Item = (String, &SampleSite<B>)> {
        self.sites.iter().map(|(k, v)| (format!("{k}"), v.as_ref()))
    }

    /// Clear the trace
    pub fn clear(&mut self, backend: &B) {
        self.sites.clear();
        self.total_log_prob = backend.scalar(B::Scalar::zero());
        self.generation = 0;
    }

    /// Number of sites
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Validate numerical stability
    ///
    /// # Errors
    ///
    /// Returns an error if any value or log probability is not finite (NaN or infinite).
    pub fn validate_numerical_stability<Backend: ComputeBackend>(&self, backend: &Backend) -> Result<(), String>
    where
        B: ComputeBackend<Tensor = Backend::Tensor>,
    {
        for (address, cow_site) in &self.sites {
            let site = cow_site.as_ref();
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::{NativeBackend, TensorOps};
    use approx::assert_relative_eq;

    #[test]
    fn test_cow_trace_sharing() {
        let backend = NativeBackend::<f64>::new();
        let mut trace = CowExecutionTrace::new(&backend);

        // Add some sites
        trace.add(
            SampleSite {
                address: Address::static_addr("x"),
                value: backend.scalar(1.0),
                log_prob: backend.scalar(-0.5),
                distribution_type: "Normal".to_string(),
                is_observed: false,
            },
            &backend,
        );

        trace.add(
            SampleSite {
                address: Address::static_addr("y"),
                value: backend.scalar(2.0),
                log_prob: backend.scalar(-1.0),
                distribution_type: "Normal".to_string(),
                is_observed: false,
            },
            &backend,
        );

        // Check initial state (sites are shared from the start now)
        let (shared, owned) = trace.sharing_stats();
        assert_eq!(shared, 2);
        assert_eq!(owned, 0);

        // Create a copy
        let mut copy = trace.propose_copy();

        // Original should now have all shared
        let (shared, owned) = copy.sharing_stats();
        assert_eq!(shared, 2);
        assert_eq!(owned, 0);

        // Modify one site in the copy
        let x_addr = Address::static_addr("x");
        copy.update_site(&x_addr, backend.scalar(1.5), backend.scalar(-0.7), &backend)
            .unwrap();

        // Check sharing after modification
        let (shared, owned) = copy.sharing_stats();
        assert_eq!(shared, 1); // y is still shared
        assert_eq!(owned, 1); // x is now owned

        // Verify values
        let x_addr = Address::static_addr("x");
        let y_addr = Address::static_addr("y");
        assert_relative_eq!(copy.get(&x_addr).unwrap().value.as_scalar(), 1.5);
        assert_relative_eq!(copy.get(&y_addr).unwrap().value.as_scalar(), 2.0);

        // Original trace should be unchanged
        assert_relative_eq!(trace.get(&x_addr).unwrap().value.as_scalar(), 1.0);
    }

    #[test]
    fn test_cow_trace_log_prob_updates() {
        let backend = NativeBackend::<f64>::new();
        let mut trace = CowExecutionTrace::new(&backend);

        // Add a site
        trace.add(
            SampleSite {
                address: Address::static_addr("x"),
                value: backend.scalar(1.0),
                log_prob: backend.scalar(-2.0),
                distribution_type: "Normal".to_string(),
                is_observed: false,
            },
            &backend,
        );

        assert_relative_eq!(trace.total_log_prob().as_scalar(), -2.0);

        // Update the site
        let x_addr = Address::static_addr("x");
        trace
            .update_site(&x_addr, backend.scalar(2.0), backend.scalar(-3.0), &backend)
            .unwrap();
        assert_relative_eq!(trace.total_log_prob().as_scalar(), -3.0);

        // Create a copy and update
        let mut copy = trace.propose_copy();
        let x_addr = Address::static_addr("x");
        copy.update_site(&x_addr, backend.scalar(3.0), backend.scalar(-1.0), &backend)
            .unwrap();

        // Copy should have new value
        assert_relative_eq!(copy.total_log_prob().as_scalar(), -1.0);

        // Original should be unchanged
        assert_relative_eq!(trace.total_log_prob().as_scalar(), -3.0);
    }
}
