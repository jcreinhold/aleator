use super::{SampleSite, Trace};
use crate::program::Address;
use std::collections::HashMap;

/// Provides replay functionality for traces.
///
/// During inference, we often need to replay a trace with different values
/// at certain sample sites. This struct facilitates that process.
#[derive(Debug, Clone)]
pub struct TraceReplay<'a> {
    /// Reference to the original trace.
    trace: &'a Trace,

    /// Override values for specific addresses.
    overrides: HashMap<Address, f64>,
}

impl<'a> TraceReplay<'a> {
    /// Creates a new replay context for a trace.
    pub(crate) fn new(trace: &'a Trace) -> Self {
        Self {
            trace,
            overrides: HashMap::new(),
        }
    }

    /// Sets an override value for a specific address.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let addr = Address::new("x");
    /// trace.add_site(SampleSite::new(
    ///     addr.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]
    /// )).unwrap();
    ///
    /// let mut replay = trace.replay();
    /// replay.set_override(addr.clone(), 2.0);
    /// ```
    pub fn set_override(&mut self, address: Address, value: f64) {
        self.overrides.insert(address, value);
    }

    /// Gets the value for an address, considering overrides.
    ///
    /// Returns the override value if set, otherwise the original trace value.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let addr = Address::new("x");
    /// trace.add_site(SampleSite::new(
    ///     addr.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]
    /// )).unwrap();
    ///
    /// let mut replay = trace.replay();
    /// assert_eq!(replay.get_value(&addr), Some(1.0));
    ///
    /// replay.set_override(addr.clone(), 2.0);
    /// assert_eq!(replay.get_value(&addr), Some(2.0));
    /// ```
    #[must_use]
    pub fn get_value(&self, address: &Address) -> Option<f64> {
        if let Some(&override_value) = self.overrides.get(address) {
            Some(override_value)
        } else {
            self.trace.get(address).map(|site| site.value)
        }
    }

    /// Gets the sample site for an address.
    ///
    /// Returns None if the address is not in the trace.
    #[must_use]
    pub fn get_site(&self, address: &Address) -> Option<&SampleSite> {
        self.trace.get(address)
    }

    /// Checks if an address exists in the trace.
    #[must_use]
    pub fn contains(&self, address: &Address) -> bool {
        self.trace.contains(address)
    }

    /// Returns whether a value has been overridden.
    #[must_use]
    pub fn is_overridden(&self, address: &Address) -> bool {
        self.overrides.contains_key(address)
    }

    /// Clears all overrides.
    pub fn clear_overrides(&mut self) {
        self.overrides.clear();
    }

    /// Gets all override values.
    #[must_use]
    pub const fn overrides(&self) -> &HashMap<Address, f64> {
        &self.overrides
    }

    /// Creates a new trace with the override values applied.
    ///
    /// This is useful when you want to create a modified trace
    /// rather than just replaying with overrides.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::trace::{Trace, SampleSite};
    /// use aleator::program::Address;
    ///
    /// let mut trace = Trace::new();
    /// let addr = Address::new("x");
    /// trace.add_site(SampleSite::new(
    ///     addr.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]
    /// )).unwrap();
    ///
    /// let mut replay = trace.replay();
    /// replay.set_override(addr.clone(), 2.0);
    ///
    /// let new_trace = replay.to_trace();
    /// assert_eq!(new_trace.get(&addr).unwrap().value, 2.0);
    /// ```
    #[must_use]
    pub fn to_trace(&self) -> Trace {
        let mut new_trace = Trace::new();

        for site in self.trace.iter() {
            let mut new_site = site.clone();

            if let Some(&override_value) = self.overrides.get(&site.address) {
                // In a real implementation, we'd recompute log_prob here
                // based on the distribution parameters
                new_site.value = override_value;
            }

            let _ = new_trace.add_site(new_site);
        }

        new_trace
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::SampleSite;
    use approx::assert_relative_eq;

    #[test]
    fn test_replay_basic() {
        let mut trace = Trace::new();
        let addr = Address::new("x");

        trace
            .add_site(SampleSite::new(addr.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]))
            .unwrap();

        let replay = trace.replay();
        assert_eq!(replay.get_value(&addr), Some(1.0));
        assert!(!replay.is_overridden(&addr));
    }

    #[test]
    fn test_replay_override() {
        let mut trace = Trace::new();
        let addr = Address::new("x");

        trace
            .add_site(SampleSite::new(addr.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]))
            .unwrap();

        let mut replay = trace.replay();
        replay.set_override(addr.clone(), 3.0);

        assert_eq!(replay.get_value(&addr), Some(3.0));
        assert!(replay.is_overridden(&addr));
    }

    #[test]
    fn test_replay_to_trace() {
        let mut trace = Trace::new();
        let addr1 = Address::new("x");
        let addr2 = Address::new("y");

        trace
            .add_site(SampleSite::new(addr1.clone(), 1.0, -1.0, "normal", vec![0.0, 1.0]))
            .unwrap();

        trace
            .add_site(SampleSite::new(addr2.clone(), 2.0, -2.0, "normal", vec![0.0, 1.0]))
            .unwrap();

        let mut replay = trace.replay();
        replay.set_override(addr1.clone(), 5.0);

        let new_trace = replay.to_trace();
        assert_relative_eq!(new_trace.get(&addr1).unwrap().value, 5.0);
        assert_relative_eq!(new_trace.get(&addr2).unwrap().value, 2.0);
    }
}
