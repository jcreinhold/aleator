//! Thread-local string interning for lock-free parallel execution.
//!
//! This module provides thread-local interning to eliminate contention
//! when running parallel MCMC chains. Each thread maintains its own
//! intern pool, ensuring zero synchronization overhead.

use fxhash::FxHashMap;
use std::cell::RefCell;
use tracing::{debug, trace};

/// Unique identifier for an interned address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressId {
    /// Single interned string
    Simple(u32),
    /// Base string + numeric index (for loops)
    Indexed(u32, usize),
    /// Two interned strings (for hierarchical addresses)
    Hierarchical(u32, u32),
    /// Auto-generated from source location (zero-cost)
    Auto(u32),
    /// Auto-generated from source location + runtime index (for time series)
    AutoIndexed(u32, usize),
}

thread_local! {
    /// Thread-local intern pool for zero-contention parallel execution.
    /// Each thread has its own pool, eliminating lock contention in parallel chains.
    static INTERN_POOL: RefCell<InternPool> = RefCell::new(InternPool::new());
}

struct InternPool {
    /// String to ID mapping using `FxHash` for 3-5x faster lookups.
    string_to_id: FxHashMap<Box<str>, AddressId>,
    /// ID to string for debug/display.
    id_to_string: Vec<Box<str>>,
    /// Pre-registered static addresses.
    static_registry: FxHashMap<AddressId, Box<str>>,
}

impl InternPool {
    fn new() -> Self {
        Self {
            string_to_id: FxHashMap::default(),
            id_to_string: Vec::new(),
            static_registry: FxHashMap::default(),
        }
    }

    /// Intern a string, returning its ID.
    /// - First time: ~25ns (allocation + `FxHash` insert)
    /// - Subsequent: ~5ns (`FxHash` lookup only)
    fn intern(&mut self, s: &str) -> AddressId {
        // Check if already interned
        if let Some(&id) = self.string_to_id.get(s) {
            trace!(string = s, id = ?id, "String already interned");
            return id;
        }

        // Check if it's a pre-registered static address
        for (&id, registered) in &self.static_registry {
            if registered.as_ref() == s {
                trace!(string = s, id = ?id, "Found pre-registered static address");
                return id;
            }
        }

        // New string - allocate ID and intern
        let raw_id = self.id_to_string.len() as u32;
        let id = AddressId::Simple(raw_id);
        let boxed: Box<str> = s.into();
        self.string_to_id.insert(boxed.clone(), id);
        self.id_to_string.push(boxed);

        debug!(
            string = s,
            id = ?id,
            total_interned = self.id_to_string.len(),
            "Interned new string"
        );

        id
    }

    /// Register a static address with a specific ID.
    /// Used for const addresses defined at compile time.
    fn register_static(&mut self, s: &str, id: AddressId) {
        let boxed: Box<str> = s.into();

        // Also ensure the id_to_string vector has space for this ID
        if let AddressId::Simple(raw_id) = id {
            // Expand the vector to accommodate this ID
            while self.id_to_string.len() <= raw_id as usize {
                self.id_to_string.push(Box::from(""));
            }
            // Store the string at the correct index
            // Safe because we just expanded the vector to accommodate this ID
            if let Some(slot) = self.id_to_string.get_mut(raw_id as usize) {
                *slot = boxed.clone();
            }
            // Also add to string_to_id map
            self.string_to_id.insert(boxed.clone(), id);
        }

        self.static_registry.insert(id, boxed);
        debug!(string = s, id = ?id, "Registered static address");
    }

    /// Get string for an ID.
    fn get_string(&self, id: AddressId) -> Option<String> {
        match id {
            AddressId::Simple(raw_id) => {
                // Check pre-registered addresses first
                if let Some(s) = self.static_registry.get(&id) {
                    return Some(s.to_string());
                }

                // Check regular interned strings
                self.id_to_string
                    .get(raw_id as usize)
                    .map(std::string::ToString::to_string)
            }
            AddressId::Indexed(base_id, index) => {
                // Reconstruct indexed address string
                self.id_to_string
                    .get(base_id as usize)
                    .map(|base| format!("{base}[{index}]"))
            }
            AddressId::Hierarchical(parent_id, child_id) => {
                // Reconstruct hierarchical address string
                let parent = self.id_to_string.get(parent_id as usize)?;
                let child = self.id_to_string.get(child_id as usize)?;
                Some(format!("{parent}/{child}"))
            }
            AddressId::Auto(hash) => {
                // Auto addresses are displayed with their hash
                // Debug info is handled in the Address Display impl
                Some(format!("auto@{hash:08x}"))
            }
            AddressId::AutoIndexed(hash, index) => {
                // Auto addresses with index are displayed with hash and index
                let addr_str = format!("auto@{hash:08x}[{index}]");
                trace!(
                    address = %addr_str,
                    hash = hash,
                    index = index,
                    "Retrieved AutoIndexed address string"
                );
                Some(addr_str)
            }
        }
    }

    /// Get statistics about the intern pool.
    fn stats(&self) -> InternStats {
        InternStats {
            total_interned: self.id_to_string.len(),
            total_static: self.static_registry.len(),
            memory_bytes: self.estimate_memory(),
        }
    }

    /// Estimate memory usage.
    fn estimate_memory(&self) -> usize {
        let string_bytes: usize = self.id_to_string.iter().map(|s| s.len()).sum();
        let static_bytes: usize = self.static_registry.values().map(|s| s.len()).sum();
        // Use saturating operations to prevent overflow
        let map_entries = self.string_to_id.len().saturating_add(self.static_registry.len());
        let overhead = map_entries.saturating_mul(32);
        string_bytes.saturating_add(static_bytes).saturating_add(overhead)
    }
}

/// Statistics about the intern pool.
#[derive(Debug, Clone)]
pub struct InternStats {
    /// Total number of interned strings.
    pub total_interned: usize,
    /// Total number of pre-registered static addresses.
    pub total_static: usize,
    /// Estimated memory usage in bytes.
    pub memory_bytes: usize,
}

/// Intern a string and return its ID.
///
/// This is the main entry point for string interning.
/// Uses thread-local storage for zero contention in parallel execution.
///
/// # Performance
/// - First time: ~25ns (string allocation + insert)
/// - Subsequent: ~5ns (`FxHash` lookup)
/// - No lock contention with parallel chains
pub fn intern_string(s: &str) -> AddressId {
    INTERN_POOL.with_borrow_mut(|pool| pool.intern(s))
}

/// Register a static address with a specific ID.
///
/// This is used to ensure const addresses defined at compile time
/// map to the correct strings. Call this at thread initialization.
///
/// # Thread-Local Behavior
/// Must be called in each thread that uses the static address.
pub fn register_static_address(s: &str, id: AddressId) {
    INTERN_POOL.with_borrow_mut(|pool| pool.register_static(s, id));
}

/// Get the string for an address ID.
///
/// Returns None if the ID is not found in this thread's pool.
pub fn get_address_string(id: AddressId) -> Option<String> {
    INTERN_POOL.with_borrow(|pool| pool.get_string(id))
}

/// Get statistics about the thread-local intern pool.
pub fn intern_stats() -> InternStats {
    INTERN_POOL.with_borrow(InternPool::stats)
}

/// Clear the thread-local intern pool.
///
/// This function is primarily intended for testing scenarios where
/// deterministic behavior is required within a thread.
///
/// # Thread-Local Behavior
/// Only affects the current thread's intern pool.
pub fn clear_intern_pool() {
    INTERN_POOL.with_borrow_mut(|pool| {
        *pool = InternPool::new();
        debug!("Cleared thread-local intern pool");
    });
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_string_interning() {
        clear_intern_pool();

        // Use unique strings to avoid conflicts with other tests
        let test_str = "test_string_interning_unique";
        let other_str = "other_string_interning_unique";

        // First intern will trigger automatic initialization
        let id1 = intern_string(test_str);
        let id2 = intern_string(test_str);
        let id3 = intern_string(other_str);

        // Same string should get same ID
        assert_eq!(id1, id2);
        // Different strings should get different IDs
        assert_ne!(id1, id3);

        // Should be able to get strings back
        let retrieved1 = get_address_string(id1);
        let retrieved3 = get_address_string(id3);

        assert!(retrieved1.is_some());
        assert!(retrieved3.is_some());
        assert_eq!(retrieved1.expect("test_str should be interned"), test_str);
        assert_eq!(retrieved3.expect("other_str should be interned"), other_str);
    }

    #[test]
    fn test_static_registration() {
        clear_intern_pool();

        // Use a high ID to avoid conflicts
        let static_id = AddressId::Simple(9999);
        let test_str = "static_test_registration_unique";
        register_static_address(test_str, static_id);

        // Interning the same string should return the static ID
        let id = intern_string(test_str);
        assert_eq!(id, static_id);

        // Should be able to get the string
        assert_eq!(get_address_string(static_id), Some(test_str.to_string()));
    }

    #[test]
    fn test_intern_stats() {
        clear_intern_pool();

        // Intern some strings
        intern_string("stat1");
        intern_string("stat2");
        intern_string("stat1"); // Duplicate

        let stats = intern_stats();
        assert_eq!(stats.total_interned, 2); // Only unique strings
        assert!(stats.memory_bytes > 0);
    }

    #[test]
    fn test_thread_locality() {
        use std::thread;

        // Each thread should have its own pool
        let handle = thread::spawn(|| {
            clear_intern_pool();

            // Intern a test string
            let id = intern_string("thread_test");

            // The ID should be valid and retrievable in this thread
            let retrieved = get_address_string(id);
            assert!(retrieved.is_some());
            assert_eq!(retrieved.unwrap(), "thread_test");

            // Return success
            "Thread test passed"
        });

        let result = handle.join().unwrap();
        assert_eq!(result, "Thread test passed");

        // Main thread has its own independent pool
        // Thread-local storage means each thread is isolated
    }
}
