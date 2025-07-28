//! High-performance string interning using `FxHash`.
//!
//! This module provides the core interning functionality that eliminates
//! string allocations in MCMC hot paths.

use fxhash::FxHashMap;
use std::sync::LazyLock;
use std::sync::RwLock;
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
}

/// Global intern pool using `FxHash` for fast lookups.
static INTERN_POOL: LazyLock<RwLock<InternPool>> = LazyLock::new(|| RwLock::new(InternPool::new()));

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
                // Add to normal intern tables for consistency
                self.string_to_id.insert(registered.clone(), id);
                // For static addresses, ensure we have the right slot
                if let AddressId::Simple(raw_id) = id {
                    while self.id_to_string.len() <= raw_id as usize {
                        self.id_to_string.push(Box::from(""));
                    }
                    self.id_to_string[raw_id as usize] = registered.clone();
                }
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
        let overhead = (self.string_to_id.len() + self.static_registry.len()) * 32;
        string_bytes + static_bytes + overhead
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
/// - First time: ~25ns (string allocation + insert)
/// - Subsequent: ~5ns (`FxHash` lookup)
///
/// # Panics
///
/// Panics if the intern pool lock is poisoned (should not happen in practice).
#[allow(clippy::panic)]
pub fn intern_string(s: &str) -> AddressId {
    // Try read lock first (common case - string already interned)
    {
        if let Ok(pool) = INTERN_POOL.read() {
            if let Some(&id) = pool.string_to_id.get(s) {
                trace!(string = s, id = ?id, "Intern cache hit (read lock)");
                return id;
            }
        }
    }

    // Need write lock to add new string
    if let Ok(mut pool) = INTERN_POOL.write() {
        pool.intern(s)
    } else {
        // In production, we could return a default ID or use a fallback
        // For now, panic is acceptable as lock poisoning indicates a serious error
        panic!("Intern pool lock poisoned");
    }
}

/// Register a static address with a specific ID.
///
/// This is used to ensure const addresses defined at compile time
/// map to the correct strings. Call this at program initialization.
pub fn register_static_address(s: &str, id: AddressId) {
    if let Ok(mut pool) = INTERN_POOL.write() {
        pool.register_static(s, id);
    }
}

/// Get the string for an address ID.
///
/// Returns None if the ID is not found (should not happen in practice).
pub fn get_address_string(id: AddressId) -> Option<String> {
    INTERN_POOL.read().ok()?.get_string(id)
}

/// Get statistics about the intern pool.
pub fn intern_stats() -> InternStats {
    INTERN_POOL.read().map(|pool| pool.stats()).unwrap_or(InternStats {
        total_interned: 0,
        total_static: 0,
        memory_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_string_interning() {
        // Use unique strings to avoid conflicts with other tests
        let test_str = "test_string_interning_unique";
        let other_str = "other_string_interning_unique";

        let id1 = intern_string(test_str);
        let id2 = intern_string(test_str);
        let id3 = intern_string(other_str);

        // Same string should get same ID
        assert_eq!(id1, id2);
        // Different strings should get different IDs
        assert_ne!(id1, id3);

        // Should be able to get strings back
        assert_eq!(get_address_string(id1), Some(test_str.to_string()));
        assert_eq!(get_address_string(id3), Some(other_str.to_string()));
    }

    #[test]
    fn test_static_registration() {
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
        // Intern some strings
        intern_string("stat1");
        intern_string("stat2");
        intern_string("stat1"); // Duplicate

        let stats = intern_stats();
        assert!(stats.total_interned >= 2);
        assert!(stats.memory_bytes > 0);
    }
}
