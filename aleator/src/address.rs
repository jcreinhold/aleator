//! Efficient address system for probabilistic models
//!
//! This module provides a zero-allocation address system for parameter tracking
//! in probabilistic models, replacing the previous string-based system.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Efficient address representation with zero-cost common cases
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Address {
    /// Static address known at compile time (no allocation)
    Static(&'static str),
    /// Dynamically interned address (one-time allocation)
    Interned(InternedId),
    /// Indexed address for loops (no string allocation)
    Indexed {
        /// Base address to index from
        base: Arc<Address>,
        /// The numeric index
        index: u32,
    },
    /// Hierarchical address (recursive, no string concat)
    Hierarchical {
        /// Parent address in the hierarchy
        parent: Arc<Address>,
        /// Child address in the hierarchy
        child: Arc<Address>,
    },
}

/// Unique identifier for interned strings
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InternedId(u32);

/// String interner for efficient address storage
#[derive(Debug, Clone)]
pub struct AddressInterner {
    strings: Vec<String>,
    lookup: HashMap<String, InternedId>,
}

impl Address {
    /// Zero-allocation constructor for static addresses
    pub const fn static_addr(s: &'static str) -> Self {
        Self::Static(s)
    }

    /// Efficient indexed address creation
    pub fn indexed(base: Self, index: u32) -> Self {
        Self::Indexed {
            base: Arc::new(base),
            index,
        }
    }

    /// Create a hierarchical address
    pub fn hierarchical(parent: Self, child: Self) -> Self {
        Self::Hierarchical {
            parent: Arc::new(parent),
            child: Arc::new(child),
        }
    }

    /// Write address to formatter without allocating
    ///
    /// # Errors
    ///
    /// Returns `fmt::Error` if writing to the formatter fails
    pub fn write_to(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(s) => f.write_str(s),
            Self::Interned(_id) => {
                // Would need interner reference to resolve
                // For now, write placeholder
                f.write_str("<interned>")
            }
            Self::Indexed { base, index } => {
                base.write_to(f)?;
                write!(f, "[{index}]")
            }
            Self::Hierarchical { parent, child } => {
                parent.write_to(f)?;
                f.write_str("/")?;
                child.write_to(f)
            }
        }
    }

    /// Convert to string for debugging (allocates)
    pub fn to_string_debug(&self) -> String {
        format!("{self:?}")
    }

    /// Check if this is a static address
    pub const fn is_static(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    /// Get static string if this is a static address
    pub const fn as_static(&self) -> Option<&'static str> {
        match self {
            Self::Static(s) => Some(s),
            _ => None,
        }
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_to(f)
    }
}

impl AddressInterner {
    /// Create a new address interner
    pub fn new() -> Self {
        Self {
            strings: Vec::new(),
            lookup: HashMap::new(),
        }
    }

    /// Intern a string and get its ID
    ///
    /// # Panics
    ///
    /// Panics if more than `u32::MAX` strings are interned
    pub fn intern(&mut self, s: &str) -> InternedId {
        if let Some(&id) = self.lookup.get(s) {
            return id;
        }

        let id = InternedId(self.strings.len().try_into().expect("Too many interned strings"));
        self.strings.push(s.to_string());
        self.lookup.insert(s.to_string(), id);
        id
    }

    /// Get the string for an interned ID
    pub fn resolve(&self, id: InternedId) -> Option<&str> {
        self.strings.get(id.0 as usize).map(String::as_str)
    }

    /// Get the number of interned strings
    #[must_use]
    #[allow(clippy::missing_const_for_fn)] // Vec::len() is not const in stable Rust
    pub fn len(&self) -> usize {
        self.strings.len()
    }

    /// Check if the interner is empty
    #[must_use]
    #[allow(clippy::missing_const_for_fn)] // Vec::is_empty() is not const in stable Rust
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }

    /// Clear all interned strings
    pub fn clear(&mut self) {
        self.strings.clear();
        self.lookup.clear();
    }
}

impl Default for AddressInterner {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for constructing addresses incrementally
#[allow(clippy::missing_const_for_fn)] // Vec::new() is not const in stable Rust
pub struct AddressBuilder {
    segments: Vec<AddressSegment>,
}

/// Segment of an address being built
pub enum AddressSegment {
    /// Static string segment
    Static(&'static str),
    /// Dynamic string segment
    Dynamic(String),
    /// Numeric index segment
    Index(u32),
}

impl AddressBuilder {
    /// Create a new address builder
    #[allow(clippy::missing_const_for_fn)] // Vec::new() is not const in stable Rust
    pub fn new() -> Self {
        Self { segments: Vec::new() }
    }

    /// Add a static segment
    #[must_use]
    pub fn push_static(mut self, segment: &'static str) -> Self {
        self.segments.push(AddressSegment::Static(segment));
        self
    }

    /// Add a dynamic segment
    #[must_use]
    pub fn push_dynamic(mut self, segment: String) -> Self {
        self.segments.push(AddressSegment::Dynamic(segment));
        self
    }

    /// Add an index segment
    #[must_use]
    pub fn push_index(mut self, index: u32) -> Self {
        self.segments.push(AddressSegment::Index(index));
        self
    }

    /// Build the final address
    pub fn build(self, interner: &mut AddressInterner) -> Address {
        if self.segments.is_empty() {
            return Address::Static("");
        }

        let mut result = None;

        for segment in self.segments {
            let (addr, is_index) = match segment {
                AddressSegment::Static(s) => (Address::Static(s), false),
                AddressSegment::Dynamic(s) => (Address::Interned(interner.intern(&s)), false),
                AddressSegment::Index(i) => {
                    if let Some(base) = result.take() {
                        (Address::indexed(base, i), true)
                    } else {
                        // Index without base, use empty base
                        (Address::indexed(Address::Static(""), i), true)
                    }
                }
            };

            if is_index {
                result = Some(addr);
            } else {
                result = Some(match result {
                    None => addr,
                    Some(parent) => Address::hierarchical(parent, addr),
                });
            }
        }

        result.unwrap_or(Address::Static(""))
    }
}

impl Default for AddressBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Fast hash implementation for addresses
pub struct AddressHasher {
    state: u64,
}

impl AddressHasher {
    /// Create a new hasher
    pub const fn new() -> Self {
        Self { state: 0 }
    }

    /// Fast hash for static addresses
    pub fn hash_static(s: &'static str) -> u64 {
        // Use pointer as hash for static strings
        s.as_ptr() as u64
    }
}

impl Default for AddressHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state = self.state.wrapping_mul(31).wrapping_add(u64::from(byte));
        }
    }

    fn write_u32(&mut self, i: u32) {
        self.state = self.state.wrapping_mul(31).wrapping_add(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.state = self.state.wrapping_mul(31).wrapping_add(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_static_address() {
        let addr = Address::static_addr("test");
        assert_eq!(addr.as_static(), Some("test"));
        assert!(addr.is_static());
        assert_eq!(format!("{addr}"), "test");
    }

    #[test]
    fn test_indexed_address() {
        let base = Address::static_addr("param");
        let indexed = Address::indexed(base, 42);
        assert_eq!(format!("{indexed}"), "param[42]");
    }

    #[test]
    fn test_hierarchical_address() {
        let parent = Address::static_addr("model");
        let child = Address::static_addr("layer");
        let hier = Address::hierarchical(parent, child);
        assert_eq!(format!("{hier}"), "model/layer");
    }

    #[test]
    fn test_address_interner() {
        let mut interner = AddressInterner::new();

        let id1 = interner.intern("test1");
        let id2 = interner.intern("test2");
        let id3 = interner.intern("test1"); // Same as id1

        assert_eq!(id1, id3);
        assert_ne!(id1, id2);

        assert_eq!(interner.resolve(id1), Some("test1"));
        assert_eq!(interner.resolve(id2), Some("test2"));
        assert_eq!(interner.len(), 2);
    }

    #[test]
    fn test_address_builder() {
        let mut interner = AddressInterner::new();

        let addr = AddressBuilder::new()
            .push_static("model")
            .push_static("layer")
            .push_index(0)
            .push_static("weight")
            .build(&mut interner);

        let expected = format!("{addr}");
        assert!(expected.contains("model"));
        assert!(expected.contains("layer"));
        assert!(expected.contains("[0]"));
        assert!(expected.contains("weight"));
    }

    #[test]
    fn test_address_equality() {
        let addr1 = Address::static_addr("test");
        let addr2 = Address::static_addr("test");
        let addr3 = Address::static_addr("other");

        assert_eq!(addr1, addr2);
        assert_ne!(addr1, addr3);
    }

    #[test]
    fn test_complex_hierarchical_address() {
        let model = Address::static_addr("model");
        let groups = Address::hierarchical(model, Address::static_addr("groups"));
        let group_0 = Address::indexed(groups, 0);
        let value = Address::hierarchical(group_0, Address::static_addr("value"));

        let display = format!("{value}");
        assert!(display.contains("model"));
        assert!(display.contains("groups"));
        assert!(display.contains("[0]"));
        assert!(display.contains("value"));
    }
}
