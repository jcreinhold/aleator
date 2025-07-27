//! Zero-allocation address system for probabilistic models.
//! # Quick Reference
//!
//! | Address Type | Use When | Performance |
//! |-------------|----------|-------------|
//! | `static_addr` | Name known at compile time | ~1ns (zero allocation) |
//! | `dynamic` | Name computed at runtime | ~25ns (one allocation) |
//! | `indexed` | Looping over arrays | ~14ns (avoids formatting) |
//! | `hierarchical` | Nested model structure | ~27ns (no concatenation) |
//!
//! # Examples
//!
//! ```rust
//! # use aleator::address::Address;
//! // Static: for fixed parameter names
//! let bias = Address::static_addr("bias");
//!
//! // Dynamic: for runtime-computed names
//! let user_id = 42;
//! let name = format!("param_{}", user_id);
//! let param = Address::dynamic(name);
//!
//! // Indexed: for arrays (avoids format!)
//! let weights = Address::static_addr("weights");
//! for i in 0..100 {
//!     let w_i = Address::indexed(weights.clone(), i);
//! }
//!
//! // Hierarchical: for nested models
//! let encoder_weight = Address::hierarchical(
//!     Address::static_addr("encoder"),
//!     Address::static_addr("weight")
//! );
//! ```
//!
//! # Rule of Thumb
//!
//! **Static by default, dynamic when necessary.** Most model parameters have
//! fixed names known at compile time. Use dynamic addresses only when the
//! name depends on runtime data.

#![allow(clippy::inline_always)]
#![allow(clippy::panic)]
#![allow(clippy::cast_sign_loss)]

pub mod intern;

// Re-export interning functions for convenience
pub use intern::{AddressId, get_address_string, intern_address, intern_stats};

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Efficient address representation with zero-cost common cases
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Address {
    /// Static address known at compile time (no allocation)
    Static(&'static str),
    /// Dynamic address (shared string for memory efficiency)
    Dynamic(Arc<str>),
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

impl Address {
    /// Creates a static address (zero allocation).
    ///
    /// Use for parameter names known at compile time.
    ///
    /// ```
    /// # use aleator::address::Address;
    /// let bias = Address::static_addr("bias");
    /// ```
    pub const fn static_addr(s: &'static str) -> Self {
        Self::Static(s)
    }

    /// Creates a dynamic address (one allocation).
    ///
    /// Use when the name is computed at runtime.
    ///
    /// ```
    /// # use aleator::address::Address;
    /// let id = 42;
    /// let addr = Address::dynamic(format!("param_{}", id));
    /// ```
    pub fn dynamic(s: impl Into<Arc<str>>) -> Self {
        Self::Dynamic(s.into())
    }

    /// Creates an indexed address for array-like parameters.
    ///
    /// More efficient than `format!("param[{}]", i)` in loops. Accepts any integer
    /// type through the `IntoIndex` trait, eliminating manual casting.
    ///
    /// # Examples
    ///
    /// ```
    /// # use aleator::address::Address;
    /// let weights = Address::static_addr("weights");
    ///
    /// // Direct usage with literals
    /// let w_5 = Address::indexed(weights.clone(), 5);  // "weights[5]"
    ///
    /// // Natural iteration without casting
    /// let values = vec![1.0, 2.0, 3.0];
    /// for i in 0..values.len() {
    ///     let w_i = Address::indexed(weights.clone(), i);  // No cast needed!
    /// }
    /// ```
    ///
    /// # Performance
    ///
    /// The generic index parameter has zero runtime cost - the compiler monomorphizes
    /// this function for each integer type, generating optimal code for each case.
    pub fn indexed<I: IntoIndex>(base: Self, index: I) -> Self {
        Self::Indexed {
            base: Arc::new(base),
            index: index.into_index(),
        }
    }

    /// Creates a hierarchical address for nested models.
    ///
    /// More efficient than string concatenation.
    ///
    /// ```
    /// # use aleator::address::Address;
    /// let encoder_weight = Address::hierarchical(
    ///     Address::static_addr("encoder"),
    ///     Address::static_addr("weight")
    /// );  // "encoder/weight"
    /// ```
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
            Self::Dynamic(s) => f.write_str(s),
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

/// Trait for types that can be converted to an Address.
///
/// This trait provides ergonomic address creation while preserving
/// performance characteristics:
/// - `&'static str` → Static address (fastest, ~1ns)
/// - `String` → Dynamic address (~25ns, heap allocation)
/// - `&String` → Dynamic address (~25ns, heap allocation + clone)
/// - `(base, index)` → Indexed address
///
/// # Examples
///
/// ```rust
/// # use aleator::address::{Address, IntoAddress};
/// // Static string literals become static addresses
/// let addr1: Address = "bias".into_address();
/// assert!(addr1.is_static());
///
/// // Dynamic strings become dynamic addresses
/// let name = format!("param_{}", 42);
/// let addr2: Address = name.into_address();
///
/// // Tuples become indexed addresses
/// let addr3: Address = ("weights", 5u32).into_address();
/// assert_eq!(format!("{addr3}"), "weights[5]");
/// ```
pub trait IntoAddress {
    /// Convert this value into an Address.
    fn into_address(self) -> Address;
}

impl IntoAddress for &'static str {
    #[inline]
    fn into_address(self) -> Address {
        Address::static_addr(self)
    }
}

impl IntoAddress for String {
    #[inline]
    fn into_address(self) -> Address {
        Address::dynamic(self)
    }
}

impl IntoAddress for &String {
    #[inline]
    fn into_address(self) -> Address {
        Address::dynamic(self.clone())
    }
}

impl IntoAddress for Address {
    #[inline]
    fn into_address(self) -> Address {
        self
    }
}

/// Trait for types convertible to address indices.
///
/// This trait enables ergonomic indexing with any integer type while maintaining
/// internal efficiency. We use u32 internally because:
///
/// 1. **Memory efficiency**: Keeping Address enum small improves cache utilization
/// 2. **Sufficient range**: 4 billion indices exceeds any practical parameter array
/// 3. **Platform consistency**: Avoids size variations between 32/64-bit systems
///
/// The trait panics on overflow rather than returning Result because indices
/// exceeding `u32::MAX` indicate algorithmic errors, not runtime conditions.
pub trait IntoIndex {
    /// Convert to u32 index, panicking on overflow.
    ///
    /// # Panics
    ///
    /// Panics if the value cannot be represented as u32. This is intentional:
    /// attempting to index beyond 4 billion elements indicates a logic error,
    /// not a recoverable runtime condition.
    fn into_index(self) -> u32;
}

// Zero-cost conversions for types that always fit.
// These compile to no-ops or single instructions.

impl IntoIndex for u8 {
    #[inline(always)]
    fn into_index(self) -> u32 {
        u32::from(self) // Compiler: zero-extend byte to dword
    }
}

impl IntoIndex for u16 {
    #[inline(always)]
    fn into_index(self) -> u32 {
        u32::from(self) // Compiler: zero-extend word to dword
    }
}

impl IntoIndex for u32 {
    #[inline(always)]
    fn into_index(self) -> u32 {
        self // Compiler: no-op
    }
}

#[allow(clippy::match_wild_err_arm)]
impl IntoIndex for usize {
    #[inline]
    fn into_index(self) -> u32 {
        // On 32-bit platforms, this compiles to a no-op.
        // On 64-bit platforms, this is a single truncation instruction
        // with a bounds check that branch prediction will optimize.
        match u32::try_from(self) {
            Ok(index) => index,
            Err(_) => {
                panic!(
                    "Address index {self} exceeds maximum of {} (u32::MAX). \
                     This likely indicates an algorithmic error - no parameter \
                     should have billions of elements.",
                    u32::MAX
                );
            }
        }
    }
}

// Optional support for signed integers when iteration uses them.
// Less common but supports patterns like: for i in -10..10

impl IntoIndex for i32 {
    #[inline]
    fn into_index(self) -> u32 {
        // Branch prediction will optimize the common non-negative case
        assert!(
            self >= 0,
            "Address index cannot be negative: {self}. \
             Use unsigned types for indices or ensure non-negative values."
        );
        self as u32 // Safe: we've verified non-negative
    }
}

impl IntoIndex for i64 {
    #[inline]
    fn into_index(self) -> u32 {
        // Two checks: non-negative and within u32 range
        match u32::try_from(self) {
            Ok(index) => index,
            Err(_) => {
                if self < 0 {
                    panic!("Address index cannot be negative: {self}. Use unsigned types for indices.");
                } else {
                    panic!("Address index {self} exceeds maximum of {} (u32::MAX).", u32::MAX);
                }
            }
        }
    }
}

impl<T: IntoAddress, I: IntoIndex> IntoAddress for (T, I) {
    #[inline]
    fn into_address(self) -> Address {
        Address::indexed(self.0.into_address(), self.1)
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
    ///
    /// Accepts any integer type, automatically converting to internal representation.
    /// This maintains the builder pattern's ergonomics while preserving type safety.
    #[must_use]
    pub fn push_index<I: IntoIndex>(mut self, index: I) -> Self {
        self.segments.push(AddressSegment::Index(index.into_index()));
        self
    }

    /// Build the final address
    pub fn build(self) -> Address {
        if self.segments.is_empty() {
            return Address::Static("");
        }

        let mut result = None;

        for segment in self.segments {
            let (addr, is_index) = match segment {
                AddressSegment::Static(s) => (Address::Static(s), false),
                AddressSegment::Dynamic(s) => (Address::Dynamic(Arc::from(s)), false),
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
    fn test_dynamic_addresses() {
        let addr1 = Address::dynamic("test1");
        let addr2 = Address::dynamic("test2");
        let addr3 = Address::dynamic("test1"); // Same content as addr1

        assert_ne!(addr1, addr2);
        // Dynamic addresses with same content are equal (Arc<str> deduplicates)
        assert_eq!(addr1, addr3);

        assert_eq!(format!("{addr1}"), "test1");
        assert_eq!(format!("{addr2}"), "test2");
        assert_eq!(format!("{addr3}"), "test1");
    }

    #[test]
    fn test_address_builder() {
        let addr = AddressBuilder::new()
            .push_static("model")
            .push_static("layer")
            .push_index(0)
            .push_static("weight")
            .build();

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

    // IntoAddress trait tests
    #[test]
    fn test_into_address_static_str() {
        let addr: Address = "bias".into_address();
        assert!(addr.is_static());
        assert_eq!(addr.as_static(), Some("bias"));
        assert_eq!(format!("{addr}"), "bias");
    }

    #[test]
    fn test_into_address_string() {
        let dynamic_name = format!("param_{}", 42);
        let addr: Address = dynamic_name.into_address();
        assert!(!addr.is_static());
        assert_eq!(format!("{addr}"), "param_42");
    }

    #[test]
    fn test_into_address_string_ref() {
        let dynamic_name = format!("param_{}", 42);
        let addr: Address = (&dynamic_name).into_address();
        assert!(!addr.is_static());
        assert_eq!(format!("{addr}"), "param_42");
    }

    #[test]
    fn test_into_address_static_str_literal() {
        // String literals are &'static str and should create static addresses
        let addr: Address = "static_param".into_address();
        assert!(addr.is_static());
        assert_eq!(format!("{addr}"), "static_param");
    }

    #[test]
    fn test_into_address_format_ref() {
        // Common pattern: &format!(...) should work
        let addr: Address = (&format!("param_{}", 123)).into_address();
        assert!(!addr.is_static());
        assert_eq!(format!("{addr}"), "param_123");
    }

    #[test]
    fn test_into_address_address() {
        let original = Address::static_addr("test");
        let addr: Address = original.clone().into_address();
        assert_eq!(addr, original);
    }

    #[test]
    fn test_into_address_tuple_static_u32() {
        let addr: Address = ("weights", 5u32).into_address();
        assert_eq!(format!("{addr}"), "weights[5]");
    }

    #[test]
    fn test_into_address_tuple_static_u16() {
        let addr: Address = ("params", 10u16).into_address();
        assert_eq!(format!("{addr}"), "params[10]");
    }

    #[test]
    fn test_into_address_tuple_string_index() {
        let base_name = format!("layer_{}", 3);
        let addr: Address = (base_name, 7u32).into_address();
        assert_eq!(format!("{addr}"), "layer_3[7]");
    }

    #[test]
    fn test_into_address_nested_tuples() {
        // Create indexed address, then index it again
        let base_addr: Address = ("matrix", 2u32).into_address();
        let nested_addr: Address = (base_addr, 5u32).into_address();
        assert_eq!(format!("{nested_addr}"), "matrix[2][5]");
    }

    #[test]
    fn test_into_address_various_integer_types() {
        // Test different integer types that implement Into<u32>
        let addr1: Address = ("test", 1u8).into_address();
        let addr2: Address = ("test", 1u16).into_address();
        let addr3: Address = ("test", 1u32).into_address();

        assert_eq!(format!("{addr1}"), "test[1]");
        assert_eq!(format!("{addr2}"), "test[1]");
        assert_eq!(format!("{addr3}"), "test[1]");

        // Note: usize does not implement Into<u32> to prevent overflow on 32-bit systems
        // Use explicit conversion: ("test", idx.try_into().unwrap()).into_address() if needed
    }

    #[test]
    fn test_into_address_performance_contract() {
        // Static strings should create static addresses
        let static_addr: Address = "bias".into_address();
        assert!(static_addr.is_static());

        // Dynamic strings should create dynamic addresses
        let dynamic_name = String::from("dynamic_param");
        let dynamic_addr: Address = dynamic_name.into_address();
        assert!(!dynamic_addr.is_static());
    }

    // Tests for IntoIndex trait
    #[test]
    fn test_into_index_unsigned_types() {
        // Test all unsigned types that should work
        assert_eq!(5u8.into_index(), 5u32);
        assert_eq!(255u8.into_index(), 255u32);

        assert_eq!(1000u16.into_index(), 1000u32);
        assert_eq!(65535u16.into_index(), 65535u32);

        assert_eq!(1_000_000u32.into_index(), 1_000_000u32);
        assert_eq!(u32::MAX.into_index(), u32::MAX);

        // Test usize on this platform
        assert_eq!(42usize.into_index(), 42u32);
        assert_eq!(1_000_000usize.into_index(), 1_000_000u32);
    }

    #[test]
    fn test_into_index_signed_types() {
        // Positive values should work
        assert_eq!(0i32.into_index(), 0u32);
        assert_eq!(42i32.into_index(), 42u32);
        assert_eq!(1_000_000i32.into_index(), 1_000_000u32);

        assert_eq!(0i64.into_index(), 0u32);
        assert_eq!(42i64.into_index(), 42u32);
        assert_eq!(1_000_000i64.into_index(), 1_000_000u32);
    }

    #[test]
    #[should_panic(expected = "Address index cannot be negative")]
    fn test_into_index_negative_i32() {
        (-1i32).into_index();
    }

    #[test]
    #[should_panic(expected = "Address index cannot be negative")]
    fn test_into_index_negative_i64() {
        (-1000i64).into_index();
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    #[should_panic(expected = "exceeds maximum")]
    fn test_into_index_usize_overflow() {
        // This test only makes sense on 64-bit platforms
        let huge_index = (u32::MAX as usize) + 1;
        huge_index.into_index();
    }

    #[test]
    #[should_panic(expected = "exceeds maximum")]
    fn test_into_index_i64_overflow() {
        let huge_index = i64::from(u32::MAX) + 1;
        huge_index.into_index();
    }

    #[test]
    fn test_indexed_address_with_various_types() {
        let base = Address::static_addr("param");

        // Test with each integer type
        let addr_u8 = Address::indexed(base.clone(), 42u8);
        let addr_u16 = Address::indexed(base.clone(), 42u16);
        let addr_u32 = Address::indexed(base.clone(), 42u32);
        let addr_usize = Address::indexed(base.clone(), 42usize);
        let addr_i32 = Address::indexed(base.clone(), 42i32);
        let addr_i64 = Address::indexed(base, 42i64);

        // All should produce the same address
        assert_eq!(format!("{addr_u8}"), "param[42]");
        assert_eq!(format!("{addr_u16}"), "param[42]");
        assert_eq!(format!("{addr_u32}"), "param[42]");
        assert_eq!(format!("{addr_usize}"), "param[42]");
        assert_eq!(format!("{addr_i32}"), "param[42]");
        assert_eq!(format!("{addr_i64}"), "param[42]");
    }

    #[test]
    fn test_natural_iteration_pattern() {
        // This test demonstrates the primary use case: natural iteration
        let base = Address::static_addr("weights");
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];

        // Before: required explicit casting
        // for i in 0..values.len() {
        //     let addr = Address::indexed(base.clone(), i as u32);
        // }

        // After: works naturally
        let mut addresses = Vec::new();
        for i in 0..values.len() {
            addresses.push(Address::indexed(base.clone(), i));
        }

        assert_eq!(addresses.len(), 5);
        assert_eq!(format!("{}", addresses[0]), "weights[0]");
        assert_eq!(format!("{}", addresses[4]), "weights[4]");
    }

    #[test]
    fn test_address_builder_with_usize() {
        // Test that AddressBuilder also works with usize
        let addr = AddressBuilder::new()
            .push_static("model")
            .push_static("layer")
            .push_index(0usize) // No cast needed
            .push_static("weight")
            .build();

        let display = format!("{addr}");
        assert!(display.contains("model"));
        assert!(display.contains("layer"));
        assert!(display.contains("[0]"));
        assert!(display.contains("weight"));
    }

    #[test]
    fn test_into_address_tuple_with_usize() {
        // Test tuple conversion with usize
        let index: usize = 10;
        let addr: Address = ("params", index).into_address();
        assert_eq!(format!("{addr}"), "params[10]");

        // Test with array length
        let array = [1, 2, 3, 4, 5];
        for i in 0..array.len() {
            let addr: Address = ("array", i).into_address();
            assert_eq!(format!("{addr}"), format!("array[{i}]"));
        }
    }
}
