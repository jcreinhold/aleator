use serde::{Deserialize, Serialize};
use std::fmt;

/// Represents a hierarchical address for sample sites in a probabilistic program.
///
/// Addresses uniquely identify sample sites across executions, enabling trace replay
/// and inference algorithms to match samples across different program runs.
///
/// # Examples
///
/// ```
/// use aleator::program::Address;
///
/// let addr = Address::new("x");
/// assert_eq!(addr.to_string(), "x");
///
/// let nested = addr.extend("loop").extend_index(0).extend("y");
/// assert_eq!(nested.to_string(), "x.loop.0.y");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Address {
    segments: Vec<String>,
}

impl Address {
    /// Creates a new address with a single segment.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// let addr = Address::new("my_sample");
    /// assert_eq!(addr.to_string(), "my_sample");
    /// ```
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            segments: vec![name.into()],
        }
    }

    /// Creates an empty address (root).
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// let root = Address::root();
    /// assert_eq!(root.to_string(), "");
    /// ```
    #[must_use]
    pub const fn root() -> Self {
        Self { segments: Vec::new() }
    }

    /// Extends the address with a new named segment.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// let addr = Address::new("model")
    ///     .extend("layer1")
    ///     .extend("weight");
    /// assert_eq!(addr.to_string(), "model.layer1.weight");
    /// ```
    #[must_use]
    pub fn extend(&self, name: impl Into<String>) -> Self {
        let mut segments = self.segments.clone();
        segments.push(name.into());
        Self { segments }
    }

    /// Extends the address with an indexed segment.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// let addr = Address::new("loop")
    ///     .extend_index(5)
    ///     .extend("sample");
    /// assert_eq!(addr.to_string(), "loop.5.sample");
    /// ```
    #[must_use]
    pub fn extend_index(&self, index: usize) -> Self {
        self.extend(index.to_string())
    }

    /// Returns the parent address, or None if this is the root.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// let addr = Address::new("a").extend("b").extend("c");
    /// let parent = addr.parent().unwrap();
    /// assert_eq!(parent.to_string(), "a.b");
    /// ```
    #[must_use]
    pub fn parent(&self) -> Option<Self> {
        if self.segments.is_empty() {
            None
        } else {
            let mut segments = self.segments.clone();
            segments.pop();
            Some(Self { segments })
        }
    }

    /// Returns the depth of the address (number of segments).
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// assert_eq!(Address::root().depth(), 0);
    /// assert_eq!(Address::new("x").depth(), 1);
    /// assert_eq!(Address::new("x").extend("y").depth(), 2);
    /// ```
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.segments.len()
    }

    /// Returns whether this address is a prefix of another.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::Address;
    ///
    /// let parent = Address::new("model").extend("layer");
    /// let child = parent.extend("weight");
    ///
    /// assert!(parent.is_prefix_of(&child));
    /// assert!(!child.is_prefix_of(&parent));
    /// ```
    #[must_use]
    pub fn is_prefix_of(&self, other: &Self) -> bool {
        self.segments.len() <= other.segments.len() && self.segments.iter().zip(&other.segments).all(|(a, b)| a == b)
    }

    /// Returns the segments of the address.
    #[must_use]
    pub fn segments(&self) -> &[String] {
        &self.segments
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.segments.join("."))
    }
}

impl From<&str> for Address {
    fn from(s: &str) -> Self {
        if s.is_empty() {
            Self::root()
        } else {
            Self {
                segments: s.split('.').map(String::from).collect(),
            }
        }
    }
}

impl From<String> for Address {
    fn from(s: String) -> Self {
        Self::from(s.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_address_creation() {
        let addr = Address::new("test");
        assert_eq!(addr.to_string(), "test");
        assert_eq!(addr.depth(), 1);
    }

    #[test]
    fn test_address_extension() {
        let addr = Address::new("a").extend("b").extend_index(0).extend("c");
        assert_eq!(addr.to_string(), "a.b.0.c");
        assert_eq!(addr.depth(), 4);
    }

    #[test]
    fn test_address_parent() {
        let addr = Address::new("a").extend("b").extend("c");

        let parent = addr.parent().unwrap();
        assert_eq!(parent.to_string(), "a.b");

        let grandparent = parent.parent().unwrap();
        assert_eq!(grandparent.to_string(), "a");

        let root = grandparent.parent().unwrap();
        assert_eq!(root, Address::root());

        let root_parent = root.parent();
        assert!(root_parent.is_none());
    }

    #[test]
    fn test_address_prefix() {
        let parent = Address::new("model");
        let child = parent.extend("layer").extend("weight");

        assert!(parent.is_prefix_of(&child));
        assert!(parent.is_prefix_of(&parent));
        assert!(!child.is_prefix_of(&parent));

        let unrelated = Address::new("other");
        assert!(!parent.is_prefix_of(&unrelated));
    }

    #[test]
    fn test_address_from_string() {
        let addr = Address::from("a.b.c");
        assert_eq!(addr.to_string(), "a.b.c");
        assert_eq!(addr.depth(), 3);

        let empty = Address::from("");
        assert_eq!(empty, Address::root());
    }
}
