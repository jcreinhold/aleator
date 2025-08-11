//! Common types and constants for the JIT compiler.

use std::sync::atomic::AtomicUsize;

/// Global compilation counter for unique function names.
///
/// This is used to generate unique function names for each compiled gradient
/// function, avoiding naming conflicts in the JIT module.
pub static COMPILATION_COUNTER: AtomicUsize = AtomicUsize::new(0);
