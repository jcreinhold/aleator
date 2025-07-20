//! Adapters for transitioning between backend trait versions

pub mod new_to_old;
pub mod old_to_new;

pub use new_to_old::{ExtractedScalar, NewToOldAdapter};
pub use old_to_new::OldToNewAdapter;
