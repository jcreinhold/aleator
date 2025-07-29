//! Performance profiling support for aleator-core distributions.
//!
//! Provides conditional tracy instrumentation for distribution operations.

/// Zone creation macro that compiles to no-op without tracy feature.
#[macro_export]
macro_rules! zone {
    ($name:expr) => {
        #[cfg(feature = "tracy")]
        let _zone = tracy_client::span!($name);
    };
    ($name:expr, $($key:ident = $value:expr),*) => {
        #[cfg(feature = "tracy")]
        let _zone = tracy_client::span!($name, $($key = $value),*);
    };
}
