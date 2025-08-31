//! Performance profiling support for Aleator.
//!
//! This crate provides tracy integration for nanosecond-precision profiling
//! of performance-critical paths in probabilistic programming workloads.
//!
//! # Why Tracy
//!
//! Traditional sampling profilers fail to capture Aleator's ultra-optimized
//! operations (6-20ns). Tracy provides frame-based profiling with minimal
//! overhead (~2.25ns per zone), enabling accurate measurement of:
//!
//! - MCMC proposal evaluation (~15ns)
//! - Delta-based trace updates (~8ns)
//! - Address interning lookups (~5ns)
//! - Distribution `sampling/log_prob` calculations
//!
//! # Usage
//!
//! Enable tracy profiling with the "tracy" feature:
//! ```bash
//! cargo build --features tracy
//! ```
//!
//! Then connect the Tracy profiler GUI to capture traces.

#[cfg(feature = "tracy")]
pub mod tracy;

#[cfg(feature = "tracy")]
pub use tracy::*;

/// Instrument a block of code with a tracy zone.
///
/// This macro provides the cleanest API for tracy instrumentation by wrapping
/// a block of code. The zone automatically ends when the block completes.
///
/// # Why Block-Based
///
/// Block-based instrumentation ensures proper zone lifetime management without
/// polluting the local namespace or risking variable shadowing. This pattern
/// mirrors Rust's ownership model - the zone lives exactly as long as the code
/// it instruments.
///
/// # Examples
/// ```
/// # use aleator_profiling::profile_zone;
/// # fn evaluate_proposal(_trace: &(), _value: f64) -> f64 { 0.0 }
/// # let trace = ();
/// # let value = 1.0;
/// let result = profile_zone!("mcmc_eval", {
///     // Code to profile
///     evaluate_proposal(&trace, value)
/// });
/// ```
#[macro_export]
macro_rules! profile_zone {
    ($name:expr, $body:expr) => {{
        #[cfg(feature = "tracy")]
        let _profiling_zone = ::tracy_client::span!($name);
        $body
    }};
}

/// Create a zone guard for manual lifetime control.
///
/// Use when you need explicit control over zone lifetime, such as conditional
/// zones or zones that span multiple scopes. The zone ends when the guard is dropped.
///
/// # Examples
/// ```
/// # use aleator_profiling::zone_guard;
/// let _zone = zone_guard!("long_operation");
/// // ... code ...
/// drop(_zone); // Explicit end
/// ```
#[macro_export]
macro_rules! zone_guard {
    ($name:expr) => {{
        #[cfg(feature = "tracy")]
        {
            ::tracy_client::span!($name)
        }
        #[cfg(not(feature = "tracy"))]
        {
            ()
        }
    }};
}

/// Conditionally create a zone based on runtime logic.
///
/// Useful for reducing overhead in tight loops where profiling every iteration
/// would distort measurements. The condition is only evaluated when tracy is enabled.
///
/// # Examples
/// ```
/// # use aleator_profiling::profile_zone_if;
/// # fn expensive_operation() {}
/// # let i = 1000;
/// profile_zone_if!(i % 1000 == 0, "sampled_iteration", {
///     expensive_operation()
/// });
/// ```
#[macro_export]
macro_rules! profile_zone_if {
    ($cond:expr, $name:expr, $body:expr) => {{
        #[cfg(feature = "tracy")]
        let _profiling_zone = if $cond {
            Some(::tracy_client::span!($name))
        } else {
            None
        };
        $body
    }};
}

/// Mark a frame boundary for frame-time analysis.
///
/// Essential for understanding MCMC iteration timing. Frame marks help tracy
/// understand iteration boundaries and compute frame times.
///
/// # Examples
/// ```
/// # use aleator_profiling::profile_frame;
/// // Simple frame mark
/// profile_frame!();
///
/// // Named frame mark (note: tracy-client doesn't support named frames,
/// // but we keep the API for future compatibility)
/// profile_frame!("chain_0");
/// ```
#[macro_export]
macro_rules! profile_frame {
    () => {
        #[cfg(feature = "tracy")]
        ::tracy_client::frame_mark();
    };
    ($name:expr) => {
        #[cfg(feature = "tracy")]
        ::tracy_client::frame_mark(); // Named frames not supported yet
    };
}

/// Plot a value in tracy's plot window.
///
/// Useful for tracking metrics like acceptance rates, log probabilities,
/// or performance counters over time.
///
/// # Limitations
///
/// Tracy requires compile-time string literals for plot names. Dynamic
/// plot names are not supported due to tracy's zero-allocation design.
///
/// # Examples
/// ```
/// # use aleator_profiling::profile_plot;
/// # let acceptance_rate = 0.85;
/// profile_plot!("acceptance_rate", acceptance_rate);
/// profile_plot!("log_prob", -2534.7);
/// ```
#[macro_export]
macro_rules! profile_plot {
    ($name:literal, $value:expr) => {
        #[cfg(feature = "tracy")]
        ::tracy_client::plot!($name, $value as f64);
    };
}

/// Set the current thread name for tracy.
///
/// Thread names help identify different chains or worker threads in the
/// profiler UI. Like plots, tracy requires compile-time string literals.
///
/// # Examples
/// ```
/// # use aleator_profiling::profile_thread_name;
/// profile_thread_name!("mcmc_chain_0");
/// profile_thread_name!("worker_thread");
/// ```
#[macro_export]
macro_rules! profile_thread_name {
    ($name:literal) => {
        #[cfg(feature = "tracy")]
        ::tracy_client::set_thread_name!($name);
    };
}
