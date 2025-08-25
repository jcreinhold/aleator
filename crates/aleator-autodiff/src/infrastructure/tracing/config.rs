//! Tracing configuration and structured logging for autodiff compiler.
//!
//! This module provides comprehensive tracing configuration for debugging
//! and monitoring the safe autodiff compiler architecture. It includes
//! structured logging fields, performance metrics, and safety monitoring.

use tracing::Level;
use tracing_subscriber::{EnvFilter, FmtSubscriber, fmt::format::FmtSpan, util::SubscriberInitExt};

/// Tracing configuration for different deployment environments.
#[allow(dead_code)] // Reserved for future performance monitoring features
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracingLevel {
    /// Production: Minimal logging for performance
    Production,
    /// Development: Detailed logging for debugging
    Development,
    /// Testing: Comprehensive logging for validation
    Testing,
    /// Benchmarking: Performance-focused logging
    Benchmarking,
}

#[allow(dead_code)] // Implementation reserved for future performance monitoring features
impl TracingLevel {
    /// Get the appropriate tracing level.
    pub fn level(&self) -> Level {
        match self {
            Self::Production => Level::WARN,
            Self::Development => Level::DEBUG,
            Self::Testing => Level::TRACE,
            Self::Benchmarking => Level::INFO,
        }
    }

    /// Get the environment filter string.
    pub fn filter(&self) -> &'static str {
        match self {
            Self::Production => "aleator_autodiff=warn",
            Self::Development => "aleator_autodiff=debug",
            Self::Testing => "aleator_autodiff=trace",
            Self::Benchmarking => "aleator_autodiff=info",
        }
    }

    /// Whether to include span timing information.
    pub fn include_spans(&self) -> FmtSpan {
        match self {
            Self::Production => FmtSpan::NONE,
            Self::Development => FmtSpan::ENTER | FmtSpan::EXIT,
            Self::Testing => FmtSpan::FULL,
            Self::Benchmarking => FmtSpan::CLOSE,
        }
    }
}

/// Initialize tracing with the specified configuration.
///
/// # Example Usage
///
/// ```rust
/// use aleator_autodiff::compiler::tracing_config::{init_tracing, TracingLevel};
///
/// // For development debugging
/// init_tracing(TracingLevel::Development);
///
/// // For production deployment
/// init_tracing(TracingLevel::Production);
/// ```
#[allow(dead_code)] // Reserved for future performance monitoring features
pub fn init_tracing(level: TracingLevel) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level.filter()));

    let subscriber = FmtSubscriber::builder()
        .with_max_level(level.level())
        .with_env_filter(filter)
        .with_span_events(level.include_spans())
        .with_thread_ids(true)
        .with_thread_names(true)
        .with_file(matches!(level, TracingLevel::Development | TracingLevel::Testing))
        .with_line_number(matches!(level, TracingLevel::Development | TracingLevel::Testing))
        .with_target(true)
        //.json()  // Remove json formatting for now
        .finish();

    subscriber.init();
}

/// Initialize tracing for testing with custom configuration.
#[allow(dead_code)] // Reserved for future performance monitoring features  
pub fn init_test_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(Level::TRACE)
        .with_test_writer()
        .with_env_filter("aleator_autodiff=trace")
        .try_init();
}

/// Structured logging field definitions for consistency across the codebase.
#[allow(dead_code)] // Reserved for future performance monitoring features
pub mod fields {
    pub const SIGNATURE_HASH: &str = "signature_hash";
    pub const PARAM_COUNT: &str = "param_count";
    pub const NODE_COUNT: &str = "node_count";
    pub const COMPILATION_MS: &str = "compilation_ms";
    pub const COMPLEXITY: &str = "complexity";
    pub const GENERATION: &str = "generation";
    pub const CACHE_SIZE: &str = "cache_size";
    pub const CACHE_WEIGHT: &str = "cache_weight";
    pub const EVICTIONS: &str = "evictions";
    pub const HIT_RATE: &str = "hit_rate";
    pub const MEMORY_USAGE: &str = "memory_usage";
    pub const SAFETY_LEVEL: &str = "safety_level";
    pub const VALIDATION_TIME_US: &str = "validation_time_us";
    pub const JIT_EXECUTION_TIME_US: &str = "jit_execution_time_us";
    pub const LOG_PROBABILITY: &str = "log_probability";
    pub const MAX_GRADIENT: &str = "max_gradient";
}

/// Performance monitoring macros for consistent timing measurements.
#[macro_export]
macro_rules! time_operation {
    ($operation:expr, $($field:ident = $value:expr),*) => {{
        let start = std::time::Instant::now();
        let result = $operation;
        let duration_us = start.elapsed().as_micros();
        tracing::debug!(
            duration_us = duration_us,
            $($field = $value,)*
            "Operation completed"
        );
        result
    }};
}

/// Safety monitoring macros for tracking critical safety events.
#[macro_export]
macro_rules! safety_event {
    ($level:ident, $message:expr, $($field:ident = $value:expr),*) => {
        tracing::$level!(
            event = "safety",
            message = $message,
            $($field = $value,)*
            "Safety event recorded"
        );
    };
}

/// Cache monitoring macros for tracking cache performance.
#[macro_export]
macro_rules! cache_event {
    ($event_type:expr, $($field:ident = $value:expr),*) => {
        tracing::debug!(
            event = "cache",
            event_type = $event_type,
            $($field = $value,)*
            "Cache event recorded"
        );
    };
}

/// Memory monitoring macros for tracking memory usage patterns.
#[macro_export]
macro_rules! memory_event {
    ($event_type:expr, $($field:ident = $value:expr),*) => {
        tracing::debug!(
            event = "memory",
            event_type = $event_type,
            $($field = $value,)*
            "Memory event recorded"
        );
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tracing_level_configuration() {
        assert_eq!(TracingLevel::Production.level(), Level::WARN);
        assert_eq!(TracingLevel::Development.level(), Level::DEBUG);
        assert_eq!(TracingLevel::Testing.level(), Level::TRACE);
        assert_eq!(TracingLevel::Benchmarking.level(), Level::INFO);
    }

    #[test]
    fn test_filter_strings() {
        assert_eq!(TracingLevel::Production.filter(), "aleator_autodiff=warn");
        assert_eq!(TracingLevel::Development.filter(), "aleator_autodiff=debug");
        assert_eq!(TracingLevel::Testing.filter(), "aleator_autodiff=trace");
        assert_eq!(TracingLevel::Benchmarking.filter(), "aleator_autodiff=info");
    }

    #[test]
    fn test_span_configuration() {
        assert_eq!(TracingLevel::Production.include_spans(), FmtSpan::NONE);
        assert_eq!(
            TracingLevel::Development.include_spans(),
            FmtSpan::ENTER | FmtSpan::EXIT
        );
        assert_eq!(TracingLevel::Testing.include_spans(), FmtSpan::FULL);
        assert_eq!(TracingLevel::Benchmarking.include_spans(), FmtSpan::CLOSE);
    }
}
