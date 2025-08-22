//! Adaptive safety configuration for runtime performance tuning.
//!
//! This module provides dynamic safety level adjustment based on
//! performance metrics and validation failures.

use crate::compiler::validation::parameter_validator::SafetyLevel;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tracing::{info, instrument, warn};

/// Safety configuration that adapts based on runtime conditions.
#[derive(Debug, Clone)]
pub struct AdaptiveSafetyConfig {
    /// Current safety level.
    current_level: Arc<RwLock<SafetyLevel>>,
    /// Performance monitor for overhead tracking.
    perf_monitor: Arc<PerformanceMonitor>,
    /// Failure tracker for safety violations.
    failure_tracker: Arc<FailureTracker>,
    /// Configuration for adaptation behavior.
    adaptation_config: AdaptationConfig,
}

/// Configuration for adaptation behavior.
#[derive(Debug, Clone)]
pub struct AdaptationConfig {
    /// Maximum acceptable validation overhead (percentage).
    pub max_overhead_percent: f64,
    /// Number of failures before escalating safety.
    pub failure_threshold: usize,
    /// Time window for failure tracking.
    pub failure_window: Duration,
    /// Cool-down period after level change.
    pub cooldown_period: Duration,
    /// Enable automatic adaptation.
    pub auto_adapt: bool,
}

impl Default for AdaptationConfig {
    fn default() -> Self {
        Self {
            max_overhead_percent: 5.0,
            failure_threshold: 3,
            failure_window: Duration::from_secs(60),
            cooldown_period: Duration::from_secs(300),
            auto_adapt: true,
        }
    }
}

impl AdaptationConfig {
    /// Create a production configuration.
    pub fn production() -> Self {
        Self {
            max_overhead_percent: 1.0,
            failure_threshold: 5,
            failure_window: Duration::from_secs(300),
            cooldown_period: Duration::from_secs(600),
            auto_adapt: true,
        }
    }

    /// Create a development configuration.
    pub fn development() -> Self {
        Self {
            max_overhead_percent: 10.0,
            failure_threshold: 1,
            failure_window: Duration::from_secs(30),
            cooldown_period: Duration::from_secs(60),
            auto_adapt: true,
        }
    }
}

/// Performance monitor for tracking validation overhead.
#[derive(Debug)]
struct PerformanceMonitor {
    /// Total validation time in nanoseconds.
    validation_time_ns: AtomicU64,
    /// Total execution time in nanoseconds.
    execution_time_ns: AtomicU64,
    /// Number of validations performed.
    validation_count: AtomicUsize,
    /// Last reset time.
    last_reset: RwLock<Instant>,
}

impl PerformanceMonitor {
    fn new() -> Self {
        Self {
            validation_time_ns: AtomicU64::new(0),
            execution_time_ns: AtomicU64::new(0),
            validation_count: AtomicUsize::new(0),
            last_reset: RwLock::new(Instant::now()),
        }
    }

    fn record_validation(&self, duration: Duration) {
        self.validation_time_ns
            .fetch_add(duration.as_nanos() as u64, Ordering::Relaxed);
        self.validation_count.fetch_add(1, Ordering::Relaxed);
    }

    fn record_execution(&self, duration: Duration) {
        self.execution_time_ns
            .fetch_add(duration.as_nanos() as u64, Ordering::Relaxed);
    }

    fn overhead_percent(&self) -> f64 {
        let validation = self.validation_time_ns.load(Ordering::Relaxed) as f64;
        let execution = self.execution_time_ns.load(Ordering::Relaxed) as f64;

        if execution > 0.0 {
            (validation / execution) * 100.0
        } else {
            0.0
        }
    }

    fn reset(&self) {
        self.validation_time_ns.store(0, Ordering::Relaxed);
        self.execution_time_ns.store(0, Ordering::Relaxed);
        self.validation_count.store(0, Ordering::Relaxed);
        if let Ok(mut last_reset) = self.last_reset.write() {
            *last_reset = Instant::now();
        }
    }
}

/// Failure tracker for safety violations.
#[derive(Debug)]
struct FailureTracker {
    /// Recent failure timestamps.
    failures: Arc<RwLock<Vec<Instant>>>,
    /// Last level change time.
    last_change: RwLock<Instant>,
}

impl FailureTracker {
    fn new() -> Self {
        Self {
            failures: Arc::new(RwLock::new(Vec::new())),
            last_change: RwLock::new(Instant::now()),
        }
    }

    fn record_failure(&self) {
        if let Ok(mut failures) = self.failures.write() {
            failures.push(Instant::now());
        }
    }

    fn recent_failures(&self, window: Duration) -> usize {
        if let Ok(failures) = self.failures.read() {
            let cutoff = Instant::now().checked_sub(window).unwrap();
            failures.iter().filter(|&&t| t > cutoff).count()
        } else {
            0
        }
    }

    fn clear_old_failures(&self, window: Duration) {
        if let Ok(mut failures) = self.failures.write() {
            let cutoff = Instant::now().checked_sub(window).unwrap();
            failures.retain(|&t| t > cutoff);
        }
    }

    fn can_change(&self, cooldown: Duration) -> bool {
        if let Ok(last_change) = self.last_change.read() {
            last_change.elapsed() > cooldown
        } else {
            true
        }
    }

    fn mark_change(&self) {
        if let Ok(mut last_change) = self.last_change.write() {
            *last_change = Instant::now();
        }
    }
}

impl AdaptiveSafetyConfig {
    /// Create a new adaptive safety configuration.
    pub fn new(initial_level: SafetyLevel, config: AdaptationConfig) -> Self {
        Self {
            current_level: Arc::new(RwLock::new(initial_level)),
            perf_monitor: Arc::new(PerformanceMonitor::new()),
            failure_tracker: Arc::new(FailureTracker::new()),
            adaptation_config: config,
        }
    }

    /// Get the current safety level.
    pub fn current_level(&self) -> SafetyLevel {
        self.current_level
            .read()
            .map(|level| *level)
            .unwrap_or(SafetyLevel::Debug)
    }

    /// Record a validation operation.
    #[instrument(skip(self))]
    pub fn record_validation(&self, duration: Duration) {
        self.perf_monitor.record_validation(duration);

        if self.adaptation_config.auto_adapt {
            self.consider_adaptation();
        }
    }

    /// Record an execution operation.
    #[instrument(skip(self))]
    pub fn record_execution(&self, duration: Duration) {
        self.perf_monitor.record_execution(duration);
    }

    /// Record a validation failure.
    #[instrument(skip(self))]
    pub fn record_failure(&self, error: &str) {
        warn!(error = error, "Validation failure recorded");
        self.failure_tracker.record_failure();

        if self.adaptation_config.auto_adapt {
            self.consider_escalation();
        }
    }

    /// Consider adapting the safety level based on performance.
    fn consider_adaptation(&self) {
        let overhead = self.perf_monitor.overhead_percent();

        // Clean up old failures
        self.failure_tracker
            .clear_old_failures(self.adaptation_config.failure_window);

        // Check if we can change levels
        if !self.failure_tracker.can_change(self.adaptation_config.cooldown_period) {
            return;
        }

        // If overhead is too high, consider reducing safety
        if overhead > self.adaptation_config.max_overhead_percent {
            self.try_reduce_safety(overhead);
        }
    }

    /// Consider escalating safety level due to failures.
    fn consider_escalation(&self) {
        let recent_failures = self
            .failure_tracker
            .recent_failures(self.adaptation_config.failure_window);

        if recent_failures >= self.adaptation_config.failure_threshold {
            self.try_increase_safety(recent_failures);
        }
    }

    /// Try to reduce safety level for better performance.
    fn try_reduce_safety(&self, overhead: f64) {
        if let Ok(mut level) = self.current_level.write() {
            let new_level = match *level {
                SafetyLevel::Paranoid => SafetyLevel::Debug,
                SafetyLevel::Debug => SafetyLevel::Production,
                SafetyLevel::Production => return, // Already at minimum
            };

            info!(
                old_level = ?*level,
                new_level = ?new_level,
                overhead_percent = overhead,
                "Reducing safety level due to performance overhead"
            );

            *level = new_level;
            self.failure_tracker.mark_change();
            self.perf_monitor.reset();
        }
    }

    /// Try to increase safety level due to failures.
    fn try_increase_safety(&self, failure_count: usize) {
        if let Ok(mut level) = self.current_level.write() {
            let new_level = match *level {
                SafetyLevel::Production => SafetyLevel::Debug,
                SafetyLevel::Debug => SafetyLevel::Paranoid,
                SafetyLevel::Paranoid => return, // Already at maximum
            };

            warn!(
                old_level = ?*level,
                new_level = ?new_level,
                failures = failure_count,
                "Increasing safety level due to validation failures"
            );

            *level = new_level;
            self.failure_tracker.mark_change();

            // Clear failure history after escalation
            if let Ok(mut failures) = self.failure_tracker.failures.write() {
                failures.clear();
            }
        }
    }

    /// Manually set the safety level.
    pub fn set_level(&self, level: SafetyLevel) {
        if let Ok(mut current) = self.current_level.write()
            && *current != level {
                info!(
                    old_level = ?*current,
                    new_level = ?level,
                    "Manually setting safety level"
                );
                *current = level;
                self.failure_tracker.mark_change();
            }
    }

    /// Get performance statistics.
    pub fn performance_stats(&self) -> PerformanceStats {
        PerformanceStats {
            overhead_percent: self.perf_monitor.overhead_percent(),
            validation_count: self.perf_monitor.validation_count.load(Ordering::Relaxed),
            recent_failures: self
                .failure_tracker
                .recent_failures(self.adaptation_config.failure_window),
            current_level: self.current_level(),
        }
    }

    /// Reset all statistics.
    pub fn reset_stats(&self) {
        self.perf_monitor.reset();
        if let Ok(mut failures) = self.failure_tracker.failures.write() {
            failures.clear();
        }
    }
}

/// Performance statistics for monitoring.
#[derive(Debug, Clone)]
pub struct PerformanceStats {
    /// Current validation overhead percentage.
    pub overhead_percent: f64,
    /// Number of validations performed.
    pub validation_count: usize,
    /// Recent failure count.
    pub recent_failures: usize,
    /// Current safety level.
    pub current_level: SafetyLevel,
}

impl Default for AdaptiveSafetyConfig {
    fn default() -> Self {
        Self::new(SafetyLevel::Production, AdaptationConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_config_creation() {
        let config = AdaptiveSafetyConfig::new(SafetyLevel::Debug, AdaptationConfig::default());

        assert_eq!(config.current_level(), SafetyLevel::Debug);
    }

    #[test]
    fn test_performance_monitoring() {
        let config = AdaptiveSafetyConfig::default();

        // Record some operations
        config.record_validation(Duration::from_millis(1));
        config.record_execution(Duration::from_millis(100));

        let stats = config.performance_stats();
        assert!(stats.overhead_percent > 0.0);
        assert_eq!(stats.validation_count, 1);
    }

    #[test]
    fn test_failure_tracking() {
        let mut adaptation_config = AdaptationConfig::default();
        adaptation_config.failure_threshold = 2;
        adaptation_config.auto_adapt = false; // Disable auto-adaptation for testing

        let config = AdaptiveSafetyConfig::new(SafetyLevel::Production, adaptation_config);

        // Record failures
        config.record_failure("Test failure 1");
        config.record_failure("Test failure 2");

        let stats = config.performance_stats();
        assert_eq!(stats.recent_failures, 2);
    }

    #[test]
    fn test_manual_level_change() {
        let config = AdaptiveSafetyConfig::default();

        config.set_level(SafetyLevel::Debug);
        assert_eq!(config.current_level(), SafetyLevel::Debug);

        config.set_level(SafetyLevel::Production);
        assert_eq!(config.current_level(), SafetyLevel::Production);
    }

    #[test]
    fn test_overhead_calculation() {
        let monitor = PerformanceMonitor::new();

        monitor.record_validation(Duration::from_millis(5));
        monitor.record_execution(Duration::from_millis(100));

        let overhead = monitor.overhead_percent();
        assert!(overhead > 4.0 && overhead < 6.0);
    }

    #[test]
    fn test_failure_window() {
        let tracker = FailureTracker::new();

        // Record failures
        tracker.record_failure();
        tracker.record_failure();

        // Check recent failures
        let recent = tracker.recent_failures(Duration::from_secs(1));
        assert_eq!(recent, 2);

        // Clear old failures
        tracker.clear_old_failures(Duration::from_millis(0));
        let recent_after = tracker.recent_failures(Duration::from_secs(1));
        assert_eq!(recent_after, 0);
    }
}
