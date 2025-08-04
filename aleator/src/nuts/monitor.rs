//! Real-time monitoring and progress tracking for NUTS sampling.
//!
//! This module provides utilities for tracking sampling progress in real-time,
//! useful for long-running NUTS chains and interactive environments.

use crate::nuts::sampler::NutsSampleInfo;
use std::time::{Duration, Instant};

/// Real-time sampling progress monitor.
///
/// Tracks sampling progress and provides estimates for completion time,
/// samples per second, and current diagnostics.
#[derive(Clone, Debug)]
pub struct ProgressMonitor {
    /// Start time of sampling
    start_time: Instant,
    /// Total expected iterations
    total_iterations: usize,
    /// Current iteration
    current_iteration: usize,
    /// Number of warmup iterations
    warmup_iterations: usize,
    /// Recent acceptance rates for smoothing
    recent_accept_rates: Vec<f64>,
    /// Recent step sizes for tracking adaptation
    recent_step_sizes: Vec<f64>,
    /// Count of divergences so far
    divergence_count: usize,
    /// Maximum tree depth observed
    max_tree_depth_seen: usize,
    /// Running mean of leapfrog steps
    mean_leapfrog_steps: f64,
    /// Window size for recent statistics
    window_size: usize,
}

impl ProgressMonitor {
    /// Create new progress monitor.
    ///
    /// # Arguments
    /// * `total_iterations` - Total number of iterations (warmup + sampling)
    /// * `warmup_iterations` - Number of warmup iterations
    pub fn new(total_iterations: usize, warmup_iterations: usize) -> Self {
        Self {
            start_time: Instant::now(),
            total_iterations,
            current_iteration: 0,
            warmup_iterations,
            recent_accept_rates: Vec::with_capacity(100),
            recent_step_sizes: Vec::with_capacity(100),
            divergence_count: 0,
            max_tree_depth_seen: 0,
            mean_leapfrog_steps: 0.0,
            window_size: 100,
        }
    }

    /// Update monitor with new sample information.
    ///
    /// # Arguments
    /// * `sample_info` - Information about the latest sample
    pub fn update(&mut self, sample_info: &NutsSampleInfo) {
        self.current_iteration = self.current_iteration.saturating_add(1);

        // Update recent statistics with windowing
        self.recent_accept_rates.push(sample_info.accept_stat);
        if self.recent_accept_rates.len() > self.window_size {
            self.recent_accept_rates.remove(0);
        }

        self.recent_step_sizes.push(sample_info.step_size);
        if self.recent_step_sizes.len() > self.window_size {
            self.recent_step_sizes.remove(0);
        }

        // Update cumulative statistics
        if sample_info.divergent {
            self.divergence_count = self.divergence_count.saturating_add(1);
        }

        self.max_tree_depth_seen = self.max_tree_depth_seen.max(sample_info.tree_depth);

        // Update running mean of leapfrog steps
        let n = self.current_iteration as f64;
        self.mean_leapfrog_steps = (n - 1.0).mul_add(self.mean_leapfrog_steps, sample_info.n_leapfrog as f64) / n;
    }

    /// Get current progress as a fraction [0, 1].
    pub fn progress_fraction(&self) -> f64 {
        self.current_iteration as f64 / self.total_iterations as f64
    }

    /// Check if currently in warmup phase.
    pub const fn is_warmup(&self) -> bool {
        self.current_iteration <= self.warmup_iterations
    }

    /// Get elapsed time since start.
    pub fn elapsed(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// Estimate time remaining.
    pub fn estimated_time_remaining(&self) -> Option<Duration> {
        if self.current_iteration == 0 {
            return None;
        }

        let elapsed_secs = self.elapsed().as_secs_f64();
        let rate = self.current_iteration as f64 / elapsed_secs;
        let remaining_iters = self.total_iterations.saturating_sub(self.current_iteration);
        let remaining_secs = remaining_iters as f64 / rate;

        Some(Duration::from_secs_f64(remaining_secs))
    }

    /// Get current sampling rate (samples per second).
    pub fn samples_per_second(&self) -> f64 {
        let elapsed_secs = self.elapsed().as_secs_f64();
        if elapsed_secs > 0.0 {
            self.current_iteration as f64 / elapsed_secs
        } else {
            0.0
        }
    }

    /// Get mean acceptance rate over recent window.
    pub fn recent_mean_accept_rate(&self) -> f64 {
        if self.recent_accept_rates.is_empty() {
            0.0
        } else {
            self.recent_accept_rates.iter().sum::<f64>() / self.recent_accept_rates.len() as f64
        }
    }

    /// Get current step size (most recent).
    pub fn current_step_size(&self) -> Option<f64> {
        self.recent_step_sizes.last().copied()
    }

    /// Get divergence rate so far.
    pub fn divergence_rate(&self) -> f64 {
        if self.current_iteration > 0 {
            self.divergence_count as f64 / self.current_iteration as f64
        } else {
            0.0
        }
    }

    /// Format progress bar string.
    pub fn progress_bar(&self, width: usize) -> String {
        let fraction = self.progress_fraction();
        let filled = (fraction * width as f64) as usize;
        let empty = width.saturating_sub(filled);

        let bar = format!("[{}{}]", "=".repeat(filled), " ".repeat(empty));
        let percent = format!("{:5.1}%", fraction * 100.0);

        format!("{bar} {percent}")
    }

    /// Generate progress report string.
    pub fn report(&self) -> String {
        let phase = if self.is_warmup() { "Warmup" } else { "Sampling" };
        let elapsed = self.elapsed();
        let eta = self
            .estimated_time_remaining()
            .map_or_else(|| "N/A".to_string(), |d| format!("{d:?}"));

        format!(
            "{} Progress: {}/{}\n\
             Phase: {}\n\
             Elapsed: {:?}\n\
             ETA: {}\n\
             Rate: {:.1} samples/sec\n\
             Accept rate: {:.3}\n\
             Step size: {:.4}\n\
             Divergences: {} ({:.1}%)\n\
             Max tree depth: {}\n\
             Mean leapfrog steps: {:.1}",
            self.progress_bar(30),
            self.current_iteration,
            self.total_iterations,
            phase,
            elapsed,
            eta,
            self.samples_per_second(),
            self.recent_mean_accept_rate(),
            self.current_step_size().unwrap_or(0.0),
            self.divergence_count,
            self.divergence_rate() * 100.0,
            self.max_tree_depth_seen,
            self.mean_leapfrog_steps
        )
    }
}

/// Callback trait for monitoring sampling progress.
///
/// Implement this trait to receive updates during NUTS sampling,
/// useful for logging, visualization, or early termination.
pub trait SamplingCallback: Send {
    /// Called after each sample is generated.
    ///
    /// # Arguments
    /// * `iteration` - Current iteration number
    /// * `sample_info` - Information about the current sample
    /// * `is_warmup` - Whether this is a warmup iteration
    ///
    /// # Returns
    /// `true` to continue sampling, `false` to stop early
    fn on_sample(&mut self, iteration: usize, sample_info: &NutsSampleInfo, is_warmup: bool) -> bool;

    /// Called when sampling completes.
    fn on_complete(&mut self, total_iterations: usize) {
        let _ = total_iterations; // Default does nothing
    }
}

/// Simple progress callback that prints to stdout.
#[derive(Debug)]
pub struct PrintProgressCallback {
    monitor: ProgressMonitor,
    print_interval: usize,
    last_print: usize,
}

impl PrintProgressCallback {
    /// Create new print progress callback.
    ///
    /// # Arguments
    /// * `total_iterations` - Total number of iterations
    /// * `warmup_iterations` - Number of warmup iterations
    /// * `print_interval` - Print progress every N iterations
    pub fn new(total_iterations: usize, warmup_iterations: usize, print_interval: usize) -> Self {
        Self {
            monitor: ProgressMonitor::new(total_iterations, warmup_iterations),
            print_interval,
            last_print: 0,
        }
    }
}

impl SamplingCallback for PrintProgressCallback {
    fn on_sample(&mut self, iteration: usize, sample_info: &NutsSampleInfo, _is_warmup: bool) -> bool {
        self.monitor.update(sample_info);

        if iteration.saturating_sub(self.last_print) >= self.print_interval {
            println!("{}", self.monitor.report());
            println!(); // Empty line for separation
            self.last_print = iteration;
        }

        true // Continue sampling
    }

    fn on_complete(&mut self, _total_iterations: usize) {
        println!("Sampling complete!");
        println!("{}", self.monitor.report());
    }
}

/// Adaptive termination callback that can stop sampling early.
///
/// Stops sampling if quality issues are detected, such as
/// excessive divergences or poor acceptance rates.
#[derive(Debug)]
pub struct AdaptiveTerminationCallback {
    max_divergence_rate: f64,
    min_accept_rate: f64,
    check_interval: usize,
    divergence_count: usize,
    accept_sum: f64,
    iteration_count: usize,
}

impl AdaptiveTerminationCallback {
    /// Create new adaptive termination callback.
    ///
    /// # Arguments
    /// * `max_divergence_rate` - Maximum allowed divergence rate
    /// * `min_accept_rate` - Minimum required acceptance rate
    /// * `check_interval` - Check termination criteria every N iterations
    pub const fn new(max_divergence_rate: f64, min_accept_rate: f64, check_interval: usize) -> Self {
        Self {
            max_divergence_rate,
            min_accept_rate,
            check_interval,
            divergence_count: 0,
            accept_sum: 0.0,
            iteration_count: 0,
        }
    }
}

impl SamplingCallback for AdaptiveTerminationCallback {
    fn on_sample(&mut self, _iteration: usize, sample_info: &NutsSampleInfo, is_warmup: bool) -> bool {
        if is_warmup {
            return true; // Don't terminate during warmup
        }

        self.iteration_count = self.iteration_count.saturating_add(1);
        if sample_info.divergent {
            self.divergence_count = self.divergence_count.saturating_add(1);
        }
        self.accept_sum += sample_info.accept_stat;

        // Check termination criteria
        if self.check_interval > 0 && self.iteration_count.checked_rem(self.check_interval) == Some(0) {
            let divergence_rate = self.divergence_count as f64 / self.iteration_count as f64;
            let mean_accept = self.accept_sum / self.iteration_count as f64;

            if divergence_rate > self.max_divergence_rate {
                eprintln!(
                    "Terminating early: divergence rate {:.3} exceeds threshold {:.3}",
                    divergence_rate, self.max_divergence_rate
                );
                return false;
            }

            if mean_accept < self.min_accept_rate {
                eprintln!(
                    "Terminating early: acceptance rate {:.3} below threshold {:.3}",
                    mean_accept, self.min_accept_rate
                );
                return false;
            }
        }

        true
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic, clippy::unwrap_used)]
    use super::*;

    #[test]
    fn test_progress_monitor() {
        let mut monitor = ProgressMonitor::new(100, 50);

        let sample_info = NutsSampleInfo {
            tree_depth: 3,
            accept_stat: 0.85,
            step_size: 0.1,
            energy: 10.0,
            divergent: false,
            n_leapfrog: 8,
        };

        for _ in 0..25 {
            monitor.update(&sample_info);
        }

        assert_eq!(monitor.current_iteration, 25);
        assert!(monitor.is_warmup());
        assert!((monitor.progress_fraction() - 0.25).abs() < 1e-10);
        assert!((monitor.recent_mean_accept_rate() - 0.85).abs() < 1e-10);
    }

    #[test]
    fn test_progress_bar() {
        let mut monitor = ProgressMonitor::new(100, 50);

        // Simulate 50% progress
        monitor.current_iteration = 50;

        let bar = monitor.progress_bar(20);
        assert!(bar.contains("=========="));
        assert!(bar.contains("50.0%"));
    }

    #[test]
    fn test_adaptive_termination() {
        let mut callback = AdaptiveTerminationCallback::new(0.1, 0.5, 10);

        // Normal sample
        let good_sample = NutsSampleInfo {
            tree_depth: 3,
            accept_stat: 0.8,
            step_size: 0.1,
            energy: 10.0,
            divergent: false,
            n_leapfrog: 8,
        };

        assert!(callback.on_sample(1, &good_sample, false));

        // Many divergent samples
        let bad_sample = NutsSampleInfo {
            divergent: true,
            accept_stat: 0.2,
            ..good_sample
        };

        for i in 2..=10 {
            let result = callback.on_sample(i, &bad_sample, false);
            // Check termination happens at the check interval (iteration 10)
            if i == 10 {
                assert!(!result, "Should terminate at iteration 10 due to high divergence rate");
                return;
            }
        }

        // If we get here, termination didn't happen when expected
        panic!("Should have terminated at iteration 10");
    }
}
