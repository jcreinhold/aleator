"""Performance benchmarking utilities."""

import gc
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import psutil


@dataclass
class BenchmarkResult:
    """Results from performance benchmarking."""

    # Timing
    elapsed_seconds: float
    samples_per_second: float

    # Memory
    peak_memory_mb: float
    memory_efficiency: float  # samples per MB

    # Sampling efficiency
    effective_sample_size: float
    ess_per_second: float

    # Convergence
    iterations_to_converge: int | None
    r_hat_final: float

    # Sample quality
    acceptance_rate: float | None
    num_divergences: int | None


class PerformanceProfiler:
    """Context manager for profiling performance of MCMC runs."""

    def __init__(self, num_samples: int) -> None:
        """Initialize the performance profiler."""
        self.num_samples = num_samples
        self.start_time: float = 0
        self.start_memory: float = 0
        self.peak_memory: float = 0
        self.process = psutil.Process()

    def __enter__(self) -> "PerformanceProfiler":
        """Start profiling."""
        # Force garbage collection to get clean baseline
        gc.collect()

        # Record starting state
        self.start_time = time.time()
        self.start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        self.peak_memory = self.start_memory

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Stop profiling."""

    def update_peak_memory(self) -> None:
        """Update peak memory usage."""
        current_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        self.peak_memory = max(self.peak_memory, current_memory)

    def get_timing_stats(self) -> dict[str, float]:
        """Get timing statistics."""
        elapsed = time.time() - self.start_time
        samples_per_sec = self.num_samples / elapsed if elapsed > 0 else 0

        return {
            "elapsed_seconds": elapsed,
            "samples_per_second": samples_per_sec,
        }

    def get_memory_stats(self) -> dict[str, float]:
        """Get memory statistics."""
        memory_used = self.peak_memory - self.start_memory
        memory_efficiency = self.num_samples / memory_used if memory_used > 0 else 0

        return {
            "memory_mb": memory_used,
            "peak_memory_mb": self.peak_memory,
            "memory_efficiency": memory_efficiency,
        }


@contextmanager
def profile_mcmc_run(num_samples: int) -> Generator[PerformanceProfiler]:
    """Context manager for profiling MCMC runs."""
    profiler = PerformanceProfiler(num_samples)
    with profiler:
        yield profiler


def benchmark_function(
    func: Callable[[], Any],
    num_runs: int = 3,
    warmup_runs: int = 1,
) -> dict[str, float]:
    """Benchmark a function with multiple runs and return statistics."""
    # Warmup runs
    for _ in range(warmup_runs):
        func()
        gc.collect()

    # Timing runs
    times = []
    for _ in range(num_runs):
        start_time = time.time()
        func()
        elapsed = time.time() - start_time
        times.append(elapsed)
        gc.collect()

    times_array = np.array(times)

    return {
        "mean_time": float(np.mean(times_array)),
        "std_time": float(np.std(times_array)),
        "min_time": float(np.min(times_array)),
        "max_time": float(np.max(times_array)),
        "median_time": float(np.median(times_array)),
    }


def estimate_convergence_time(
    r_hat_values: list[float],
    target_r_hat: float = 1.01,
) -> int | None:
    """Estimate when chains converged based on R-hat values."""
    for i, r_hat in enumerate(r_hat_values):
        if r_hat <= target_r_hat:
            return i + 1  # 1-indexed
    return None


def compute_sampling_efficiency(
    samples: np.ndarray,
    elapsed_time: float,
    chains: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute various sampling efficiency metrics."""
    from .validation import effective_sample_size, r_hat_diagnostic

    # ESS computation
    ess = effective_sample_size(samples)
    ess_per_second = ess / elapsed_time if elapsed_time > 0 else 0

    # R-hat if chains provided
    r_hat = 1.0
    if chains and len(chains) > 1:
        try:
            r_hat = r_hat_diagnostic(chains)
        except ValueError:
            r_hat = float("nan")

    return {
        "effective_sample_size": ess,
        "ess_per_second": ess_per_second,
        "r_hat": r_hat,
        "samples_per_second": len(samples) / elapsed_time if elapsed_time > 0 else 0,
    }


def create_benchmark_result(
    samples: np.ndarray,
    profiler: PerformanceProfiler,
    chains: list[np.ndarray] | None = None,
    r_hat_history: list[float] | None = None,
    acceptance_rate: float | None = None,
    num_divergences: int | None = None,
) -> BenchmarkResult:
    """Create a comprehensive benchmark result."""
    # Get timing and memory stats
    timing_stats = profiler.get_timing_stats()
    memory_stats = profiler.get_memory_stats()

    # Compute sampling efficiency
    efficiency_stats = compute_sampling_efficiency(samples, timing_stats["elapsed_seconds"], chains)

    # Estimate convergence time
    iterations_to_converge = None
    if r_hat_history:
        iterations_to_converge = estimate_convergence_time(r_hat_history)

    return BenchmarkResult(
        elapsed_seconds=timing_stats["elapsed_seconds"],
        samples_per_second=timing_stats["samples_per_second"],
        peak_memory_mb=memory_stats["peak_memory_mb"],
        memory_efficiency=memory_stats["memory_efficiency"],
        effective_sample_size=efficiency_stats["effective_sample_size"],
        ess_per_second=efficiency_stats["ess_per_second"],
        iterations_to_converge=iterations_to_converge,
        r_hat_final=efficiency_stats["r_hat"],
        acceptance_rate=acceptance_rate,
        num_divergences=num_divergences,
    )


def compare_performance(
    aleator_result: BenchmarkResult,
    reference_result: BenchmarkResult,
) -> dict[str, float]:
    """Compare performance between Aleator and reference implementation."""

    def safe_ratio(a: float, b: float) -> float:
        return a / b if b > 0 else float("inf")

    return {
        "time_ratio": safe_ratio(aleator_result.elapsed_seconds, reference_result.elapsed_seconds),
        "ess_ratio": safe_ratio(aleator_result.effective_sample_size, reference_result.effective_sample_size),
        "ess_per_second_ratio": safe_ratio(aleator_result.ess_per_second, reference_result.ess_per_second),
        "memory_ratio": safe_ratio(aleator_result.peak_memory_mb, reference_result.peak_memory_mb),
        "samples_per_second_ratio": safe_ratio(aleator_result.samples_per_second, reference_result.samples_per_second),
    }
