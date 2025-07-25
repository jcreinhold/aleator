"""Performance and benchmark tests for aleator."""

import time
import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest

import aleator

from .aleator_test_utils import (
    get_available_backends,
    log_prob_batch,
    sample_n,
)


class TestPerformance:
    """Performance benchmarks for aleator."""

    @pytest.fixture
    def timer(self) -> Callable[[], float]:
        """High-resolution timer for benchmarking."""
        return time.perf_counter

    def test_normal_sampling_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark Normal distribution sampling performance."""
        dist = aleator.Normal(0, 1)
        n_samples = 100_000

        # Single sample performance
        start = timer()
        for i in range(1000):
            dist.sample(seed=42 + i)  # Use different seeds for each sample
        single_time = timer() - start

        # Batch sampling performance using helper
        start = timer()
        _ = sample_n(dist, n_samples, seed=42)
        batch_time = timer() - start

        # Report performance metrics
        single_samples_per_sec = 1000 / single_time
        batch_samples_per_sec = n_samples / batch_time

        print("\nNormal sampling performance:")
        print(f"  Single: {single_samples_per_sec:.0f} samples/sec")
        print(f"  Batch:  {batch_samples_per_sec:.0f} samples/sec")

        # Basic performance thresholds (adjusted for the new API)
        # The new API does single samples in a loop, so it will be slower
        assert single_samples_per_sec > 10_000  # At least 10K single samples/sec
        assert batch_samples_per_sec > 100_000  # At least 100K batch samples/sec

    def test_beta_sampling_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark Beta distribution sampling performance."""
        dist = aleator.Beta(2, 3)
        n_samples = 50_000  # Smaller size since Beta is typically slower

        start = timer()
        samples = sample_n(dist, n_samples, seed=42)
        elapsed = timer() - start

        samples_per_sec = n_samples / elapsed
        print(f"\nBeta sampling performance: {samples_per_sec:.0f} samples/sec")

        # Basic performance threshold (lower than Normal due to complexity)
        assert samples_per_sec > 50_000
        assert len(samples) == n_samples
        assert np.all((samples >= 0) & (samples <= 1))

    def test_log_prob_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark log probability computation performance."""
        dist = aleator.Normal(0, 1)
        values = np.random.default_rng(42).standard_normal(10_000)

        # Single log_prob performance
        start = timer()
        for v in values[:100]:
            dist.log_prob(float(v))
        single_time = timer() - start

        # Batch log_prob performance using helper
        start = timer()
        log_probs = log_prob_batch(dist, values)
        batch_time = timer() - start

        # Report performance metrics
        single_evals_per_sec = 100 / single_time
        batch_evals_per_sec = len(values) / batch_time

        print("\nLog prob performance:")
        print(f"  Single: {single_evals_per_sec:.0f} evals/sec")
        print(f"  Batch:  {batch_evals_per_sec:.0f} evals/sec")

        # Basic performance thresholds
        assert single_evals_per_sec > 50_000  # At least 50K single evals/sec
        assert batch_evals_per_sec > 200_000  # At least 200K batch evals/sec
        assert len(log_probs) == len(values)

    def test_backend_performance_comparison(self, timer: Callable[[], float]) -> None:
        """Compare performance between different backends."""
        backends = get_available_backends()

        if len(backends) < 2:
            pytest.skip("Need at least 2 backends for performance comparison")

        n_samples = 10_000
        results = {}

        for backend in backends:
            backend_name = type(backend).__name__
            dist = aleator.Normal(0.0, 1.0, backend=backend)

            # Test sampling performance
            start = timer()
            samples = sample_n(dist, n_samples, seed=42)
            sampling_time = timer() - start

            # Test log_prob performance
            values = samples[:1000]  # Use subset for log_prob test
            start = timer()
            _ = log_prob_batch(dist, values)
            log_prob_time = timer() - start

            results[backend_name] = {
                "sampling_time": sampling_time,
                "log_prob_time": log_prob_time,
                "samples_per_sec": n_samples / sampling_time,
                "log_probs_per_sec": len(values) / log_prob_time,
            }

        # Report results
        print("\nBackend performance comparison:")
        for backend_name, metrics in results.items():
            print(f"  {backend_name}:")
            print(f"    Sampling: {metrics['samples_per_sec']:.0f} samples/sec")
            print(f"    Log prob: {metrics['log_probs_per_sec']:.0f} evals/sec")

        # All backends should meet minimum performance
        for metrics in results.values():
            assert metrics["samples_per_sec"] > 10_000
            assert metrics["log_probs_per_sec"] > 50_000

    @pytest.mark.slow
    def test_memory_efficiency(self) -> None:
        """Test memory efficiency of large sample generation."""
        tracemalloc.start()

        dist = aleator.Normal(0, 1)

        # Get baseline memory
        baseline = tracemalloc.get_traced_memory()[0]

        # Generate large sample using helper
        n_samples = 1_000_000
        samples = sample_n(dist, n_samples, seed=42)

        # Check memory usage
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        # Memory should be roughly n_samples * 8 bytes (float64) plus overhead
        expected_memory = n_samples * 8
        actual_memory = peak - baseline

        print("\nMemory efficiency:")
        print(f"  Expected: {expected_memory / 1024 / 1024:.1f} MB")
        print(f"  Actual:   {actual_memory / 1024 / 1024:.1f} MB")
        print(f"  Overhead: {actual_memory / expected_memory:.1f}x")

        # Allow reasonable overhead for Python objects and helper functions
        # The new API with loops will have more overhead than the old batch API
        assert actual_memory < expected_memory * 6  # Allow 6x overhead
        assert len(samples) == n_samples

    def test_distribution_sampling_comparison(self, timer: Callable[[], float]) -> None:
        """Compare sampling performance across different distributions."""
        n_samples = 50_000
        distributions = [
            ("Normal", aleator.Normal(0, 1)),
            ("Beta", aleator.Beta(2, 3)),
            ("Uniform", aleator.Uniform(-1, 1)),
            ("Gamma", aleator.Gamma(2, 1)),
            ("Bernoulli", aleator.Bernoulli(0.5)),
        ]

        results = {}
        for name, dist in distributions:
            start = timer()
            _ = sample_n(dist, n_samples, seed=42)
            elapsed = timer() - start

            samples_per_sec = n_samples / elapsed
            results[name] = samples_per_sec

        print("\nDistribution sampling performance comparison:")
        for dist_name, perf in sorted(results.items(), key=lambda x: x[1], reverse=True):
            print(f"  {dist_name}: {perf:.0f} samples/sec")

        # All distributions should meet minimum performance
        for perf in results.values():
            assert perf > 10_000  # At least 10K samples/sec

    def test_large_parameter_sampling(self, timer: Callable[[], float]) -> None:
        """Test performance with distributions with large parameter values."""
        # Test Normal with large std
        dist_large_std = aleator.Normal(0, 1000)

        start = timer()
        samples_large = sample_n(dist_large_std, 10_000, seed=42)
        elapsed_large = timer() - start

        # Test Normal with small std
        dist_small_std = aleator.Normal(0, 0.001)

        start = timer()
        samples_small = sample_n(dist_small_std, 10_000, seed=42)
        elapsed_small = timer() - start

        print("\nLarge parameter performance:")
        print(f"  Large std: {10_000 / elapsed_large:.0f} samples/sec")
        print(f"  Small std: {10_000 / elapsed_small:.0f} samples/sec")

        # Performance should be reasonable for both
        assert 10_000 / elapsed_large > 5_000
        assert 10_000 / elapsed_small > 5_000

        # Samples should have expected properties
        assert samples_large.std() > 500  # Should be large
        assert samples_small.std() < 0.01  # Should be small

    @pytest.mark.parametrize("n_samples", [1_000, 10_000, 100_000])
    def test_scalability(self, n_samples: int, timer: Callable[[], float]) -> None:
        """Test performance scalability with different sample sizes."""
        dist = aleator.Normal(0, 1)

        start = timer()
        samples = sample_n(dist, n_samples, seed=42)
        elapsed = timer() - start

        samples_per_sec = n_samples / elapsed

        print(f"\nScalability test (n={n_samples}): {samples_per_sec:.0f} samples/sec")

        # Performance should scale reasonably
        # Smaller batches might have more overhead per sample
        if n_samples >= 10_000:
            assert samples_per_sec > 50_000
        else:
            assert samples_per_sec > 10_000

        assert len(samples) == n_samples

    def test_reproducible_timing(self, timer: Callable[[], float]) -> None:
        """Test that timing is consistent across runs."""
        dist = aleator.Normal(0, 1)
        n_samples = 10_000

        # Run multiple times and check consistency
        times = []
        for run in range(5):
            start = timer()
            _ = sample_n(dist, n_samples, seed=42 + run)
            elapsed = timer() - start
            times.append(elapsed)

        # Calculate coefficient of variation
        mean_time = np.mean(times)
        std_time = np.std(times)
        cv = std_time / mean_time

        print("\nTiming consistency:")
        print(f"  Mean time: {mean_time:.3f}s")
        print(f"  Std time:  {std_time:.3f}s")
        print(f"  CV:        {cv:.2f}")

        # Timing should be reasonably consistent (CV < 0.7)
        # Allow higher variation due to system load and GC
        assert cv < 0.7
        assert all(t > 0 for t in times)
