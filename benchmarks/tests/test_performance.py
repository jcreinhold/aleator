"""Performance and benchmark tests for aleator-py."""

import time
from collections.abc import Callable

import aleator_py
import numpy as np
import pytest


class TestPerformance:
    """Performance benchmarks for aleator-py."""

    @pytest.fixture
    def timer(self) -> Callable[[], float]:
        """High-resolution timer for benchmarking."""
        return time.perf_counter

    def test_normal_sampling_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark Normal distribution sampling performance."""
        dist = aleator_py.Normal(0, 1)
        n_samples = 100_000
        
        # Single sample performance
        start = timer()
        for _ in range(1000):
            dist.sample()
        single_time = timer() - start
        
        # Batch sampling performance
        start = timer()
        samples = dist.sample_n(n_samples)
        batch_time = timer() - start
        
        # Ensure batch sampling is more efficient
        single_equivalent_time = (single_time / 1000) * n_samples
        assert batch_time < single_equivalent_time * 0.5  # At least 2x faster
        
        # Basic performance threshold (should generate at least 1M samples/sec)
        samples_per_sec = n_samples / batch_time
        assert samples_per_sec > 1_000_000

    def test_beta_sampling_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark Beta distribution sampling performance."""
        dist = aleator_py.Beta(2, 3)
        n_samples = 100_000
        
        start = timer()
        samples = dist.sample_n(n_samples)
        elapsed = timer() - start
        
        # Basic performance threshold
        samples_per_sec = n_samples / elapsed
        assert samples_per_sec > 1_000_000

    def test_log_prob_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark log probability computation performance."""
        dist = aleator_py.Normal(0, 1)
        values = np.random.randn(10_000)
        
        # Single log_prob performance
        start = timer()
        for v in values[:100]:
            dist.log_prob(v)
        single_time = timer() - start
        
        # Batch log_prob performance
        start = timer()
        log_probs = dist.log_prob_batch(values)
        batch_time = timer() - start
        
        # Ensure batch computation is more efficient
        single_equivalent_time = (single_time / 100) * len(values)
        assert batch_time < single_equivalent_time * 0.1  # At least 10x faster

    @pytest.mark.slow
    def test_memory_efficiency(self) -> None:
        """Test memory efficiency of large sample generation."""
        import tracemalloc
        
        tracemalloc.start()
        
        dist = aleator_py.Normal(0, 1)
        
        # Get baseline memory
        baseline = tracemalloc.get_traced_memory()[0]
        
        # Generate large sample
        n_samples = 1_000_000
        samples = dist.sample_n(n_samples)
        
        # Check memory usage
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        
        # Memory should be roughly n_samples * 8 bytes (float64) plus overhead
        expected_memory = n_samples * 8
        actual_memory = peak - baseline
        
        # Allow 2x overhead for temporary allocations
        assert actual_memory < expected_memory * 2

    def test_forward_sample_performance(self, timer: Callable[[], float]) -> None:
        """Benchmark forward_sample function performance."""
        normal = aleator_py.Normal(0, 1)
        beta = aleator_py.Beta(2, 2)
        n_samples = 100_000
        
        # Normal distribution
        start = timer()
        samples = aleator_py.forward_sample(normal, n_samples, seed=42)
        normal_time = timer() - start
        
        # Beta distribution
        start = timer()
        samples = aleator_py.forward_sample(beta, n_samples, seed=42)
        beta_time = timer() - start
        
        # Both should achieve good performance
        assert n_samples / normal_time > 1_000_000
        assert n_samples / beta_time > 1_000_000