"""Performance benchmarks for aleator-py."""

import time

import pytest

import aleator


@pytest.mark.benchmark
@pytest.mark.slow
class TestPerformanceBenchmarks:
    """Performance benchmarks for NUTS and other samplers."""

    @pytest.mark.skip(reason="NUTS API not yet available through Python bindings")
    def test_nuts_jit_compilation_speedup(self):
        """Test that JIT compilation provides significant speedup."""

        def model(sample, observe):
            # Simple hierarchical model
            mu = sample("mu", aleator.normal(0.0, 10.0))
            tau = sample("tau", aleator.gamma(2.0, 2.0))

            # Multiple observations
            data = [1.2, 2.3, 1.8, 2.1, 1.9, 2.0, 2.2, 1.7]
            for i, y in enumerate(data):
                theta_i = sample(f"theta_{i}", aleator.normal(mu, tau))
                observe(f"y_{i}", aleator.normal(theta_i, 1.0), y)

            return mu

        nuts = aleator.NUTS(model, num_params=10)  # mu, tau, and 8 theta parameters

        # First run - includes JIT compilation
        start = time.time()
        results1 = nuts.sample(warmup=100, samples=200)
        first_time = time.time() - start

        # Second run - uses compiled code
        start = time.time()
        results2 = nuts.sample(warmup=100, samples=200)
        second_time = time.time() - start

        # Verify JIT provides speedup
        speedup = first_time / second_time
        assert speedup > 1.5, f"JIT speedup too low: {speedup:.2f}x (expected >1.5x)"

        # Verify results are valid
        assert len(results1.samples) == 200
        assert len(results2.samples) == 200
        assert results1.mean_accept_prob > 0.5
        assert results2.mean_accept_prob > 0.5

    @pytest.mark.parametrize("num_samples", [100, 500, 1000])
    def test_mcmc_scaling(self, num_samples):
        """Test MCMC performance scaling with number of samples."""

        def simple_model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            observe("y", aleator.normal(x, 1.0), 2.0)
            return x

        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=1, warmup=50, samples=num_samples, seed=42)

        start = time.time()
        result = sampler.sample(simple_model, config)
        elapsed = time.time() - start

        # Verify performance is reasonable
        samples_per_second = num_samples / elapsed
        assert samples_per_second > 100, f"Too slow: {samples_per_second:.1f} samples/sec"

        # Verify results
        assert len(result.samples) == num_samples

    def test_memory_usage(self, memory_profiler):
        """Test memory usage stays reasonable during sampling."""

        def model(sample, observe):
            # Model with many parameters
            params = []
            for i in range(20):
                p = sample(f"param_{i}", aleator.normal(0.0, 1.0))
                params.append(p)
            return params[0]

        sampler = aleator.MetropolisHastings(step_size=0.1)
        config = aleator.MCMCConfig(chains=2, warmup=100, samples=500, seed=42)

        memory_profiler.start()
        result = sampler.sample(model, config)
        peak_memory_mb = memory_profiler.get_peak_memory()
        memory_profiler.stop()

        # Verify memory usage is reasonable
        assert peak_memory_mb < 100, f"Memory usage too high: {peak_memory_mb:.1f} MB"

        # Verify results (2 chains × 500 samples = 1000 total)
        assert len(result.samples) == 1000  # 2 chains × 500 samples
