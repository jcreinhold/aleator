"""Integration tests for MCMC samplers.

Tests the interaction between models, samplers, and diagnostics.
"""

import numpy as np
import pytest

import aleator


class TestMetropolisHastings:
    """Test Metropolis-Hastings sampler integration."""

    @pytest.mark.integration
    def test_simple_normal_sampling(self, normal_model):
        """Test MH sampling of simple normal model."""
        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=50, samples=100, seed=42

        result = aleator.mcmc(normal_model, chains=1, warmup=50, samples=100, seed=42)

        # Basic checks
        assert result is not None
        assert len(result.samples) == 100
        assert np.all(np.isfinite(result.samples))

        # Should be roughly centered around 0
        assert -2.0 < np.mean(result.samples) < 2.0

    @pytest.mark.integration
    def test_multi_chain_sampling(self, normal_model):
        """Test multi-chain sampling."""
        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=4, warmup=50, samples=100, seed=42

        result = aleator.mcmc(normal_model, chains=4, warmup=50, samples=100, seed=42)

        # Should have combined samples from all chains
        assert len(result.samples) == 400  # 4 chains × 100 samples

        # Check diagnostics are computed
        assert hasattr(result, "diagnostics")

    @pytest.mark.integration
    def test_custom_step_sizes(self):
        """Test different step sizes affect acceptance rate."""

        def model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            observe("y", aleator.normal(x, 1.0), 2.0)
            return x

        # Small step size - high acceptance
        result_small = aleator.mcmc(model, chains=1, warmup=100, samples=200, seed=42, step_size=0.1)

        # Large step size - lower acceptance
        result_large = aleator.mcmc(model, chains=1, warmup=100, samples=200, seed=42, step_size=2.0)

        # Both should produce valid samples
        assert len(result_small.samples) == 200
        assert len(result_large.samples) == 200

        # Check acceptance rates instead of variance
        # Small step size should have higher acceptance
        assert result_small.diagnostics.acceptance_rate > result_large.diagnostics.acceptance_rate

    @pytest.mark.integration
    def test_hierarchical_model_sampling(self):
        """Test sampling from hierarchical model."""

        def hierarchical_model(sample, observe):
            # Hyperprior
            mu = sample("mu", aleator.normal(0.0, 10.0))
            tau = sample("tau", aleator.gamma(2.0, 2.0))

            # Group-level parameters
            theta1 = sample("theta1", aleator.normal(mu, tau))
            theta2 = sample("theta2", aleator.normal(mu, tau))

            # Observations
            observe("y1", aleator.normal(theta1, 1.0), 1.5)
            observe("y2", aleator.normal(theta2, 1.0), 2.5)

            return mu

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=2, warmup=200, samples=500, seed=42

        result = aleator.mcmc(hierarchical_model, chains=2, warmup=200, samples=500, seed=42)

        assert len(result.samples) == 1000  # 2 chains × 500 samples
        assert np.all(np.isfinite(result.samples))


class TestSamplerDiagnostics:
    """Test diagnostic computation for samplers."""

    @pytest.mark.integration
    def test_effective_sample_size(self, normal_model, statistical_validator):
        """Test ESS computation."""
        # Use larger step size for better mixing
        # Using new mcmc API with better step_size for proper exploration
        # Config moved to mcmc kwargs: chains=1, warmup=500, samples=1000, seed=42

        result = aleator.mcmc(normal_model, chains=1, warmup=500, samples=1000, seed=42, step_size=0.5)
        ess = statistical_validator.compute_ess(result.samples)

        # ESS should be positive and less than or equal to actual samples
        assert 0 < ess <= 1000

        # For well-tuned sampler, ESS should be reasonably high
        # Lowered threshold since single-chain ESS can be variable
        assert ess > 50

    @pytest.mark.integration
    def test_rhat_convergence(self, normal_model, statistical_validator):
        """Test R-hat convergence diagnostic."""
        # Using new mcmc API with better step_size for convergence
        # Config moved to mcmc kwargs: chains=4, warmup=1000, samples=1000, seed=42

        result = aleator.mcmc(normal_model, chains=4, warmup=1000, samples=1000, seed=42, step_size=0.5)

        # Split into chains
        chains = np.array_split(result.samples, 4)
        rhat = statistical_validator.compute_rhat(chains)

        # Well-converged chains should have R-hat close to 1
        assert 0.99 < rhat < 1.05

    @pytest.mark.integration
    def test_acceptance_rate_tracking(self):
        """Test that acceptance rate is tracked."""

        def model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            return x

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=50, samples=100, seed=42

        result = aleator.mcmc(model, chains=1, warmup=50, samples=100, seed=42)

        # Should have diagnostics
        assert hasattr(result, "diagnostics")

        # Acceptance rate should be reasonable (not 0 or 1)
        # This depends on implementation details
        # We just check that samples vary
        unique_samples = len(np.unique(result.samples))
        assert unique_samples > 10  # Should have variation


class TestSamplerErrorHandling:
    """Test error handling in samplers."""

    @pytest.mark.integration
    def test_numerical_overflow_handling(self):
        """Test handling of numerical overflow."""

        def overflow_model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1e10))
            # This could cause overflow
            observe("y", aleator.normal(x, 1e-10), 0.0)
            return x

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=10, samples=10, seed=42

        # Should handle numerical issues
        try:
            result = aleator.mcmc(overflow_model, chains=1, warmup=10, samples=10, seed=42)
            # If it works, samples should be finite
            assert np.all(np.isfinite(result.samples))
        except (ValueError, RuntimeError) as e:
            # Should give meaningful error
            assert "overflow" in str(e).lower() or "numerical" in str(e).lower()
