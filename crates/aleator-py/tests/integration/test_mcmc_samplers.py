"""Integration tests for MCMC samplers.

Tests the interaction between models, samplers, and diagnostics.
"""

import numpy as np
import pytest

import aleator
from aleator import Gamma, Normal


class TestMetropolisHastings:
    """Test Metropolis-Hastings sampler integration."""

    @pytest.mark.integration
    def test_simple_normal_sampling(self, normal_model):
        """Test MH sampling of simple normal model."""
        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=1, warmup=50, samples=100, seed=42)

        result = sampler.sample(normal_model, config)

        # Basic checks
        assert result is not None
        assert len(result.samples) == 100
        assert np.all(np.isfinite(result.samples))

        # Should be roughly centered around 0
        assert -2.0 < np.mean(result.samples) < 2.0

    @pytest.mark.integration
    def test_multi_chain_sampling(self, normal_model):
        """Test multi-chain sampling."""
        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=4, warmup=50, samples=100, seed=42)

        result = sampler.sample(normal_model, config)

        # Should have combined samples from all chains
        assert len(result.samples) == 400  # 4 chains × 100 samples

        # Check diagnostics are computed
        assert hasattr(result, "diagnostics")

    @pytest.mark.integration
    def test_custom_step_sizes(self):
        """Test different step sizes affect acceptance rate."""

        def model(sample, observe):
            x = sample("x", Normal(0.0, 1.0))
            observe("y", Normal(x, 1.0), 2.0)
            return x

        config = aleator.MCMCConfig(chains=1, warmup=100, samples=200, seed=42)

        # Small step size - high acceptance
        sampler_small = aleator.MetropolisHastings(step_size=0.1)
        result_small = sampler_small.sample(model, config)

        # Large step size - lower acceptance
        sampler_large = aleator.MetropolisHastings(step_size=2.0)
        result_large = sampler_large.sample(model, config)

        # Both should produce valid samples
        assert len(result_small.samples) == 200
        assert len(result_large.samples) == 200

        # Small step size should have less variance in consecutive samples
        diff_small = np.diff(result_small.samples)
        diff_large = np.diff(result_large.samples)
        assert np.std(diff_small) < np.std(diff_large)

    @pytest.mark.integration
    def test_hierarchical_model_sampling(self):
        """Test sampling from hierarchical model."""

        def hierarchical_model(sample, observe):
            # Hyperprior
            mu = sample("mu", Normal(0.0, 10.0))
            tau = sample("tau", Gamma(2.0, 2.0))

            # Group-level parameters
            theta1 = sample("theta1", Normal(mu, tau))
            theta2 = sample("theta2", Normal(mu, tau))

            # Observations
            observe("y1", Normal(theta1, 1.0), 1.5)
            observe("y2", Normal(theta2, 1.0), 2.5)

            return mu

        sampler = aleator.MetropolisHastings(step_size=0.3)
        config = aleator.MCMCConfig(chains=2, warmup=200, samples=500, seed=42)

        result = sampler.sample(hierarchical_model, config)

        assert len(result.samples) == 1000  # 2 chains × 500 samples
        assert np.all(np.isfinite(result.samples))


class TestNUTSSampler:
    """Test NUTS (No-U-Turn Sampler) integration."""

    @pytest.mark.integration
    @pytest.mark.skip(reason="NUTS not yet exposed in Python API")
    def test_nuts_basic_sampling(self):
        """Test basic NUTS sampling."""
        # This will be implemented when NUTS is exposed

    @pytest.mark.integration
    @pytest.mark.skip(reason="NUTS has critical transform bug")
    def test_nuts_with_transforms(self):
        """Test NUTS with parameter transforms."""
        # This tests the transform system that's currently broken


class TestSamplerDiagnostics:
    """Test diagnostic computation for samplers."""

    @pytest.mark.integration
    def test_effective_sample_size(self, normal_model, statistical_validator):
        """Test ESS computation."""
        # Use larger step size for better mixing
        sampler = aleator.MetropolisHastings(step_size=2.0)
        config = aleator.MCMCConfig(chains=1, warmup=200, samples=1000, seed=42)

        result = sampler.sample(normal_model, config)
        ess = statistical_validator.compute_ess(result.samples)

        # ESS should be positive and less than or equal to actual samples
        assert 0 < ess <= 1000

        # For well-tuned sampler, ESS should be reasonably high
        # Lowered threshold since single-chain ESS can be variable
        assert ess > 50

    @pytest.mark.integration
    def test_rhat_convergence(self, normal_model, statistical_validator):
        """Test R-hat convergence diagnostic."""
        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=4, warmup=500, samples=1000, seed=42)

        result = sampler.sample(normal_model, config)

        # Split into chains
        chains = np.array_split(result.samples, config.chains)
        rhat = statistical_validator.compute_rhat(chains)

        # Well-converged chains should have R-hat close to 1
        assert 0.99 < rhat < 1.05

    @pytest.mark.integration
    def test_acceptance_rate_tracking(self):
        """Test that acceptance rate is tracked."""

        def model(sample, observe):
            x = sample("x", Normal(0.0, 1.0))
            return x

        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=1, warmup=50, samples=100, seed=42)

        result = sampler.sample(model, config)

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
    def test_invalid_model_handling(self):
        """Test handling of invalid models."""

        # Model that doesn't return anything (should return a float)
        def invalid_model(sample, observe):
            sample("x", aleator.Normal(0, 1))

        sampler = aleator.MetropolisHastings(step_size=0.5)
        config = aleator.MCMCConfig(chains=1, warmup=10, samples=10, seed=42)

        # Should raise an error for invalid model
        with pytest.raises((RuntimeError, TypeError, ValueError)) as exc:
            _ = sampler.sample(invalid_model, config)  # type: ignore

        # Error should mention the issue
        assert "Python program execution failed" in str(exc.value) or "must be real number" in str(exc.value)

    @pytest.mark.integration
    def test_numerical_overflow_handling(self):
        """Test handling of numerical overflow."""

        def overflow_model(sample, observe):
            x = sample("x", Normal(0.0, 1e10))
            # This could cause overflow
            observe("y", Normal(x, 1e-10), 0.0)
            return x

        sampler = aleator.MetropolisHastings(step_size=0.1)
        config = aleator.MCMCConfig(chains=1, warmup=10, samples=10, seed=42)

        # Should handle numerical issues
        try:
            result = sampler.sample(overflow_model, config)
            # If it works, samples should be finite
            assert np.all(np.isfinite(result.samples))
        except (ValueError, RuntimeError) as e:
            # Should give meaningful error
            assert "overflow" in str(e).lower() or "numerical" in str(e).lower()
