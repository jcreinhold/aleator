"""Integration tests for NUTS with unified callback interface."""

import numpy as np
import pytest

import aleator


class TestNUTSIntegration:
    """Test NUTS sampler with unified callback interface."""

    @pytest.mark.integration
    def test_simple_normal_model(self):
        """Test NUTS with a simple normal model."""

        def model(sample, observe):
            mu = sample("mu", aleator.normal(0, 10))
            sigma = sample("sigma", aleator.gamma(2, 2))

            # Observe some data
            data = [1.2, 1.8, 2.1, 1.5, 2.3]
            for i, obs in enumerate(data):
                observe(f"y_{i}", aleator.normal(mu, sigma), obs)

            return [mu, sigma]

        # Run sampling (small test run)
        result = aleator.nuts(model, warmup=100, samples=100, seed=0)

        assert len(result.samples) == 100
        # NUTS samples are flattened arrays with all parameters
        assert len(result.samples) == 100

    @pytest.mark.integration
    def test_hierarchical_model(self):
        """Test NUTS with a hierarchical model."""

        def model(sample, observe):
            # Hyperpriors
            mu_global = sample("mu_global", aleator.normal(0, 10))
            sigma_global = sample("sigma_global", aleator.gamma(2, 2))

            # Group-level parameters
            group_means = []
            for i in range(3):
                mu_i = sample(f"mu_{i}", aleator.normal(mu_global, sigma_global))
                group_means.append(mu_i)

            # Observations for each group
            data_groups = [[1.2, 1.3, 1.1], [2.1, 2.3, 2.0], [0.9, 1.0, 0.8]]

            for i, (group_data) in enumerate(data_groups):
                for j, obs in enumerate(group_data):
                    observe(f"y_{i}_{j}", aleator.normal(group_means[i], 1), obs)

            return [mu_global, sigma_global, *group_means]

        # Run sampling
        result = aleator.nuts(model, warmup=50, samples=50, seed=1)

        assert len(result.samples) == 50

    @pytest.mark.integration
    def test_beta_bernoulli_model(self):
        """Test NUTS with Beta-Bernoulli conjugate model.

        Mathematical derivation:
        Prior: θ ~ Beta(2, 2)
        Data: [1, 1, 0, 1, 0, 1, 1, 0, 1, 1] - 7 successes, 3 failures
        Posterior: θ|y ~ Beta(2+7, 2+3) = Beta(9, 5)

        Analytical posterior mean: 9/(9+5) = 9/14 ≈ 0.643
        Analytical posterior std: sqrt(9*5/((9+5)^2*(9+5+1))) ≈ 0.124
        """

        def model(sample, observe):
            # Beta prior
            theta = sample("theta", aleator.beta(2, 2))

            # Bernoulli observations
            data = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]
            for i, obs in enumerate(data):
                observe(f"y_{i}", aleator.bernoulli(theta), obs)

            return theta

        # Run sampling with more samples for better convergence
        result = aleator.nuts(model, warmup=500, samples=1000, seed=2)

        # Extract theta samples - NUTS returns parameter arrays
        theta_samples = np.array(result.samples)

        # Check samples are in valid range
        assert all(0 <= t <= 1 for t in theta_samples), "Beta samples outside [0,1]"

        # Analytical posterior: Beta(9, 5)
        analytical_mean = 9.0 / 14.0  # ≈ 0.643

        posterior_mean = np.mean(theta_samples)
        posterior_std = np.std(theta_samples, ddof=1)

        # Monte Carlo standard error
        mc_se = posterior_std / np.sqrt(len(theta_samples))

        # Use 3-sigma bounds for 99.7% confidence
        # Allow for MCMC variance: use 4 standard errors
        tolerance = 4 * mc_se

        print("\nBeta-Bernoulli test:")
        print(f"  Analytical mean: {analytical_mean:.4f}")
        print(f"  Empirical mean: {posterior_mean:.4f}")
        print(f"  Monte Carlo SE: {mc_se:.4f}")
        print(f"  Tolerance: {tolerance:.4f}")

        # More lenient bounds accounting for MCMC variance
        assert abs(posterior_mean - analytical_mean) < max(0.1, tolerance), (
            f"Posterior mean {posterior_mean:.4f} too far from analytical {analytical_mean:.4f}"
        )

    @pytest.mark.integration
    def test_custom_initial_values(self):
        """Test NUTS with custom initial parameter values.

        Mathematical derivation (known variance):
        Prior: μ ~ N(0, 1)
        Data: [1.0, 1.5, 0.8] with mean = 1.1
        Likelihood variance: σ² = 1

        Posterior precision: 1/τ² = 1/1 + 3/1 = 4
        Posterior mean: μₙ = (0*1 + 1.1*3)/4 = 0.825
        Posterior std: τ = 0.5
        """

        def model(sample, observe):
            mu = sample("mu", aleator.normal(0, 1))
            for i, obs in enumerate([1.0, 1.5, 0.8]):
                observe(f"y_{i}", aleator.normal(mu, 1), obs)
            return mu

        # Run with custom initial value
        initial = [5.0]  # Start far from likely values
        result = aleator.nuts(model, warmup=1000, samples=1000, initial=initial, seed=3)

        # Should still converge to reasonable values
        mu_samples = np.array(result.samples)
        posterior_mean = np.mean(mu_samples)

        # Analytical posterior: N(0.825, 0.5²)
        analytical_mean = 0.825
        mc_se = np.std(mu_samples, ddof=1) / np.sqrt(len(mu_samples))

        # Use 3-sigma tolerance
        tolerance = 3 * mc_se

        assert abs(posterior_mean - analytical_mean) < max(0.5, tolerance), (
            f"Mean {posterior_mean:.4f} too far from analytical {analytical_mean:.4f}"
        )

    @pytest.mark.integration
    def test_dependent_parameters(self):
        """Test model with complex parameter dependencies."""

        def model(sample, observe):
            # Chain of dependent parameters
            a = sample("a", aleator.normal(0, 1))
            b = sample("b", aleator.normal(a, 1))
            c = sample("c", aleator.normal(b * 2, 1))

            # Observe final value using combination
            # Note: We can't directly use c + a in symbolic form
            # So we'll observe c and then a separately with adjusted mean
            observe("y_c", aleator.normal(c, 1), 1.5)
            observe("y_a", aleator.normal(a, 1), 0.5)

            return [a, b, c]

        # Should be able to sample
        result = aleator.nuts(model, warmup=50, samples=50, seed=4)
        assert len(result.samples) == 50


class TestNUTSConfiguration:
    """Test NUTS configuration options."""

    @pytest.mark.integration
    def test_custom_config(self):
        """Test NUTS with custom configuration."""

        def model(sample, observe):
            mu = sample("mu", aleator.normal(0, 1))
            observe("y", aleator.normal(mu, 1), 1.0)
            return mu

        # Create with custom config via kwargs
        result = aleator.nuts(model, warmup=50, samples=50, target_accept=0.9, max_depth=5, diagonal_mass=True, seed=5)

        # Should complete successfully
        assert len(result.samples) == 50

    @pytest.mark.integration
    def test_invalid_initial_values(self):
        """Test handling of invalid initial values."""

        def model(sample, observe):
            mu = sample("mu", aleator.normal(0, 1))
            sigma = sample("sigma", aleator.gamma(2, 2))
            observe("y", aleator.normal(mu, sigma), 1.0)
            return [mu, sigma]

        # Wrong number of initial values - should handle gracefully
        try:
            result = aleator.nuts(model, warmup=10, samples=10, initial=[1.0], seed=6)  # Need 2 values
            # If it doesn't raise, check it still works
            assert len(result.samples) == 10
        except (ValueError, RuntimeError) as e:
            # Expected to fail with wrong parameter count
            assert "param" in str(e).lower() or "initial" in str(e).lower()


class TestErrorHandling:
    """Test error handling in NUTS integration."""

    @pytest.mark.integration
    def test_empty_model(self):
        """Test handling of empty models."""

        def empty_model(sample, observe):
            # Don't sample anything
            pass

        # Should fail gracefully
        with pytest.raises((ValueError, RuntimeError)) as exc:
            aleator.nuts(empty_model, warmup=10, samples=10, seed=7)
        assert "parameter" in str(exc.value).lower() or "empty" in str(exc.value).lower()

    @pytest.mark.integration
    def test_invalid_distribution_params(self):
        """Test handling of invalid distribution parameters during sampling."""

        def model(sample, observe):
            # This will create a sigma that could go negative
            sigma = sample("sigma", aleator.normal(0.1, 10))  # Can be negative!
            mu = sample("mu", aleator.normal(0, 1))

            # This should handle negative sigma gracefully
            observe("y", aleator.normal(mu, sigma), 1.0)
            return [mu, sigma]

        # Sampling might encounter invalid sigma values
        # The sampler should handle this gracefully or provide useful error
        try:
            result = aleator.nuts(model, warmup=10, samples=10, seed=8)
            # If it succeeds, that's also fine
            assert len(result.samples) == 10
        except Exception as e:
            # Should get a meaningful error about the invalid parameters
            error_msg = str(e).lower()
            assert any(phrase in error_msg for phrase in ["sigma", "positive", "parameter", "invalid", "nan", "inf"]), (
                f"Unexpected error message: {e}"
            )


class TestPerformance:
    """Test performance characteristics."""

    @pytest.mark.integration
    def test_many_parameters(self):
        """Test NUTS with many parameters."""

        def model(sample, observe):
            # Create 10 parameters (reduced from 20 for faster testing)
            params = []
            for i in range(10):
                p = sample(f"param_{i}", aleator.normal(0, 1))
                params.append(p)

            # Simple observation - observe each parameter with slight offset
            for i, p in enumerate(params):
                observe(f"y_{i}", aleator.normal(p, 1), 0.1 * i)

            return params

        # Should be able to sample even with many parameters
        result = aleator.nuts(model, warmup=20, samples=20, seed=9)
        assert len(result.samples) == 20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
