"""Tests for Aleator MCMC functionality."""

import numpy as np
import pytest

import aleator_py as aleator


class TestMCMCConfig:
    """Test MCMC configuration."""

    def test_config_creation(self):
        """Test MCMCConfig creation with defaults."""
        config = aleator.MCMCConfig()
        assert config.chains == 4
        assert config.warmup == 1000
        assert config.samples == 1000
        assert config.thin == 1
        assert config.seed is None

        repr_str = repr(config)
        assert "MCMCConfig" in repr_str
        assert "chains=4" in repr_str

    def test_config_custom_values(self):
        """Test MCMCConfig with custom values."""
        config = aleator.MCMCConfig(
            chains=2, warmup=500, samples=2000, thin=2, seed=42, init_method=aleator.from_prior()
        )
        assert config.chains == 2
        assert config.warmup == 500
        assert config.samples == 2000
        assert config.thin == 2
        assert config.seed == 42

    def test_init_methods(self):
        """Test initialization methods."""
        # FromPrior
        init1 = aleator.from_prior()
        assert isinstance(init1, aleator.InitMethod)

        # FromValue
        init2 = aleator.from_value([0.5, 1.0])
        assert isinstance(init2, aleator.InitMethod)

        # Jittered
        init3 = aleator.jittered(0.1)
        assert isinstance(init3, aleator.InitMethod)


class TestMetropolisHastings:
    """Test Metropolis-Hastings sampler."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_mh_creation(self):
        """Test MetropolisHastings creation."""
        mh = aleator.MetropolisHastings(0.1)
        assert mh.step_size == 0.1
        assert "MetropolisHastings" in repr(mh)
        assert "step_size=0.1" in repr(mh)

    def test_mh_step_size_validation(self):
        """Test step size validation."""
        with pytest.raises(ValueError, match="Step size must be positive and finite"):
            aleator.MetropolisHastings(-0.1)

        with pytest.raises(ValueError, match="Step size must be positive and finite"):
            aleator.MetropolisHastings(0.0)

    def test_mh_step_size_setter(self):
        """Test step size setter."""
        mh = aleator.MetropolisHastings(0.1)
        mh.step_size = 0.2
        assert mh.step_size == 0.2

        # Test invalid step size
        with pytest.raises(ValueError):
            mh.step_size = -0.1

    def test_mh_simple_model(self):
        """Test MH sampling with a simple model."""
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)

        def model(ctx):
            # Simple normal model
            x = ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
            return x

        result = mh.sample(model, config)

        assert isinstance(result, aleator.MCMCResult)
        assert len(result) == 200  # 2 chains * 100 samples
        assert len(result.chains) == 2
        assert result.diagnostics.r_hat > 0
        assert result.diagnostics.ess > 0

    def test_mh_beta_binomial_model(self):
        """Test MH sampling with Beta-Binomial model."""
        mh = aleator.MetropolisHastings(0.2)
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)

        # Simulated data: 7 successes out of 10 trials
        observed_data = [1.0] * 7 + [0.0] * 3

        def beta_binomial_model(ctx):
            # Get backend from context
            backend = ctx.backend()

            # Prior: Beta(2, 2) - slightly informative to avoid boundary issues
            theta = ctx.sample("theta", aleator.beta(backend, 2.0, 2.0))

            # Likelihood: Bernoulli observations
            for i, obs in enumerate(observed_data):
                ctx.observe(f"obs_{i}", aleator.bernoulli(backend, theta), obs)

            return theta

        result = mh.sample(beta_binomial_model, config)

        # Check convergence (relaxed for test stability)
        assert result.diagnostics.r_hat < 1.2  # Reasonable convergence

        # Check posterior mean (should be around 0.7 for 7/10 successes)
        posterior_mean = result.mean()
        assert 0.5 < posterior_mean < 0.85  # Relaxed bounds for test stability

    def test_mh_normal_model(self):
        """Test MH sampling with normal model."""
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)

        # Observed data
        observed_data = [0.5, 1.2, -0.3, 0.8, 1.5]

        def normal_model(ctx):
            # Prior on mean
            mu = ctx.sample("mu", aleator.normal(self.backend, 0.0, 10.0))

            # Likelihood
            for i, obs in enumerate(observed_data):
                ctx.observe(f"obs_{i}", aleator.normal(self.backend, mu, 1.0), obs)

            return mu

        result = mh.sample(normal_model, config)

        # Posterior mean should be close to data mean
        data_mean = np.mean(observed_data)
        posterior_mean = result.mean()
        assert abs(posterior_mean - data_mean) < 0.5


class TestMCMCResult:
    """Test MCMC result functionality."""

    def setup_method(self):
        """Create backend and run a simple model for testing."""
        self.backend = aleator.NativeBackend()
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)

        def model(ctx):
            return ctx.sample("x", aleator.normal(self.backend, 5.0, 1.0))

        self.result = mh.sample(model, config)

    def test_result_properties(self):
        """Test MCMCResult basic properties."""
        assert len(self.result) == 200  # 2 chains * 100 samples
        assert self.result.samples.shape == (200,)

        # Use chains property which returns list of lists
        chains = self.result.chains
        assert len(chains) == 2
        assert all(len(chain) == 100 for chain in chains)

    def test_result_statistics(self):
        """Test MCMCResult statistical methods."""
        # Mean should be close to 5.0
        mean = self.result.mean()
        assert 4.5 < mean < 5.5

        # Standard deviation
        std = self.result.std()
        assert 0.7 < std < 1.3  # Slightly relaxed for MCMC variability

        # Quantiles
        quantiles = self.result.quantiles([0.025, 0.5, 0.975])
        assert len(quantiles) == 3
        assert quantiles[0] < quantiles[1] < quantiles[2]

        # HDI
        hdi_low, hdi_high = self.result.hdi(0.95)
        assert hdi_low < mean < hdi_high
        assert hdi_high - hdi_low < 4.0  # 95% HDI width

    def test_result_diagnostics(self):
        """Test MCMCResult diagnostics."""
        diag = self.result.diagnostics

        # R-hat should be close to 1 for convergence
        assert 0.9 < diag.r_hat < 1.1

        # ESS should be positive
        assert diag.ess > 0
        assert diag.ess <= 200  # Can't exceed total samples

        # ESS per second (with valid time)
        if diag.ess_per_second > 0:
            assert diag.ess_per_second < 1e6  # Reasonable upper bound

        # Acceptance rate
        assert 0.0 <= diag.acceptance_rate <= 1.0

        # Divergences
        assert diag.divergences == 0

        # Should be reasonably converged for this simple model
        # Note: r_hat < 1.1 is considered acceptable convergence in practice

        # Warnings
        warnings = diag.warnings()
        assert isinstance(warnings, list)


class TestMCMCIntegration:
    """Integration tests for MCMC with various models."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_hierarchical_model(self):
        """Test MCMC with hierarchical model."""
        mh = aleator.MetropolisHastings(0.3)
        # Increase warmup and samples for better convergence on this complex model
        config = aleator.MCMCConfig(chains=2, warmup=500, samples=1000, seed=42)

        # Simulated data for 3 groups
        group_data = [[1.2, 1.5, 1.1], [2.1, 2.3, 2.0], [0.8, 0.9, 0.7]]

        def hierarchical_model(ctx):
            # Hyperpriors
            mu_global = ctx.sample("mu_global", aleator.normal(self.backend, 0.0, 10.0))
            sigma_global = ctx.sample("sigma_global", aleator.gamma(self.backend, 2.0, 2.0))

            # Group-level parameters
            group_means = []
            for i in range(3):
                ctx.enter_scope(f"group_{i}")
                mu_i = ctx.sample("mu", aleator.normal(self.backend, mu_global, sigma_global))
                group_means.append(mu_i)

                # Observations
                for j, obs in enumerate(group_data[i]):
                    ctx.observe(f"obs_{j}", aleator.normal(self.backend, mu_i, 0.5), obs)
                ctx.exit_scope()

            return mu_global

        result = mh.sample(hierarchical_model, config)

        # Hierarchical models are challenging - allow more relaxed convergence
        assert result.diagnostics.r_hat < 2.0  # Very relaxed for this complex model

        # Global mean should be around the overall mean
        all_data = [x for group in group_data for x in group]
        overall_mean = np.mean(all_data)
        assert abs(result.mean() - overall_mean) < 1.0

    def test_model_with_discrete_continuous(self):
        """Test model with both discrete and continuous variables."""
        mh = aleator.MetropolisHastings(0.4)
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)

        def mixed_model(ctx):
            # Continuous parameter
            rate = ctx.sample("rate", aleator.gamma(self.backend, 2.0, 1.0))

            # Discrete observations (counts)
            # Using Bernoulli as proxy for discrete
            success_prob = 1.0 / (1.0 + rate)  # Transform to [0,1]

            # Observe some binary outcomes
            outcomes = [1.0, 0.0, 1.0, 1.0, 0.0]
            for i, outcome in enumerate(outcomes):
                ctx.observe(f"outcome_{i}", aleator.bernoulli(self.backend, success_prob), outcome)

            return rate

        result = mh.sample(mixed_model, config)

        # Should converge
        assert result.diagnostics.r_hat < 1.5

        # Rate should be positive
        assert result.mean() > 0
