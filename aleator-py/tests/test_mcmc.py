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
            chains=2,
            warmup=500,
            samples=2000,
            thin=2,
            seed=42,
            init_method=aleator.from_prior()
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

    def test_mh_creation(self):
        """Test MetropolisHastings creation."""
        mh = aleator.MetropolisHastings(0.1)
        assert mh.step_size == 0.1
        assert "MetropolisHastings" in repr(mh)
        assert "step_size=0.1" in repr(mh)

    def test_mh_step_size_validation(self):
        """Test step size validation."""
        with pytest.raises(ValueError, match="Invalid step size"):
            aleator.MetropolisHastings(-0.1)
        
        with pytest.raises(ValueError, match="Invalid step size"):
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
        config = aleator.MCMCConfig(
            chains=2,
            warmup=100,
            samples=200,
            seed=42
        )
        
        def model(ctx):
            # Simple normal model
            x = ctx.sample("x", aleator.normal(0.0, 1.0))
            return x
        
        result = mh.sample(model, config)
        
        assert isinstance(result, aleator.MCMCResult)
        assert len(result) == 400  # 2 chains * 200 samples
        assert len(result.chains) == 2
        assert result.diagnostics.r_hat > 0
        assert result.diagnostics.ess > 0

    def test_mh_beta_binomial_model(self):
        """Test MH sampling with Beta-Binomial model."""
        mh = aleator.MetropolisHastings(0.1)
        config = aleator.MCMCConfig(
            chains=2,
            warmup=500,
            samples=1000,
            seed=42
        )
        
        # Simulated data: 7 successes out of 10 trials
        observed_data = [1.0] * 7 + [0.0] * 3
        
        def beta_binomial_model(ctx):
            # Prior: Beta(1, 1) = Uniform(0, 1)
            theta = ctx.sample("theta", aleator.beta(1.0, 1.0))
            
            # Likelihood: Bernoulli observations
            for i, obs in enumerate(observed_data):
                ctx.observe(f"obs_{i}", aleator.bernoulli(theta), obs)
            
            return theta
        
        result = mh.sample(beta_binomial_model, config)
        
        # Check convergence
        assert result.diagnostics.is_converged() or result.diagnostics.r_hat < 1.1
        
        # Check posterior mean (should be around 0.67 for Beta(8, 4))
        posterior_mean = result.mean()
        assert 0.5 < posterior_mean < 0.8

    def test_mh_normal_model(self):
        """Test MH sampling with normal model."""
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(
            chains=2,
            warmup=200,
            samples=500,
            seed=42
        )
        
        # Observed data
        observed_data = [0.5, 1.2, -0.3, 0.8, 1.5]
        
        def normal_model(ctx):
            # Prior on mean
            mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
            
            # Likelihood
            for i, obs in enumerate(observed_data):
                ctx.observe(f"obs_{i}", aleator.normal(mu, 1.0), obs)
            
            return mu
        
        result = mh.sample(normal_model, config)
        
        # Posterior mean should be close to data mean
        data_mean = np.mean(observed_data)
        posterior_mean = result.mean()
        assert abs(posterior_mean - data_mean) < 0.5


class TestMCMCResult:
    """Test MCMC result object."""

    def test_result_properties(self):
        """Test MCMCResult properties and methods."""
        # Run a simple model
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(chains=2, warmup=100, samples=200, seed=42)
        
        def model(ctx):
            return ctx.sample("x", aleator.normal(5.0, 2.0))
        
        result = mh.sample(model, config)
        
        # Test basic properties
        assert len(result) == 400  # 2 chains * 200 samples
        assert isinstance(result.samples, np.ndarray)
        assert len(result.chains) == 2
        
        # Test statistical methods
        mean = result.mean()
        assert 4.0 < mean < 6.0  # Should be around 5.0
        
        std = result.std()
        assert 1.5 < std < 2.5  # Should be around 2.0
        
        # Test quantiles
        quantiles = result.quantiles([0.25, 0.5, 0.75])
        assert len(quantiles) == 3
        assert quantiles[0] < quantiles[1] < quantiles[2]
        
        # Test HDI
        hdi_low, hdi_high = result.hdi(0.95)
        assert hdi_low < mean < hdi_high
        assert hdi_high - hdi_low > 0
        
        # Test repr
        repr_str = repr(result)
        assert "MCMCResult" in repr_str
        assert "samples=" in repr_str
        assert "chains=2" in repr_str

    def test_result_hdi_validation(self):
        """Test HDI validation."""
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(chains=1, warmup=10, samples=20, seed=42)
        
        def model(ctx):
            return ctx.sample("x", aleator.normal(0.0, 1.0))
        
        result = mh.sample(model, config)
        
        # Test invalid HDI probabilities
        with pytest.raises(ValueError, match="Probability must be in"):
            result.hdi(0.0)
        
        with pytest.raises(ValueError, match="Probability must be in"):
            result.hdi(1.0)


class TestChainDiagnostics:
    """Test chain diagnostics."""

    def test_diagnostics_properties(self):
        """Test ChainDiagnostics properties."""
        mh = aleator.MetropolisHastings(0.5)
        config = aleator.MCMCConfig(chains=4, warmup=200, samples=500, seed=42)
        
        def model(ctx):
            return ctx.sample("x", aleator.normal(0.0, 1.0))
        
        result = mh.sample(model, config)
        diag = result.diagnostics
        
        # Test properties
        assert diag.r_hat >= 1.0
        assert diag.ess > 0
        assert 0.0 <= diag.acceptance_rate <= 1.0
        assert diag.divergences == 0  # MH doesn't have divergences
        
        # Test methods
        converged = diag.is_converged()
        assert isinstance(converged, bool)
        
        warnings = diag.warnings()
        assert isinstance(warnings, list)
        
        # Test repr
        repr_str = repr(diag)
        assert "ChainDiagnostics" in repr_str
        assert "r_hat=" in repr_str
        assert "ess=" in repr_str

    def test_diagnostics_warnings(self):
        """Test diagnostic warnings."""
        # Create a pathological case with poor mixing
        mh = aleator.MetropolisHastings(0.01)  # Very small step size
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)
        
        def model(ctx):
            return ctx.sample("x", aleator.normal(0.0, 1.0))
        
        result = mh.sample(model, config)
        warnings = result.diagnostics.warnings()
        
        # Should have warnings about poor convergence or low ESS
        assert len(warnings) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])