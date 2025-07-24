"""Tests for Aleator HMC functionality."""

import numpy as np
import pytest

import aleator_py as aleator


class TestBurnBackendAvailability:
    """Test burn backend availability detection."""

    def test_burn_backend_availability_check(self):
        """Test that we can check burn backend availability."""
        # This should always work, returning True or False
        available = aleator.is_burn_backend_available()
        assert isinstance(available, bool)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="HMC requires burn-backend")
class TestHMCConfig:
    """Test HMC configuration."""

    def test_config_creation_defaults(self):
        """Test HMCConfig creation with defaults."""
        config = aleator.HMCConfig()
        assert config.step_size == 0.1
        assert config.num_leapfrog_steps == 10
        assert config.adapt_mass_matrix is True
        assert config.adapt_step_size is True
        assert config.target_accept_rate == 0.65
        assert config.max_energy_divergence == 1000.0

        repr_str = repr(config)
        assert "HMCConfig" in repr_str
        assert "step_size=0.1" in repr_str

    def test_config_custom_values(self):
        """Test HMCConfig with custom values."""
        config = aleator.HMCConfig(
            step_size=0.05,
            num_leapfrog_steps=20,
            adapt_mass_matrix=False,
            adapt_step_size=False,
            target_accept_rate=0.8,
            max_energy_divergence=500.0,
        )
        assert config.step_size == 0.05
        assert config.num_leapfrog_steps == 20
        assert config.adapt_mass_matrix is False
        assert config.adapt_step_size is False
        assert config.target_accept_rate == 0.8
        assert config.max_energy_divergence == 500.0

    def test_config_validation(self):
        """Test HMCConfig parameter validation."""
        # Invalid step size
        with pytest.raises(ValueError, match="Step size must be positive"):
            aleator.HMCConfig(step_size=-0.1)

        with pytest.raises(ValueError, match="Step size must be positive"):
            aleator.HMCConfig(step_size=0.0)

        # Invalid num_leapfrog_steps
        with pytest.raises(ValueError, match="Number of leapfrog steps must be at least 1"):
            aleator.HMCConfig(num_leapfrog_steps=0)

        # Invalid target_accept_rate
        with pytest.raises(ValueError, match="Target acceptance rate must be in"):
            aleator.HMCConfig(target_accept_rate=0.0)

        with pytest.raises(ValueError, match="Target acceptance rate must be in"):
            aleator.HMCConfig(target_accept_rate=1.0)

    def test_config_setters(self):
        """Test HMCConfig property setters."""
        config = aleator.HMCConfig()

        # Valid updates
        config.step_size = 0.2
        assert config.step_size == 0.2

        config.num_leapfrog_steps = 15
        assert config.num_leapfrog_steps == 15

        config.adapt_mass_matrix = False
        assert config.adapt_mass_matrix is False

        # Invalid updates
        with pytest.raises(ValueError):
            config.step_size = -0.1

        with pytest.raises(ValueError):
            config.num_leapfrog_steps = 0


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="HMC requires burn-backend")
class TestHMCSampler:
    """Test HMC sampler."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_hmc_creation(self):
        """Test HMC sampler creation."""
        # Default config
        hmc = aleator.HMC()
        assert "HMC" in repr(hmc)

        # Custom config
        config = aleator.HMCConfig(step_size=0.05)
        hmc = aleator.HMC(config)
        assert hmc.config.step_size == 0.05

    def test_hmc_simple_normal(self):
        """Test HMC sampling with simple normal model."""
        hmc = aleator.HMC(aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=10))
        config = aleator.MCMCConfig(chains=2, warmup=50, samples=100, seed=42)

        def model(ctx):
            # Simple standard normal
            x = ctx.sample("x", aleator.normal(ctx.backend(), 0.0, 1.0))
            return x

        result = hmc.sample(model, config)

        assert isinstance(result, aleator.MCMCResult)
        assert len(result) == 200  # 2 chains * 100 samples
        assert len(result.chains) == 2

        # Check samples are reasonable (around 0 with std ~1)
        samples = np.array(result.samples)
        assert -4 < samples.mean() < 4
        assert 0.5 < samples.std() < 2.0

    def test_hmc_constrained_beta(self):
        """Test HMC with constrained distribution (Beta)."""
        hmc = aleator.HMC(aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=10, adapt_step_size=False))
        config = aleator.MCMCConfig(chains=1, warmup=100, samples=200, seed=42)

        def beta_model(ctx):
            # Sample from Beta(2, 5)
            theta = ctx.sample("theta", aleator.beta(ctx.backend(), 2.0, 5.0))
            return theta

        result = hmc.sample(beta_model, config)

        # Check all samples are in [0, 1]
        samples = result.samples
        assert all(0.0 <= s <= 1.0 for s in samples), "Beta samples must be in [0, 1]"

        # Check mean is reasonable (theoretical mean = 2/(2+5) ≈ 0.286)
        mean = np.mean(samples)
        assert 0.2 < mean < 0.4, f"Mean {mean} outside expected range"

    def test_hmc_hierarchical_model(self):
        """Test HMC with a simple hierarchical model."""
        hmc = aleator.HMC()
        config = aleator.MCMCConfig(chains=2, warmup=100, samples=200, seed=123)

        # Simulated data
        observed_data = [1.2, 0.8, 1.5, 0.9, 1.1]

        def hierarchical_model(ctx):
            backend = ctx.backend()

            # Hyperprior on group mean
            group_mean = ctx.sample("group_mean", aleator.normal(backend, 0.0, 10.0))

            # Hyperprior on group std (using Gamma for positivity)
            group_std = ctx.sample("group_std", aleator.gamma(backend, 2.0, 2.0))

            # Individual effects
            effects = []
            for i in range(len(observed_data)):
                effect = ctx.sample(f"effect_{i}", aleator.normal(backend, group_mean, group_std))
                effects.append(effect)

                # Likelihood
                ctx.observe(f"obs_{i}", aleator.normal(backend, effect, 0.1), observed_data[i])

            return group_mean

        result = hmc.sample(hierarchical_model, config)

        # Check convergence
        assert result.diagnostics.r_hat < 1.1
        assert result.diagnostics.ess > 50

        # Group mean should be around the data mean
        data_mean = np.mean(observed_data)
        posterior_mean = result.mean()
        assert abs(posterior_mean - data_mean) < 0.5


class TestHMCWithoutBurnBackend:
    """Test HMC behavior when burn-backend is not available."""
    
    def test_always_available_function(self):
        """Test that availability check always works."""
        # This should always work regardless of backend
        available = aleator.is_burn_backend_available()
        assert isinstance(available, bool)

    @pytest.mark.skipif(aleator.is_burn_backend_available(), reason="Test for when burn backend is not available")
    def test_hmc_not_available_error(self):
        """Test that HMC class is not available when burn-backend is not available."""
        # HMC should not exist as an attribute when burn-backend is disabled
        assert not hasattr(aleator, 'HMC')

    @pytest.mark.skipif(aleator.is_burn_backend_available(), reason="Test for when burn backend is not available")
    def test_hmc_config_without_backend(self):
        """Test that HMCConfig is not available when burn-backend is not available."""
        # HMCConfig should not exist as an attribute when burn-backend is disabled
        assert not hasattr(aleator, 'HMCConfig')
