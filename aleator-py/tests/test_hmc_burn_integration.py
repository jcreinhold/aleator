"""Comprehensive tests for HMC with burn backend integration."""
import pytest
import numpy as np
import aleator


def test_burn_backend_creation():
    """Test that we can create a burn backend."""
    backend = aleator.BurnBackend()
    assert backend.supports_autodiff is True
    assert "Autodiff" in backend.backend_type
    assert str(backend) == "BurnBackend with automatic differentiation"
    assert repr(backend) == "BurnBackend(autodiff=true)"


def test_burn_backend_equality():
    """Test burn backend equality."""
    backend1 = aleator.BurnBackend()
    backend2 = aleator.BurnBackend()
    assert backend1 == backend2


def test_context_with_burn_backend():
    """Test creating a context with burn backend."""
    backend = aleator.BurnBackend()
    ctx = aleator.Context(backend)
    
    # Should return a burn backend
    ctx_backend = ctx.backend
    assert isinstance(ctx_backend, aleator.BurnBackend)
    assert ctx_backend.supports_autodiff is True


def test_distributions_with_burn_backend():
    """Test creating distributions with burn backend."""
    backend = aleator.BurnBackend()
    
    # Test all distribution types
    normal = aleator.normal(backend, 0.0, 1.0)
    beta = aleator.beta(backend, 2.0, 2.0)
    uniform = aleator.uniform(backend, 0.0, 1.0)
    gamma = aleator.gamma(backend, 2.0, 1.0)
    bernoulli = aleator.bernoulli(backend, 0.5)
    categorical = aleator.categorical(backend, [0.3, 0.7])
    
    # All should be created successfully
    assert normal is not None
    assert beta is not None
    assert uniform is not None
    assert gamma is not None
    assert bernoulli is not None
    assert categorical is not None


def test_hmc_config_creation():
    """Test HMC configuration creation and validation."""
    # Default config
    config = aleator.HMCConfig()
    assert config.step_size == 0.1
    assert config.num_leapfrog_steps == 10
    assert config.adapt_mass_matrix is True
    assert config.adapt_step_size is True
    assert config.target_accept_rate == 0.65
    assert config.max_energy_divergence == 1000.0
    
    # Custom config
    config = aleator.HMCConfig(
        step_size=0.05,
        num_leapfrog_steps=20,
        adapt_mass_matrix=False,
        adapt_step_size=False,
        target_accept_rate=0.8,
        max_energy_divergence=500.0
    )
    assert config.step_size == 0.05
    assert config.num_leapfrog_steps == 20
    assert config.adapt_mass_matrix is False
    assert config.adapt_step_size is False
    assert config.target_accept_rate == 0.8
    assert config.max_energy_divergence == 500.0
    
    # Test setters
    config.step_size = 0.2
    assert config.step_size == 0.2
    
    config.num_leapfrog_steps = 30
    assert config.num_leapfrog_steps == 30
    
    config.adapt_mass_matrix = True
    assert config.adapt_mass_matrix is True
    
    # Test repr
    repr_str = repr(config)
    assert "HMCConfig" in repr_str
    assert "step_size=0.2" in repr_str


def test_hmc_config_validation():
    """Test HMC configuration parameter validation."""
    # Invalid step size
    with pytest.raises(ValueError, match="Step size must be positive"):
        aleator.HMCConfig(step_size=0.0)
    
    with pytest.raises(ValueError, match="Step size must be positive"):
        aleator.HMCConfig(step_size=-0.1)
    
    with pytest.raises(ValueError, match="Step size must be positive"):
        config = aleator.HMCConfig()
        config.step_size = 0.0
    
    # Invalid leapfrog steps
    with pytest.raises(ValueError, match="Number of leapfrog steps must be at least 1"):
        aleator.HMCConfig(num_leapfrog_steps=0)
    
    # Invalid target accept rate
    with pytest.raises(ValueError, match="Target acceptance rate must be in"):
        aleator.HMCConfig(target_accept_rate=0.0)
    
    with pytest.raises(ValueError, match="Target acceptance rate must be in"):
        aleator.HMCConfig(target_accept_rate=1.0)
    
    # Invalid max energy divergence
    with pytest.raises(ValueError, match="Maximum energy divergence must be positive"):
        aleator.HMCConfig(max_energy_divergence=0.0)


def test_hmc_sampler_creation():
    """Test creating HMC sampler."""
    config = aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=10)
    
    # Define a simple model
    def model(ctx):
        x = ctx.sample("x", aleator.normal(ctx.backend, 0.0, 1.0))
        return None
    
    hmc = aleator.HMC(model, config)
    assert hmc is not None


def test_hmc_simple_normal_sampling():
    """Test HMC sampling from a simple normal distribution."""
    config = aleator.HMCConfig(
        step_size=0.1,
        num_leapfrog_steps=10,
        adapt_step_size=True,
        adapt_mass_matrix=True
    )
    
    # Simple normal model
    def normal_model(ctx):
        ctx.sample("x", aleator.normal(ctx.backend(), 0.0, 1.0))
    
    hmc = aleator.HMC(normal_model, config)
    
    # Run sampling
    num_samples = 100
    samples = hmc.sample(num_samples, num_warmup=50)
    
    assert isinstance(samples, dict)
    assert "x" in samples
    assert len(samples["x"]) == num_samples
    
    # Check samples are reasonable (should be around mean=0, std=1)
    x_samples = np.array(samples["x"])
    assert np.abs(np.mean(x_samples)) < 0.5  # Mean should be close to 0
    assert 0.5 < np.std(x_samples) < 1.5    # Std should be close to 1


def test_hmc_beta_distribution():
    """Test HMC sampling from a beta distribution."""
    config = aleator.HMCConfig(
        step_size=0.05,
        num_leapfrog_steps=20,
        adapt_step_size=True
    )
    
    # Beta distribution model
    def beta_model(ctx):
        ctx.sample("p", aleator.beta(ctx.backend(), 2.0, 5.0))
    
    hmc = aleator.HMC(beta_model, config)
    
    # Run sampling
    num_samples = 200
    samples = hmc.sample(num_samples, num_warmup=100)
    
    assert "p" in samples
    assert len(samples["p"]) == num_samples
    
    # Beta(2, 5) has mean = 2/(2+5) = 0.286
    p_samples = np.array(samples["p"])
    assert 0.0 <= np.min(p_samples) <= 1.0  # Beta is in [0,1]
    assert 0.0 <= np.max(p_samples) <= 1.0
    assert 0.15 < np.mean(p_samples) < 0.45  # Should be around 0.286


def test_hmc_multiple_parameters():
    """Test HMC with multiple parameters."""
    config = aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=15)
    
    # Multi-parameter model
    def multi_param_model(ctx):
        ctx.sample("mu", aleator.normal(ctx.backend(), 0.0, 1.0))
        ctx.sample("sigma", aleator.gamma(ctx.backend(), 2.0, 2.0))
    
    hmc = aleator.HMC(multi_param_model, config)
    
    # Run sampling
    num_samples = 100
    samples = hmc.sample(num_samples, num_warmup=50)
    
    assert "mu" in samples
    assert "sigma" in samples
    assert len(samples["mu"]) == num_samples
    assert len(samples["sigma"]) == num_samples
    
    # Check sigma is positive (gamma distribution)
    sigma_samples = np.array(samples["sigma"])
    assert np.all(sigma_samples > 0)


def test_hmc_with_observations():
    """Test HMC with observed data."""
    config = aleator.HMCConfig(
        step_size=0.05,
        num_leapfrog_steps=20,
        adapt_step_size=True
    )
    
    # Model with observations
    observed_data = [1.0, 1.0, 0.0, 1.0, 1.0]
    
    def coin_flip_model(ctx):
        # Prior on bias
        p = ctx.sample("bias", aleator.beta(ctx.backend(), 1.0, 1.0))
        
        # Observe coin flips
        for i, outcome in enumerate(observed_data):
            ctx.observe(f"flip_{i}", aleator.bernoulli(ctx.backend(), p), outcome)
    
    hmc = aleator.HMC(coin_flip_model, config)
    
    # Run sampling
    num_samples = 200
    samples = hmc.sample(num_samples, num_warmup=100)
    
    assert "bias" in samples
    assert len(samples["bias"]) == num_samples
    
    # With 4 heads out of 5 flips, posterior should favor higher bias
    bias_samples = np.array(samples["bias"])
    assert 0.5 < np.mean(bias_samples) < 0.9


def test_hmc_hierarchical_model():
    """Test HMC with hierarchical model using scopes."""
    config = aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=10)
    
    def hierarchical_model(ctx):
        # Global parameters
        global_mean = ctx.sample("global_mean", aleator.normal(ctx.backend(), 0.0, 1.0))
        global_std = ctx.sample("global_std", aleator.gamma(ctx.backend(), 2.0, 2.0))
        
        # Group-level parameters
        for group in range(2):
            ctx.enter_scope(f"group_{group}")
            ctx.sample("mean", aleator.normal(ctx.backend(), global_mean, global_std))
            ctx.exit_scope()
    
    hmc = aleator.HMC(hierarchical_model, config)
    
    # Run sampling
    num_samples = 100
    samples = hmc.sample(num_samples, num_warmup=50)
    
    # Check we have all expected parameters
    assert "global_mean" in samples
    assert "global_std" in samples
    assert "group_0/mean" in samples
    assert "group_1/mean" in samples


def test_hmc_sample_validation():
    """Test HMC sample method parameter validation."""
    config = aleator.HMCConfig()
    
    def model(ctx):
        ctx.sample("x", aleator.normal(ctx.backend, 0.0, 1.0))
    
    hmc = aleator.HMC(model, config)
    
    # Invalid number of samples
    with pytest.raises(ValueError, match="Number of samples must be positive"):
        hmc.sample(0)
    
    # Negative values cause OverflowError in PyO3 when converting to unsigned
    with pytest.raises(OverflowError):
        hmc.sample(-10)
    
    # Invalid warmup samples (negative values cause OverflowError)
    with pytest.raises(OverflowError):
        hmc.sample(100, num_warmup=-10)


def test_context_sampling_with_burn():
    """Test that context sampling works with burn backend."""
    backend = aleator.BurnBackend()
    ctx = aleator.Context(backend)
    
    # Sample from various distributions
    x = ctx.sample("x", aleator.normal(backend, 0.0, 1.0))
    assert isinstance(x, float)
    
    p = ctx.sample("p", aleator.beta(backend, 2.0, 2.0))
    assert 0.0 <= p <= 1.0
    
    u = ctx.sample("u", aleator.uniform(backend, -1.0, 1.0))
    assert -1.0 <= u <= 1.0


def test_context_observe_with_burn():
    """Test that context observe works with burn backend."""
    backend = aleator.BurnBackend()
    ctx = aleator.Context(backend)
    
    # Test observe with various distributions
    ctx.observe("x", aleator.normal(backend, 0.0, 1.0), 0.5)
    ctx.observe("p", aleator.beta(backend, 2.0, 2.0), 0.5)
    ctx.observe("coin", aleator.bernoulli(backend, 0.7), 1.0)
    
    # Should not raise any errors


def test_hmc_convergence():
    """Test that HMC converges to correct distribution."""
    config = aleator.HMCConfig(
        step_size=0.1,
        num_leapfrog_steps=20,
        adapt_step_size=True,
        adapt_mass_matrix=True
    )
    
    # For now, test convergence on a simple normal distribution
    # The hardcoded model samples from N(0, 1)
    def normal_model(ctx):
        ctx.sample("x", aleator.normal(ctx.backend(), 0.0, 1.0))
    
    hmc = aleator.HMC(normal_model, config)
    
    # Run longer chain for convergence
    num_samples = 1000
    samples = hmc.sample(num_samples, num_warmup=500)
    
    x_samples = np.array(samples["x"])
    
    # Check convergence to N(0, 1)
    sample_mean = np.mean(x_samples)
    sample_std = np.std(x_samples)
    
    # Should be close to mean=0, std=1
    assert np.abs(sample_mean) < 0.1
    assert np.abs(sample_std - 1.0) < 0.1
    
    # Also test the coin flip model with observations
    def coin_model(ctx):
        # This will use the WithObservations model type
        p = ctx.sample("bias", aleator.beta(ctx.backend(), 1.0, 1.0))
        for i in range(5):
            ctx.observe(f"flip_{i}", aleator.bernoulli(ctx.backend(), p), 1.0 if i != 2 else 0.0)
    
    hmc_coin = aleator.HMC(coin_model, config)
    coin_samples = hmc_coin.sample(500, num_warmup=200)
    
    # With 4 heads out of 5 flips, bias should be around 0.8
    bias_samples = np.array(coin_samples["bias"])
    assert 0.5 < np.mean(bias_samples) < 0.9


if __name__ == "__main__":
    # Run a simple test
    test_burn_backend_creation()
    test_hmc_simple_normal_sampling()
    print("Basic tests passed!")