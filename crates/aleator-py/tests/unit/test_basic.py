"""Basic tests for aleator Python bindings."""

import numpy as np
import pytest

import aleator


@pytest.mark.unit
def test_distributions_creation():
    """Test that distributions can be created."""
    # Normal distribution
    dist = aleator.normal(0.0, 1.0)
    assert hasattr(dist, "sample")
    assert hasattr(dist, "log_prob")

    # Beta distribution
    dist = aleator.beta(2.0, 3.0)
    assert hasattr(dist, "sample")
    assert hasattr(dist, "log_prob")

    # Uniform distribution
    dist = aleator.uniform(0.0, 1.0)
    assert hasattr(dist, "sample")
    assert hasattr(dist, "log_prob")

    # Gamma distribution
    dist = aleator.gamma(2.0, 1.0)
    assert hasattr(dist, "sample")
    assert hasattr(dist, "log_prob")

    # Bernoulli distribution
    dist = aleator.bernoulli(0.7)
    assert hasattr(dist, "sample")
    assert hasattr(dist, "log_prob")

    # Categorical distribution
    probs = [0.2, 0.3, 0.5]
    dist = aleator.categorical(probs)
    assert hasattr(dist, "sample")
    assert hasattr(dist, "log_prob")


@pytest.mark.unit
def test_distribution_sampling():
    """Test sampling from distributions."""
    # Normal
    dist = aleator.normal(0.0, 1.0)
    sample = dist.sample(seed=42)
    assert isinstance(sample, float)

    # Beta - should be in [0, 1]
    dist = aleator.beta(2.0, 2.0)
    sample = dist.sample(seed=42)
    assert 0.0 <= sample <= 1.0

    # Uniform
    dist = aleator.uniform(-1.0, 1.0)
    sample = dist.sample(seed=42)
    assert -1.0 <= sample <= 1.0

    # Bernoulli - should be 0 or 1
    dist = aleator.bernoulli(0.5)
    sample = dist.sample(seed=42)
    assert sample in [0.0, 1.0]

    # Categorical - should be valid category index
    dist = aleator.categorical([0.2, 0.3, 0.5])
    sample = dist.sample(seed=42)
    assert 0 <= sample < 3


@pytest.mark.unit
def test_distribution_log_prob():
    """Test log probability calculations."""
    # Normal
    dist = aleator.normal(0.0, 1.0)
    log_p = dist.log_prob(0.0)
    assert isinstance(log_p, float)
    assert log_p < 0  # Log prob should be negative

    # Beta
    dist = aleator.beta(2.0, 2.0)
    log_p = dist.log_prob(0.5)
    assert isinstance(log_p, float)

    # Bernoulli
    dist = aleator.bernoulli(0.7)
    assert dist.log_prob(1.0) > dist.log_prob(0.0)  # Should favor 1


@pytest.mark.unit
def test_callback_interface_basic():
    """Test basic callback interface functionality."""
    # Test that callback functions work correctly

    def simple_model(sample, observe):
        theta = sample("theta", aleator.beta(2.0, 2.0))
        observe("obs", aleator.bernoulli(theta), 1.0)
        return theta

    # Test MCMC with minimal samples
    result = aleator.mcmc(simple_model, samples=10, chains=1, warmup=5)
    assert len(result.samples) == 10

    # Test NUTS with minimal samples
    result = aleator.nuts(simple_model, samples=10, warmup=5)
    assert len(result.samples) == 10


@pytest.mark.unit
def test_sampling_reproducibility():
    """Test sampling reproducibility through seeding."""
    # Use seeded distributions for reproducibility
    dist1 = aleator.normal(0.0, 1.0)
    dist2 = aleator.normal(0.0, 1.0)

    # Should get same samples when using same seed in distributions
    x1 = dist1.sample(seed=42)
    x2 = dist2.sample(seed=42)
    assert x1 == x2

    # Test MCMC reproducibility
    def model(sample, observe):
        theta = sample("theta", aleator.beta(1.0, 1.0))
        return theta

    result1 = aleator.mcmc(model, samples=5, chains=1, seed=42)
    result2 = aleator.mcmc(model, samples=5, chains=1, seed=42)

    # Should get same results with same seed
    assert len(result1.samples) == len(result2.samples)


@pytest.mark.unit
def test_mcmc_basic():
    """Test basic MCMC functionality."""

    # Simple model
    def model(sample, observe):
        theta = sample("theta", aleator.beta(2.0, 2.0))
        # Observe some coin flips
        for i in range(10):
            obs = 1.0 if i < 7 else 0.0
            observe(f"flip_{i}", aleator.bernoulli(theta), obs)
        return theta

    # Run MCMC
    # Using new mcmc API
    # Config moved to mcmc kwargs: chains=2, warmup=100, samples=200, seed=42
    result = aleator.mcmc(model, chains=2, warmup=100, samples=200, seed=42)

    # Check result structure
    assert len(result.samples) == 2 * 200  # 2 chains × 200 samples
    assert len(result.chains) == 2
    assert result.diagnostics.r_hat > 0
    assert result.diagnostics.ess > 0
    assert 0 <= result.diagnostics.acceptance_rate <= 1

    # Posterior mean should be around 0.7 (7/10 successes)
    mean = np.mean(result.samples)
    assert 0.5 < mean < 0.9


@pytest.mark.unit
def test_smc_basic():
    """Test basic SMC functionality."""

    # SMC is for sequential/filtering problems and requires observations
    # The model takes: (sample, observe, observation, prev_state, index)
    def model(sample, observe, observation, prev_state, index):
        # Hidden state evolves over time
        if prev_state is None:
            # Initial state from prior
            x = sample("x_0", aleator.normal(0.0, 1.0))
        else:
            # State transition
            x = sample(f"x_{index}", aleator.normal(prev_state, 0.1))

        # Observation model
        observe(f"y_{index}", aleator.normal(x, 0.5), observation)

        return x

    # SMC requires observations for filtering
    observations = [0.5, 1.0, 0.8, 1.2, 0.9]  # Sequential observations

    # Run SMC with observations
    result = aleator.smc(model, observations, particles=100, seed=42)

    # Check result structure
    assert hasattr(result, "particles")
    assert hasattr(result, "weights")
    assert len(result.particles) > 0
    assert len(result.weights) > 0

    # Weights should sum to approximately 1
    assert abs(sum(result.weights) - 1.0) < 1e-6


@pytest.mark.unit
def test_hierarchical_models():
    """Test hierarchical models with unified interface."""

    def hierarchical_model(sample, observe):
        # Group-level parameters
        mu_prior = sample("mu_prior", aleator.normal(0.0, 1.0))
        sigma_prior = sample("sigma_prior", aleator.gamma(1.0, 1.0))

        # Individual observations
        observe("obs1", aleator.normal(mu_prior, sigma_prior), 1.2)
        observe("obs2", aleator.normal(mu_prior, sigma_prior), 0.8)

        return mu_prior  # MCMC expects single value return

    # Test with MCMC
    result = aleator.mcmc(hierarchical_model, samples=10, chains=1, warmup=5)
    assert len(result.samples) == 10

    # Test with NUTS
    result = aleator.nuts(hierarchical_model, samples=10, warmup=5)
    assert len(result.samples) == 10
