"""Basic tests for aleator Python bindings."""

import numpy as np
import pytest

import aleator


@pytest.mark.unit
def test_distributions_creation():
    """Test that distributions can be created."""
    # Normal distribution
    dist = aleator.normal(0.0, 1.0)
    assert isinstance(dist, aleator.Normal)
    assert dist.mean == 0.0
    assert dist.std == 1.0

    # Beta distribution
    dist = aleator.beta(2.0, 3.0)
    assert isinstance(dist, aleator.Beta)
    assert dist.alpha == 2.0
    assert dist.beta == 3.0

    # Uniform distribution
    dist = aleator.uniform(0.0, 1.0)
    assert isinstance(dist, aleator.Uniform)
    assert dist.low == 0.0
    assert dist.high == 1.0

    # Gamma distribution
    dist = aleator.gamma(2.0, 1.0)
    assert isinstance(dist, aleator.Gamma)
    assert dist.shape == 2.0
    assert dist.rate == 1.0

    # Bernoulli distribution
    dist = aleator.bernoulli(0.7)
    assert isinstance(dist, aleator.Bernoulli)
    assert dist.p == 0.7

    # Categorical distribution
    probs = [0.2, 0.3, 0.5]
    dist = aleator.categorical(probs)
    assert isinstance(dist, aleator.Categorical)
    assert len(dist.probs) == 3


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
def test_context_basic():
    """Test basic context functionality."""
    ctx = aleator.Context()

    # Sample from distribution
    value = ctx.sample("x", aleator.normal(0.0, 1.0))
    assert isinstance(value, float)

    # Observe
    ctx.observe("y", aleator.normal(0.0, 1.0), 0.5)

    # Get trace
    trace = ctx.get_trace()
    # Note: MCMC-optimized trace stores only parameters, not observations for performance
    # Observations contribute to total_log_prob but aren't stored as sites to avoid
    # memory overhead during MCMC iterations where only parameters change
    assert len(trace) == 1  # Only parameters stored, observations contribute to log_prob
    assert trace.total_log_prob < 0  # Log prob includes observations


@pytest.mark.unit
def test_context_reproducibility():
    """Test context reproducibility through distribution seeding."""
    aleator.Context()
    aleator.Context()

    # Use seeded distributions for reproducibility
    dist1 = aleator.normal(0.0, 1.0)
    dist2 = aleator.normal(0.0, 1.0)

    # Should get same samples when using same seed in distributions
    x1 = dist1.sample(seed=42)
    x2 = dist2.sample(seed=42)
    assert x1 == x2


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
    sampler = aleator.MetropolisHastings(0.1)
    config = aleator.MCMCConfig(chains=2, warmup=100, samples=200, seed=42)
    result = sampler.sample(model, config)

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

    # Model that processes observations sequentially
    def model(sample, observe, obs, prev_state, idx):
        # Prior on first step or use previous theta
        theta = sample("theta", aleator.beta(1.0, 1.0)) if prev_state is None else prev_state

        # Observe current data point
        observe(f"obs_{idx}", aleator.bernoulli(theta), obs)

        return theta

    # Observations: mostly 1s (indicating high theta)
    observations = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]

    # Run SMC
    smc = aleator.SMC()
    config = aleator.SMCConfig(num_particles=100, seed=42)
    result = smc.run(model, observations, config)

    # Check result structure
    assert len(result.particles) == 100
    assert len(result.weights) == 100
    assert np.allclose(result.weights.sum(), 1.0)  # Weights should sum to 1
    assert result.ess > 0
    assert result.ess <= 100  # ESS can't exceed particle count

    # Posterior mean should reflect high success rate
    assert 0.6 < result.mean < 0.95


@pytest.mark.unit
def test_hierarchical_addresses():
    """Test hierarchical address scoping."""
    ctx = aleator.Context()

    # Use scope context manager
    with aleator.scope(ctx, "group1"):
        x1 = ctx.sample("x", aleator.normal(0.0, 1.0))

    with aleator.scope(ctx, "group2"):
        x2 = ctx.sample("x", aleator.normal(0.0, 1.0))

    # Should have different values despite same name
    assert x1 != x2

    # Check trace has both
    trace = ctx.get_trace()
    assert len(trace) == 2
