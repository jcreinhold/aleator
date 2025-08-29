"""Core Python-Rust binding tests.

Tests for the scalar-first Python bindings focusing on:
- Distribution creation and sampling
- Context operations
- MCMC functionality
- Type safety and error handling
"""

import gc

import pytest

import aleator


class TestDistributionBasics:
    """Test basic distribution operations."""

    @pytest.mark.unit
    def test_normal_distribution(self):
        """Test Normal distribution creation and operations."""
        dist = aleator.normal(0.0, 1.0)
        assert "Normal" in repr(dist)

        # Sampling
        sample = dist.sample()
        assert isinstance(sample, float)

        # Seeded sampling
        sample1 = dist.sample(seed=42)
        sample2 = dist.sample(seed=42)
        assert sample1 == sample2  # Deterministic with same seed

        # Log probability
        log_prob = dist.log_prob(0.0)
        assert isinstance(log_prob, float)
        assert log_prob < 0  # Log probability should be negative

    @pytest.mark.unit
    def test_beta_distribution(self):
        """Test Beta distribution."""
        dist = aleator.beta(2.0, 3.0)
        sample = dist.sample(seed=42)
        assert 0.0 <= sample <= 1.0  # Beta samples are in [0, 1]

        log_prob = dist.log_prob(0.5)
        assert isinstance(log_prob, float)

    @pytest.mark.unit
    def test_uniform_distribution(self):
        """Test Uniform distribution."""
        dist = aleator.uniform(0.0, 10.0)
        sample = dist.sample(seed=42)
        assert 0.0 <= sample < 10.0  # Uniform samples in [low, high)

    @pytest.mark.unit
    def test_gamma_distribution(self):
        """Test Gamma distribution."""
        dist = aleator.gamma(2.0, 1.0)
        sample = dist.sample(seed=42)
        assert sample >= 0.0  # Gamma samples are positive

    @pytest.mark.unit
    def test_bernoulli_distribution(self):
        """Test Bernoulli distribution."""
        dist = aleator.bernoulli(0.7)
        sample = dist.sample(seed=42)
        assert sample in [0.0, 1.0]  # Bernoulli returns 0 or 1

    @pytest.mark.unit
    def test_categorical_distribution(self):
        """Test Categorical distribution."""
        dist = aleator.categorical([0.2, 0.5, 0.3])
        sample = dist.sample(seed=42)
        assert sample in [0.0, 1.0, 2.0]  # Category indices


class TestDistributionProperties:
    """Test distribution property access."""

    @pytest.mark.unit
    def test_normal_properties(self):
        """Test Normal distribution properties."""
        dist = aleator.Normal(3.0, 2.0)
        assert dist.mean == 3.0
        assert dist.std == 2.0

    @pytest.mark.unit
    def test_beta_properties(self):
        """Test Beta distribution properties."""
        dist = aleator.Beta(2.0, 3.0)
        assert dist.alpha == 2.0
        assert dist.beta == 3.0

    @pytest.mark.unit
    def test_uniform_properties(self):
        """Test Uniform distribution properties."""
        dist = aleator.Uniform(-1.0, 5.0)
        assert dist.low == -1.0
        assert dist.high == 5.0

    @pytest.mark.unit
    def test_gamma_properties(self):
        """Test Gamma distribution properties."""
        dist = aleator.Gamma(2.0, 1.5)
        assert dist.shape == 2.0
        assert dist.rate == 1.5

    @pytest.mark.unit
    def test_bernoulli_properties(self):
        """Test Bernoulli distribution properties."""
        dist = aleator.Bernoulli(0.7)
        assert dist.p == 0.7

    @pytest.mark.unit
    def test_categorical_properties(self):
        """Test Categorical distribution properties."""
        probs = [0.2, 0.5, 0.3]
        dist = aleator.Categorical(probs)
        assert dist.probs == probs


class TestContextOperations:
    """Test Context functionality."""

    @pytest.mark.unit
    def test_context_creation(self):
        """Test Context creation and basic usage."""
        ctx = aleator.Context()
        assert "Context" in repr(ctx)

    @pytest.mark.unit
    def test_context_sampling(self):
        """Test sampling with Context."""
        ctx = aleator.Context()
        dist = aleator.normal(0.0, 1.0)

        value = ctx.sample("x", dist)
        assert isinstance(value, float)

        # Check trace
        trace = ctx.get_trace()
        assert len(trace) == 1

    @pytest.mark.unit
    def test_context_observation(self):
        """Test observations with Context."""
        ctx = aleator.Context()
        dist = aleator.normal(0.0, 1.0)

        ctx.observe("obs", dist, 1.0)

        trace = ctx.get_trace()
        # Note: MCMC-optimized trace stores only parameters, not observations
        # Observations contribute to log_prob but aren't stored as sites for performance
        assert len(trace) == 0  # No parameters sampled, only observation recorded
        assert trace.total_log_prob < 0  # Observations contribute to log probability

    @pytest.mark.unit
    def test_context_hierarchical_scopes(self):
        """Test hierarchical scoping."""
        ctx = aleator.Context()

        ctx.enter_scope("group1")
        ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.exit_scope()

        ctx.enter_scope("group2")
        ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.exit_scope()

        trace = ctx.get_trace()
        assert len(trace) == 2

        # Clear and test again
        ctx.reset()
        assert len(ctx.get_trace()) == 0

    @pytest.mark.unit
    def test_scope_context_manager(self):
        """Test scope context manager."""
        ctx = aleator.Context()

        with aleator.scope(ctx, "test_scope"):
            ctx.sample("x", aleator.normal(0.0, 1.0))

        trace = ctx.get_trace()
        sites = trace.sites()
        assert len(sites) == 1
        assert "test_scope" in sites[0].address


class TestErrorHandling:
    """Test Python exception handling."""

    @pytest.mark.unit
    def test_distribution_parameter_validation(self):
        """Test distribution parameter validation."""
        # Normal - negative std
        with pytest.raises(ValueError, match="must be positive"):
            aleator.normal(0.0, -1.0)

        # Beta - invalid parameters
        with pytest.raises(ValueError, match="must be positive"):
            aleator.beta(-1.0, 2.0)

        with pytest.raises(ValueError, match="must be positive"):
            aleator.beta(2.0, 0.0)

        # Bernoulli - probability out of range
        with pytest.raises(ValueError, match="must be in"):
            aleator.bernoulli(-0.1)

        with pytest.raises(ValueError, match="must be in"):
            aleator.bernoulli(1.1)

    @pytest.mark.unit
    def test_categorical_validation(self):
        """Test Categorical distribution validation."""
        # Empty probabilities
        with pytest.raises(ValueError):
            aleator.categorical([])

        # Negative probabilities
        with pytest.raises(ValueError):
            aleator.categorical([0.5, -0.2, 0.7])

    @pytest.mark.unit
    def test_mcmc_parameter_validation(self):
        """Test MCMC parameter validation."""
        # Invalid step size
        with pytest.raises(ValueError, match="must be positive"):
            aleator.MetropolisHastings(-0.1)

        with pytest.raises(ValueError, match="must be positive"):
            aleator.MetropolisHastings(0.0)


class TestMCMCOperations:
    """Test MCMC functionality."""

    @pytest.mark.unit
    def test_mcmc_config_creation(self):
        """Test MCMCConfig creation and properties."""
        config = aleator.MCMCConfig()
        assert config.chains >= 1
        assert config.warmup >= 0
        assert config.samples >= 1

        # Custom configuration
        config = aleator.MCMCConfig(chains=2, warmup=100, samples=500, seed=42)
        assert config.chains == 2
        assert config.warmup == 100
        assert config.samples == 500
        assert config.seed == 42

    @pytest.mark.unit
    def test_metropolis_hastings_creation(self):
        """Test MetropolisHastings sampler creation."""
        # Standard sampler
        sampler = aleator.MetropolisHastings(step_size=0.1)
        assert sampler.step_size == 0.1
        assert not sampler.is_adaptive

        # Adaptive sampler
        adaptive_sampler = aleator.MetropolisHastings(step_size=0.1, adaptive=True)
        assert adaptive_sampler.step_size == 0.1
        assert adaptive_sampler.is_adaptive

        # Auto-tuned sampler
        auto_sampler = aleator.MetropolisHastings.adaptive()
        assert auto_sampler.step_size == 0.0  # Sentinel for auto-tuned
        assert auto_sampler.is_adaptive

    @pytest.mark.unit
    def test_simple_mcmc_sampling(self):
        """Test basic MCMC sampling."""

        def simple_model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            return x

        sampler = aleator.MetropolisHastings(step_size=0.1)
        config = aleator.MCMCConfig(chains=1, warmup=10, samples=20, seed=42)
        result = sampler.sample(simple_model, config)

        # Check result structure
        assert hasattr(result, "samples")
        assert hasattr(result, "diagnostics")
        assert len(result) == 20  # number of samples

        # Check diagnostics
        diag = result.diagnostics
        assert hasattr(diag, "r_hat")
        assert hasattr(diag, "ess")
        assert hasattr(diag, "acceptance_rate")

    @pytest.mark.unit
    def test_init_methods(self):
        """Test initialization methods."""
        # FromPrior
        init1 = aleator.from_prior()
        assert isinstance(init1, aleator.FromPrior)

        # FromValue - expects a list of values
        init2 = aleator.from_value([1.0, 2.0, 3.0])
        assert isinstance(init2, aleator.FromValue)

        # Jittered - expects scale parameter only
        init3 = aleator.jittered(scale=0.1)
        assert isinstance(init3, aleator.Jittered)


class TestExecutionTrace:
    """Test execution trace functionality."""

    @pytest.mark.unit
    def test_trace_basic_operations(self):
        """Test basic trace operations."""
        ctx = aleator.Context()

        # Sample and observe
        ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.observe("y", aleator.normal(0.0, 1.0), 1.5)

        trace = ctx.get_trace()
        # Note: MCMC-optimized trace stores only parameters, not observations for performance
        # Only the sampled parameter 'x' is stored, observation 'y' contributes to log_prob only
        assert len(trace) == 1  # Only parameters stored, observations contribute to log_prob

        # Check sites
        sites = trace.sites()
        # Only sampled parameters appear as sites, not observations
        assert len(sites) == 1  # Only parameters stored as sites

        # Check site properties
        for site in sites:
            assert hasattr(site, "address")
            assert hasattr(site, "value")
            assert hasattr(site, "log_prob")
            assert hasattr(site, "is_observed")

    @pytest.mark.unit
    def test_trace_log_prob(self):
        """Test trace log probability calculation."""
        ctx = aleator.Context()
        ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.observe("y", aleator.normal(0.0, 1.0), 0.0)

        trace = ctx.get_trace()
        total_log_prob = trace.total_log_prob
        assert isinstance(total_log_prob, float)


class TestPythonSpecificBehavior:
    """Test Python-specific behavior and idioms."""

    @pytest.mark.unit
    def test_repr_and_str(self):
        """Test string representations follow Python conventions."""
        # Distributions
        dist = aleator.Normal(0.0, 1.0)
        assert "Normal" in repr(dist)
        assert "mean=0" in repr(dist)

        # Context
        ctx = aleator.Context()
        assert "Context" in repr(ctx)

        # MCMC Config
        config = aleator.MCMCConfig()
        repr_str = repr(config)
        assert "MCMCConfig" in repr_str

    @pytest.mark.unit
    def test_property_access(self):
        """Test property access works as expected."""
        # Distribution properties
        dist = aleator.Normal(3.0, 2.0)
        assert dist.mean == 3.0
        assert dist.std == 2.0

        # MCMC properties (immutable by design)
        sampler = aleator.MetropolisHastings(step_size=0.1)
        assert sampler.step_size == 0.1
        assert not sampler.is_adaptive

        # Test that properties are read-only (frozen class)
        with pytest.raises(AttributeError, match="attribute 'step_size' of .* objects is not writable"):
            sampler.step_size = 0.2

    @pytest.mark.unit
    def test_module_attributes(self):
        """Test module-level attributes."""
        # Version info
        assert hasattr(aleator, "__version__")
        assert isinstance(aleator.__version__, str)

        # __all__ exports
        assert hasattr(aleator, "__all__")
        assert "Normal" in aleator.__all__
        assert "Context" in aleator.__all__
        assert "MetropolisHastings" in aleator.__all__


class TestMemoryManagement:
    """Test memory management and GC interaction."""

    @pytest.mark.unit
    def test_no_memory_leaks(self):
        """Test that objects are properly garbage collected."""
        # Create and destroy many objects
        for i in range(100):
            dist = aleator.normal(0.0, 1.0)
            _ = dist.sample(seed=i)

            ctx = aleator.Context()
            ctx.sample("x", dist)

        # Force garbage collection
        gc.collect()
        # If we get here without memory errors, basic cleanup works


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
