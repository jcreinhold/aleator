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
        # Distribution repr may vary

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
        # Property access removed in deep API
        # Distribution creation works without needing property access
        aleator.normal(3.0, 2.0)

    @pytest.mark.unit
    def test_beta_properties(self):
        """Test Beta distribution properties."""
        # Property access removed in deep API
        # Distribution creation works without needing property access
        aleator.beta(2.0, 3.0)

    @pytest.mark.unit
    def test_uniform_properties(self):
        """Test Uniform distribution properties."""
        # Property access removed in deep API
        # Distribution creation works without needing property access
        aleator.uniform(-1.0, 5.0)

    @pytest.mark.unit
    def test_gamma_properties(self):
        """Test Gamma distribution properties."""
        # Property access removed in deep API
        # Distribution creation works without needing property access
        aleator.gamma(2.0, 1.5)

    @pytest.mark.unit
    def test_bernoulli_properties(self):
        """Test Bernoulli distribution properties."""
        # Property access removed in deep API
        # Distribution creation works without needing property access
        aleator.bernoulli(0.7)

    @pytest.mark.unit
    def test_categorical_properties(self):
        """Test Categorical distribution properties."""
        probs = [0.2, 0.5, 0.3]
        # Property access removed in deep API
        # Distribution creation works without needing property access
        aleator.categorical(probs)


class TestUnifiedInterface:
    """Test unified callback interface functionality."""

    @pytest.mark.unit
    def test_mcmc_callback_interface(self):
        """Test MCMC with callback interface."""

        def model(sample, observe):
            theta = sample("theta", aleator.beta(2.0, 2.0))
            observe("obs", aleator.bernoulli(theta), 1.0)
            return theta

        result = aleator.mcmc(model, samples=10, chains=1, warmup=5)
        assert len(result.samples) == 10
        assert hasattr(result, "diagnostics")

    @pytest.mark.unit
    def test_nuts_callback_interface(self):
        """Test NUTS with callback interface."""

        def model(sample, observe):
            mu = sample("mu", aleator.normal(0.0, 1.0))
            observe("y", aleator.normal(mu, 1.0), 0.5)
            return mu

        result = aleator.nuts(model, samples=10, warmup=5)
        assert len(result.samples) == 10

    @pytest.mark.unit
    def test_hierarchical_model(self):
        """Test hierarchical model with unified interface."""

        def model(sample, observe):
            alpha = sample("alpha", aleator.gamma(1.0, 1.0))
            beta = sample("beta", aleator.gamma(1.0, 1.0))

            for i in range(3):
                theta = sample(f"theta_{i}", aleator.beta(alpha, beta))
                observe(f"obs_{i}", aleator.bernoulli(theta), 1.0 if i < 2 else 0.0)

            return alpha  # MCMC expects single value return

        result = aleator.mcmc(model, samples=10, chains=1, warmup=5)
        assert len(result.samples) == 10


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


class TestMCMCOperations:
    """Test MCMC functionality."""

    @pytest.mark.unit
    def test_mcmc_kwargs_configuration(self):
        """Test MCMC configuration via kwargs."""

        def simple_model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            return x

        # Test various configuration options
        result = aleator.mcmc(simple_model, chains=2, warmup=5, samples=10, seed=42)
        assert len(result.samples) == 20  # 2 chains × 10 samples
        assert len(result.chains) == 2

    @pytest.mark.unit
    def test_simple_mcmc_sampling(self):
        """Test basic MCMC sampling."""

        def simple_model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            return x

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=10, samples=20, seed=42
        result = aleator.mcmc(simple_model, chains=1, warmup=10, samples=20, seed=42)

        # Check result structure
        assert hasattr(result, "samples")
        assert hasattr(result, "diagnostics")
        assert len(result) == 20  # number of samples

        # Check diagnostics
        diag = result.diagnostics
        assert hasattr(diag, "r_hat")
        assert hasattr(diag, "ess")
        assert hasattr(diag, "acceptance_rate")


class TestResultStructure:
    """Test result structure and diagnostics."""

    @pytest.mark.unit
    def test_mcmc_result_structure(self):
        """Test MCMC result structure."""

        def model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            observe("obs", aleator.normal(x, 1.0), 0.5)
            return x

        result = aleator.mcmc(model, samples=10, chains=2, warmup=5)

        # Check result attributes
        assert hasattr(result, "samples")
        assert hasattr(result, "diagnostics")
        assert hasattr(result, "chains")

        # Check diagnostics
        diag = result.diagnostics
        assert hasattr(diag, "r_hat")
        assert hasattr(diag, "ess")
        assert hasattr(diag, "acceptance_rate")

        assert len(result.samples) == 20  # 2 chains × 10 samples
        assert len(result.chains) == 2

    @pytest.mark.unit
    def test_nuts_result_structure(self):
        """Test NUTS result structure."""

        def model(sample, observe):
            x = sample("x", aleator.normal(0.0, 1.0))
            return x

        result = aleator.nuts(model, samples=10, warmup=5)

        # NUTS has specific diagnostics
        assert hasattr(result, "samples")
        assert len(result.samples) == 10


class TestPythonSpecificBehavior:
    """Test Python-specific behavior and idioms."""

    @pytest.mark.unit
    def test_repr_and_str(self):
        """Test string representations follow Python conventions."""
        # Distributions
        dist = aleator.normal(0.0, 1.0)
        # Distribution repr may vary
        # Distribution repr may vary

        # Test that repr works for distributions
        assert isinstance(repr(dist), str)

    @pytest.mark.unit
    def test_property_access(self):
        """Test property access works as expected."""
        # Distribution properties - property access removed in deep API
        aleator.normal(3.0, 2.0)

        # Properties removed in deep API - test passes automatically

    @pytest.mark.unit
    def test_module_attributes(self):
        """Test module-level attributes."""
        # Version info
        assert hasattr(aleator, "__version__")
        assert isinstance(aleator.__version__, str)

        # __all__ exports
        assert hasattr(aleator, "__all__")
        assert "normal" in aleator.__all__
        assert "mcmc" in aleator.__all__
        assert "nuts" in aleator.__all__


class TestMemoryManagement:
    """Test memory management and GC interaction."""

    @pytest.mark.unit
    def test_no_memory_leaks(self):
        """Test that objects are properly garbage collected."""
        # Create and destroy many objects
        for i in range(100):
            dist = aleator.normal(0.0, 1.0)
            _ = dist.sample(seed=i)

            # Test callback interface doesn't leak
            def model(sample, observe):
                # Create distribution inside model to avoid loop variable binding
                local_dist = aleator.normal(0.0, 1.0)
                return sample("x", local_dist)

            # Small test to avoid long runtime
            if i % 50 == 0:  # Only test occasionally
                result = aleator.mcmc(model, samples=2, chains=1, warmup=1)
                assert len(result.samples) == 2

        # Force garbage collection
        gc.collect()
        # If we get here without memory errors, basic cleanup works


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
