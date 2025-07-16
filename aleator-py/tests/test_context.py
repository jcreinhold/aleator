"""Tests for Aleator Context API."""

import numpy as np
import pytest

import aleator_py as aleator


class TestContext:
    """Test Context functionality."""

    def test_context_creation(self):
        """Test Context creation with and without seed."""
        ctx1 = aleator.Context()
        assert repr(ctx1) == "Context()"
        
        ctx2 = aleator.Context(seed=42)
        assert repr(ctx2) == "Context()"

    def test_context_sampling(self):
        """Test sampling from distributions in context."""
        ctx = aleator.Context(seed=42)
        
        # Sample from various distributions
        x = ctx.sample("x", aleator.normal(0.0, 1.0))
        assert isinstance(x, float)
        
        y = ctx.sample("y", aleator.beta(2.0, 2.0))
        assert 0.0 <= y <= 1.0
        
        z = ctx.sample("z", aleator.uniform(0.0, 10.0))
        assert 0.0 <= z <= 10.0

    def test_context_observation(self):
        """Test observation in context."""
        ctx = aleator.Context()
        
        # Observe values
        ctx.observe("obs1", aleator.normal(0.0, 1.0), 0.5)
        ctx.observe("obs2", aleator.beta(2.0, 2.0), 0.7)
        
        # Get trace to verify observations
        trace = ctx.trace()
        assert len(trace) == 2
        
        sites = trace.sites()
        assert all(site.is_observed for site in sites)
        assert sites[0].address == "obs1"
        assert sites[0].value == 0.5
        assert sites[1].address == "obs2"
        assert sites[1].value == 0.7

    def test_context_batch_operations(self):
        """Test batch sampling and observation."""
        ctx = aleator.Context(seed=42)
        
        # Batch sampling
        names = ["x1", "x2", "x3"]
        samples = ctx.sample_batch(names, aleator.normal(0.0, 1.0))
        assert samples.shape == (3,)
        assert isinstance(samples, np.ndarray)
        
        # Batch observation
        obs_names = ["obs1", "obs2", "obs3"]
        obs_values = np.array([0.1, 0.2, 0.3])
        ctx.observe_batch(obs_names, aleator.normal(0.0, 1.0), obs_values)
        
        # Verify in trace
        trace = ctx.trace()
        assert len(trace) == 6  # 3 samples + 3 observations

    def test_context_unsupported_distribution(self):
        """Test error handling for unsupported distributions."""
        ctx = aleator.Context()
        
        # Mock unsupported distribution
        class UnsupportedDist:
            pass
        
        with pytest.raises(TypeError, match="Unsupported distribution type"):
            ctx.sample("x", UnsupportedDist())

    def test_batch_length_mismatch(self):
        """Test error handling for batch length mismatch."""
        ctx = aleator.Context()
        
        names = ["obs1", "obs2"]
        values = np.array([0.1, 0.2, 0.3])  # Length mismatch
        
        with pytest.raises(ValueError, match="must have the same length"):
            ctx.observe_batch(names, aleator.normal(0.0, 1.0), values)


class TestExecutionTrace:
    """Test ExecutionTrace functionality."""

    def test_trace_creation(self):
        """Test trace creation and access."""
        ctx = aleator.Context()
        
        # Sample and observe
        ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.observe("y", aleator.normal(0.0, 1.0), 1.5)
        
        trace = ctx.trace()
        assert len(trace) == 2
        assert isinstance(repr(trace), str)
        assert "ExecutionTrace" in repr(trace)
        assert "total_log_prob=" in repr(trace)

    def test_trace_sites(self):
        """Test accessing trace sites."""
        ctx = aleator.Context(seed=42)
        
        x = ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.observe("y", aleator.normal(x, 1.0), 0.5)
        
        trace = ctx.trace()
        sites = trace.sites()
        
        assert len(sites) == 2
        assert sites[0].address == "x"
        assert not sites[0].is_observed
        assert sites[1].address == "y"
        assert sites[1].is_observed
        assert sites[1].value == 0.5

    def test_trace_get_site(self):
        """Test getting specific sites from trace."""
        ctx = aleator.Context()
        
        ctx.sample("x", aleator.normal(0.0, 1.0))
        ctx.sample("y", aleator.beta(2.0, 2.0))
        
        trace = ctx.trace()
        
        x_site = trace.get_site("x")
        assert x_site is not None
        assert x_site.address == "x"
        
        missing_site = trace.get_site("z")
        assert missing_site is None

    def test_trace_total_log_prob(self):
        """Test total log probability calculation."""
        ctx = aleator.Context(seed=42)
        
        # Create a simple model
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        ctx.observe("obs", aleator.normal(mu, 1.0), 0.5)
        
        trace = ctx.trace()
        total_log_prob = trace.total_log_prob()
        
        assert isinstance(total_log_prob, float)
        assert np.isfinite(total_log_prob)
        assert total_log_prob < 0  # Log probabilities are negative


class TestTraceSite:
    """Test TraceSite functionality."""

    def test_trace_site_properties(self):
        """Test TraceSite properties."""
        ctx = aleator.Context()
        
        value = ctx.sample("test", aleator.normal(5.0, 2.0))
        trace = ctx.trace()
        site = trace.sites()[0]
        
        assert site.address == "test"
        assert site.value == value
        assert isinstance(site.log_prob, float)
        assert not site.is_observed
        
        # Test repr
        repr_str = repr(site)
        assert "TraceSite" in repr_str
        assert "address='test'" in repr_str
        assert "observed=False" in repr_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])