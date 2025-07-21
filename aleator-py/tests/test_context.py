"""Tests for Aleator Context API."""

import numpy as np
import pytest

import aleator_py as aleator


class TestContext:
    """Test Context functionality."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_context_creation(self):
        """Test Context creation with and without seed."""
        ctx1 = aleator.Context(self.backend)
        assert ctx1.backend is not None

        ctx2 = aleator.Context(self.backend, seed=42)
        assert ctx2.backend is not None

    def test_context_sampling(self):
        """Test sampling from distributions in context."""
        ctx = aleator.Context(self.backend, seed=42)

        # Sample from various distributions
        x = ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
        assert isinstance(x, float)

        y = ctx.sample("y", aleator.beta(self.backend, 2.0, 2.0))
        assert 0.0 <= y <= 1.0

        z = ctx.sample("z", aleator.uniform(self.backend, 0.0, 10.0))
        assert 0.0 <= z <= 10.0

    def test_context_observation(self):
        """Test observation in context."""
        ctx = aleator.Context(self.backend)

        # Observe values
        ctx.observe("obs1", aleator.normal(self.backend, 0.0, 1.0), 0.5)
        ctx.observe("obs2", aleator.beta(self.backend, 2.0, 2.0), 0.7)

        # Get trace to verify observations
        trace = ctx.trace()
        assert len(trace) == 2

        sites = trace.sites()
        assert all(site.is_observed for site in sites)

        # Convert to dict for deterministic access
        sites_by_addr = {site.address: site for site in sites}
        assert "obs1" in sites_by_addr
        assert sites_by_addr["obs1"].value == 0.5
        assert "obs2" in sites_by_addr
        assert sites_by_addr["obs2"].value == 0.7

    def test_context_batch_operations(self):
        """Test batch sampling and observation."""
        ctx = aleator.Context(self.backend, seed=42)

        # Batch sampling
        names = ["x1", "x2", "x3"]
        samples = ctx.sample_batch(names, aleator.normal(self.backend, 0.0, 1.0))
        assert samples.shape == (3,)
        assert isinstance(samples, np.ndarray)

        # Batch observation
        obs_names = ["obs1", "obs2", "obs3"]
        obs_values = np.array([0.1, 0.2, 0.3])
        ctx.observe_batch(obs_names, aleator.normal(self.backend, 0.0, 1.0), obs_values)

        # Verify in trace
        trace = ctx.trace()
        assert len(trace) == 6  # 3 samples + 3 observations

    def test_context_unsupported_distribution(self):
        """Test error handling for unsupported distributions."""
        ctx = aleator.Context(self.backend)

        # Mock unsupported distribution
        class UnsupportedDist:
            pass

        with pytest.raises(TypeError, match="Unsupported distribution type"):
            ctx.sample("x", UnsupportedDist())

    def test_batch_length_mismatch(self):
        """Test error handling for batch length mismatch."""
        ctx = aleator.Context(self.backend)

        names = ["obs1", "obs2"]
        values = np.array([0.1, 0.2, 0.3])  # Length mismatch

        with pytest.raises(ValueError, match="must have the same length"):
            ctx.observe_batch(names, aleator.normal(self.backend, 0.0, 1.0), values)

    def test_context_hierarchical_scopes(self):
        """Test hierarchical scopes."""
        ctx = aleator.Context(self.backend)

        # Sample at root
        ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))

        # Enter scope and sample
        ctx.enter_scope("group1")
        ctx.sample("y", aleator.beta(self.backend, 2.0, 2.0))
        ctx.exit_scope()

        # Use scope context manager
        with aleator.scope(ctx, "group2"):
            ctx.sample("z", aleator.uniform(self.backend, 0.0, 1.0))

        # Check trace addresses
        trace = ctx.trace()
        sites = trace.sites()
        assert len(sites) == 3

        # Sites are returned from a HashMap, so order is non-deterministic
        addresses = {site.address for site in sites}
        assert addresses == {"x", "group1/y", "group2/z"}

    def test_context_clear_trace(self):
        """Test clearing the trace."""
        ctx = aleator.Context(self.backend)

        # Add some samples
        ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
        ctx.sample("y", aleator.beta(self.backend, 2.0, 2.0))

        trace = ctx.trace()
        assert len(trace) == 2

        # Clear and verify
        ctx.clear_trace()
        trace = ctx.trace()
        assert len(trace) == 0


class TestExecutionTrace:
    """Test ExecutionTrace functionality."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_trace_creation(self):
        """Test trace creation and access."""
        ctx = aleator.Context(self.backend)

        # Create a trace with samples and observations
        x = ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
        ctx.observe("obs", aleator.normal(self.backend, x, 1.0), 0.5)

        trace = ctx.trace()
        assert len(trace) == 2

    def test_trace_sites(self):
        """Test trace site properties."""
        ctx = aleator.Context(self.backend, seed=42)

        # Sample and observe
        ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
        ctx.observe("obs", aleator.normal(self.backend, 0.0, 1.0), 0.5)

        trace = ctx.trace()
        sites = trace.sites()

        # Convert to dict for deterministic access
        sites_by_addr = {site.address: site for site in sites}

        # Check sample site
        assert "x" in sites_by_addr
        assert not sites_by_addr["x"].is_observed
        assert isinstance(sites_by_addr["x"].value, float)
        assert isinstance(sites_by_addr["x"].log_prob, float)

        # Check observation site
        assert "obs" in sites_by_addr
        assert sites_by_addr["obs"].is_observed
        assert sites_by_addr["obs"].value == 0.5

    def test_trace_total_log_prob(self):
        """Test total log probability calculation."""
        ctx = aleator.Context(self.backend, seed=42)

        # Create a simple model
        x = ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
        ctx.observe("obs", aleator.normal(self.backend, x, 1.0), 0.5)

        trace = ctx.trace()
        total_log_prob = trace.total_log_prob()
        assert isinstance(total_log_prob, float)
        assert np.isfinite(total_log_prob)

    def test_trace_get_site(self):
        """Test getting specific sites from trace."""
        ctx = aleator.Context(self.backend)

        # Create trace
        ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
        ctx.sample("y", aleator.beta(self.backend, 2.0, 2.0))

        trace = ctx.trace()

        # Get specific sites
        x_site = trace.get_site("x")
        assert x_site is not None
        assert x_site.address == "x"

        y_site = trace.get_site("y")
        assert y_site is not None
        assert y_site.address == "y"

        # Non-existent site
        z_site = trace.get_site("z")
        assert z_site is None


class TestScopeManager:
    """Test scope manager functionality."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_scope_manager(self):
        """Test scope manager context."""
        ctx = aleator.Context(self.backend)

        # Sample outside scope
        ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))

        # Use scope manager
        with aleator.scope(ctx, "nested"):
            ctx.sample("y", aleator.beta(self.backend, 2.0, 2.0))

            # Nested scope
            with aleator.scope(ctx, "deeper"):
                ctx.sample("z", aleator.uniform(self.backend, 0.0, 1.0))

        # Check addresses
        trace = ctx.trace()
        sites = trace.sites()
        addresses = {site.address for site in sites}
        assert addresses == {"x", "nested/y", "nested/deeper/z"}

    def test_scope_exception_handling(self):
        """Test scope manager handles exceptions properly."""
        ctx = aleator.Context(self.backend)

        try:
            with aleator.scope(ctx, "test"):
                ctx.sample("x", aleator.normal(self.backend, 0.0, 1.0))
                raise ValueError("Test exception")
        except ValueError:
            pass

        # Scope should be exited even with exception
        # Next sample should not be in the scope
        ctx.sample("y", aleator.beta(self.backend, 2.0, 2.0))

        trace = ctx.trace()
        sites = trace.sites()
        addresses = {site.address for site in sites}
        assert "test/x" in addresses
        assert "y" in addresses
        assert "test/y" not in addresses  # Not "test/y"
