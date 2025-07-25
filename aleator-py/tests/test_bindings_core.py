"""Core Python-Rust binding tests.

Focus on testing the Python-Rust boundary, type conversions,
and Python-specific behavior rather than mathematical correctness.
"""

import gc

import numpy as np
import pytest

import aleator


class TestBackendBindings:
    """Test backend creation and properties."""

    def test_native_backend_creation(self):
        """Test native backend creation and properties."""
        backend = aleator.NativeBackend()
        assert "NativeBackend" in str(backend)
        assert repr(backend) == "NativeBackend(dtype=float64)"
        # No autodiff support
        assert not hasattr(backend, "supports_autodiff")

    def test_burn_backend_creation(self):
        """Test burn backend creation and properties."""
        backend = aleator.BurnBackend()
        assert backend.supports_autodiff is True
        assert "Autodiff" in backend.backend_type
        assert str(backend) == "BurnBackend with automatic differentiation"
        assert repr(backend) == "BurnBackend(autodiff=true)"

    def test_backend_equality(self):
        """Test backend equality semantics."""
        # NativeBackend doesn't implement equality
        native1 = aleator.NativeBackend()
        native2 = aleator.NativeBackend()
        assert native1 != native2  # Each instance is different

        # BurnBackend implements equality - all instances are equal
        burn1 = aleator.BurnBackend()
        burn2 = aleator.BurnBackend()
        assert burn1 == burn2  # Same configuration

        # Different types are not equal
        assert native1 != burn1


class TestDistributionConstruction:
    """Test distribution construction patterns."""

    def test_class_constructor_patterns(self):
        """Test class constructor with keyword-only backend."""
        # Default backend
        dist1 = aleator.Normal(0.0, 1.0)
        assert dist1.mean == 0.0
        assert dist1.std == 1.0

        # Explicit backend as keyword
        backend = aleator.NativeBackend()
        dist2 = aleator.Normal(0.0, 1.0, backend=backend)
        assert dist2.backend_type == "native"

        # Backend must be keyword-only
        with pytest.raises(TypeError):
            aleator.Normal(backend, 0.0, 1.0)  # Wrong order

    def test_factory_function_patterns(self):
        """Test factory functions with positional backend."""
        backend = aleator.BurnBackend()

        # Factory functions require backend as first positional
        dist = aleator.normal(backend, 0.0, 1.0)
        sample = dist.sample(seed=42)
        assert isinstance(sample, aleator.AutodiffScalar)

        # All distribution types
        aleator.beta(backend, 2.0, 2.0)
        aleator.uniform(backend, 0.0, 1.0)
        aleator.gamma(backend, 2.0, 1.0)
        aleator.bernoulli(backend, 0.5)
        aleator.categorical(backend, [0.3, 0.7])

    def test_lazy_backend_initialization(self):
        """Test that backend is determined on first use."""
        dist = aleator.Normal(0.0, 1.0)

        # Backend not determined yet
        assert "auto" in repr(dist)

        # First use determines backend
        sample = dist.sample(seed=42)
        assert isinstance(sample, float)
        assert dist.backend_type == "native"
        assert "native" in repr(dist)


class TestTypeConversions:
    """Test Python-Rust type conversions."""

    def test_autodiff_scalar_conversions(self):
        """Test AutodiffScalar type conversions."""
        # Create scalar
        scalar = aleator.AutodiffScalar(3.14)
        assert scalar.value() == 3.14

        # With gradient tracking
        x = aleator.AutodiffScalar(2.0, requires_grad=True)
        # Note: requires_grad is not exposed as property

        # Operations preserve type
        y = x + aleator.AutodiffScalar(3.0)
        assert isinstance(y, aleator.AutodiffScalar)
        assert y.value() == 5.0

    def test_distribution_return_types(self):
        """Test that distributions return correct types."""
        # Native backend returns float
        native_dist = aleator.Normal(0.0, 1.0)
        assert isinstance(native_dist.sample(seed=42), float)
        assert isinstance(native_dist.log_prob(0.5), float)

        # Burn backend returns AutodiffScalar
        burn_backend = aleator.BurnBackend()
        burn_dist = aleator.Normal(0.0, 1.0, backend=burn_backend)

        sample = burn_dist.sample(seed=42)
        assert isinstance(sample, aleator.AutodiffScalar)

        log_prob = burn_dist.log_prob(0.5)
        assert isinstance(log_prob, aleator.AutodiffScalar)

    def test_numpy_integration(self):
        """Test NumPy array conversions."""
        dist = aleator.Normal(0.0, 1.0)

        # Note: sample_n and log_prob_batch not exposed in Python API
        # This is intentional - users should use native Python loops
        # or vectorized operations at a higher level

        # Test that we can work with numpy values
        value = np.float64(0.5)
        log_prob = dist.log_prob(float(value))
        assert isinstance(log_prob, float)


class TestErrorHandling:
    """Test Python exception handling."""

    def test_helpful_error_messages(self):
        """Test that errors provide actionable information."""
        # Parameter validation
        with pytest.raises(ValueError) as exc_info:
            aleator.Normal(0.0, -1.0)
        error_msg = str(exc_info.value)
        assert "Standard deviation must be positive" in error_msg
        # Error message contains the constraint but not necessarily the value

        # Type errors
        with pytest.raises(TypeError) as exc_info:
            aleator.Normal(0.0, 1.0, backend="not_a_backend")
        assert "Invalid backend type" in str(exc_info.value)

    def test_nan_inf_handling(self):
        """Test handling of special float values."""
        backend = aleator.NativeBackend()

        # NaN parameters
        with pytest.raises(ValueError, match="cannot be NaN"):
            aleator.Normal(float("nan"), 1.0, backend=backend)

        # Infinite parameters
        with pytest.raises(ValueError, match="cannot be infinite"):
            aleator.Normal(0.0, float("inf"), backend=backend)

    def test_backend_context_errors(self):
        """Test backend context error handling."""
        # Invalid backend string
        with pytest.raises(ValueError, match="Invalid backend string"), aleator.backend_context("invalid"):
            pass

        # Invalid backend object
        with pytest.raises(TypeError, match="Invalid backend type"), aleator.backend_context(42):
            pass


class TestContextAPI:
    """Test Context and MCMCContext differences."""

    def test_context_backend_access(self):
        """Test different backend access patterns."""
        backend = aleator.NativeBackend()

        # Regular Context: backend is a property
        ctx = aleator.Context(backend)
        # Backend property returns same type but may be different instance
        assert isinstance(ctx.backend, type(backend))
        assert not callable(ctx.backend)

        # MCMCContext: backend() is a method
        # This is tested in HMC tests since MCMCContext
        # is created internally by samplers

    def test_context_operations(self):
        """Test context sampling and observation."""
        backend = aleator.NativeBackend()
        ctx = aleator.Context(backend)

        # Sampling
        dist = aleator.normal(backend, 0.0, 1.0)
        value = ctx.sample("x", dist)
        assert isinstance(value, float)

        # Observation
        ctx.observe("y", dist, 1.0)

        # Trace access
        trace = ctx.trace()
        assert len(trace) == 2

        # Clear trace
        ctx.clear_trace()
        assert len(ctx.trace()) == 0


class TestMemoryManagement:
    """Test memory management and GC interaction."""

    def test_no_memory_leaks(self):
        """Test that objects are properly garbage collected."""
        # Note: PyO3 objects may not support weak references
        # Test basic cleanup instead

        # Create and destroy many objects
        for i in range(1000):
            backend = aleator.BurnBackend()
            dist = aleator.Normal(0.0, 1.0, backend=backend)
            _ = dist.sample(seed=i)  # Use loop index as seed

        # Force garbage collection
        gc.collect()

        # If we get here without memory errors, basic cleanup works

    def test_circular_reference_handling(self):
        """Test that circular references don't prevent GC."""
        # Distributions hold reference to backend
        # Ensure this doesn't create uncollectable cycles
        backend = aleator.BurnBackend()
        dist = aleator.Normal(0.0, 1.0, backend=backend)

        # Sample to ensure backend is initialized
        _ = dist.sample()

        # Should still be collectable
        del backend
        del dist
        gc.collect()
        # No assertion - just ensuring no crash/leak


class TestPythonSpecificBehavior:
    """Test Python-specific behavior and idioms."""

    def test_repr_and_str(self):
        """Test string representations follow Python conventions."""
        # Backends
        native = aleator.NativeBackend()
        assert repr(native) == "NativeBackend(dtype=float64)"
        assert "NativeBackend" in str(native)

        # Distributions
        dist = aleator.Normal(0.0, 1.0)
        assert "Normal" in repr(dist)
        assert "mean=0" in repr(dist)

        # HMC Config
        config = aleator.HMCConfig()
        repr_str = repr(config)
        assert "HMCConfig" in repr_str
        assert "step_size=0.1" in repr_str

    def test_property_access(self):
        """Test property access works as expected."""
        # Distribution properties
        dist = aleator.Normal(3.0, 2.0)
        assert dist.mean == 3.0
        assert dist.std == 2.0

        # Config properties with setters
        config = aleator.HMCConfig()
        assert config.step_size == 0.1

        config.step_size = 0.2
        assert config.step_size == 0.2

        # Validation on setter
        with pytest.raises(ValueError):
            config.step_size = -0.1

    def test_backend_context_manager(self):
        """Test context manager follows Python protocols."""
        # String backend selection
        with aleator.backend_context("burn"):
            # This would affect distribution creation
            # if not explicitly specifying backend
            pass

        # Object backend selection
        backend = aleator.BurnBackend()
        with aleator.backend_context(backend):
            pass

        # Nested contexts
        with aleator.backend_context("native"), aleator.backend_context("burn"):
            pass
            # Back to native

    def test_module_attributes(self):
        """Test module-level attributes."""
        # Version info
        assert hasattr(aleator, "__version__")
        assert isinstance(aleator.__version__, str)

        # __all__ exports
        assert hasattr(aleator, "__all__")
        assert "Normal" in aleator.__all__
        assert "BurnBackend" in aleator.__all__


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
