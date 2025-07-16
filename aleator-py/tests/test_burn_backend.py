"""Tests for Burn autodiff backend integration."""

import math

import pytest

import aleator_py as aleator


class TestBurnBackendAvailability:
    """Test burn backend availability."""

    def test_is_burn_backend_available(self):
        """Test checking burn backend availability."""
        available = aleator.is_burn_backend_available()
        assert isinstance(available, bool)

    @pytest.mark.skipif(aleator.is_burn_backend_available(), reason="Burn backend is available")
    def test_error_when_burn_not_available(self):
        """Test error messages when burn backend is not available."""
        with pytest.raises(RuntimeError, match="Burn backend not available"):
            aleator.AutodiffScalar(1.0)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestAutodiffScalar:
    """Test AutodiffScalar functionality."""

    def test_scalar_creation(self):
        """Test creating autodiff scalars."""
        # With gradient tracking
        x = aleator.AutodiffScalar(3.14, requires_grad=True)
        assert x.value() == pytest.approx(3.14)

        # Without gradient tracking
        y = aleator.AutodiffScalar(2.71, requires_grad=False)
        assert y.value() == pytest.approx(2.71)

    def test_scalar_repr(self):
        """Test scalar string representation."""
        x = aleator.AutodiffScalar(42.0)
        assert "AutodiffScalar(42" in repr(x)

    def test_arithmetic_operations(self):
        """Test basic arithmetic operations."""
        x = aleator.AutodiffScalar(10.0)
        y = aleator.AutodiffScalar(3.0)

        # Addition
        z = x + y
        assert z.value() == pytest.approx(13.0)

        # Subtraction
        z = x - y
        assert z.value() == pytest.approx(7.0)

        # Multiplication
        z = x * y
        assert z.value() == pytest.approx(30.0)

        # Division
        z = x / y
        assert z.value() == pytest.approx(10.0 / 3.0)

        # Negation
        z = -x
        assert z.value() == pytest.approx(-10.0)

    def test_mathematical_functions(self):
        """Test mathematical functions."""
        # Exponential
        x = aleator.AutodiffScalar(1.0)
        y = x.exp()
        assert y.value() == pytest.approx(math.e)

        # Logarithm
        x = aleator.AutodiffScalar(math.e)
        y = x.log()
        assert y.value() == pytest.approx(1.0)

        # Square root
        x = aleator.AutodiffScalar(4.0)
        y = x.sqrt()
        assert y.value() == pytest.approx(2.0)

        # Power
        x = aleator.AutodiffScalar(2.0)
        y = aleator.AutodiffScalar(3.0)
        z = x.pow(y)
        assert z.value() == pytest.approx(8.0)

        # Trigonometric
        x = aleator.AutodiffScalar(0.0)
        assert x.sin().value() == pytest.approx(0.0)
        assert x.cos().value() == pytest.approx(1.0)

        x = aleator.AutodiffScalar(math.pi / 2)
        assert x.sin().value() == pytest.approx(1.0, abs=1e-7)
        assert x.cos().value() == pytest.approx(0.0, abs=1e-7)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestGradientComputation:
    """Test gradient computation functionality."""

    def test_simple_gradient(self):
        """Test gradient of simple function."""
        # f(x) = x^2, f'(x) = 2x
        x = aleator.AutodiffScalar(3.0, requires_grad=True)
        y = x * x

        grads = aleator.backward(y, [("x", x)])
        assert grads.get("x") == pytest.approx(6.0)  # 2 * 3

    def test_chain_rule(self):
        """Test gradient with chain rule."""
        # f(x) = exp(x^2), f'(x) = 2x * exp(x^2)
        x = aleator.AutodiffScalar(1.0, requires_grad=True)
        x_squared = x * x
        y = x_squared.exp()

        grads = aleator.backward(y, [("x", x)])
        expected = 2.0 * 1.0 * math.exp(1.0)
        assert grads.get("x") == pytest.approx(expected)

    def test_multiple_inputs(self):
        """Test gradients with multiple inputs."""
        # f(x, y) = x*y + x^2
        x = aleator.AutodiffScalar(2.0, requires_grad=True)
        y = aleator.AutodiffScalar(3.0, requires_grad=True)

        z = x * y + x * x

        grads = aleator.backward(z, [("x", x), ("y", y)])

        # df/dx = y + 2x = 3 + 2*2 = 7
        assert grads.get("x") == pytest.approx(7.0)

        # df/dy = x = 2
        assert grads.get("y") == pytest.approx(2.0)

    def test_gradients_repr(self):
        """Test gradients string representation."""
        x = aleator.AutodiffScalar(2.0, requires_grad=True)
        y = x * x
        grads = aleator.backward(y, [("x", x)])
        assert "Gradients" in repr(grads)

    def test_gradients_all(self):
        """Test getting all gradients as dict."""
        x = aleator.AutodiffScalar(2.0, requires_grad=True)
        y = aleator.AutodiffScalar(3.0, requires_grad=True)
        z = x + y

        grads = aleator.backward(z, [("x", x), ("y", y)])
        all_grads = grads.all()

        assert isinstance(all_grads, dict)
        assert all_grads["x"] == pytest.approx(1.0)
        assert all_grads["y"] == pytest.approx(1.0)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestAutodiffIntegration:
    """Test integration with Aleator's probabilistic programming."""

    def test_log_prob_gradient(self):
        """Test computing gradients of log probabilities."""
        # Normal distribution log prob gradient
        mean = aleator.AutodiffScalar(0.0, requires_grad=True)
        std = aleator.AutodiffScalar(1.0, requires_grad=False)
        x = aleator.AutodiffScalar(1.0, requires_grad=False)

        # log p(x | mean, std) for normal distribution
        # Manually compute to demonstrate autodiff
        diff = x - mean
        z = diff / std
        log_prob = (
            aleator.AutodiffScalar(-0.5) * z * z - std.log() - aleator.AutodiffScalar(0.5 * math.log(2 * math.pi))
        )

        grads = aleator.backward(log_prob, [("mean", mean)])

        # For normal distribution: d/d(mean) log p(x) = (x - mean) / std^2
        # At x=1, mean=0, std=1: gradient = 1
        assert grads.get("mean") == pytest.approx(1.0)

    def test_complex_model_gradient(self):
        """Test gradients in a complex probabilistic model."""
        # Hierarchical model: y ~ Normal(a*x + b, sigma)
        a = aleator.AutodiffScalar(2.0, requires_grad=True)
        b = aleator.AutodiffScalar(1.0, requires_grad=True)
        x = aleator.AutodiffScalar(3.0, requires_grad=False)
        y = aleator.AutodiffScalar(7.5, requires_grad=False)  # observed
        sigma = aleator.AutodiffScalar(0.1, requires_grad=False)

        # Prediction
        y_pred = a * x + b

        # Negative log likelihood (simplified)
        diff = y - y_pred
        nll = aleator.AutodiffScalar(0.5) * (diff * diff) / (sigma * sigma)

        grads = aleator.backward(nll, [("a", a), ("b", b)])

        # At optimal values (a=2, b=1), y_pred = 7, y = 7.5
        # diff = 0.5, d(nll)/da = -diff * x / sigma^2 = -0.5 * 3 / 0.01 = -150
        assert grads.get("a") == pytest.approx(-150.0)
        assert grads.get("b") == pytest.approx(-50.0)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_division_by_zero(self):
        """Test division by zero behavior."""
        x = aleator.AutodiffScalar(1.0)
        zero = aleator.AutodiffScalar(0.0)

        # Division by zero should produce infinity
        result = x / zero
        assert math.isinf(result.value())

    def test_nan_propagation(self):
        """Test NaN propagation."""
        nan = aleator.AutodiffScalar(float("nan"))
        x = aleator.AutodiffScalar(1.0)

        # NaN should propagate through operations
        assert math.isnan((nan + x).value())
        assert math.isnan((nan * x).value())
        assert math.isnan(nan.exp().value())

    def test_log_of_negative(self):
        """Test logarithm of negative numbers."""
        x = aleator.AutodiffScalar(-1.0)
        result = x.log()
        assert math.isnan(result.value())

    def test_sqrt_of_negative(self):
        """Test square root of negative numbers."""
        x = aleator.AutodiffScalar(-1.0)
        result = x.sqrt()
        assert math.isnan(result.value())


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestPerformance:
    """Test performance-related aspects."""

    def test_large_computation_graph(self):
        """Test building and differentiating a large computation graph."""
        # Build a chain of operations
        x = aleator.AutodiffScalar(1.0, requires_grad=True)
        y = x

        for _ in range(10):
            y = y * aleator.AutodiffScalar(1.1) + aleator.AutodiffScalar(0.1)

        # Should complete without stack overflow
        grads = aleator.backward(y, [("x", x)])
        assert grads.get("x") is not None

    def test_multiple_backward_calls(self):
        """Test that backward can be called multiple times."""
        x = aleator.AutodiffScalar(2.0, requires_grad=True)
        y1 = x * x
        y2 = x * x * x

        # Compute gradients for different outputs
        grads1 = aleator.backward(y1, [("x", x)])
        grads2 = aleator.backward(y2, [("x", x)])

        assert grads1.get("x") == pytest.approx(4.0)  # 2x at x=2
        assert grads2.get("x") == pytest.approx(12.0)  # 3x^2 at x=2
