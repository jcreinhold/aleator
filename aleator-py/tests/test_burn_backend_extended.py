"""Extended tests for Burn autodiff backend demonstrating advanced functionality."""

import math
import time

import pytest

import aleator_py as aleator


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestAdvancedGradients:
    """Test advanced gradient computation scenarios."""

    def test_higher_order_polynomial(self):
        """Test gradients of higher-order polynomials."""
        # f(x) = x^4 - 2x^3 + 3x^2 - 4x + 5
        # f'(x) = 4x^3 - 6x^2 + 6x - 4
        x = aleator.AutodiffScalar(2.0, requires_grad=True)

        # Build the polynomial
        x2 = x * x
        x3 = x2 * x
        x4 = x3 * x

        y = (
            x4
            - aleator.AutodiffScalar(2.0) * x3
            + aleator.AutodiffScalar(3.0) * x2
            - aleator.AutodiffScalar(4.0) * x
            + aleator.AutodiffScalar(5.0)
        )

        grads = aleator.backward(y, [("x", x)])

        # At x=2: f'(2) = 4*8 - 6*4 + 6*2 - 4 = 32 - 24 + 12 - 4 = 16
        assert grads.get("x") == pytest.approx(16.0)

    def test_trigonometric_composition(self):
        """Test gradients of composed trigonometric functions."""
        # f(x) = sin(cos(x))
        # f'(x) = -sin(x) * cos(cos(x))
        x = aleator.AutodiffScalar(math.pi / 4, requires_grad=True)

        cos_x = x.cos()
        y = cos_x.sin()

        grads = aleator.backward(y, [("x", x)])

        # At x=π/4: cos(π/4) = √2/2, sin(π/4) = √2/2
        # f'(π/4) = -√2/2 * cos(√2/2)
        expected = -math.sqrt(2) / 2 * math.cos(math.sqrt(2) / 2)
        assert grads.get("x") == pytest.approx(expected, rel=1e-5)

    def test_exponential_logarithm_composition(self):
        """Test gradients involving exp and log."""
        # f(x) = x * exp(log(x))
        # Since exp(log(x)) = x, f(x) = x^2, so f'(x) = 2x
        x = aleator.AutodiffScalar(3.0, requires_grad=True)

        log_x = x.log()
        exp_log_x = log_x.exp()
        y = x * exp_log_x

        grads = aleator.backward(y, [("x", x)])
        assert grads.get("x") == pytest.approx(6.0)  # 2 * 3

    def test_multi_path_gradient_flow(self):
        """Test gradient flow through multiple computational paths."""
        # f(x, y) = x*y + x^2*y + x*y^2
        # ∂f/∂x = y + 2xy + y^2
        # ∂f/∂y = x + x^2 + 2xy
        x = aleator.AutodiffScalar(2.0, requires_grad=True)
        y = aleator.AutodiffScalar(3.0, requires_grad=True)

        # Multiple paths to output
        path1 = x * y
        path2 = x * x * y
        path3 = x * y * y

        z = path1 + path2 + path3

        grads = aleator.backward(z, [("x", x), ("y", y)])

        # At x=2, y=3:
        # ∂f/∂x = 3 + 2*2*3 + 9 = 3 + 12 + 9 = 24
        # ∂f/∂y = 2 + 4 + 2*2*3 = 2 + 4 + 12 = 18
        assert grads.get("x") == pytest.approx(24.0)
        assert grads.get("y") == pytest.approx(18.0)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestRealWorldApplications:
    """Test real-world applications of automatic differentiation."""

    def test_neural_network_layer(self):
        """Test gradient computation for a simple neural network layer."""
        # Simulate: output = sigmoid(W*x + b)
        # where sigmoid(z) = 1 / (1 + exp(-z))

        # Parameters
        w = aleator.AutodiffScalar(0.5, requires_grad=True)
        b = aleator.AutodiffScalar(-0.2, requires_grad=True)

        # Input
        x = aleator.AutodiffScalar(2.0, requires_grad=False)

        # Forward pass
        z = w * x + b  # 0.5 * 2 - 0.2 = 0.8

        # Sigmoid activation using exp
        neg_z = -z
        exp_neg_z = neg_z.exp()
        one = aleator.AutodiffScalar(1.0)
        sigmoid = one / (one + exp_neg_z)

        # Compute gradients
        grads = aleator.backward(sigmoid, [("w", w), ("b", b)])

        # For sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))
        # z = 0.8, sigmoid(0.8) ≈ 0.6900
        # sigmoid'(0.8) ≈ 0.6900 * 0.3100 ≈ 0.2139
        sigmoid_val = 1 / (1 + math.exp(-0.8))
        sigmoid_grad = sigmoid_val * (1 - sigmoid_val)

        # ∂output/∂w = x * sigmoid'(z) = 2.0 * sigmoid_grad
        # ∂output/∂b = sigmoid'(z)
        assert grads.get("w") == pytest.approx(2.0 * sigmoid_grad, rel=1e-4)
        assert grads.get("b") == pytest.approx(sigmoid_grad, rel=1e-4)

    def test_loss_function_gradient(self):
        """Test gradient of mean squared error loss."""
        # MSE = 0.5 * (y_pred - y_true)^2
        # ∂MSE/∂y_pred = y_pred - y_true

        y_true = aleator.AutodiffScalar(1.0, requires_grad=False)
        y_pred = aleator.AutodiffScalar(1.5, requires_grad=True)

        diff = y_pred - y_true
        squared = diff * diff
        half = aleator.AutodiffScalar(0.5)
        mse = half * squared

        grads = aleator.backward(mse, [("y_pred", y_pred)])

        # ∂MSE/∂y_pred = 1.5 - 1.0 = 0.5
        assert grads.get("y_pred") == pytest.approx(0.5)

    def test_logistic_regression_gradient(self):
        """Test gradient computation for logistic regression."""
        # Binary cross-entropy loss for single sample
        # L = -[y*log(p) + (1-y)*log(1-p)]
        # where p = sigmoid(w*x + b)

        # Model parameters
        w = aleator.AutodiffScalar(0.3, requires_grad=True)
        b = aleator.AutodiffScalar(-0.1, requires_grad=True)

        # Training sample
        x = aleator.AutodiffScalar(1.5, requires_grad=False)
        # True label is 1.0 (implicitly used in the loss computation)

        # Forward pass
        z = w * x + b  # 0.3 * 1.5 - 0.1 = 0.35

        # Sigmoid
        neg_z = -z
        exp_neg_z = neg_z.exp()
        one = aleator.AutodiffScalar(1.0)
        p = one / (one + exp_neg_z)

        # Binary cross-entropy
        # For numerical stability, we compute it directly
        # When y=1: L = -log(p)
        neg_one = aleator.AutodiffScalar(-1.0)
        loss = neg_one * p.log()

        grads = aleator.backward(loss, [("w", w), ("b", b)])

        # For logistic regression with y=1:
        # ∂L/∂w = x * (p - y) = 1.5 * (p - 1)
        # ∂L/∂b = p - y = p - 1
        p_val = 1 / (1 + math.exp(-0.35))
        expected_dw = 1.5 * (p_val - 1)
        expected_db = p_val - 1

        assert grads.get("w") == pytest.approx(expected_dw, rel=1e-4)
        assert grads.get("b") == pytest.approx(expected_db, rel=1e-4)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestPerformanceCharacteristics:
    """Test and demonstrate performance characteristics."""

    def test_gradient_computation_overhead(self):
        """Measure overhead of gradient computation."""
        # Time forward pass without gradients
        start = time.time()
        for _ in range(100):
            x = aleator.AutodiffScalar(2.0, requires_grad=False)
            y = x * x + x.sin() * x.cos()
            _ = y.value()
        forward_time = time.time() - start

        # Time forward + backward pass with gradients
        start = time.time()
        for _ in range(100):
            x = aleator.AutodiffScalar(2.0, requires_grad=True)
            y = x * x + x.sin() * x.cos()
            grads = aleator.backward(y, [("x", x)])
            _ = grads.get("x")
        backward_time = time.time() - start

        # Gradient computation should be at most 3-4x slower than forward pass
        overhead_ratio = backward_time / forward_time
        assert overhead_ratio < 5.0, f"Gradient overhead too high: {overhead_ratio:.1f}x"

        # Print for information
        print("Performance metrics:")
        print(f"Forward pass: {forward_time * 1000:.2f}ms for 100 iterations")
        print(f"Forward + Backward: {backward_time * 1000:.2f}ms for 100 iterations")
        print(f"Overhead ratio: {overhead_ratio:.1f}x")

    def test_complex_graph_performance(self):
        """Test performance with complex computation graphs."""

        def build_complex_graph(x):
            """Build a complex computation graph."""
            # Layer 1: Multiple operations
            a = x * x
            b = x.sin()
            c = x.cos()

            # Layer 2: Combinations
            d = a + b
            e = b * c
            f = a - c

            # Layer 3: More combinations
            g = d * e
            h = e / (f + aleator.AutodiffScalar(1.0))

            # Final output
            return g + h

        # Measure time for complex graph
        start = time.time()
        x = aleator.AutodiffScalar(1.5, requires_grad=True)
        y = build_complex_graph(x)
        grads = aleator.backward(y, [("x", x)])
        grad_value = grads.get("x")
        elapsed = time.time() - start

        # Should complete quickly (< 10ms for single evaluation)
        assert elapsed < 0.01, f"Complex graph too slow: {elapsed * 1000:.2f}ms"
        assert grad_value is not None

    def test_memory_efficiency(self):
        """Test memory efficiency of gradient computation."""
        # Build a deep computation graph
        x = aleator.AutodiffScalar(1.0, requires_grad=True)
        y = x

        # Create a deep chain of operations
        for i in range(50):
            if i % 3 == 0:
                y = y * aleator.AutodiffScalar(1.01)
            elif i % 3 == 1:
                y = y + aleator.AutodiffScalar(0.01)
            else:
                y = y.sin() + y

        # Should be able to compute gradients without memory issues
        grads = aleator.backward(y, [("x", x)])
        assert grads.get("x") is not None


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestNumericalAccuracy:
    """Test numerical accuracy of gradient computations."""

    def test_finite_differences_comparison(self):
        """Compare autodiff gradients with finite differences."""

        def f(x_val):
            """Compute the test function value."""
            # f(x) = x^3 * sin(x)
            return x_val**3 * math.sin(x_val)

        # Test point
        x_val = 2.0

        # Autodiff gradient
        x = aleator.AutodiffScalar(x_val, requires_grad=True)
        x3 = x * x * x
        sin_x = x.sin()
        y = x3 * sin_x
        grads = aleator.backward(y, [("x", x)])
        autodiff_grad = grads.get("x")

        # Finite difference gradient
        eps = 1e-7
        fd_grad = (f(x_val + eps) - f(x_val - eps)) / (2 * eps)

        # Analytical gradient for verification
        # f'(x) = 3x^2 * sin(x) + x^3 * cos(x)
        analytical_grad = 3 * x_val**2 * math.sin(x_val) + x_val**3 * math.cos(x_val)

        # Should match to high precision
        assert autodiff_grad == pytest.approx(analytical_grad, rel=1e-6)
        assert autodiff_grad == pytest.approx(fd_grad, rel=1e-5)

    def test_gradient_stability(self):
        """Test gradient stability near critical points."""
        # Test near x=0 where some functions have singularities
        test_points = [1e-6, 1e-3, 0.1, 1.0, 10.0]

        for x_val in test_points:
            x = aleator.AutodiffScalar(x_val, requires_grad=True)

            # f(x) = sqrt(x^2 + eps) - eps^(1/2)
            # This approximates |x| but is differentiable everywhere
            eps = aleator.AutodiffScalar(1e-8)
            x_squared = x * x
            y = (x_squared + eps).sqrt() - eps.sqrt()

            grads = aleator.backward(y, [("x", x)])
            grad = grads.get("x")

            # Gradient should be approximately sign(x)
            expected = x_val / math.sqrt(x_val**2 + 1e-8)
            assert grad == pytest.approx(expected, rel=1e-4)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
class TestIntegrationWithAleator:
    """Test integration with Aleator's probabilistic programming features."""

    def test_distribution_parameter_gradients(self):
        """Test computing gradients with respect to distribution parameters."""
        # Gradient of normal log probability with respect to mean
        mean = aleator.AutodiffScalar(2.0, requires_grad=True)
        std = aleator.AutodiffScalar(1.0, requires_grad=False)
        observed = aleator.AutodiffScalar(2.5, requires_grad=False)

        # Manually compute normal log prob
        # log p(x|μ,σ) = -0.5 * ((x-μ)/σ)^2 - log(σ) - 0.5*log(2π)
        diff = observed - mean
        z = diff / std
        half = aleator.AutodiffScalar(0.5)
        neg_half = -half
        z_squared = z * z

        log_prob = neg_half * z_squared - std.log() - half * aleator.AutodiffScalar(math.log(2 * math.pi))

        grads = aleator.backward(log_prob, [("mean", mean)])

        # ∂log p/∂μ = (x - μ) / σ^2 = (2.5 - 2.0) / 1^2 = 0.5
        assert grads.get("mean") == pytest.approx(0.5)

    def test_hierarchical_model_gradients(self):
        """Test gradients in a hierarchical model setup."""
        # Simple hierarchical model: y ~ Normal(a * x, sigma)
        # We want gradients of log p(y|x,a,sigma) w.r.t. a

        a = aleator.AutodiffScalar(1.5, requires_grad=True)
        x = aleator.AutodiffScalar(2.0, requires_grad=False)
        y_obs = aleator.AutodiffScalar(3.2, requires_grad=False)
        sigma = aleator.AutodiffScalar(0.5, requires_grad=False)

        # Compute mean
        mean = a * x  # 1.5 * 2 = 3.0

        # Log probability
        diff = y_obs - mean
        z = diff / sigma
        half = aleator.AutodiffScalar(0.5)
        neg_half = -half
        z_squared = z * z

        log_prob = neg_half * z_squared - sigma.log() - half * aleator.AutodiffScalar(math.log(2 * math.pi))

        grads = aleator.backward(log_prob, [("a", a)])

        # ∂log p/∂a = ∂log p/∂μ * ∂μ/∂a = ((y - μ) / σ^2) * x
        # = ((3.2 - 3.0) / 0.25) * 2 = (0.2 / 0.25) * 2 = 0.8 * 2 = 1.6
        assert grads.get("a") == pytest.approx(1.6, rel=1e-5)
