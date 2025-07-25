"""Tests for distributions with burn backend."""

import numpy as np
import pytest

import aleator


def test_normal_with_burn_backend():
    """Test Normal distribution with burn backend."""
    backend = aleator.BurnBackend()

    # Create distribution with burn backend
    dist = aleator.Normal(0.0, 1.0, backend=backend)

    # Test sampling
    sample = dist.sample()
    assert isinstance(sample, aleator.AutodiffScalar)

    # Test value extraction
    value = sample.value()
    assert isinstance(value, float)

    # Test log_prob
    log_prob = dist.log_prob(sample)
    assert isinstance(log_prob, aleator.AutodiffScalar)

    # Test with_burn_distribution
    def check_burn_dist(burn_dist):
        assert burn_dist is not None
        return True

    assert dist.with_burn_distribution(check_burn_dist)


def test_beta_with_burn_backend():
    """Test Beta distribution with burn backend."""
    backend = aleator.BurnBackend()

    dist = aleator.Beta(2.0, 5.0, backend=backend)

    # Test sampling
    sample = dist.sample()
    assert isinstance(sample, aleator.AutodiffScalar)

    # Test value extraction
    value = sample.value()
    assert 0.0 <= value <= 1.0  # Beta samples are in [0, 1]

    # Test log_prob
    log_prob = dist.log_prob(sample)
    assert isinstance(log_prob, aleator.AutodiffScalar)


def test_uniform_with_burn_backend():
    """Test Uniform distribution with burn backend."""
    backend = aleator.BurnBackend()

    dist = aleator.Uniform(0.0, 10.0, backend=backend)

    # Test sampling
    sample = dist.sample()
    assert isinstance(sample, aleator.AutodiffScalar)

    # Test value extraction
    value = sample.value()
    assert 0.0 <= value <= 10.0  # Uniform samples are in [low, high]

    # Test log_prob
    log_prob = dist.log_prob(sample)
    assert isinstance(log_prob, aleator.AutodiffScalar)
    assert log_prob.value() == pytest.approx(np.log(0.1))  # log(1/(10-0))


def test_gamma_with_burn_backend():
    """Test Gamma distribution with burn backend."""
    backend = aleator.BurnBackend()

    dist = aleator.Gamma(2.0, 1.0, backend=backend)

    # Test sampling
    sample = dist.sample()
    assert isinstance(sample, aleator.AutodiffScalar)

    # Test value extraction
    value = sample.value()
    assert value >= 0.0  # Gamma samples are positive

    # Test log_prob
    log_prob = dist.log_prob(sample)
    assert isinstance(log_prob, aleator.AutodiffScalar)


def test_bernoulli_with_burn_backend():
    """Test Bernoulli distribution with burn backend."""
    backend = aleator.BurnBackend()

    dist = aleator.Bernoulli(0.7, backend=backend)

    # Test sampling
    sample = dist.sample()
    assert isinstance(sample, bool)

    # Test log_prob with bool input
    log_prob = dist.log_prob(True)
    assert isinstance(log_prob, aleator.AutodiffScalar)
    assert log_prob.value() == pytest.approx(np.log(0.7))

    log_prob_false = dist.log_prob(False)
    assert isinstance(log_prob_false, aleator.AutodiffScalar)
    assert log_prob_false.value() == pytest.approx(np.log(0.3))


def test_categorical_with_burn_backend():
    """Test Categorical distribution with burn backend."""
    backend = aleator.BurnBackend()

    probs = [0.2, 0.3, 0.5]
    dist = aleator.Categorical(probs, backend=backend)

    # Test sampling
    sample = dist.sample()
    assert isinstance(sample, int)
    assert 0 <= sample < len(probs)

    # Test log_prob
    log_prob = dist.log_prob(1)
    assert isinstance(log_prob, aleator.AutodiffScalar)
    assert log_prob.value() == pytest.approx(np.log(0.3))


def test_backend_context():
    """Test backend context manager."""
    _ = aleator.BurnBackend()

    # Test context manager
    with aleator.backend_context("burn"):
        dist = aleator.Normal(0.0, 1.0)
        sample = dist.sample()
        assert isinstance(sample, aleator.AutodiffScalar)

    # Outside context, should use native backend
    dist = aleator.Normal(0.0, 1.0)
    sample = dist.sample()
    assert isinstance(sample, float)


def test_mixed_backends_error():
    """Test that mixing backends raises appropriate errors."""
    backend = aleator.BurnBackend()

    # Create distribution with burn backend
    _ = aleator.Normal(backend, 0.0, 1.0)

    # Try to use with_burn_distribution on native backend
    native_dist = aleator.Normal(0.0, 1.0)

    with pytest.raises(TypeError, match="burn backend"):
        native_dist.with_burn_distribution(lambda d: d)


def test_autodiff_scalar_operations():
    """Test AutodiffScalar arithmetic operations."""
    _ = aleator.BurnBackend()

    # Create scalars
    a = aleator.AutodiffScalar(3.0)
    b = aleator.AutodiffScalar(2.0)

    # Test addition
    c = a + b
    assert c.value() == 5.0

    # Test subtraction
    d = a - b
    assert d.value() == 1.0

    # Test multiplication
    e = a * b
    assert e.value() == 6.0

    # Test division
    f = a / b
    assert f.value() == 1.5


def test_parameter_validation_with_burn():
    """Test parameter validation with burn backend."""
    backend = aleator.BurnBackend()

    # Test NaN validation
    with pytest.raises(ValueError, match="cannot be NaN"):
        aleator.Normal(float("nan"), 1.0, backend=backend)

    # Test infinity validation
    with pytest.raises(ValueError, match="cannot be infinite"):
        aleator.Normal(0.0, float("inf"), backend=backend)

    # Test negative standard deviation
    with pytest.raises(ValueError, match="must be positive"):
        aleator.Normal(0.0, -1.0, backend=backend)
