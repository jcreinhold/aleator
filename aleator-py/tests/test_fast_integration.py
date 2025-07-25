"""Fast integration tests for quick feedback during development.

These tests verify basic functionality with minimal samples.
"""

import pytest

import aleator


def test_quick_hmc_smoke_test():
    """Quick smoke test for HMC functionality."""

    def simple_model(ctx):
        backend = ctx.backend()
        ctx.sample("x", aleator.normal(backend, 0.0, 1.0))

    config = aleator.HMCConfig(step_size=0.1, num_leapfrog_steps=5)
    hmc = aleator.HMC(simple_model, config)

    # Very minimal samples just to verify it works
    samples = hmc.sample(num_samples=10, num_warmup=5)

    assert "x" in samples
    assert len(samples["x"]) == 10


def test_quick_burn_backend():
    """Quick test of burn backend functionality."""
    backend = aleator.BurnBackend()
    dist = aleator.Normal(0.0, 1.0, backend=backend)

    # Single sample
    sample = dist.sample(seed=42)
    assert isinstance(sample, aleator.AutodiffScalar)

    # Log prob
    log_p = dist.log_prob(0.0)
    assert isinstance(log_p, aleator.AutodiffScalar)


def test_quick_gradient():
    """Quick gradient computation test."""
    x = aleator.AutodiffScalar(2.0, requires_grad=True)
    y = x * x

    grads = aleator.backward(y, [("x", x)])
    assert grads.get("x") == pytest.approx(4.0)


def test_quick_context_operations():
    """Quick test of context operations."""
    backend = aleator.NativeBackend()
    ctx = aleator.Context(backend)

    # Sample and observe
    dist = aleator.normal(backend, 0.0, 1.0)
    ctx.sample("param", dist)
    ctx.observe("data", dist, 0.5)

    # Check trace
    trace = ctx.trace()
    assert len(trace) == 2


def test_quick_hierarchical():
    """Quick hierarchical model test."""

    def mini_hierarchical(ctx):
        backend = ctx.backend()
        mu = ctx.sample("mu", aleator.normal(backend, 0.0, 1.0))

        ctx.enter_scope("group")
        ctx.sample("x", aleator.normal(backend, mu, 0.5))
        ctx.exit_scope()

    hmc = aleator.HMC(mini_hierarchical, aleator.HMCConfig())
    samples = hmc.sample(num_samples=5, num_warmup=5)

    assert "mu" in samples
    assert "group/x" in samples
