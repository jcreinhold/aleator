"""Tests for the lazy distribution system with symbolic values."""

import json

import pytest

from aleator.lazy_distributions import (
    Bernoulli,
    Beta,
    Exponential,
    Gamma,
    Normal,
    Uniform,
)
from aleator.recording_context import RecordingContext, ValidationError, validate_model
from aleator.symbolic import Symbolic, SymbolicOp, to_rust_value_spec


class TestSymbolicValues:
    """Test symbolic value system."""

    @pytest.mark.unit
    def test_symbolic_creation(self):
        """Test creating symbolic values."""
        sym = Symbolic("param1", 0)
        assert sym.name == "param1"
        assert sym.param_idx == 0
        assert "param1" in repr(sym)

    @pytest.mark.unit
    def test_symbolic_arithmetic(self):
        """Test arithmetic operations on symbolic values."""
        a = Symbolic("a", 0)
        b = Symbolic("b", 1)

        # Addition
        result = a + b
        assert isinstance(result, SymbolicOp)
        assert result.op == "add"

        # Subtraction
        result = a - b
        assert result.op == "sub"

        # Multiplication
        result = a * b
        assert result.op == "mul"

        # Division
        result = a / b
        assert result.op == "div"

        # Power
        result = a**2
        assert result.op == "pow"

    @pytest.mark.unit
    def test_symbolic_with_constants(self):
        """Test operations with constants."""
        a = Symbolic("a", 0)

        # Add constant
        result = a + 5
        assert isinstance(result, SymbolicOp)
        assert result.right == 5.0  # Constants are just floats

        # Multiply by constant
        result = a * 2.5
        assert result.right == 2.5

    @pytest.mark.unit
    def test_rust_value_spec_generation(self):
        """Test generation of Rust value specifications."""
        # Constant
        spec = to_rust_value_spec(5.0)
        assert spec == {"type": "constant", "value": 5.0}

        # Symbolic
        sym = Symbolic("x", 0)
        spec = to_rust_value_spec(sym)
        assert spec == {"type": "param", "index": 0}

        # Operation
        op = sym + 1
        spec = to_rust_value_spec(op)
        assert spec["type"] == "op"
        assert spec["op"] == "add"
        assert spec["left"]["type"] == "param"
        assert spec["right"]["type"] == "constant"


class TestLazyDistributions:
    """Test lazy distribution classes."""

    @pytest.mark.unit
    def test_normal_distribution(self):
        """Test Normal distribution with symbolic values."""
        mu = Symbolic("mu", 0)
        sigma = Symbolic("sigma", 1)

        dist = Normal(mu, sigma)
        spec = dist.to_rust_spec()

        assert spec["type"] == "Normal"
        assert spec["mu"]["type"] == "param"
        assert spec["mu"]["index"] == 0
        assert spec["sigma"]["type"] == "param"
        assert spec["sigma"]["index"] == 1

    @pytest.mark.unit
    def test_gamma_distribution(self):
        """Test Gamma distribution."""
        shape = Symbolic("shape", 0)
        rate = 2.0  # Constant

        dist = Gamma(shape, rate)
        spec = dist.to_rust_spec()

        assert spec["type"] == "Gamma"
        assert spec["shape"]["type"] == "param"
        assert spec["rate"]["type"] == "constant"
        assert spec["rate"]["value"] == 2.0

    @pytest.mark.unit
    def test_beta_distribution(self):
        """Test Beta distribution."""
        alpha = Symbolic("alpha", 0)
        beta_param = Symbolic("beta", 1)

        dist = Beta(alpha, beta_param)
        spec = dist.to_rust_spec()

        assert spec["type"] == "Beta"
        assert spec["alpha"]["type"] == "param"
        assert spec["beta"]["type"] == "param"

    @pytest.mark.unit
    def test_uniform_distribution(self):
        """Test Uniform distribution."""
        low = 0.0
        high = Symbolic("high", 0)

        dist = Uniform(low, high)
        spec = dist.to_rust_spec()

        assert spec["type"] == "Uniform"
        assert spec["low"]["type"] == "constant"
        assert spec["low"]["value"] == 0.0
        assert spec["high"]["type"] == "param"

    @pytest.mark.unit
    def test_bernoulli_distribution(self):
        """Test Bernoulli distribution."""
        p = Symbolic("p", 0)

        dist = Bernoulli(p)
        spec = dist.to_rust_spec()

        assert spec["type"] == "Bernoulli"
        assert spec["p"]["type"] == "param"

    @pytest.mark.unit
    def test_distributions_with_operations(self):
        """Test distributions with symbolic operations."""
        mu = Symbolic("mu", 0)
        sigma = Symbolic("sigma", 1)

        # Normal with transformed parameters
        dist = Normal(mu * 2, sigma + 1)
        spec = dist.to_rust_spec()

        assert spec["mu"]["type"] == "op"
        assert spec["mu"]["op"] == "mul"
        assert spec["sigma"]["type"] == "op"
        assert spec["sigma"]["op"] == "add"


class TestRecordingContext:
    """Test recording context functionality."""

    @pytest.mark.unit
    def test_basic_recording(self):
        """Test basic model recording."""
        ctx = RecordingContext()

        # Sample from a prior
        mu = ctx.sample("mu", Normal(0, 1))
        assert isinstance(mu, Symbolic)
        assert mu.param_idx == 0

        # Sample another parameter
        sigma = ctx.sample("sigma", Gamma(1, 1))
        assert sigma.param_idx == 1

        # Observe data
        ctx.observe("y", Normal(mu, sigma), 1.5)

        # Check recorded operations
        assert len(ctx.operations) == 3
        assert ctx.param_count == 2
        assert ctx.param_names == ["mu", "sigma"]

    @pytest.mark.unit
    def test_dependent_distributions(self):
        """Test distributions with dependent parameters."""
        ctx = RecordingContext()

        # Hierarchical model
        alpha = ctx.sample("alpha", Gamma(1, 1))
        beta = ctx.sample("beta", Gamma(1, 1))
        theta = ctx.sample("theta", Beta(alpha, beta))

        # Observe binary data
        ctx.observe("obs", Bernoulli(theta), 1.0)

        assert ctx.param_count == 3
        assert len(ctx.operations) == 4

    @pytest.mark.unit
    def test_multiple_observations(self):
        """Test multiple observations."""
        ctx = RecordingContext()

        mu = ctx.sample("mu", Normal(0, 10))
        sigma = ctx.sample("sigma", Exponential(1))

        # Observe multiple data points
        data = [1.2, 2.3, 1.8, 2.1]
        ctx.observe("y", Normal(mu, sigma), data)

        # Should create separate observe operations
        assert len(ctx.operations) == 2 + len(data)
        assert "y_0" in ctx.observed_data
        assert "y_3" in ctx.observed_data

    @pytest.mark.unit
    def test_json_serialization(self):
        """Test JSON serialization and deserialization."""
        ctx = RecordingContext()

        mu = ctx.sample("mu", Normal(0, 1))
        ctx.observe("y", Normal(mu, 1), 2.5)

        # Serialize to JSON
        json_str = ctx.to_json()
        data = json.loads(json_str)

        assert data["num_params"] == 1
        assert data["param_names"] == ["mu"]
        assert len(data["operations"]) == 2

        # Deserialize from JSON
        ctx2 = RecordingContext.from_json(json_str)
        assert ctx2.param_count == ctx.param_count
        assert ctx2.param_names == ctx.param_names

    @pytest.mark.unit
    def test_model_summary(self):
        """Test model summary generation."""
        ctx = RecordingContext()

        mu = ctx.sample("mu", Normal(0, 1))
        sigma = ctx.sample("sigma", Gamma(2, 2))
        ctx.observe("y", Normal(mu, sigma), 1.5)

        summary = ctx.summary()
        assert "Parameters: 2" in summary
        assert "Operations: 3" in summary
        assert "[0] mu" in summary
        assert "[1] sigma" in summary


class TestModelValidation:
    """Test model validation."""

    @pytest.mark.unit
    def test_empty_model_validation(self):
        """Test validation of empty models."""
        ctx = RecordingContext()

        with pytest.raises(ValidationError) as exc:
            validate_model(ctx)
        assert "no parameters" in str(exc.value)

    @pytest.mark.unit
    def test_no_observations_validation(self):
        """Test validation of models without observations."""
        ctx = RecordingContext()
        ctx.sample("mu", Normal(0, 1))

        with pytest.raises(ValidationError) as exc:
            validate_model(ctx)
        assert "no observations" in str(exc.value)

    @pytest.mark.unit
    def test_duplicate_names_validation(self):
        """Test validation of duplicate parameter names."""
        ctx = RecordingContext()
        ctx.param_names = ["mu", "sigma", "mu"]  # Duplicate
        ctx.param_count = 3
        ctx.operations = [{"type": "sample", "name": "mu"}, {"type": "observe", "name": "y"}]

        with pytest.raises(ValidationError) as exc:
            validate_model(ctx)
        assert "Duplicate parameter names" in str(exc.value)

    @pytest.mark.unit
    def test_valid_model(self):
        """Test validation of a valid model."""
        ctx = RecordingContext()
        mu = ctx.sample("mu", Normal(0, 1))
        ctx.observe("y", Normal(mu, 1), 2.5)

        # Should not raise
        validate_model(ctx)


class TestLazyProgramIntegration:
    """Test integration with Rust lazy program."""

    @pytest.mark.integration
    def test_simple_model_to_rust(self):
        """Test converting a simple model to Rust format."""
        ctx = RecordingContext()

        mu = ctx.sample("mu", Normal(0, 10))
        sigma = ctx.sample("sigma", Exponential(1))
        ctx.observe("y", Normal(mu, sigma), 2.5)

        # Get Rust program specification
        spec = ctx.to_rust_program()

        assert spec["num_params"] == 2
        assert len(spec["operations"]) == 3

        # Check sample operations
        op = spec["operations"][0]
        assert op["type"] == "sample"
        assert op["name"] == "mu"
        assert op["distribution"]["type"] == "Normal"

        # Check observe operation
        op = spec["operations"][2]
        assert op["type"] == "observe"
        assert op["value"] == 2.5

    @pytest.mark.integration
    def test_hierarchical_model_to_rust(self):
        """Test converting a hierarchical model."""
        ctx = RecordingContext()

        # Group-level parameters
        mu_global = ctx.sample("mu_global", Normal(0, 10))
        sigma_global = ctx.sample("sigma_global", Exponential(1))

        # Individual parameters (dependent on group)
        mu_i = ctx.sample("mu_i", Normal(mu_global, sigma_global))

        # Observations
        ctx.observe("y", Normal(mu_i, 1), [1.2, 1.5, 1.8])

        spec = ctx.to_rust_program()

        # Check dependency encoding
        mu_i_op = spec["operations"][2]
        assert mu_i_op["distribution"]["mu"]["type"] == "param"
        assert mu_i_op["distribution"]["mu"]["index"] == 0  # mu_global
        assert mu_i_op["distribution"]["sigma"]["type"] == "param"
        assert mu_i_op["distribution"]["sigma"]["index"] == 1  # sigma_global


class TestEdgeCases:
    """Test edge cases and error conditions."""

    @pytest.mark.integration
    def test_invalid_distribution_type(self):
        """Test handling of invalid distribution types."""
        ctx = RecordingContext()

        # Try to use a non-LazyDistribution
        with pytest.raises(TypeError) as exc:
            ctx.sample("x", "not_a_distribution")
        assert "Expected LazyDistribution" in str(exc.value)

    @pytest.mark.integration
    def test_complex_arithmetic_chains(self):
        """Test complex chains of arithmetic operations."""
        a = Symbolic("a", 0)
        b = Symbolic("b", 1)
        c = Symbolic("c", 2)

        # Complex expression: (a + b) * c / (a - 1)
        result = ((a + b) * c) / (a - 1)

        spec = to_rust_value_spec(result)
        assert spec["type"] == "op"
        assert spec["op"] == "div"

    @pytest.mark.integration
    def test_zero_parameters_edge_case(self):
        """Test model with observations but no parameters."""
        ctx = RecordingContext()

        # Only observations, no sampling
        ctx.observe("y", Normal(0, 1), 2.5)

        assert ctx.param_count == 0
        assert len(ctx.operations) == 1

    @pytest.mark.integration
    def test_large_number_of_parameters(self):
        """Test model with many parameters."""
        ctx = RecordingContext()

        # Create 100 parameters
        params = []
        for i in range(100):
            p = ctx.sample(f"param_{i}", Normal(0, 1))
            params.append(p)

        assert ctx.param_count == 100
        assert len(ctx.param_names) == 100

        # Use some in a dependent distribution
        mean = params[0] + params[1]
        ctx.observe("y", Normal(mean, 1), 0.5)

        spec = ctx.to_rust_program()
        assert spec["num_params"] == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
