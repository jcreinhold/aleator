"""Recording context for capturing model structure with symbolic values.

This context records all sampling and observation operations during model
definition, building a program that can be replayed with different parameter
values.
"""

import json
from typing import Any

from .lazy_distributions import LazyDistribution
from .symbolic import Symbolic


class RecordingContext:
    """Context that records model operations with symbolic values.

    This context is used during the model definition phase to capture
    the structure of the probabilistic model. It returns symbolic values
    for samples, allowing dependent distributions to be defined naturally.
    """

    def __init__(self) -> None:
        """Initialize an empty recording context."""
        self.operations: list[dict[str, Any]] = []
        self.param_count: int = 0
        self.param_names: list[str] = []
        self.observed_data: dict[str, float] = {}

    def sample(self, name: str, distribution: LazyDistribution) -> Symbolic:
        """Record a sample operation and return a symbolic value.

        Args:
            name: Name of the parameter to sample
            distribution: Lazy distribution to sample from

        Returns:
            Symbolic value representing the sampled parameter

        Raises:
            TypeError: If distribution is not a LazyDistribution

        """
        if not isinstance(distribution, LazyDistribution):
            raise TypeError(
                f"Expected LazyDistribution, got {type(distribution).__name__}. "
                f"Use aleator distributions like aleator.normal(), aleator.gamma(), etc."
            )

        # Create symbolic value for this parameter
        param = Symbolic(name, self.param_count)
        self.param_count += 1
        self.param_names.append(name)

        # Record the sample operation
        self.operations.append(
            {"type": "sample", "name": name, "distribution": distribution.to_rust_spec(), "param_idx": param.param_idx}
        )

        return param

    def observe(self, name: str, distribution: LazyDistribution, value: float | list[float]) -> None:
        """Record an observe operation.

        Args:
            name: Name of the observation
            distribution: Lazy distribution for the likelihood
            value: Observed data value(s)

        Raises:
            TypeError: If distribution is not a LazyDistribution

        """
        if not isinstance(distribution, LazyDistribution):
            raise TypeError(
                f"Expected LazyDistribution, got {type(distribution).__name__}. "
                f"Use aleator distributions like aleator.normal(), aleator.gamma(), etc."
            )

        # Handle both single values and lists
        if isinstance(value, list):
            # Record multiple observations
            for i, v in enumerate(value):
                obs_name = f"{name}_{i}"
                self.operations.append(
                    {
                        "type": "observe",
                        "name": obs_name,
                        "distribution": distribution.to_rust_spec(),
                        "value": float(v),
                    }
                )
                self.observed_data[obs_name] = float(v)
        else:
            # Single observation
            self.operations.append(
                {"type": "observe", "name": name, "distribution": distribution.to_rust_spec(), "value": float(value)}
            )
            self.observed_data[name] = float(value)

    def to_rust_program(self) -> dict[str, Any]:
        """Convert recorded operations to Rust program specification.

        Returns:
            Dictionary containing program specification for Rust

        """
        return {
            "operations": self.operations,
            "num_params": self.param_count,
            "param_names": self.param_names,
            "observed_data": self.observed_data,
        }

    def to_json(self) -> str:
        """Serialize the recorded program to JSON.

        Returns:
            JSON string representation of the program

        """
        return json.dumps(self.to_rust_program(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "RecordingContext":
        """Deserialize a recording context from JSON.

        Args:
            json_str: JSON string to deserialize

        Returns:
            RecordingContext with loaded operations

        """
        data = json.loads(json_str)
        ctx = cls()
        ctx.operations = data["operations"]
        ctx.param_count = data["num_params"]
        ctx.param_names = data["param_names"]
        ctx.observed_data = data.get("observed_data", {})
        return ctx

    def get_param_names(self) -> list[str]:
        """Get list of parameter names in order.

        Returns:
            List of parameter names

        """
        return self.param_names.copy()

    def get_num_params(self) -> int:
        """Get the number of parameters in the model.

        Returns:
            Number of parameters

        """
        return self.param_count

    def summary(self) -> str:
        """Get a human-readable summary of the recorded model.

        Returns:
            String summary of the model structure

        """
        lines = [
            "Recorded Model Summary",
            "=" * 40,
            f"Parameters: {self.param_count}",
            f"Operations: {len(self.operations)}",
            "",
            "Parameters:",
        ]

        for i, name in enumerate(self.param_names):
            lines.append(f"  [{i}] {name}")

        lines.append("")
        lines.append("Operations:")

        for op in self.operations:
            if op["type"] == "sample":
                dist_type = op["distribution"]["type"]
                lines.append(f"  sample '{op['name']}' ~ {dist_type}")
            elif op["type"] == "observe":
                dist_type = op["distribution"]["type"]
                lines.append(f"  observe '{op['name']}' ~ {dist_type} = {op['value']}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"RecordingContext(params={self.param_count}, operations={len(self.operations)})"


class ValidationError(Exception):
    """Raised when model validation fails."""


def validate_model(ctx: RecordingContext) -> None:
    """Validate a recorded model for common issues.

    Args:
        ctx: Recording context to validate

    Raises:
        ValidationError: If the model has issues

    """
    if ctx.param_count == 0:
        raise ValidationError("Model has no parameters to sample")

    if len(ctx.operations) == 0:
        raise ValidationError("Model has no operations")

    # Check for at least one observe
    has_observe = any(op["type"] == "observe" for op in ctx.operations)
    if not has_observe:
        raise ValidationError("Model has no observations (no likelihood)")

    # Check parameter names are unique
    if len(set(ctx.param_names)) != len(ctx.param_names):
        duplicates = [name for name in ctx.param_names if ctx.param_names.count(name) > 1]
        raise ValidationError(f"Duplicate parameter names: {duplicates}")

    # TODO: Add more validation as needed
    # - Check for unused parameters
    # - Check for circular dependencies
    # - Validate distribution parameters are in valid ranges
