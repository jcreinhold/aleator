"""Symbolic value system for lazy distribution evaluation.

This module provides symbolic values that can be used during model recording
to capture parameter dependencies without needing concrete values.
"""

from dataclasses import dataclass
from typing import Any, Union

# Forward declaration for type hints
SymbolicValue = Union["Symbolic", "SymbolicOp", float]


@dataclass
class Symbolic:
    """Represents a symbolic parameter value during model recording.

    Attributes:
        name: Parameter name for debugging
        param_idx: Index in the parameter vector

    """

    name: str
    param_idx: int

    def __float__(self) -> float:
        """Prevent conversion to float during recording."""
        raise ValueError(
            f"Cannot convert symbolic value '{self.name}' to float during recording. "
            "This usually means a distribution is trying to validate parameters too early."
        )

    def __repr__(self) -> str:
        return f"Symbolic({self.name}, idx={self.param_idx})"

    # Arithmetic operations return symbolic operations
    def __add__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("add", self, ensure_symbolic(other))

    def __radd__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("add", ensure_symbolic(other), self)

    def __sub__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("sub", self, ensure_symbolic(other))

    def __rsub__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("sub", ensure_symbolic(other), self)

    def __mul__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("mul", self, ensure_symbolic(other))

    def __rmul__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("mul", ensure_symbolic(other), self)

    def __truediv__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("div", self, ensure_symbolic(other))

    def __rtruediv__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("div", ensure_symbolic(other), self)

    def __neg__(self) -> "SymbolicOp":
        return SymbolicOp("neg", self, None)

    def __pow__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("pow", self, ensure_symbolic(other))

    def __rpow__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("pow", ensure_symbolic(other), self)


@dataclass
class SymbolicOp:
    """Represents an operation on symbolic values.

    Attributes:
        op: Operation name ('add', 'sub', 'mul', 'div', 'pow', 'neg')
        left: Left operand
        right: Right operand (None for unary operations like 'neg')

    """

    op: str
    left: SymbolicValue
    right: SymbolicValue | None

    def __float__(self) -> float:
        """Prevent conversion to float during recording."""
        raise ValueError(
            f"Cannot convert symbolic operation '{self.op}' to float during recording. "
            "Operations on symbolic values remain symbolic until execution."
        )

    def __repr__(self) -> str:
        if self.right is None:
            return f"SymbolicOp({self.op}, {self.left})"
        return f"SymbolicOp({self.op}, {self.left}, {self.right})"

    # Chain operations
    def __add__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("add", self, ensure_symbolic(other))

    def __radd__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("add", ensure_symbolic(other), self)

    def __sub__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("sub", self, ensure_symbolic(other))

    def __rsub__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("sub", ensure_symbolic(other), self)

    def __mul__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("mul", self, ensure_symbolic(other))

    def __rmul__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("mul", ensure_symbolic(other), self)

    def __truediv__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("div", self, ensure_symbolic(other))

    def __rtruediv__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("div", ensure_symbolic(other), self)

    def __neg__(self) -> "SymbolicOp":
        return SymbolicOp("neg", self, None)

    def __pow__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("pow", self, ensure_symbolic(other))

    def __rpow__(self, other: SymbolicValue) -> "SymbolicOp":
        return SymbolicOp("pow", ensure_symbolic(other), self)


# SymbolicValue type is already defined at the top of the file
def ensure_symbolic(value: Any) -> SymbolicValue:
    """Convert value to symbolic representation if needed.

    Args:
        value: Value to convert

    Returns:
        Symbolic, SymbolicOp, or float value

    Raises:
        TypeError: If value cannot be converted to symbolic

    """
    if isinstance(value, Symbolic | SymbolicOp):
        return value
    elif isinstance(value, int | float):
        return float(value)
    else:
        raise TypeError(
            f"Cannot convert {type(value).__name__} to symbolic. Expected Symbolic, SymbolicOp, float, or int."
        )


def resolve_value(value: SymbolicValue, params: dict[int, float]) -> float:  # noqa: PLR0911, PLR0912
    """Resolve a symbolic value given concrete parameter values.

    Args:
        value: Symbolic value to resolve
        params: Dictionary mapping parameter indices to values

    Returns:
        Resolved float value

    Raises:
        KeyError: If a required parameter is missing
        ValueError: If an unknown operation is encountered

    """
    if isinstance(value, float | int):
        return float(value)

    elif isinstance(value, Symbolic):
        if value.param_idx not in params:
            raise KeyError(
                f"Parameter '{value.name}' (index {value.param_idx}) not found in params. "
                f"Available indices: {sorted(params.keys())}"
            )
        return params[value.param_idx]

    elif isinstance(value, SymbolicOp):
        left = resolve_value(value.left, params)

        if value.op == "neg":
            return -left

        # Binary operations
        if value.right is None:
            raise ValueError(f"Binary operation '{value.op}' missing right operand")

        right = resolve_value(value.right, params)

        if value.op == "add":
            return left + right
        elif value.op == "sub":
            return left - right
        elif value.op == "mul":
            return left * right
        elif value.op == "div":
            if abs(right) < 1e-10:
                raise ValueError(f"Division by near-zero value: {right}")
            return left / right
        elif value.op == "pow":
            return float(left**right)
        else:
            raise ValueError(f"Unknown operation: {value.op}")

    else:
        raise TypeError(f"Cannot resolve value of type {type(value).__name__}")


def to_rust_value_spec(value: SymbolicValue) -> dict[str, Any]:
    """Convert symbolic value to Rust ValueSpec representation.

    Args:
        value: Symbolic value to convert

    Returns:
        Dictionary representation for Rust deserialization

    """
    if isinstance(value, float | int):
        return {"type": "constant", "value": float(value)}

    elif isinstance(value, Symbolic):
        return {"type": "param", "index": value.param_idx}

    elif isinstance(value, SymbolicOp):
        if value.op == "neg":
            # Represent negation as 0 - x
            return {
                "type": "op",
                "op": "sub",
                "left": {"type": "constant", "value": 0.0},
                "right": to_rust_value_spec(value.left),
            }
        else:
            if value.right is None:
                raise ValueError(f"Binary operation '{value.op}' missing right operand")
            return {
                "type": "op",
                "op": value.op,
                "left": to_rust_value_spec(value.left),
                "right": to_rust_value_spec(value.right),
            }

    else:
        raise TypeError(f"Cannot convert {type(value).__name__} to Rust spec")
