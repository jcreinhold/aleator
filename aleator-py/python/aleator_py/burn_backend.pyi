"""Type stubs for Burn autodiff backend."""

from typing import overload

class AutodiffScalar:
    """Scalar value with automatic differentiation support."""

    def __init__(self, value: float, requires_grad: bool = True) -> None:
        """Create a new autodiff scalar.

        Args:
            value: The scalar value.
            requires_grad: Whether to track gradients for this scalar.

        Raises:
            RuntimeError: If burn backend is not available.

        """

    def value(self) -> float:
        """Get the scalar value as float."""

    def exp(self) -> AutodiffScalar:
        """Compute exponential."""

    def log(self) -> AutodiffScalar:
        """Compute natural logarithm."""

    def sqrt(self) -> AutodiffScalar:
        """Compute square root."""

    def pow(self, exponent: AutodiffScalar) -> AutodiffScalar:
        """Compute power."""

    def sin(self) -> AutodiffScalar:
        """Compute sine."""

    def cos(self) -> AutodiffScalar:
        """Compute cosine."""

    def __add__(self, other: AutodiffScalar) -> AutodiffScalar: ...
    def __sub__(self, other: AutodiffScalar) -> AutodiffScalar: ...
    def __mul__(self, other: AutodiffScalar) -> AutodiffScalar: ...
    def __truediv__(self, other: AutodiffScalar) -> AutodiffScalar: ...
    def __neg__(self) -> AutodiffScalar: ...
    def __repr__(self) -> str: ...

class Gradients:
    """Result of backward propagation containing gradients."""

    def get(self, name: str) -> float | None:
        """Get gradient for a specific variable by name."""

    def all(self) -> dict[str, float]:
        """Get all gradients as a dictionary."""

    def __repr__(self) -> str: ...

@overload
def backward(output: AutodiffScalar, inputs: None = None) -> Gradients: ...
@overload
def backward(output: AutodiffScalar, inputs: list[tuple[str, AutodiffScalar]]) -> Gradients: ...
def is_burn_backend_available() -> bool:
    """Check if burn backend is available."""
