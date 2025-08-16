"""Lazy distribution classes that work with symbolic values.

These distributions don't validate parameters during construction, allowing
them to work with symbolic values during model recording.
"""

from __future__ import annotations

from typing import Any

from .symbolic import SymbolicValue, ensure_symbolic, to_rust_value_spec


class LazyDistribution:
    """Base class for lazy distributions."""

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to specification for Rust deserialization.

        Returns:
            Dictionary with distribution type and parameters

        """
        raise NotImplementedError("Subclasses must implement to_rust_spec")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(...)"


class Normal(LazyDistribution):
    """Normal (Gaussian) distribution.

    Parameters can be concrete values or symbolic expressions.
    """

    def __init__(self, mu: float | SymbolicValue, sigma: float | SymbolicValue):
        """Initialize Normal distribution.

        Args:
            mu: Mean (location parameter)
            sigma: Standard deviation (scale parameter, must be positive)

        """
        self.mu = ensure_symbolic(mu)
        self.sigma = ensure_symbolic(sigma)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Normal", "mu": to_rust_value_spec(self.mu), "sigma": to_rust_value_spec(self.sigma)}

    def __repr__(self) -> str:
        return f"Normal(mu={self.mu}, sigma={self.sigma})"


class Gamma(LazyDistribution):
    """Gamma distribution.

    Parameterized by shape and rate (both must be positive).
    """

    def __init__(self, shape: float | SymbolicValue, rate: float | SymbolicValue):
        """Initialize Gamma distribution.

        Args:
            shape: Shape parameter (alpha > 0)
            rate: Rate parameter (beta > 0)

        """
        self.shape = ensure_symbolic(shape)
        self.rate = ensure_symbolic(rate)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Gamma", "shape": to_rust_value_spec(self.shape), "rate": to_rust_value_spec(self.rate)}

    def __repr__(self) -> str:
        return f"Gamma(shape={self.shape}, rate={self.rate})"


class Beta(LazyDistribution):
    """Beta distribution.

    Parameterized by alpha and beta (both must be positive).
    """

    def __init__(self, alpha: float | SymbolicValue, beta: float | SymbolicValue):
        """Initialize Beta distribution.

        Args:
            alpha: First shape parameter (alpha > 0)
            beta: Second shape parameter (beta > 0)

        """
        self.alpha = ensure_symbolic(alpha)
        self.beta = ensure_symbolic(beta)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Beta", "alpha": to_rust_value_spec(self.alpha), "beta": to_rust_value_spec(self.beta)}

    def __repr__(self) -> str:
        return f"Beta(alpha={self.alpha}, beta={self.beta})"


class Uniform(LazyDistribution):
    """Uniform distribution.

    Continuous uniform distribution on [low, high].
    """

    def __init__(self, low: float | SymbolicValue, high: float | SymbolicValue):
        """Initialize Uniform distribution.

        Args:
            low: Lower bound
            high: Upper bound (must be > low)

        """
        self.low = ensure_symbolic(low)
        self.high = ensure_symbolic(high)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Uniform", "low": to_rust_value_spec(self.low), "high": to_rust_value_spec(self.high)}

    def __repr__(self) -> str:
        return f"Uniform(low={self.low}, high={self.high})"


class Exponential(LazyDistribution):
    """Exponential distribution.

    Parameterized by rate (lambda).
    """

    def __init__(self, rate: float | SymbolicValue):
        """Initialize Exponential distribution.

        Args:
            rate: Rate parameter (lambda > 0)

        """
        self.rate = ensure_symbolic(rate)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Exponential", "rate": to_rust_value_spec(self.rate)}

    def __repr__(self) -> str:
        return f"Exponential(rate={self.rate})"


class Cauchy(LazyDistribution):
    """Cauchy distribution.

    Heavy-tailed distribution with location and scale parameters.
    """

    def __init__(self, location: float | SymbolicValue, scale: float | SymbolicValue):
        """Initialize Cauchy distribution.

        Args:
            location: Location parameter (median)
            scale: Scale parameter (> 0)

        """
        self.location = ensure_symbolic(location)
        self.scale = ensure_symbolic(scale)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {
            "type": "Cauchy",
            "location": to_rust_value_spec(self.location),
            "scale": to_rust_value_spec(self.scale),
        }

    def __repr__(self) -> str:
        return f"Cauchy(location={self.location}, scale={self.scale})"


class HalfCauchy(LazyDistribution):
    """Half-Cauchy distribution.

    Cauchy distribution truncated to positive values.
    Commonly used as a prior for scale parameters.
    """

    def __init__(self, scale: float | SymbolicValue):
        """Initialize Half-Cauchy distribution.

        Args:
            scale: Scale parameter (> 0)

        """
        self.scale = ensure_symbolic(scale)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "HalfCauchy", "scale": to_rust_value_spec(self.scale)}

    def __repr__(self) -> str:
        return f"HalfCauchy(scale={self.scale})"


class HalfNormal(LazyDistribution):
    """Half-Normal distribution.

    Normal distribution truncated to positive values.
    """

    def __init__(self, sigma: float | SymbolicValue):
        """Initialize Half-Normal distribution.

        Args:
            sigma: Standard deviation parameter (> 0)

        """
        self.sigma = ensure_symbolic(sigma)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "HalfNormal", "sigma": to_rust_value_spec(self.sigma)}

    def __repr__(self) -> str:
        return f"HalfNormal(sigma={self.sigma})"


class StudentT(LazyDistribution):
    """Student's t-distribution.

    Heavy-tailed distribution with degrees of freedom parameter.
    """

    def __init__(
        self,
        df: float | SymbolicValue,
        loc: float | SymbolicValue = 0.0,
        scale: float | SymbolicValue = 1.0,
    ):
        """Initialize Student's t-distribution.

        Args:
            df: Degrees of freedom (> 0)
            loc: Location parameter
            scale: Scale parameter (> 0)

        """
        self.df = ensure_symbolic(df)
        self.loc = ensure_symbolic(loc)
        self.scale = ensure_symbolic(scale)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {
            "type": "StudentT",
            "df": to_rust_value_spec(self.df),
            "loc": to_rust_value_spec(self.loc),
            "scale": to_rust_value_spec(self.scale),
        }

    def __repr__(self) -> str:
        return f"StudentT(df={self.df}, loc={self.loc}, scale={self.scale})"


class Bernoulli(LazyDistribution):
    """Bernoulli distribution.

    Binary distribution with probability p of success.
    """

    def __init__(self, p: float | SymbolicValue):
        """Initialize Bernoulli distribution.

        Args:
            p: Probability of success (0 <= p <= 1)

        """
        self.p = ensure_symbolic(p)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Bernoulli", "p": to_rust_value_spec(self.p)}

    def __repr__(self) -> str:
        return f"Bernoulli(p={self.p})"


class Categorical(LazyDistribution):
    """Categorical distribution.

    Discrete distribution over K categories.
    """

    def __init__(self, probs: list[SymbolicValue | float] | SymbolicValue):
        """Initialize Categorical distribution.

        Args:
            probs: Probabilities for each category (must sum to 1)

        """
        # Handle list of probabilities
        if isinstance(probs, list):
            self.probs: list[SymbolicValue] | SymbolicValue = [ensure_symbolic(p) for p in probs]
        else:
            # Single symbolic value representing all probabilities
            self.probs = ensure_symbolic(probs)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        if isinstance(self.probs, list):
            return {"type": "Categorical", "probs": [to_rust_value_spec(p) for p in self.probs]}
        else:
            return {"type": "Categorical", "probs": to_rust_value_spec(self.probs)}

    def __repr__(self) -> str:
        return f"Categorical(probs={self.probs})"


class Poisson(LazyDistribution):
    """Poisson distribution.

    Discrete distribution for count data.
    """

    def __init__(self, rate: float | SymbolicValue):
        """Initialize Poisson distribution.

        Args:
            rate: Rate parameter (lambda > 0)

        """
        self.rate = ensure_symbolic(rate)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Poisson", "rate": to_rust_value_spec(self.rate)}

    def __repr__(self) -> str:
        return f"Poisson(rate={self.rate})"


class Binomial(LazyDistribution):
    """Binomial distribution.

    Number of successes in n independent Bernoulli trials.
    """

    def __init__(self, n: int | SymbolicValue, p: float | SymbolicValue):
        """Initialize Binomial distribution.

        Args:
            n: Number of trials (n >= 0)
            p: Probability of success per trial (0 <= p <= 1)

        """
        self.n = ensure_symbolic(n)
        self.p = ensure_symbolic(p)

    def to_rust_spec(self) -> dict[str, Any]:
        """Convert to Rust specification format."""
        return {"type": "Binomial", "n": to_rust_value_spec(self.n), "p": to_rust_value_spec(self.p)}

    def __repr__(self) -> str:
        return f"Binomial(n={self.n}, p={self.p})"


# Convenience functions for creating distributions
def normal(mu: float | SymbolicValue, sigma: float | SymbolicValue) -> Normal:
    """Create a Normal distribution."""
    return Normal(mu, sigma)


def gamma(shape: float | SymbolicValue, rate: float | SymbolicValue) -> Gamma:
    """Create a Gamma distribution."""
    return Gamma(shape, rate)


def beta(alpha: float | SymbolicValue, beta_param: float | SymbolicValue) -> Beta:
    """Create a Beta distribution."""
    return Beta(alpha, beta_param)


def uniform(low: float | SymbolicValue, high: float | SymbolicValue) -> Uniform:
    """Create a Uniform distribution."""
    return Uniform(low, high)


def exponential(rate: float | SymbolicValue) -> Exponential:
    """Create an Exponential distribution."""
    return Exponential(rate)


def cauchy(location: float | SymbolicValue, scale: float | SymbolicValue) -> Cauchy:
    """Create a Cauchy distribution."""
    return Cauchy(location, scale)


def half_cauchy(scale: float | SymbolicValue) -> HalfCauchy:
    """Create a Half-Cauchy distribution."""
    return HalfCauchy(scale)


def half_normal(sigma: float | SymbolicValue) -> HalfNormal:
    """Create a Half-Normal distribution."""
    return HalfNormal(sigma)


def student_t(
    df: float | SymbolicValue, loc: float | SymbolicValue = 0.0, scale: float | SymbolicValue = 1.0
) -> StudentT:
    """Create a Student's t-distribution."""
    return StudentT(df, loc, scale)


def bernoulli(p: float | SymbolicValue) -> Bernoulli:
    """Create a Bernoulli distribution."""
    return Bernoulli(p)


def categorical(probs: list[SymbolicValue | float] | SymbolicValue) -> Categorical:
    """Create a Categorical distribution."""
    return Categorical(probs)


def poisson(rate: float | SymbolicValue) -> Poisson:
    """Create a Poisson distribution."""
    return Poisson(rate)


def binomial(n: int | SymbolicValue, p: float | SymbolicValue) -> Binomial:
    """Create a Binomial distribution."""
    return Binomial(n, p)
