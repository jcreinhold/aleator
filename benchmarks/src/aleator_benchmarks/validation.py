"""Statistical validation framework for benchmark results."""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ValidationResult:
    """Results of statistical validation between Aleator and reference implementations."""

    # Statistical equivalence tests
    ks_test_p_value: float
    wasserstein_distance: float
    mean_absolute_error: float
    coverage_probability: float

    # Performance metrics
    effective_sample_size_ratio: float
    memory_usage_ratio: float
    time_ratio: float

    # Convergence diagnostics
    aleator_r_hat: float
    reference_r_hat: float
    aleator_ess: float
    reference_ess: float

    def is_mathematically_equivalent(self, tolerance: float = 0.01) -> bool:
        """Check if Aleator implementation is mathematically equivalent to reference."""
        return (
            self.ks_test_p_value > 0.05  # Distributions are statistically equivalent
            and self.mean_absolute_error < tolerance  # Means agree within tolerance
            and self.coverage_probability > 0.93  # Proper uncertainty quantification
            and self.aleator_r_hat < 1.01  # Aleator converged
            and self.reference_r_hat < 1.01  # Reference converged
        )

    def is_performance_competitive(self) -> bool:
        """Check if Aleator performance is competitive with reference."""
        return (
            self.effective_sample_size_ratio >= 0.8  # ESS within 20%
            and self.memory_usage_ratio <= 1.2  # Memory within 20%
            and self.time_ratio <= 1.1  # Time within 10%
        )


def kolmogorov_smirnov_test(samples1: np.ndarray, samples2: np.ndarray) -> tuple[float, float]:
    """Perform two-sample Kolmogorov-Smirnov test."""
    # Guard against empty samples
    if len(samples1) == 0 or len(samples2) == 0:
        return 1.0, 0.0  # Maximum disagreement, minimum p-value
    statistic, p_value = stats.ks_2samp(samples1, samples2)
    return statistic, p_value


def wasserstein_distance(samples1: np.ndarray, samples2: np.ndarray) -> float:
    """Compute Wasserstein (Earth Mover's) distance between two samples."""
    # Guard against empty samples
    if len(samples1) == 0 or len(samples2) == 0:
        return np.inf  # Return infinity for empty distributions
    return stats.wasserstein_distance(samples1, samples2)


def coverage_probability(
    samples: np.ndarray,
    true_value: float,
    confidence_level: float = 0.95,
) -> float:
    """Compute coverage probability of credible intervals."""
    # Guard against empty samples
    if len(samples) == 0:
        return 0.0  # No coverage if no samples

    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100

    lower = np.percentile(samples, lower_percentile)
    upper = np.percentile(samples, upper_percentile)

    return float(lower <= true_value <= upper)


def effective_sample_size(samples: np.ndarray) -> float:
    """Compute effective sample size using autocorrelation."""
    # Guard against empty samples
    if len(samples) == 0:
        return 0.0

    # Simple ESS approximation - in practice would use more sophisticated methods
    n = len(samples)

    # Compute autocorrelation
    def autocorr(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
        if max_lag is None:
            max_lag = min(n // 4, 200)  # Reasonable default

        # Center the data
        x_centered = x - np.mean(x)

        # Compute autocorrelation using FFT
        f_transform = np.fft.fft(x_centered, n=2 * n)
        autocorr_fft = np.fft.ifft(f_transform * np.conj(f_transform)).real
        autocorr_fft = autocorr_fft[: max_lag + 1] / autocorr_fft[0]

        return np.asarray(autocorr_fft)

    # Compute autocorrelation
    rho = autocorr(samples)

    # Find first negative autocorrelation
    first_negative = np.where(rho < 0)[0]
    cutoff = first_negative[0] if len(first_negative) > 0 else len(rho)

    # Compute integrated autocorrelation time
    tau_int = 1 + 2 * np.sum(rho[1:cutoff]) if cutoff > 1 else 1.0

    # Effective Sample Size calculation
    ess = n / (2 * tau_int + 1)
    return max(1.0, ess)  # ESS should be at least 1


def r_hat_diagnostic(chains: list[np.ndarray]) -> float:
    """Compute Gelman-Rubin R-hat convergence diagnostic."""
    if len(chains) < 2:
        raise ValueError("Need at least 2 chains for R-hat computation")

    n_samples = len(chains[0])

    # Check all chains have same length
    if not all(len(chain) == n_samples for chain in chains):
        raise ValueError("All chains must have the same length")

    # Convert to numpy array for easier computation
    chain_array = np.array(chains)  # Shape: (n_chains, n_samples)

    # Compute chain means
    chain_means = np.mean(chain_array, axis=1)

    # Between-chain variance
    between_chain_var = n_samples * np.var(chain_means, ddof=1)

    # Within-chain variance
    within_chain_var = np.mean([np.var(chain, ddof=1) for chain in chains])

    # Marginal posterior variance estimate
    var_plus = ((n_samples - 1) / n_samples) * within_chain_var + (1 / n_samples) * between_chain_var

    # R-hat
    r_hat = np.sqrt(var_plus / within_chain_var)

    return float(r_hat)


def validate_posterior_equivalence(
    aleator_samples: np.ndarray,
    reference_samples: np.ndarray,
    aleator_chains: list[np.ndarray] | None = None,
    reference_chains: list[np.ndarray] | None = None,
    true_value: float | None = None,
    aleator_timing: dict[str, float] | None = None,
    reference_timing: dict[str, float] | None = None,
) -> ValidationResult:
    """Validate that Aleator produces equivalent results to reference implementation."""
    # Statistical tests
    ks_statistic, ks_p_value = kolmogorov_smirnov_test(aleator_samples, reference_samples)
    wasserstein_dist = wasserstein_distance(aleator_samples, reference_samples)

    # Mean absolute error
    aleator_mean = np.mean(aleator_samples) if len(aleator_samples) > 0 else np.nan
    reference_mean = np.mean(reference_samples) if len(reference_samples) > 0 else np.nan
    mean_error = (
        abs(aleator_mean - reference_mean) if not (np.isnan(aleator_mean) or np.isnan(reference_mean)) else np.inf
    )

    # Coverage probability (if true value is known)
    if true_value is not None:
        coverage_prob = coverage_probability(aleator_samples, true_value)
    else:
        # Use reference as "truth" if no analytical solution
        coverage_prob = coverage_probability(aleator_samples, reference_mean)

    # Effective sample size ratio
    aleator_ess = effective_sample_size(aleator_samples)
    reference_ess = effective_sample_size(reference_samples)
    ess_ratio = aleator_ess / reference_ess if reference_ess > 0 else 1.0

    # R-hat diagnostics
    aleator_r_hat = 1.0
    reference_r_hat = 1.0

    if aleator_chains and len(aleator_chains) > 1:
        try:
            aleator_r_hat = r_hat_diagnostic(aleator_chains)
        except ValueError:
            aleator_r_hat = float("nan")

    if reference_chains and len(reference_chains) > 1:
        try:
            reference_r_hat = r_hat_diagnostic(reference_chains)
        except ValueError:
            reference_r_hat = float("nan")

    # Performance ratios (defaults if not provided)
    memory_ratio = 1.0
    time_ratio = 1.0

    if aleator_timing and reference_timing:
        if "memory_mb" in aleator_timing and "memory_mb" in reference_timing:
            memory_ratio = aleator_timing["memory_mb"] / reference_timing["memory_mb"]

        if "elapsed_seconds" in aleator_timing and "elapsed_seconds" in reference_timing:
            time_ratio = aleator_timing["elapsed_seconds"] / reference_timing["elapsed_seconds"]

    return ValidationResult(
        ks_test_p_value=ks_p_value,
        wasserstein_distance=wasserstein_dist,
        mean_absolute_error=mean_error,
        coverage_probability=coverage_prob,
        effective_sample_size_ratio=ess_ratio,
        memory_usage_ratio=memory_ratio,
        time_ratio=time_ratio,
        aleator_r_hat=aleator_r_hat,
        reference_r_hat=reference_r_hat,
        aleator_ess=aleator_ess,
        reference_ess=reference_ess,
    )
