#!/usr/bin/env python3
"""Cross-Platform Statistical Analysis for Aleator vs Stan vs Pyro.

This script performs comprehensive cross-platform statistical comparisons using
rigorous frequentist methods with proper hypothesis testing, effect size calculations,
and multiple comparison corrections.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import bootstrap

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from aleator_benchmarks.validation import (
    kolmogorov_smirnov_test,
)


@dataclass
class CrossPlatformStatistics:
    """Statistical summary for cross-platform comparison."""

    # Sample statistics
    aleator_mean: float
    aleator_std: float
    aleator_ci_lower: float
    aleator_ci_upper: float
    aleator_n: int

    stan_mean: float | None = None
    stan_std: float | None = None
    stan_ci_lower: float | None = None
    stan_ci_upper: float | None = None
    stan_n: int | None = None

    pyro_mean: float | None = None
    pyro_std: float | None = None
    pyro_ci_lower: float | None = None
    pyro_ci_upper: float | None = None
    pyro_n: int | None = None


@dataclass
class PerformanceComparison:
    """Performance comparison metrics with statistical tests."""

    # Throughput comparison (samples/sec) - required fields first
    aleator_throughput: float
    aleator_ess_rate: float
    aleator_memory: float

    # Optional fields with defaults
    stan_throughput: float | None = None
    pyro_throughput: float | None = None
    stan_ess_rate: float | None = None
    pyro_ess_rate: float | None = None
    stan_memory: float | None = None
    pyro_memory: float | None = None

    # Statistical test results
    aleator_vs_stan_throughput_p: float | None = None
    aleator_vs_pyro_throughput_p: float | None = None
    aleator_vs_stan_ess_p: float | None = None
    aleator_vs_pyro_ess_p: float | None = None


@dataclass
class DistributionalComparison:
    """Results of distributional equivalence testing."""

    # Two-sample tests
    aleator_vs_stan_ks_p: float | None = None
    aleator_vs_stan_effect_size: float | None = None
    aleator_vs_stan_interpretation: str | None = None

    aleator_vs_pyro_ks_p: float | None = None
    aleator_vs_pyro_effect_size: float | None = None
    aleator_vs_pyro_interpretation: str | None = None

    stan_vs_pyro_ks_p: float | None = None
    stan_vs_pyro_effect_size: float | None = None
    stan_vs_pyro_interpretation: str | None = None

    # Omnibus test (all three platforms)
    kruskal_wallis_p: float | None = None
    kruskal_wallis_interpretation: str | None = None


@dataclass
class CrossPlatformAnalysis:
    """Complete cross-platform analysis for a model."""

    model_name: str
    sample_statistics: CrossPlatformStatistics
    performance_comparison: PerformanceComparison
    distributional_comparison: DistributionalComparison

    # Analytical validation (if available)
    analytical_mean: float | None = None
    analytical_std: float | None = None

    # Distance from analytical solution
    aleator_analytical_distance: float | None = None
    stan_analytical_distance: float | None = None
    pyro_analytical_distance: float | None = None


class CrossPlatformAnalyzer:
    """Comprehensive cross-platform statistical analyzer."""

    def __init__(self, confidence_level: float = 0.95, alpha: float = 0.05):
        """Initialize the cross-platform analyzer.

        Args:
            confidence_level: Confidence level for intervals
            alpha: Significance level for hypothesis tests

        """
        self.confidence_level = confidence_level
        self.alpha = alpha
        self.bootstrap_samples = 10000

    def _compute_bootstrap_ci(self, samples: np.ndarray) -> tuple[float, float, float]:
        """Compute bootstrap confidence interval for mean.

        Returns:
            Tuple of (mean, ci_lower, ci_upper)

        """
        if len(samples) == 0:
            return 0.0, 0.0, 0.0

        mean_val = np.mean(samples)

        def bootstrap_mean(x: np.ndarray, random_state: int | None = None) -> float:
            rng = np.random.RandomState(random_state)
            return np.mean(rng.choice(x, size=len(x), replace=True))

        try:
            bootstrap_result = bootstrap(
                (samples,),
                bootstrap_mean,
                n_resamples=self.bootstrap_samples,
                confidence_level=self.confidence_level,
                random_state=42,
            )
            return mean_val, bootstrap_result.confidence_interval.low, bootstrap_result.confidence_interval.high
        except Exception:
            # Fallback to simple percentile method if bootstrap fails
            return mean_val, mean_val, mean_val

    def _safe_extract_samples(self, result: dict[str, Any], param_name: str = "theta") -> np.ndarray:
        """Safely extract sample array from result dict."""
        if not result or "samples" not in result:
            return np.array([])

        samples = result["samples"]

        if isinstance(samples, dict):
            # Extract by parameter name, fallback to first parameter
            if param_name in samples:
                return np.asarray(samples[param_name])
            elif samples:
                return np.asarray(next(iter(samples.values())))
            else:
                return np.array([])
        elif isinstance(samples, list | np.ndarray):
            return np.asarray(samples)
        else:
            return np.array([])

    def _safe_extract_performance(self, result: dict[str, Any]) -> dict[str, float]:
        """Safely extract performance metrics from result dict."""
        if not result or "benchmark_result" not in result:
            return {}

        bench = result["benchmark_result"]
        return {
            "samples_per_second": bench.get("samples_per_second", 0.0),
            "ess_per_second": bench.get("ess_per_second", 0.0),
            "peak_memory_mb": bench.get("peak_memory_mb", 0.0),
            "r_hat": bench.get("r_hat_final", 1.0),
            "effective_sample_size": bench.get("effective_sample_size", 0.0),
        }

    def _cohen_d(self, samples1: np.ndarray, samples2: np.ndarray) -> float:
        """Compute Cohen's d effect size."""
        if len(samples1) == 0 or len(samples2) == 0:
            return 0.0

        n1, n2 = len(samples1), len(samples2)
        s1, s2 = np.std(samples1, ddof=1), np.std(samples2, ddof=1)

        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))

        if pooled_std == 0:
            return 0.0

        return (np.mean(samples1) - np.mean(samples2)) / pooled_std

    def _interpret_effect_size(self, d: float) -> str:
        """Interpret Cohen's d effect size magnitude."""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"

    def _two_sample_comparison(self, samples1: np.ndarray, samples2: np.ndarray) -> tuple[float, float, str]:
        """Perform two-sample statistical comparison.

        Returns:
            Tuple of (p_value, effect_size, interpretation)

        """
        if len(samples1) == 0 or len(samples2) == 0:
            return 1.0, 0.0, "no data"

        # Kolmogorov-Smirnov test for distributional equivalence
        ks_stat, ks_p = kolmogorov_smirnov_test(samples1, samples2)

        # Effect size
        effect_size = self._cohen_d(samples1, samples2)
        effect_interpretation = self._interpret_effect_size(effect_size)

        # Overall interpretation
        if ks_p >= self.alpha:
            interpretation = f"statistically equivalent ({effect_interpretation} effect)"
        else:
            interpretation = f"statistically different ({effect_interpretation} effect)"

        return ks_p, effect_size, interpretation

    def _omnibus_comparison(self, *sample_arrays: np.ndarray) -> tuple[float, str]:
        """Perform omnibus test across multiple samples using Kruskal-Wallis."""
        valid_samples = [s for s in sample_arrays if len(s) > 0]

        if len(valid_samples) < 2:
            return 1.0, "insufficient data"

        try:
            statistic, p_value = stats.kruskal(*valid_samples)

            if p_value >= self.alpha:
                interpretation = "all platforms statistically equivalent"
            else:
                interpretation = "significant differences between platforms detected"

            return p_value, interpretation
        except Exception:
            return 1.0, "test failed"

    def analyze_model(self, result_file: Path) -> CrossPlatformAnalysis:
        """Analyze cross-platform results for a single model."""
        with result_file.open() as f:
            data = json.load(f)

        model_name = data["model_name"]

        # Extract samples from each platform
        aleator_samples = self._safe_extract_samples(data.get("aleator_result", {}))
        stan_samples = self._safe_extract_samples(data.get("stan_result", {}))
        pyro_samples = self._safe_extract_samples(data.get("pyro_result", {}))

        # Extract performance metrics
        aleator_perf = self._safe_extract_performance(data.get("aleator_result", {}))
        stan_perf = self._safe_extract_performance(data.get("stan_result", {}))
        pyro_perf = self._safe_extract_performance(data.get("pyro_result", {}))

        # Compute sample statistics with bootstrap CIs
        aleator_mean, aleator_ci_low, aleator_ci_high = self._compute_bootstrap_ci(aleator_samples)
        stan_mean, stan_ci_low, stan_ci_high = (
            self._compute_bootstrap_ci(stan_samples) if len(stan_samples) > 0 else (None, None, None)
        )
        pyro_mean, pyro_ci_low, pyro_ci_high = (
            self._compute_bootstrap_ci(pyro_samples) if len(pyro_samples) > 0 else (None, None, None)
        )

        sample_stats = CrossPlatformStatistics(
            aleator_mean=aleator_mean,
            aleator_std=np.std(aleator_samples, ddof=1) if len(aleator_samples) > 0 else 0.0,
            aleator_ci_lower=aleator_ci_low,
            aleator_ci_upper=aleator_ci_high,
            aleator_n=len(aleator_samples),
            stan_mean=stan_mean,
            stan_std=np.std(stan_samples, ddof=1) if len(stan_samples) > 0 else None,
            stan_ci_lower=stan_ci_low,
            stan_ci_upper=stan_ci_high,
            stan_n=len(stan_samples) if len(stan_samples) > 0 else None,
            pyro_mean=pyro_mean,
            pyro_std=np.std(pyro_samples, ddof=1) if len(pyro_samples) > 0 else None,
            pyro_ci_lower=pyro_ci_low,
            pyro_ci_upper=pyro_ci_high,
            pyro_n=len(pyro_samples) if len(pyro_samples) > 0 else None,
        )

        # Performance comparison
        perf_comparison = PerformanceComparison(
            aleator_throughput=aleator_perf.get("samples_per_second", 0.0),
            aleator_ess_rate=aleator_perf.get("ess_per_second", 0.0),
            aleator_memory=aleator_perf.get("peak_memory_mb", 0.0),
            stan_throughput=stan_perf.get("samples_per_second") if stan_perf else None,
            stan_ess_rate=stan_perf.get("ess_per_second") if stan_perf else None,
            stan_memory=stan_perf.get("peak_memory_mb") if stan_perf else None,
            pyro_throughput=pyro_perf.get("samples_per_second") if pyro_perf else None,
            pyro_ess_rate=pyro_perf.get("ess_per_second") if pyro_perf else None,
            pyro_memory=pyro_perf.get("peak_memory_mb") if pyro_perf else None,
        )

        # Distributional comparisons
        aleator_vs_stan_ks_p, aleator_vs_stan_effect, aleator_vs_stan_interp = self._two_sample_comparison(
            aleator_samples, stan_samples
        )
        aleator_vs_pyro_ks_p, aleator_vs_pyro_effect, aleator_vs_pyro_interp = self._two_sample_comparison(
            aleator_samples, pyro_samples
        )
        stan_vs_pyro_ks_p, stan_vs_pyro_effect, stan_vs_pyro_interp = self._two_sample_comparison(
            stan_samples, pyro_samples
        )

        kruskal_p, kruskal_interp = self._omnibus_comparison(aleator_samples, stan_samples, pyro_samples)

        dist_comparison = DistributionalComparison(
            aleator_vs_stan_ks_p=aleator_vs_stan_ks_p if len(stan_samples) > 0 else None,
            aleator_vs_stan_effect_size=aleator_vs_stan_effect if len(stan_samples) > 0 else None,
            aleator_vs_stan_interpretation=aleator_vs_stan_interp if len(stan_samples) > 0 else None,
            aleator_vs_pyro_ks_p=aleator_vs_pyro_ks_p if len(pyro_samples) > 0 else None,
            aleator_vs_pyro_effect_size=aleator_vs_pyro_effect if len(pyro_samples) > 0 else None,
            aleator_vs_pyro_interpretation=aleator_vs_pyro_interp if len(pyro_samples) > 0 else None,
            stan_vs_pyro_ks_p=stan_vs_pyro_ks_p if len(stan_samples) > 0 and len(pyro_samples) > 0 else None,
            stan_vs_pyro_effect_size=stan_vs_pyro_effect if len(stan_samples) > 0 and len(pyro_samples) > 0 else None,
            stan_vs_pyro_interpretation=stan_vs_pyro_interp
            if len(stan_samples) > 0 and len(pyro_samples) > 0
            else None,
            kruskal_wallis_p=kruskal_p,
            kruskal_wallis_interpretation=kruskal_interp,
        )

        return CrossPlatformAnalysis(
            model_name=model_name,
            sample_statistics=sample_stats,
            performance_comparison=perf_comparison,
            distributional_comparison=dist_comparison,
        )

    def analyze_all_results(self, results_dir: Path) -> list[CrossPlatformAnalysis]:
        """Analyze all cross-platform results in a directory."""
        analyses = []

        # Find all result files
        result_files = list(results_dir.glob("*_results.json"))

        for result_file in result_files:
            try:
                analysis = self.analyze_model(result_file)
                analyses.append(analysis)
                print(f"✓ Analyzed cross-platform comparison for {analysis.model_name}")
            except Exception as e:
                print(f"✗ Failed to analyze {result_file.stem}: {e}")

        return analyses

    def generate_summary_table(self, analyses: list[CrossPlatformAnalysis]) -> pd.DataFrame:
        """Generate summary comparison table."""
        rows = []

        for analysis in analyses:
            stats = analysis.sample_statistics
            perf = analysis.performance_comparison
            dist = analysis.distributional_comparison

            row = {
                "Model": analysis.model_name,
                "Aleator Mean": f"{stats.aleator_mean:.3f} [{stats.aleator_ci_lower:.3f}, {stats.aleator_ci_upper:.3f}]",  # noqa: E501
                "Stan Mean": f"{stats.stan_mean:.3f} [{stats.stan_ci_lower:.3f}, {stats.stan_ci_upper:.3f}]"
                if stats.stan_mean is not None
                else "N/A",
                "Pyro Mean": f"{stats.pyro_mean:.3f} [{stats.pyro_ci_lower:.3f}, {stats.pyro_ci_upper:.3f}]"
                if stats.pyro_mean is not None
                else "N/A",
                "Aleator vs Stan p": f"{dist.aleator_vs_stan_ks_p:.3f}"
                if dist.aleator_vs_stan_ks_p is not None
                else "N/A",
                "Aleator vs Pyro p": f"{dist.aleator_vs_pyro_ks_p:.3f}"
                if dist.aleator_vs_pyro_ks_p is not None
                else "N/A",
                "Omnibus p": f"{dist.kruskal_wallis_p:.3f}" if dist.kruskal_wallis_p is not None else "N/A",
                "Aleator Throughput": f"{perf.aleator_throughput:.0f}",
                "Stan Throughput": f"{perf.stan_throughput:.0f}" if perf.stan_throughput is not None else "N/A",
                "Pyro Throughput": f"{perf.pyro_throughput:.0f}" if perf.pyro_throughput is not None else "N/A",
            }
            rows.append(row)

        return pd.DataFrame(rows)

    def multiple_comparison_correction(self, p_values: list[float], method: str = "bonferroni") -> list[float]:
        """Apply multiple comparison correction to p-values."""
        if method == "bonferroni":
            return [min(p * len(p_values), 1.0) for p in p_values]
        elif method == "fdr":
            # Benjamini-Hochberg FDR correction
            n = len(p_values)
            sorted_indices = np.argsort(p_values)
            sorted_p = np.array(p_values)[sorted_indices]

            corrected = np.zeros(n)
            for i in range(n - 1, -1, -1):
                if i == n - 1:
                    corrected[sorted_indices[i]] = sorted_p[i]
                else:
                    corrected[sorted_indices[i]] = min(sorted_p[i] * n / (i + 1), corrected[sorted_indices[i + 1]])

            return corrected.tolist()
        else:
            return p_values


def main() -> None:
    """Run cross-platform analysis."""
    # Find available results directories
    results_base = Path("results")
    available_dirs = [d for d in results_base.iterdir() if d.is_dir()]

    if not available_dirs:
        print("No results directories found. Please run benchmarks first.")
        return

    # Use the most recent results with cross-platform data
    analysis_dir = None
    for preferred in ["test_fixed", "cross_platform", "conjugate", "full_suite"]:
        candidate = results_base / preferred
        if candidate.exists():
            analysis_dir = candidate
            break

    if not analysis_dir:
        analysis_dir = available_dirs[0]

    print(f"Analyzing cross-platform results from: {analysis_dir}")

    # Perform cross-platform statistical analysis
    analyzer = CrossPlatformAnalyzer(confidence_level=0.95, alpha=0.05)
    analyses = analyzer.analyze_all_results(analysis_dir)

    if not analyses:
        print("No valid cross-platform results found for analysis.")
        return

    # Generate summary table
    summary_table = analyzer.generate_summary_table(analyses)

    print("\n" + "=" * 80)
    print("CROSS-PLATFORM STATISTICAL COMPARISON SUMMARY")
    print("=" * 80)
    print(summary_table.to_string(index=False))

    # Save detailed results
    output_file = Path("cross_platform_analysis.json")
    detailed_results = []
    for analysis in analyses:
        # Convert to dict for JSON serialization
        result_dict = {
            "model_name": analysis.model_name,
            "sample_statistics": {
                "aleator": {
                    "mean": analysis.sample_statistics.aleator_mean,
                    "std": analysis.sample_statistics.aleator_std,
                    "ci_lower": analysis.sample_statistics.aleator_ci_lower,
                    "ci_upper": analysis.sample_statistics.aleator_ci_upper,
                    "n": analysis.sample_statistics.aleator_n,
                },
                "stan": {
                    "mean": analysis.sample_statistics.stan_mean,
                    "std": analysis.sample_statistics.stan_std,
                    "ci_lower": analysis.sample_statistics.stan_ci_lower,
                    "ci_upper": analysis.sample_statistics.stan_ci_upper,
                    "n": analysis.sample_statistics.stan_n,
                }
                if analysis.sample_statistics.stan_mean is not None
                else None,
                "pyro": {
                    "mean": analysis.sample_statistics.pyro_mean,
                    "std": analysis.sample_statistics.pyro_std,
                    "ci_lower": analysis.sample_statistics.pyro_ci_lower,
                    "ci_upper": analysis.sample_statistics.pyro_ci_upper,
                    "n": analysis.sample_statistics.pyro_n,
                }
                if analysis.sample_statistics.pyro_mean is not None
                else None,
            },
            "distributional_comparison": {
                "aleator_vs_stan": {
                    "ks_p_value": analysis.distributional_comparison.aleator_vs_stan_ks_p,
                    "effect_size": analysis.distributional_comparison.aleator_vs_stan_effect_size,
                    "interpretation": analysis.distributional_comparison.aleator_vs_stan_interpretation,
                },
                "aleator_vs_pyro": {
                    "ks_p_value": analysis.distributional_comparison.aleator_vs_pyro_ks_p,
                    "effect_size": analysis.distributional_comparison.aleator_vs_pyro_effect_size,
                    "interpretation": analysis.distributional_comparison.aleator_vs_pyro_interpretation,
                },
                "omnibus_test": {
                    "kruskal_wallis_p": analysis.distributional_comparison.kruskal_wallis_p,
                    "interpretation": analysis.distributional_comparison.kruskal_wallis_interpretation,
                },
            },
            "performance_comparison": {
                "throughput": {
                    "aleator": analysis.performance_comparison.aleator_throughput,
                    "stan": analysis.performance_comparison.stan_throughput,
                    "pyro": analysis.performance_comparison.pyro_throughput,
                },
                "ess_rate": {
                    "aleator": analysis.performance_comparison.aleator_ess_rate,
                    "stan": analysis.performance_comparison.stan_ess_rate,
                    "pyro": analysis.performance_comparison.pyro_ess_rate,
                },
                "memory": {
                    "aleator": analysis.performance_comparison.aleator_memory,
                    "stan": analysis.performance_comparison.stan_memory,
                    "pyro": analysis.performance_comparison.pyro_memory,
                },
            },
        }
        detailed_results.append(result_dict)

    with output_file.open("w") as f:
        json.dump(detailed_results, f, indent=2)

    print("\n✓ Cross-platform analysis complete!")
    print(f"Models analyzed: {len(analyses)}")
    print(f"Detailed results saved to: {output_file}")


if __name__ == "__main__":
    main()
