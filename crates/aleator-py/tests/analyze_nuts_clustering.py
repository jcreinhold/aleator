"""Comprehensive analysis of NUTS clustering behavior to identify root causes."""

import numpy as np

import aleator as al
from aleator.lazy_distributions import Bernoulli, Beta
from aleator.recording_context import RecordingContext


def analyze_position_dependence():
    """Analyze if NUTS clustering depends on starting position."""
    print("=" * 70)
    print("ANALYZING POSITION-DEPENDENT CLUSTERING")
    print("=" * 70)

    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    # Test different starting positions
    start_positions = [0.1, 0.3, 0.5, 0.7, 0.9]

    print("Starting position | Final samples | Clustering pattern")
    print("------------------|---------------|-------------------")

    all_results = {}

    for start_pos in start_positions:
        nuts = al.NUTS.from_lazy_program(lazy_program)

        # Note: NUTS doesn't have direct position setting, so we'll use multiple runs
        # to see if there's variation
        results = nuts.sample(warmup=30, samples=20)
        samples = np.array([s[0] for s in results.samples])

        # Analyze clustering
        mean_pos = samples.mean()
        boundary_count = np.sum((samples < 0.05) | (samples > 0.95))
        stuck_in_region = np.std(samples) < 0.1  # Very low variance indicates stuck

        clustering_pattern = "STUCK" if stuck_in_region else "MIXED" if boundary_count < 5 else "BOUNDARY"

        print(
            f"{start_pos:16.1f} | [{samples.min():.3f}, {samples.max():.3f}] | {clustering_pattern} ({boundary_count}/20 boundary)"  # noqa: E501
        )

        all_results[start_pos] = {
            "samples": samples,
            "mean": mean_pos,
            "std": np.std(samples),
            "boundary_count": boundary_count,
            "pattern": clustering_pattern,
        }

    return all_results


def analyze_step_size_effects():
    """Analyze how step size affects clustering."""
    print("\n" + "=" * 70)
    print("ANALYZING STEP SIZE EFFECTS ON CLUSTERING")
    print("=" * 70)

    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    # Test different step size configurations via target_accept_prob
    accept_probs = [0.6, 0.7, 0.8, 0.9, 0.95]  # Higher = smaller step size

    print("Target Accept | Final step | Sample range | Boundary clustering")
    print("--------------|------------|--------------|-------------------")

    for target_accept in accept_probs:
        config = al.NUTSConfig(
            target_accept_prob=target_accept,
            max_tree_depth=8,
            adapt_steps=50,
        )
        nuts = al.NUTS.from_lazy_program(lazy_program, config)

        results = nuts.sample(warmup=50, samples=20)
        samples = np.array([s[0] for s in results.samples])

        boundary_count = np.sum((samples < 0.05) | (samples > 0.95))

        # Note: final_step_size might not be available, use a placeholder
        step_size = getattr(results, "final_step_size", "N/A")
        step_str = f"{step_size:10.6f}" if isinstance(step_size, float) else f"{step_size:>10s}"
        print(
            f"{target_accept:12.2f} | {step_str} | [{samples.min():.3f}, {samples.max():.3f}] | {boundary_count:7d}/20"
        )

    print("\nExpected: Higher target accept prob -> smaller step size -> better mixing")


def analyze_warmup_effects():
    """Analyze how warmup period affects final mixing."""
    print("\n" + "=" * 70)
    print("ANALYZING WARMUP PERIOD EFFECTS")
    print("=" * 70)

    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    warmup_periods = [10, 50, 100, 200, 500]

    print("Warmup steps | Sample range | Boundary clustering | Mixing quality")
    print("-------------|--------------|-------------------|---------------")

    for warmup in warmup_periods:
        nuts = al.NUTS.from_lazy_program(lazy_program)
        results = nuts.sample(warmup=warmup, samples=30)
        samples = np.array([s[0] for s in results.samples])

        boundary_count = np.sum((samples < 0.05) | (samples > 0.95))

        # Estimate mixing via autocorrelation
        autocorr = np.corrcoef(samples[:-1], samples[1:])[0, 1] if len(samples) > 1 else 0
        mixing_quality = "GOOD" if autocorr < 0.5 else "POOR"

        print(
            f"{warmup:11d} | [{samples.min():.3f}, {samples.max():.3f}] | {boundary_count:9d}/30 | {mixing_quality} (ρ={autocorr:.3f})"  # noqa: E501,RUF001
        )

    print("\nExpected: More warmup -> better adaptation -> better mixing")


def analyze_geometric_issues():
    """Analyze specific geometric issues with Beta distribution."""
    print("\n" + "=" * 70)
    print("ANALYZING GEOMETRIC ISSUES")
    print("=" * 70)

    # Test different Beta parameterizations
    beta_configs = [
        (1.0, 1.0, "Uniform"),
        (2.0, 2.0, "Symmetric"),
        (0.5, 0.5, "U-shaped"),
        (5.0, 2.0, "Skewed"),
        (10.0, 10.0, "Concentrated"),
    ]

    print("Prior shape | Description | Sample range | Boundary clustering | Issues")
    print("------------|-------------|--------------|-------------------|-------")

    for alpha, beta, desc in beta_configs:

        def model(ctx, alpha=alpha, beta=beta):
            theta = ctx.sample("theta", Beta(alpha, beta))
            ctx.observe("y", Bernoulli(theta), [1, 0, 1])

        recording_ctx = RecordingContext()
        model(recording_ctx)
        json_spec = recording_ctx.to_json()
        lazy_program = al.LazyProgram.from_json(json_spec)
        nuts = al.NUTS.from_lazy_program(lazy_program)

        try:
            results = nuts.sample(warmup=100, samples=30)
            samples = np.array([s[0] for s in results.samples])

            boundary_count = np.sum((samples < 0.05) | (samples > 0.95))

            # Identify specific issues
            issues = []
            if boundary_count > 15:
                issues.append("SEVERE_CLUSTERING")
            if np.std(samples) < 0.05:
                issues.append("STUCK")
            num_divergent = getattr(results, "num_divergent", 0)
            if num_divergent > 0:
                issues.append(f"DIVERGENT({num_divergent})")

            issue_str = ", ".join(issues) if issues else "OK"

            print(
                f"Beta({alpha:3.1f},{beta:3.1f}) | {desc:11s} | [{samples.min():.3f}, {samples.max():.3f}] | {boundary_count:9d}/30 | {issue_str}"  # noqa: E501
            )

        except Exception as e:
            print(f"Beta({alpha:3.1f},{beta:3.1f}) | {desc:11s} | ERROR: {str(e)[:30]}...")

    print("\nNOTE: U-shaped Beta(0.5,0.5) is particularly challenging due to")
    print("      infinite density at boundaries and poor geometry.")


def main():
    """Run comprehensive NUTS clustering analysis."""
    print("COMPREHENSIVE NUTS CLUSTERING ANALYSIS")
    print("=" * 70)
    print("Analyzing root causes of boundary clustering in Beta-Bernoulli model")
    print()

    # Run all analyses
    _ = analyze_position_dependence()
    analyze_step_size_effects()
    analyze_warmup_effects()
    analyze_geometric_issues()

    print("\n" + "=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)
    print("Look for patterns in:")
    print("1. Position dependence - does clustering depend on starting position?")
    print("2. Step size effects - do smaller steps improve mixing?")
    print("3. Warmup effects - does more adaptation help?")
    print("4. Geometric issues - are some Beta shapes more problematic?")
    print()
    print("These patterns will reveal whether the issue is:")
    print("- Algorithmic (step size, adaptation)")
    print("- Geometric (constraint transforms)")
    print("- Implementation (bugs in NUTS)")


if __name__ == "__main__":
    main()
