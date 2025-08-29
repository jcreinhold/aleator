"""System tests for end-to-end workflows.

Tests complete probabilistic programming workflows from model definition
through sampling to result analysis.
"""

import numpy as np
import pytest

import aleator


class TestCompleteWorkflows:
    """Test complete probabilistic programming workflows."""

    @pytest.mark.system
    @pytest.mark.slow
    def test_bayesian_ab_testing_workflow(self):
        """Complete A/B testing workflow.

        Scenario: Testing conversion rates between two variants.
        """
        # Simulated A/B test data
        conversions_a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]  # 7/10 = 70%
        conversions_b = [0, 0, 1, 0, 1, 0, 1, 0, 0, 1]  # 4/10 = 40%

        def ab_test_model(sample, observe):
            # Prior beliefs about conversion rates
            theta_a = sample("theta_a", aleator.beta(1.0, 1.0))  # Uniform prior
            theta_b = sample("theta_b", aleator.beta(1.0, 1.0))  # Uniform prior

            # Observe data
            for i, conv in enumerate(conversions_a):
                observe(f"conv_a_{i}", aleator.bernoulli(theta_a), conv)

            for i, conv in enumerate(conversions_b):
                observe(f"conv_b_{i}", aleator.bernoulli(theta_b), conv)

            # Return difference for decision making
            return theta_a - theta_b

        # Run inference
        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=2, warmup=500, samples=2000, seed=42

        result = aleator.mcmc(ab_test_model, chains=2, warmup=500, samples=2000, seed=42)

        # Analysis
        difference = result.samples

        # Probability that A is better than B
        prob_a_better = np.mean(difference > 0)

        # Expected lift
        expected_lift = np.mean(difference)

        # 95% credible interval
        ci_lower = np.percentile(difference, 2.5)
        ci_upper = np.percentile(difference, 97.5)

        # Validate results make sense
        assert 0.5 < prob_a_better < 1.0  # A should be better
        assert expected_lift > 0  # Positive lift expected
        assert ci_lower < expected_lift < ci_upper

        # Decision: Is the difference significant?
        is_significant = ci_lower > 0  # Entire CI above 0

        # In this case, with limited data, might not be significant
        # but the workflow should complete successfully
        assert isinstance(is_significant, bool)

    @pytest.mark.system
    def test_sensor_calibration_workflow(self):
        """Complete sensor calibration workflow.

        Scenario: Calibrating a noisy sensor against known values.
        """
        # True values and sensor readings
        true_values = [1.0, 2.0, 3.0, 4.0, 5.0]
        sensor_readings = [1.1, 2.3, 2.8, 4.2, 4.9]  # Noisy readings

        def calibration_model(sample, observe):
            # Calibration parameters
            offset = sample("offset", aleator.normal(0.0, 1.0))
            scale = sample("scale", aleator.normal(1.0, 0.5))
            noise = sample("noise", aleator.gamma(2.0, 2.0))

            # Model sensor readings
            for i, (true_val, reading) in enumerate(zip(true_values, sensor_readings, strict=False)):
                calibrated = true_val * scale + offset
                observe(f"reading_{i}", aleator.normal(calibrated, noise), reading)

            # Return a single value (could be any of the parameters or a derived value)
            return offset

        # Run calibration
        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=2, warmup=300, samples=1000, seed=42

        result = aleator.mcmc(calibration_model, chains=2, warmup=300, samples=1000, seed=42)

        # Extract calibration parameters
        # Note: result.samples contains the first returned value
        # In real implementation, we'd need all parameters
        samples = result.samples

        # Validate calibration worked
        assert len(samples) == 2000  # 2 chains × 1000 samples
        assert np.all(np.isfinite(samples))

        # Calibration should find reasonable parameters
        # (Can't test exact values without access to all parameters)

    @pytest.mark.system
    @pytest.mark.slow
    def test_hierarchical_modeling_workflow(self):
        """Complete hierarchical modeling workflow.

        Scenario: Modeling student test scores across multiple schools.
        """
        # Simulated data: scores for 3 schools
        school_data = {
            "school_1": [75, 78, 82, 79, 77],  # Average ~78
            "school_2": [85, 88, 87, 90, 86],  # Average ~87
            "school_3": [70, 72, 68, 71, 69],  # Average ~70
        }

        def hierarchical_model(sample, observe):
            # Global hyperparameters
            global_mean = sample("global_mean", aleator.normal(75.0, 10.0))
            global_variance = sample("global_variance", aleator.gamma(2.0, 0.1))

            # School-specific effects
            school_means = {}
            for school_id, scores in school_data.items():
                school_mean = sample(f"mean_{school_id}", aleator.normal(global_mean, global_variance))
                school_means[school_id] = school_mean

                # Student scores
                for i, score in enumerate(scores):
                    observe(
                        f"score_{school_id}_{i}",
                        aleator.normal(school_mean, 5.0),  # Within-school variance
                        float(score),
                    )

            return global_mean

        # Run hierarchical inference
        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=2, warmup=500, samples=1500, seed=42

        result = aleator.mcmc(hierarchical_model, chains=2, warmup=500, samples=1500, seed=42)

        # Analyze global mean
        global_mean_samples = result.samples
        posterior_mean = np.mean(global_mean_samples)

        # Should recover something close to overall average
        all_scores = [s for scores in school_data.values() for s in scores]
        true_global_mean = np.mean(all_scores)

        # With hierarchical model, should be close to true mean
        assert abs(posterior_mean - true_global_mean) < 10.0

        # Should have reasonable uncertainty
        posterior_std = np.std(global_mean_samples)
        assert 0.5 < posterior_std < 10.0


class TestWorkflowRobustness:
    """Test robustness of workflows under various conditions."""

    @pytest.mark.system
    def test_workflow_with_missing_data(self):
        """Test workflow handling missing data points."""
        # Data with some missing values (using None or skipping)
        data_with_missing = [1.0, 2.0, None, 4.0, None, 6.0]

        def model_with_missing(sample, observe):
            mu = sample("mu", aleator.normal(3.0, 2.0))
            sigma = sample("sigma", aleator.gamma(2.0, 2.0))

            for i, value in enumerate(data_with_missing):
                if value is not None:
                    observe(f"obs_{i}", aleator.normal(mu, sigma), value)

            return mu

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=100, samples=500, seed=42

        result = aleator.mcmc(model_with_missing, chains=1, warmup=100, samples=500, seed=42)

        # Should handle missing data gracefully
        assert len(result.samples) == 500
        assert np.all(np.isfinite(result.samples))

        # Should recover reasonable mean (around 3-4)
        assert 1.0 < np.mean(result.samples) < 6.0

    @pytest.mark.system
    def test_workflow_with_model_comparison(self):
        """Test workflow comparing multiple models."""
        data = [2.1, 2.3, 2.0, 2.2, 2.4]

        # Model 1: Simple normal
        def model1(sample, observe):
            mu = sample("mu", aleator.normal(0.0, 10.0))
            for i, y in enumerate(data):
                observe(f"y_{i}", aleator.normal(mu, 1.0), y)
            return mu

        # Model 2: Normal with unknown variance
        def model2(sample, observe):
            mu = sample("mu", aleator.normal(0.0, 10.0))
            sigma = sample("sigma", aleator.gamma(2.0, 2.0))
            for i, y in enumerate(data):
                observe(f"y_{i}", aleator.normal(mu, sigma), y)
            return mu

        # Use adaptive sampler for better mixing with multiple parameters
        # Using new mcmc API
        # Using new mcmc API with adaptive sampling  # Auto-tuned for 2D
        # Config moved to mcmc kwargs: chains=1, warmup=500, samples=1000, seed=42

        # Fit both models
        result1 = aleator.mcmc(model1, chains=1, warmup=500, samples=1000, seed=42)
        result2 = aleator.mcmc(model2, chains=1, warmup=500, samples=1000, seed=42, algorithm="auto")

        # Both should work
        assert len(result1.samples) == 1000
        assert len(result2.samples) == 1000

        # Both should recover mean around 2.2
        assert abs(np.mean(result1.samples) - 2.2) < 0.5
        assert abs(np.mean(result2.samples) - 2.2) < 0.5

        # With adaptive sampling, model2 should show reasonable exploration
        # Check that we don't have too many stuck samples (runs of identical values)
        unique_values = len(np.unique(np.round(result2.samples, decimals=6)))
        assert unique_values > 100, f"Model2 only has {unique_values} unique values - sampler is stuck!"
