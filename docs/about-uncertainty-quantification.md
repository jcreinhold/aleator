# About Uncertainty Quantification

## The Nature of Uncertainty

Uncertainty is not a deficiency to be eliminated but a fundamental aspect of knowledge itself. In probabilistic programming, uncertainty quantification (UQ) represents the systematic study of how to measure, propagate, and reason about what we don't know. This field sits at the intersection of mathematics, statistics, philosophy, and computation, providing tools for making rational decisions in the face of incomplete information.

The mathematical foundation of uncertainty quantification rests on probability theory, but its implementation in computational systems like Aleator requires careful consideration of how abstract mathematical concepts translate into practical algorithms and data structures. Every design decision in Aleator reflects an understanding of uncertainty's dual nature: it is both a mathematical object (probability distributions) and a computational challenge (how to efficiently sample, store, and manipulate these distributions).

## Types of Uncertainty: A Taxonomy

### Aleatoric Uncertainty: The Irreducible Randomness

Aleatoric uncertainty, from the Latin word for "dice," represents the inherent randomness in the world—the uncertainty that would remain even if we had perfect knowledge of all relevant parameters. This type of uncertainty is fundamental to the physical processes being modeled and cannot be reduced through additional data or better models.

In probabilistic programming, aleatoric uncertainty manifests through the noise terms in our models:

```rust
// Aleatoric uncertainty in measurement
let true_value = 2.5;
let measurement_noise = 0.1;
let observed_value = exec.sample("observation",
                                &Normal::new(true_value, measurement_noise)?)?;
```

The `measurement_noise` parameter captures our understanding that even perfect instruments have finite precision, and physical processes have inherent variability. This uncertainty is irreducible—no amount of additional data will make it disappear.

**Mathematical Characterization**: Aleatoric uncertainty is characterized by probability distributions that are fixed by the physics of the problem. These distributions don't change as we collect more data; they represent the fundamental noise characteristics of the system.

**Computational Implications**: In Aleator, aleatoric uncertainty requires efficient sampling from known distributions. The `Distribution` trait's `sample` method must accurately capture the statistical properties of the underlying physical process.

### Epistemic Uncertainty: The Reducible Ignorance

Epistemic uncertainty, from the Greek word for "knowledge," represents our ignorance about the true values of model parameters. This uncertainty can, in principle, be reduced through additional data, better experiments, or more sophisticated models.

In Bayesian inference, epistemic uncertainty is represented by the posterior distribution over parameters:

```rust
// Epistemic uncertainty about model parameters
let alpha = exec.sample("alpha", &Normal::new(0.0, 1.0)?)?;  // Prior uncertainty
let beta = exec.sample("beta", &Normal::new(0.0, 1.0)?)?;   // Prior uncertainty

// As we observe data, our uncertainty about alpha and beta decreases
for (i, (x, y)) in data.iter().enumerate() {
    let predicted_mean = alpha * x + beta;
    exec.observe(&format!("obs_{}", i), &Normal::new(predicted_mean, 0.1)?, *y)?;
}
```

The width of the posterior distribution over `alpha` and `beta` quantifies our remaining epistemic uncertainty. With more data, these posteriors typically become narrower, reflecting our increased knowledge.

**Mathematical Characterization**: Epistemic uncertainty is characterized by probability distributions that evolve as we collect data. The posterior distribution P(θ|D) becomes more concentrated as the dataset D grows.

**Computational Implications**: Epistemic uncertainty requires sophisticated inference algorithms to compute posterior distributions. Aleator's `Inference` trait provides a framework for implementing these algorithms.

### Model Uncertainty: The Structural Ignorance

Model uncertainty represents our ignorance about the correct mathematical structure of the problem. Should we use a linear or nonlinear model? How many parameters are needed? What functional form best captures the underlying relationships?

Model uncertainty is perhaps the most challenging to quantify because it involves comparing different mathematical structures:

```rust
// Model uncertainty: linear vs. quadratic
enum RegressionModel {
    Linear { alpha: f64, beta: f64 },
    Quadratic { alpha: f64, beta: f64, gamma: f64 },
}

impl RegressionModel {
    fn predict(&self, x: f64) -> f64 {
        match self {
            RegressionModel::Linear { alpha, beta } => alpha * x + beta,
            RegressionModel::Quadratic { alpha, beta, gamma } => alpha * x * x + beta * x + gamma,
        }
    }
}
```

**Mathematical Characterization**: Model uncertainty is often addressed through model comparison techniques like Bayes factors or information criteria. These methods compare the marginal likelihood of different models.

**Computational Implications**: Model uncertainty requires techniques for model selection and model averaging. Aleator's architecture supports this through its flexible `Program` trait, which can represent different model structures.

## Uncertainty Propagation: From Parameters to Predictions

### The Mathematical Framework

Uncertainty propagation addresses the fundamental question: if we have uncertainty about model parameters, how does this uncertainty affect our predictions? Mathematically, this involves computing the predictive distribution:

**P(y*|D) = ∫ P(y*|θ)P(θ|D) dθ**

This integral represents the average of the likelihood P(y\*|θ) weighted by the posterior distribution P(θ|D). The result captures both aleatoric uncertainty (from the likelihood) and epistemic uncertainty (from the posterior).

### Computational Realization in Aleator

Aleator implements uncertainty propagation through its trace-based execution model:

```rust
fn propagate_uncertainty<P: Program<R>>(model: &P,
                                       posterior_samples: &[Trace])
    -> Result<Vec<f64>, InferenceError> {
    let mut predictions = Vec::new();

    for sample in posterior_samples {
        // Each sample represents one draw from P(θ|D)
        let prediction = model.predict_with_params(sample)?;
        predictions.push(prediction);
    }

    // The collection of predictions approximates P(y*|D)
    Ok(predictions)
}
```

This Monte Carlo approach to uncertainty propagation is both conceptually simple and computationally tractable. Each posterior sample contributes one realization of the predictive distribution.

### Nonlinear Uncertainty Propagation

When models are nonlinear, uncertainty propagation becomes more complex. Small uncertainties in parameters can lead to large uncertainties in predictions, and the shape of the predictive distribution may be highly non-Gaussian.

Consider a nonlinear model with uncertain parameters:

```rust
fn nonlinear_model(x: f64, params: &[f64]) -> f64 {
    let a = params[0];
    let b = params[1];
    let c = params[2];

    a * (b * x).exp() + c * x.powf(2.0)
}
```

Even if the parameter uncertainties are Gaussian, the predictive distribution may be highly skewed or multimodal. Aleator's sampling-based approach naturally handles these complexities.

## Quantification Methods and Metrics

### Credible Intervals: Bayesian Uncertainty Bounds

Credible intervals provide a natural way to quantify uncertainty in Bayesian inference. A 95% credible interval for a parameter θ is an interval [a, b] such that P(a ≤ θ ≤ b | D) = 0.95.

```rust
fn compute_credible_interval(samples: &[f64], confidence_level: f64) -> (f64, f64) {
    let mut sorted_samples = samples.to_vec();
    sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let alpha = 1.0 - confidence_level;
    let lower_idx = (alpha / 2.0 * samples.len() as f64) as usize;
    let upper_idx = ((1.0 - alpha / 2.0) * samples.len() as f64) as usize;

    (sorted_samples[lower_idx], sorted_samples[upper_idx])
}
```

**Interpretation**: A credible interval directly expresses our uncertainty about the parameter. There is a 95% probability that the true parameter value lies within the interval.

**Computational Advantages**: Credible intervals are easily computed from posterior samples, making them natural for Monte Carlo-based inference.

### Prediction Intervals: Uncertainty About Future Observations

While credible intervals quantify parameter uncertainty, prediction intervals quantify uncertainty about future observations. These intervals must account for both parameter uncertainty and measurement noise:

```rust
fn compute_prediction_interval(model: &dyn PredictiveModel,
                             posterior_samples: &[Trace],
                             x_new: f64,
                             confidence_level: f64) -> (f64, f64) {
    let mut predictions = Vec::new();

    for sample in posterior_samples {
        // Get parameters from this posterior sample
        let params = extract_parameters(sample);

        // Make prediction with these parameters
        let mean_prediction = model.predict(x_new, &params);

        // Add measurement noise
        let noisy_prediction = sample_from_predictive_distribution(mean_prediction, &params);
        predictions.push(noisy_prediction);
    }

    compute_credible_interval(&predictions, confidence_level)
}
```

**Interpretation**: A prediction interval expresses our uncertainty about what we might observe in a future experiment. It's typically wider than a credible interval because it includes both parameter uncertainty and measurement noise.

### Entropy and Information-Theoretic Measures

Entropy provides a fundamental measure of uncertainty that doesn't depend on specific interval choices:

**H(X) = -∫ P(x) log P(x) dx**

For discrete distributions, this becomes:

**H(X) = -Σ P(x) log P(x)**

High entropy indicates high uncertainty, while low entropy indicates low uncertainty.

```rust
fn compute_entropy(samples: &[f64]) -> f64 {
    // Estimate probability density using kernel density estimation
    let density = estimate_density(samples);

    // Compute entropy using Monte Carlo approximation
    let mut entropy = 0.0;
    for &x in samples {
        let p = density.evaluate(x);
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    entropy / samples.len() as f64
}
```

**Advantages**: Entropy provides a single scalar measure of uncertainty that can be compared across different problems.

**Limitations**: Entropy depends on the choice of probability density estimation method and can be sensitive to outliers.

### Variance and Standard Deviation

For unimodal, roughly symmetric distributions, variance provides a simple measure of uncertainty:

```rust
fn compute_uncertainty_statistics(samples: &[f64]) -> UncertaintyStats {
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let variance = samples.iter()
        .map(|&x| (x - mean).powi(2))
        .sum::<f64>() / samples.len() as f64;
    let std_dev = variance.sqrt();

    UncertaintyStats {
        mean,
        variance,
        std_dev,
        entropy: compute_entropy(samples),
    }
}
```

**Interpretation**: Standard deviation provides a measure of the "typical" uncertainty around the mean value.

**Limitations**: Variance is not meaningful for multimodal distributions and can be dominated by outliers.

## Uncertainty in Decision Making

### Expected Utility Theory

Uncertainty quantification becomes crucial when we need to make decisions under uncertainty. Expected utility theory provides a framework for optimal decision making:

**EU(a) = ∫ U(a, θ) P(θ|D) dθ**

Where EU(a) is the expected utility of action a, U(a, θ) is the utility function, and P(θ|D) is the posterior distribution.

```rust
struct DecisionProblem {
    actions: Vec<Action>,
    utility_function: Box<dyn Fn(&Action, &[f64]) -> f64>,
}

impl DecisionProblem {
    fn optimal_action(&self, posterior_samples: &[Trace]) -> Action {
        let mut best_action = &self.actions[0];
        let mut best_expected_utility = f64::NEG_INFINITY;

        for action in &self.actions {
            let expected_utility = self.compute_expected_utility(action, posterior_samples);
            if expected_utility > best_expected_utility {
                best_expected_utility = expected_utility;
                best_action = action;
            }
        }

        best_action.clone()
    }

    fn compute_expected_utility(&self, action: &Action, posterior_samples: &[Trace]) -> f64 {
        let mut total_utility = 0.0;

        for sample in posterior_samples {
            let params = extract_parameters(sample);
            let utility = (self.utility_function)(action, &params);
            total_utility += utility;
        }

        total_utility / posterior_samples.len() as f64
    }
}
```

**Computational Advantages**: Monte Carlo approximation of expected utility is straightforward and doesn't require analytical integration.

**Practical Considerations**: The choice of utility function critically affects the optimal decision. Utility functions must capture the decision maker's preferences about different outcomes.

### Risk Assessment and Management

Uncertainty quantification enables quantitative risk assessment:

```rust
fn assess_risk(predictions: &[f64], threshold: f64) -> RiskAssessment {
    let exceedance_probability = predictions.iter()
        .filter(|&&x| x > threshold)
        .count() as f64 / predictions.len() as f64;

    let mean_prediction = predictions.iter().sum::<f64>() / predictions.len() as f64;
    let std_prediction = compute_std_dev(predictions);

    RiskAssessment {
        exceedance_probability,
        mean_prediction,
        std_prediction,
        worst_case: predictions.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
        best_case: predictions.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
    }
}
```

**Applications**: Risk assessment is crucial in finance, engineering, environmental science, and public policy.

**Challenges**: Risk assessment requires careful consideration of tail events and extreme outcomes that may be poorly represented in limited samples.

## Computational Challenges in Uncertainty Quantification

### Curse of Dimensionality

As the number of parameters increases, the volume of the parameter space grows exponentially, making it increasingly difficult to adequately sample the posterior distribution:

```rust
fn effective_sample_size_multivariate(samples: &[Vec<f64>]) -> f64 {
    let n = samples.len() as f64;
    let p = samples[0].len() as f64;

    // Effective sample size decreases with dimensionality
    // This is a simplified approximation
    n / (1.0 + p / 10.0)
}
```

**Implications**: High-dimensional uncertainty quantification requires sophisticated sampling algorithms and careful convergence diagnostics.

**Mitigation Strategies**: Dimensionality reduction, parameter selection, and advanced MCMC methods help address these challenges.

### Computational Cost

Uncertainty quantification typically requires many forward model evaluations:

```rust
pub struct ComputationalBudget {
    max_forward_evaluations: usize,
    max_wall_time: std::time::Duration,
    target_accuracy: f64,
}

impl ComputationalBudget {
    pub fn is_exhausted(&self, current_evaluations: usize,
                       elapsed_time: std::time::Duration) -> bool {
        current_evaluations >= self.max_forward_evaluations ||
        elapsed_time >= self.max_wall_time
    }
}
```

**Optimization Strategies**: Surrogate models, parallel computing, and adaptive sampling can reduce computational cost.

**Trade-offs**: Computational efficiency must be balanced against accuracy requirements.

### Numerical Stability

Uncertainty quantification often involves computing small probabilities and their ratios:

```rust
fn log_sum_exp(log_values: &[f64]) -> f64 {
    let max_val = log_values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let sum = log_values.iter()
        .map(|&x| (x - max_val).exp())
        .sum::<f64>();
    max_val + sum.ln()
}
```

**Numerical Techniques**: Log-space computation, numerically stable algorithms, and careful handling of extreme values are essential.

## Validation and Verification

### Posterior Predictive Checks

The ultimate test of uncertainty quantification is whether our uncertainty estimates are well-calibrated:

```rust
fn posterior_predictive_check(model: &dyn PredictiveModel,
                            posterior_samples: &[Trace],
                            test_data: &[(f64, f64)]) -> CalibrationMetrics {
    let mut predictions = Vec::new();
    let mut observations = Vec::new();

    for (x, y) in test_data {
        let prediction_samples = generate_predictions(model, posterior_samples, *x);
        predictions.push(prediction_samples);
        observations.push(*y);
    }

    compute_calibration_metrics(&predictions, &observations)
}
```

**Calibration**: Well-calibrated uncertainty estimates should have the property that 95% prediction intervals contain the true value 95% of the time.

**Coverage**: Coverage probability measures how often uncertainty intervals contain the true values.

### Cross-Validation

Cross-validation provides a way to assess uncertainty quantification performance:

```rust
fn cross_validate_uncertainty(model: &dyn PredictiveModel,
                            data: &[(f64, f64)],
                            k_folds: usize) -> CrossValidationResults {
    let mut coverage_probabilities = Vec::new();
    let mut interval_widths = Vec::new();

    for fold in 0..k_folds {
        let (train_data, test_data) = split_data(data, fold, k_folds);

        // Train model on training data
        let posterior_samples = fit_model(model, &train_data);

        // Test uncertainty quantification on test data
        for (x, y) in test_data {
            let prediction_interval = compute_prediction_interval(model, &posterior_samples, x, 0.95);
            let covers = prediction_interval.0 <= y && y <= prediction_interval.1;
            coverage_probabilities.push(covers);
            interval_widths.push(prediction_interval.1 - prediction_interval.0);
        }
    }

    CrossValidationResults {
        mean_coverage: coverage_probabilities.iter().map(|&x| x as f64).sum::<f64>() / coverage_probabilities.len() as f64,
        mean_interval_width: interval_widths.iter().sum::<f64>() / interval_widths.len() as f64,
    }
}
```

## Applications and Case Studies

### Climate Modeling

Climate models involve massive uncertainty quantification challenges:

```rust
struct ClimateModel {
    parameters: Vec<f64>,
    forcings: Vec<f64>,
    initial_conditions: Vec<f64>,
}

impl ClimateModel {
    fn predict_temperature(&self, time_horizon: f64) -> f64 {
        // Complex climate dynamics with many uncertain parameters
        // Each parameter has associated uncertainty
        // Predictions must account for all sources of uncertainty
        unimplemented!()
    }
}
```

**Challenges**: High dimensionality, nonlinear dynamics, long time horizons, and multiple sources of uncertainty.

**Approaches**: Ensemble modeling, emulators, and reduced-order models help manage computational complexity.

### Financial Risk Management

Financial applications require careful uncertainty quantification for risk management:

```rust
struct PortfolioModel {
    assets: Vec<Asset>,
    correlations: Matrix<f64>,
    uncertainty_parameters: Vec<f64>,
}

impl PortfolioModel {
    fn simulate_returns(&self, time_horizon: f64) -> Vec<f64> {
        // Simulate portfolio returns under uncertainty
        // Account for parameter uncertainty and market volatility
        unimplemented!()
    }

    fn value_at_risk(&self, confidence_level: f64) -> f64 {
        let return_samples = self.simulate_returns(1.0);
        compute_percentile(&return_samples, 1.0 - confidence_level)
    }
}
```

**Requirements**: Extreme value analysis, tail risk estimation, and regulatory compliance.

**Techniques**: Monte Carlo simulation, stress testing, and scenario analysis.

### Medical Diagnosis

Medical applications require uncertainty quantification for diagnosis and treatment decisions:

```rust
struct DiagnosticModel {
    symptoms: Vec<Symptom>,
    test_results: Vec<TestResult>,
    disease_probabilities: Vec<f64>,
}

impl DiagnosticModel {
    fn diagnose(&self) -> DiagnosisResult {
        // Compute probability of each disease given symptoms and test results
        // Account for uncertainty in test accuracy and disease prevalence
        unimplemented!()
    }
}
```

**Challenges**: High stakes decisions, limited data, and complex interactions between symptoms and diseases.

**Approaches**: Bayesian networks, expert elicitation, and evidence synthesis.

## Future Directions

### Automated Uncertainty Quantification

Future developments may enable automated uncertainty quantification:

```rust
#[derive(UncertaintyQuantification)]
struct AutoModel {
    #[parameter(prior = "Normal(0, 1)")]
    slope: f64,

    #[parameter(prior = "Normal(0, 1)")]
    intercept: f64,

    #[parameter(prior = "HalfNormal(0.5)")]
    noise: f64,
}

impl AutoModel {
    #[predict]
    fn predict(&self, x: f64) -> f64 {
        self.slope * x + self.intercept
    }
}
```

**Capabilities**: Automatic prior elicitation, model selection, and uncertainty propagation.

**Challenges**: Ensuring that automated methods produce meaningful uncertainty estimates.

### Real-Time Uncertainty Quantification

Many applications require real-time uncertainty updates:

```rust
struct StreamingUncertaintyQuantifier {
    online_posterior: OnlinePosterior,
    prediction_buffer: CircularBuffer<f64>,
}

impl StreamingUncertaintyQuantifier {
    fn update(&mut self, new_observation: f64) {
        self.online_posterior.update(new_observation);
        let new_prediction = self.online_posterior.predict();
        self.prediction_buffer.push(new_prediction);
    }
}
```

**Applications**: Robotics, autonomous vehicles, and financial trading.

**Challenges**: Maintaining accuracy while meeting real-time constraints.

### Integration with Machine Learning

The boundary between traditional uncertainty quantification and machine learning continues to blur:

```rust
struct HybridModel {
    mechanistic_component: Box<dyn MechanisticModel>,
    neural_component: Box<dyn NeuralNetwork>,
    uncertainty_quantifier: Box<dyn UncertaintyQuantifier>,
}

impl HybridModel {
    fn predict_with_uncertainty(&self, input: &[f64]) -> PredictionWithUncertainty {
        let mechanistic_output = self.mechanistic_component.predict(input);
        let neural_output = self.neural_component.predict(input);
        let combined_output = self.combine_outputs(mechanistic_output, neural_output);

        self.uncertainty_quantifier.quantify_uncertainty(combined_output)
    }
}
```

**Opportunities**: Combining physics-based models with data-driven approaches.

**Challenges**: Ensuring that hybrid models provide meaningful uncertainty estimates.

## Philosophical Implications

### The Nature of Knowledge

Uncertainty quantification forces us to confront fundamental questions about the nature of knowledge:

- What does it mean to "know" something?
- How should we act when our knowledge is incomplete?
- What is the relationship between subjective beliefs and objective reality?

These questions have no easy answers, but uncertainty quantification provides tools for reasoning about them systematically.

### The Limits of Prediction

Uncertainty quantification also reveals the limits of prediction:

- Some systems are inherently unpredictable due to chaos or quantum effects
- Our models are always approximations of reality
- Future conditions may differ from past conditions in unforeseen ways

Recognizing these limits is essential for responsible use of predictive models.

## Conclusion

Uncertainty quantification represents one of the most important and challenging aspects of probabilistic programming. It requires deep integration of mathematical theory, computational methods, and practical considerations. Aleator's architecture provides a solid foundation for uncertainty quantification through its trace-based execution model, flexible inference algorithms, and principled handling of probability distributions.

The field continues to evolve rapidly, driven by advances in computational methods, growing appreciation for the importance of uncertainty in decision making, and increasing availability of computational resources. As these trends continue, uncertainty quantification will become even more central to scientific computing, engineering design, and data analysis.

The ultimate goal of uncertainty quantification is not to eliminate uncertainty—which is impossible—but to quantify it accurately so that we can make better decisions despite our ignorance. This requires humility about the limits of our knowledge combined with sophisticated tools for reasoning about what we don't know.

Aleator contributes to this goal by providing a principled, efficient, and extensible platform for uncertainty quantification. As the field continues to advance, Aleator's design will enable researchers and practitioners to explore new frontiers in the systematic study of uncertainty.

## Further Reading

### Foundational Texts

- Jaynes, E. T. (2003). _Probability Theory: The Logic of Science_
- Sivia, D. S., & Skilling, J. (2006). _Data Analysis: A Bayesian Tutorial_
- O'Hagan, A., & West, M. (2010). _The Oxford Handbook of Applied Bayesian Analysis_

### Uncertainty Quantification Methods

- Smith, R. C. (2013). _Uncertainty Quantification: Theory, Implementation, and Applications_
- Le Maître, O., & Knio, O. M. (2010). _Spectral Methods for Uncertainty Quantification_
- Eldred, M. S., & Burkardt, J. (2009). "Comparison of non-intrusive polynomial chaos and stochastic collocation methods for uncertainty quantification." _AIAA_

### Decision Theory

- Berger, J. O. (1985). _Statistical Decision Theory and Bayesian Analysis_
- Raiffa, H., & Schlaifer, R. (1961). _Applied Statistical Decision Theory_
- French, S. (1986). _Decision Theory: An Introduction to the Mathematics of Rationality_

### Computational Methods

- Gelman, A., et al. (2013). _Bayesian Data Analysis_
- Robert, C. P., & Casella, G. (2004). _Monte Carlo Statistical Methods_
- Liu, J. S. (2001). _Monte Carlo Strategies in Scientific Computing_
