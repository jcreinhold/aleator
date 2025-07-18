# Aleator Tutorials

Learn probabilistic programming through hands-on examples that build from simple to complex.

## Tutorial Structure

Each tutorial is a complete, runnable Rust program in the `aleator/examples/` directory. They're designed to be read in order, with each building on concepts from the previous ones.

## The Tutorials

### Tutorial 1: Weather Prediction

**File**: `aleator/examples/tutorial_01_weather_prediction.rs`

Your first probabilistic program! Learn:

- How to sample from probability distributions
- Combining multiple random variables
- Conditional probability (sunny vs cloudy days)
- Running forward sampling

**Key Concepts**: Distributions, sampling, conditional logic

**Run it**:

```bash
cargo run --example tutorial_01_weather_prediction
```

**Location:** `aleator/examples/tutorial_02_coin_flipping.rs`
**Goal:** Simulate coin flips and analyze random sequences

**Key Concepts:**

- Bernoulli distribution for binary outcomes
- Sequence analysis and pattern recognition
- Law of large numbers demonstration
- Statistical analysis of random events

**Example Output:**

```
Fair coin (10 flips): H T H H T T H T T H
Success rate: 6/10 (60.0%)
Longest heads streak: 3
```

### Tutorial 3: Modeling Uncertainty

**Location:** `aleator/examples/tutorial_03_uncertainty_modeling.rs`
**Goal:** Model measurement uncertainty with Gaussian distributions

**Key Concepts:**

- Measurement uncertainty quantification
- Uncertainty propagation through calculations
- Confidence intervals and sample statistics
- Precision vs. accuracy concepts
- Effect of sample size on estimates

**Example Output:**

```
Height measurements: 175.2 ± 2.1 cm (95% CI: 171.1 - 179.3)
BMI (calculated): 22.3 ± 0.5 kg/m² (95% CI: 21.3 - 23.3)
```

### Tutorial 4: Simple Predictions

**Location:** `aleator/examples/tutorial_04_linear_predictions.rs`
**Goal:** Linear regression with forward sampling

**Key Concepts:**

- Linear models for prediction
- Prediction uncertainty quantification
- Interpolation vs. extrapolation
- Noise effects on prediction confidence
- Synthetic data generation

**Example Output:**

```
Linear Model: weight = 0.85 * height - 75.2 (± 3.1 kg noise)
Height: 170 cm → Weight: 69.3 ± 3.1 kg (95% CI: 63.2 - 75.4)
```

## Technical Implementation

### Architecture

- **Module structure:** `src/tutorials/mod.rs` with individual tutorial modules
- **API integration:** Uses core Aleator APIs (`forward_sample`, distributions, etc.)
- **Error handling:** Comprehensive error handling with `Result` types
- **Testing:** Full test coverage for all tutorial functionality

### Key Design Decisions

1. **Forward inference only:** Focuses on sampling rather than complex inference
2. **Concrete examples:** Real-world inspired models (weather, measurements, etc.)
3. **Progressive complexity:** Each tutorial builds on previous knowledge
4. **Immediate results:** Every step produces visible, meaningful output
5. **"We" language:** Collaborative tutorial style

### Code Quality

- **Idiomatic Rust:** Follows Rust best practices and aleator conventions
- **Documentation:** Comprehensive inline documentation with examples
- **Type safety:** Proper error handling and type management
- **Performance:** Efficient sampling and computation

## Educational Objectives

### Learning Progression

1. **Confidence building:** Start with simple, successful examples
2. **Concept introduction:** Introduce probabilistic programming concepts gradually
3. **Practical application:** Show real-world use cases and patterns
4. **Statistical literacy:** Build understanding of uncertainty and randomness
5. **API mastery:** Demonstrate aleator's core functionality

### Key Insights Taught

- Randomness is structured and predictable in aggregate
- All real measurements have uncertainty
- Uncertainty propagates through calculations
- Sample size affects estimation quality
- Forward sampling is a powerful inference technique

## Testing and Validation

### Test Coverage

- **Unit tests:** Test individual functions and components
- **Integration tests:** Test complete tutorial workflows
- **Statistical tests:** Validate probabilistic properties (convergence, etc.)
- **Example tests:** Ensure tutorial runner works correctly

### Quality Assurance

- **Compiler warnings:** Clean compilation with minimal warnings
- **Clippy compliance:** Follows project's extensive Clippy configuration
- **Documentation tests:** All code examples in docs are tested
- **Reproducibility:** Consistent behavior across runs (statistical variance expected)

## Future Extensions

### Potential Additions

1. **Bayesian inference tutorials:** MCMC and variational inference
2. **Advanced models:** Hierarchical models, mixture models
3. **Visualization tutorials:** Integration with plotting libraries
4. **Performance tutorials:** Optimization and scaling techniques
5. **Domain-specific examples:** Finance, biology, machine learning

### Maintenance

- **API updates:** Keep synchronized with aleator core API changes
- **Content updates:** Refresh examples and explanations based on user feedback
- **Performance optimization:** Improve tutorial execution speed
- **Additional testing:** Expand test coverage for edge cases

## Conclusion

The Aleator tutorial series provides a comprehensive introduction to probabilistic programming through hands-on examples. The progressive structure builds confidence while teaching fundamental concepts, making probabilistic programming accessible to developers new to the field.

The implementation demonstrates best practices in educational content design, Rust programming, and probabilistic programming pedagogy.
