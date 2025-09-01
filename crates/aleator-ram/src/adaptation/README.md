# Vihola's Robust Adaptive Metropolis Algorithm: Complete Implementation Guide

## Executive Summary

The Robust Adaptive Metropolis (RAM) algorithm combines covariance structure learning with acceptance rate control using efficient Cholesky rank-1 updates. The algorithm estimates the shape of the target distribution while simultaneously coercing the acceptance rate, adding no extra computational cost compared to the standard AM algorithm. Key innovation: the scaling matrix update $S_n S_n^T = S_{n-1}\left(I + \eta_n(\alpha_n - \alpha^*)\frac{U_n U_n^T}{\|U_n\|^2}\right)S_{n-1}^T$.

## Complete Mathematical Formulation

### Core Update Equations

**Proposal Generation:**
$$Y_n = X_{n-1} + S_{n-1} U_n$$
where $U_n \sim \mathcal{N}(0, I)$ and $S_n$ is the lower-triangular Cholesky factor.

**Acceptance Probability:**
$$\alpha_n = \min\left(1, \frac{\pi(Y_n)}{\pi(X_{n-1})}\right)$$

**Step Size Sequence:**
$$\eta_n = \min(1, n^{-\gamma} \cdot d)$$
where $\gamma = 2/3$ (default) and $d$ is the problem dimension.

**Matrix Update (Core Innovation):**
$$S_n S_n^T = S_{n-1} A_n S_{n-1}^T$$
where $A_n = I + \eta_n(\alpha_n - \alpha^*)\frac{U_n U_n^T}{\|U_n\|^2}$

**Equivalently (for implementation):**
$$S_n = S_{n-1} \sqrt{A_n}$$

### Robbins-Monro Foundation

The adaptation follows Robbins-Monro stochastic approximation principles with the update:
$$\theta_{n+1} = \theta_n - a_n(\alpha_n - \alpha^*)$$
where $\theta$ represents the logarithmic scaling parameters and $a_n$ is the step size sequence satisfying:

- $\sum_{n=0}^{\infty} a_n = \infty$ (infinite total adaptation)
- $\sum_{n=0}^{\infty} a_n^2 < \infty$ (diminishing individual steps)

## Detailed Step-by-Step Algorithm

### Main Algorithm Loop

```rust
// Rust-style pseudocode with detailed implementation
struct RAMState {
    x: Vec<f64>,           // Current state
    S: Matrix<f64>,        // Lower triangular scaling matrix
    alpha_star: f64,       // Target acceptance rate (0.234)
    gamma: f64,            // Step size parameter (2/3)
    dimension: usize,
    log_prob_x: f64,      // Current log probability
}

impl RAMState {
    fn new(initial_x: Vec<f64>, initial_S: Matrix<f64>,
           alpha_star: f64, gamma: f64) -> Self {
        let log_prob_x = log_target(&initial_x);
        RAMState {
            x: initial_x,
            S: initial_S,
            alpha_star,
            gamma,
            dimension: initial_x.len(),
            log_prob_x,
        }
    }

    fn step(&mut self, iteration: usize) -> bool {
        // Step 1: Generate proposal direction
        let u: Vec<f64> = generate_standard_normal(self.dimension);

        // Step 2: Compute proposal using current scaling matrix
        let proposal = &self.x + &self.S * &u;
        let log_prob_proposal = log_target(&proposal);

        // Step 3: Compute acceptance probability
        let alpha = (log_prob_proposal - self.log_prob_x).exp().min(1.0);

        // Step 4: Accept or reject
        let accepted = random_uniform() < alpha;
        if accepted {
            self.x = proposal;
            self.log_prob_x = log_prob_proposal;
        }

        // Step 5: Compute step size
        let eta = f64::min(1.0,
            (iteration as f64).powf(-self.gamma) * self.dimension as f64);

        // Step 6: Update scaling matrix (CRITICAL STEP)
        self.update_scaling_matrix(&u, alpha, eta);

        accepted
    }

    fn update_scaling_matrix(&mut self, u: &Vec<f64>, alpha: f64, eta: f64) {
        // Compute u_norm_squared for numerical stability
        let u_norm_sq = u.iter().map(|&x| x * x).sum::<f64>();

        // Prevent division by zero
        if u_norm_sq < f64::EPSILON {
            return; // Skip update if u is effectively zero
        }

        // Compute adaptation magnitude
        let adaptation_factor = eta * (alpha - self.alpha_star) / u_norm_sq;

        // Determine update or downdate based on acceptance rate
        if adaptation_factor > 0.0 {
            // Acceptance rate too high → increase variance (rank-1 UPDATE)
            self.cholesky_rank_one_update(u, adaptation_factor);
        } else if adaptation_factor < 0.0 {
            // Acceptance rate too low → decrease variance (rank-1 DOWNDATE)
            self.cholesky_rank_one_downdate(u, -adaptation_factor);
        }
        // If adaptation_factor ≈ 0, no update needed
    }
}
```

## Cholesky Rank-1 Update/Downdate Implementation

### The Core Computational Challenge

Instead of computing the full matrix update and performing new Cholesky decomposition, we use rank-one update or downdate on the previous $S_{i-1}$ to obtain $S_i$, which is computationally much more efficient.

### Rank-1 Update Algorithm (When $\alpha_n > \alpha^*$)

**Mathematical Foundation:**
We want to compute $L_{new}$ such that $L_{new} L_{new}^T = L L^T + \beta u u^T$ where $\beta > 0$.

The update is based on the observation that $R^TR + uu^T = [u,R^T][u,R^T]^T = [u,R^T]Q^TQ[u,R^T]^T$, and we construct $Q$ using Givens rotations so that $Q[u,R^T]^T=[0,R_1^T]^T$.

```rust
impl RAMState {
    fn cholesky_rank_one_update(&mut self, u: &Vec<f64>, beta: f64) {
        // We need to update S such that S_new * S_new^T = S * S^T + beta * u * u^T

        // Step 1: Scale the update vector
        let scaled_u: Vec<f64> = u.iter().map(|&x| x * beta.sqrt()).collect();

        // Step 2: Use Givens rotations to incorporate the rank-1 update
        let mut work_vector = scaled_u.clone();

        // Apply sequence of Givens rotations to eliminate elements of work_vector
        // while updating the Cholesky factor
        for i in 0..self.dimension {
            self.apply_givens_update(i, &mut work_vector);
        }
    }

    fn apply_givens_update(&mut self, row: usize, work_vector: &mut Vec<f64>) {
        // Compute Givens rotation parameters to zero out work_vector[row]
        let (c, s) = compute_givens_rotation(self.S[(row, row)], work_vector[row]);

        // Update diagonal element
        let new_diag = (self.S[(row, row)].powi(2) + work_vector[row].powi(2)).sqrt();
        self.S[(row, row)] = new_diag;

        // Apply rotation to remaining elements in this row
        for col in (row + 1)..self.dimension {
            let s_old = self.S[(col, row)];  // Note: lower triangular storage
            self.S[(col, row)] = c * s_old + s * work_vector[col];
            work_vector[col] = -s * s_old + c * work_vector[col];
        }
    }
}

// Numerically stable Givens rotation computation
fn compute_givens_rotation(a: f64, b: f64) -> (f64, f64) {
    // Handle special cases for numerical stability
    if b.abs() < f64::EPSILON {
        return (a.signum().max(0.0), 0.0);
    }

    if a.abs() < f64::EPSILON {
        return (0.0, -b.signum());
    }

    // Use the larger magnitude element to avoid overflow/underflow
    if b.abs() > a.abs() {
        let tau = a / b;
        let s = 1.0 / (1.0 + tau * tau).sqrt();
        let c = s * tau;
        (c, -s * b.signum())
    } else {
        let tau = b / a;
        let c = 1.0 / (1.0 + tau * tau).sqrt();
        let s = c * tau;
        (c * a.signum(), -s)
    }
}
```

### Rank-1 Downdate Algorithm (When $\alpha_n < \alpha^*$)

**Mathematical Foundation:**
Compute $L_{new}$ such that $L_{new} L_{new}^T = L L^T - \beta u u^T$ where $\beta > 0$.

Downdating can fail if the resulting matrix is not positive definite, so we need careful checks.

```rust
impl RAMState {
    fn cholesky_rank_one_downdate(&mut self, u: &Vec<f64>, beta: f64) -> Result<(), String> {
        // Check if downdate is possible (maintains positive definiteness)
        if !self.is_downdate_safe(u, beta) {
            return Err("Downdate would result in non-positive-definite matrix".to_string());
        }

        // Step 1: Scale the downdate vector
        let scaled_u: Vec<f64> = u.iter().map(|&x| x * beta.sqrt()).collect();

        // Step 2: Forward solve to find w such that L * w = scaled_u
        let mut w = vec![0.0; self.dimension];
        for i in 0..self.dimension {
            let mut sum = 0.0;
            for j in 0..i {
                sum += self.S[(i, j)] * w[j];
            }
            w[i] = (scaled_u[i] - sum) / self.S[(i, i)];
        }

        // Step 3: Check that ||w||² < 1 for positive definiteness
        let w_norm_sq: f64 = w.iter().map(|&x| x * x).sum();
        if w_norm_sq >= 1.0 - f64::EPSILON {
            return Err("Downdate would violate positive definiteness".to_string());
        }

        // Step 4: Apply hyperbolic Givens rotations (for downdating)
        self.apply_hyperbolic_rotations(&w)?;

        Ok(())
    }

    fn apply_hyperbolic_rotations(&mut self, w: &Vec<f64>) -> Result<(), String> {
        let mut work_vector = w.clone();

        // Apply sequence of hyperbolic rotations from bottom to top
        for i in (0..self.dimension).rev() {
            let (c, s) = self.compute_hyperbolic_rotation(
                self.S[(i, i)], work_vector[i])?;

            // Update diagonal element using hyperbolic identity
            let new_diag = (self.S[(i, i)].powi(2) - work_vector[i].powi(2)).sqrt();
            if new_diag <= f64::EPSILON {
                return Err("Downdate resulted in singular matrix".to_string());
            }
            self.S[(i, i)] = new_diag;

            // Apply hyperbolic rotation to sub-diagonal elements
            for j in 0..i {
                let s_old = self.S[(i, j)];
                self.S[(i, j)] = c * s_old - s * work_vector[j];
                work_vector[j] = -s * s_old + c * work_vector[j];
            }
        }

        Ok(())
    }

    fn compute_hyperbolic_rotation(&self, a: f64, b: f64) -> Result<(f64, f64), String> {
        // For hyperbolic rotations in downdating: cosh²θ - sinh²θ = 1
        if a.abs() <= b.abs() {
            return Err("Hyperbolic rotation not possible".to_string());
        }

        let tau = b / a;
        let c = 1.0 / (1.0 - tau * tau).sqrt();
        let s = c * tau;

        if c < 1.0 {
            return Err("Invalid hyperbolic parameters".to_string());
        }

        Ok((c, s))
    }

    fn is_downdate_safe(&self, u: &Vec<f64>, beta: f64) -> bool {
        // Quick check: solve L * w = sqrt(beta) * u and verify ||w||² < 1
        let scaled_u: Vec<f64> = u.iter().map(|&x| x * beta.sqrt()).collect();
        let w = self.forward_substitute(&scaled_u);
        let w_norm_sq: f64 = w.iter().map(|&x| x * x).sum();
        w_norm_sq < 1.0 - f64::EPSILON
    }

    fn forward_substitute(&self, rhs: &Vec<f64>) -> Vec<f64> {
        let mut result = vec![0.0; self.dimension];
        for i in 0..self.dimension {
            let mut sum = 0.0;
            for j in 0..i {
                sum += self.S[(i, j)] * result[j];
            }
            result[i] = (rhs[i] - sum) / self.S[(i, i)];
        }
        result
    }
}
```

## Matrix Square Root Computation for $S_n = S_{n-1} \sqrt{A_n}$

### Efficient Matrix Square Root Algorithm

The key computational challenge is computing $\sqrt{A_n}$ where $A_n = I + \eta_n(\alpha_n - \alpha^*)\frac{u_n u_n^T}{\|u_n\|^2}$.

```rust
impl RAMState {
    fn compute_matrix_square_root(&self, A: &Matrix<f64>) -> Matrix<f64> {
        // For rank-1 updates to identity: A = I + β * v * v^T
        // Use specialized algorithm rather than general matrix square root

        // Method 1: Eigenvalue decomposition for rank-1 update to identity
        // A = I + β*v*v^T has eigenvalues: 1 (with multiplicity n-1) and 1+β*||v||²
        self.sqrt_rank_one_update_identity(A)
    }

    fn sqrt_rank_one_update_identity(&self, A: &Matrix<f64>) -> Matrix<f64> {
        // Extract the rank-1 update parameters from A = I + β*v*v^T
        // This is numerically stable for the specific structure in RAM

        let n = self.dimension;
        let mut result = Matrix::identity(n);

        // For A = I + β*v*v^T, sqrt(A) = I + (γ/(1+γ))*v*v^T
        // where γ = (sqrt(1 + β*||v||²) - 1)/||v||²

        // Extract β and v from A (A - I should be rank-1)
        let diff = A - Matrix::identity(n);

        // Find the rank-1 structure (this is problem-specific optimization)
        let (beta, v) = self.extract_rank_one_structure(&diff);

        if beta.abs() < f64::EPSILON {
            return Matrix::identity(n); // No update needed
        }

        let v_norm_sq = v.iter().map(|&x| x * x).sum::<f64>();

        if v_norm_sq < f64::EPSILON {
            return Matrix::identity(n);
        }

        // Compute γ = (sqrt(1 + β) - 1)/β for small β expansion
        let gamma = if beta.abs() < 0.1 {
            // Use Taylor expansion: γ ≈ 1/2 - β/8 + β²/16 - ... for numerical stability
            0.5 - beta / 8.0 + beta.powi(2) / 16.0
        } else {
            ((1.0 + beta).sqrt() - 1.0) / beta
        };

        // Update: sqrt(A) = I + γ * v * v^T / ||v||²
        for i in 0..n {
            for j in 0..n {
                result[(i, j)] += gamma * v[i] * v[j] / v_norm_sq;
            }
        }

        result
    }
}
```

### Alternative: Direct Cholesky Update Without Matrix Square Root

**More Efficient Approach:** Update the Cholesky factor directly without computing the matrix square root.

```rust
impl RAMState {
    fn efficient_scaling_update(&mut self, u: &Vec<f64>, alpha: f64, eta: f64) {
        let u_norm_sq = u.iter().map(|&x| x * x).sum::<f64>();

        if u_norm_sq < f64::EPSILON {
            return;
        }

        let adaptation_magnitude = eta * (alpha - self.alpha_star) / u_norm_sq;

        // Create the update vector: v = sqrt(|adaptation_magnitude|) * u / ||u||
        let scale_factor = adaptation_magnitude.abs().sqrt() / u_norm_sq.sqrt();
        let update_vector: Vec<f64> = u.iter().map(|&x| x * scale_factor).collect();

        if adaptation_magnitude > 0.0 {
            // Rank-1 update: increase covariance
            self.direct_cholesky_update(&update_vector);
        } else {
            // Rank-1 downdate: decrease covariance
            self.direct_cholesky_downdate(&update_vector);
        }
    }

    fn direct_cholesky_update(&mut self, v: &Vec<f64>) {
        // Efficient O(n²) algorithm using Givens rotations
        let mut work_v = v.clone();

        for k in 0..self.dimension {
            // Compute Givens rotation to eliminate work_v[k]
            let diag_k = self.S[(k, k)];
            let r_new = (diag_k.powi(2) + work_v[k].powi(2)).sqrt();

            if r_new < f64::EPSILON {
                continue; // Skip if essentially zero
            }

            let c = diag_k / r_new;
            let s = work_v[k] / r_new;

            // Update diagonal element
            self.S[(k, k)] = r_new;

            // Apply Givens rotation to remaining elements
            for j in (k + 1)..self.dimension {
                let l_old = self.S[(j, k)];
                self.S[(j, k)] = c * l_old + s * work_v[j];
                work_v[j] = -s * l_old + c * work_v[j];
            }
        }
    }

    fn direct_cholesky_downdate(&mut self, v: &Vec<f64>) -> Result<(), String> {
        // First, solve L * w = v using forward substitution
        let w = self.forward_substitute(v);

        // Check positive definiteness: ||w||² must be < 1
        let w_norm_sq: f64 = w.iter().map(|&x| x * x).sum();
        if w_norm_sq >= 1.0 - f64::EPSILON {
            return Err("Downdate would destroy positive definiteness".to_string());
        }

        // Apply hyperbolic Givens rotations from bottom to top
        let mut work_w = w.clone();

        for k in (0..self.dimension).rev() {
            let diag_k = self.S[(k, k)];
            let w_k = work_w[k];

            // Compute hyperbolic rotation parameters
            if diag_k.powi(2) <= w_k.powi(2) + f64::EPSILON {
                return Err("Downdate failed: diagonal element too small".to_string());
            }

            let r_new = (diag_k.powi(2) - w_k.powi(2)).sqrt();
            let c = diag_k / r_new;
            let s = w_k / r_new;

            // Update diagonal element
            self.S[(k, k)] = r_new;

            // Apply hyperbolic rotation to sub-diagonal elements
            for i in (k + 1)..self.dimension {
                let l_old = self.S[(i, k)];
                self.S[(i, k)] = c * l_old - s * work_w[i];
                work_w[i] = -s * l_old + c * work_w[i];
            }
        }

        Ok(())
    }
}
```

## Numerical Stability Considerations

### Critical Stability Issues and Solutions

**1. Underflow/Overflow Prevention:**

```rust
const MIN_SCALING_FACTOR: f64 = 1e-12;
const MAX_SCALING_FACTOR: f64 = 1e12;
const NUMERICAL_EPSILON: f64 = f64::EPSILON * 100.0;

impl RAMState {
    fn safe_adaptation_factor(&self, alpha: f64, eta: f64, u_norm_sq: f64) -> f64 {
        if u_norm_sq < NUMERICAL_EPSILON {
            return 0.0; // No update if direction is numerically zero
        }

        let raw_factor = eta * (alpha - self.alpha_star) / u_norm_sq;

        // Clamp to prevent extreme updates
        raw_factor.clamp(-MAX_SCALING_FACTOR, MAX_SCALING_FACTOR)
    }

    fn validate_matrix_condition(&self) -> bool {
        // Check diagonal elements for near-singularity
        for i in 0..self.dimension {
            if self.S[(i, i)] < MIN_SCALING_FACTOR {
                return false;
            }
        }
        true
    }
}
```

**2. Positive Definiteness Monitoring:**
Matrix square root algorithms require careful monitoring of positive definiteness.

```rust
impl RAMState {
    fn ensure_positive_definite(&mut self) {
        // Regularization strategy if matrix becomes ill-conditioned
        for i in 0..self.dimension {
            if self.S[(i, i)] < MIN_SCALING_FACTOR {
                // Add small regularization to diagonal
                self.S[(i, i)] = MIN_SCALING_FACTOR;

                // Zero out the corresponding row to maintain triangular structure
                for j in 0..i {
                    self.S[(i, j)] = 0.0;
                }
            }
        }
    }

    fn compute_condition_number(&self) -> f64 {
        // Estimate condition number using diagonal elements
        let min_diag = self.S.diagonal().iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max_diag = self.S.diagonal().iter().fold(0.0, |a, &b| a.max(b));
        (max_diag / min_diag).powi(2) // For L*L^T condition number
    }
}
```

**3. Adaptive Step Size with Safeguards:**
Step size adaptation requires safeguards to prevent algorithm restarts.

```rust
impl RAMState {
    fn adaptive_step_size(&self, iteration: usize, recent_acceptances: &[bool]) -> f64 {
        let base_eta = f64::min(1.0,
            (iteration as f64).powf(-self.gamma) * self.dimension as f64);

        // Apply safeguards based on recent performance
        let recent_rate = recent_acceptances.iter()
            .map(|&x| if x { 1.0 } else { 0.0 })
            .sum::<f64>() / recent_acceptances.len() as f64;

        // Reduce step size if acceptance rate is extremely far from target
        let rate_deviation = (recent_rate - self.alpha_star).abs();
        if rate_deviation > 0.3 {
            base_eta * 0.5 // Conservative adaptation when far from target
        } else {
            base_eta
        }
    }
}
```

## Performance Optimizations

### Memory Layout and Cache Efficiency

```rust
// Optimize memory access patterns for cache efficiency
impl Matrix<f64> {
    // Store in column-major order for efficient Cholesky operations
    fn new_cholesky_optimized(size: usize) -> Self {
        Matrix::new_with_layout(size, size, MemoryLayout::ColumnMajor)
    }

    // Specialized access for lower triangular matrices
    fn lower_triangular_access(&self, i: usize, j: usize) -> f64 {
        if i >= j {
            self.data[j * self.rows + i] // Column-major access
        } else {
            0.0 // Upper triangular is zero
        }
    }
}
```

### SIMD-Optimized Vector Operations

```rust
use std::arch::x86_64::*;

fn dot_product_simd(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut sum = 0.0;

    // Process 4 elements at a time using AVX2
    let chunks = n / 4;
    for i in 0..chunks {
        unsafe {
            let va = _mm256_loadu_pd(&a[i * 4]);
            let vb = _mm256_loadu_pd(&b[i * 4]);
            let prod = _mm256_mul_pd(va, vb);

            let mut temp = [0.0; 4];
            _mm256_storeu_pd(temp.as_mut_ptr(), prod);
            sum += temp.iter().sum::<f64>();
        }
    }

    // Handle remaining elements
    for i in (chunks * 4)..n {
        sum += a[i] * b[i];
    }

    sum
}
```

## Complete Implementation Framework

### Full RAM Sampler Implementation

```rust
pub struct RobustAdaptiveMetropolis {
    state: RAMState,
    target_log_density: Box<dyn Fn(&Vec<f64>) -> f64>,
    samples: Vec<Vec<f64>>,
    acceptance_history: Vec<bool>,
    diagnostics: RAMDiagnostics,
}

#[derive(Default)]
struct RAMDiagnostics {
    total_iterations: usize,
    total_acceptances: usize,
    scaling_matrix_updates: usize,
    numerical_warnings: Vec<String>,
    condition_numbers: Vec<f64>,
}

impl RobustAdaptiveMetropolis {
    pub fn new(
        initial_x: Vec<f64>,
        initial_scaling: Option<Matrix<f64>>,
        target_log_density: Box<dyn Fn(&Vec<f64>) -> f64>,
        alpha_target: Option<f64>,
        gamma: Option<f64>,
    ) -> Self {
        let dimension = initial_x.len();
        let S = initial_scaling.unwrap_or_else(|| Matrix::identity(dimension));
        let alpha_star = alpha_target.unwrap_or(0.234);
        let gamma_val = gamma.unwrap_or(2.0 / 3.0);

        let state = RAMState::new(initial_x, S, alpha_star, gamma_val);

        RobustAdaptiveMetropolis {
            state,
            target_log_density,
            samples: Vec::new(),
            acceptance_history: Vec::new(),
            diagnostics: RAMDiagnostics::default(),
        }
    }

    pub fn sample(&mut self, n_iterations: usize) -> Result<(), String> {
        self.samples.reserve(n_iterations);
        self.acceptance_history.reserve(n_iterations);

        for iteration in 1..=n_iterations {
            // Perform one RAM step
            let accepted = self.state.step(iteration);

            // Store results
            self.samples.push(self.state.x.clone());
            self.acceptance_history.push(accepted);

            // Update diagnostics
            self.update_diagnostics(iteration, accepted)?;

            // Periodic stability checks
            if iteration % 1000 == 0 {
                self.perform_stability_checks()?;
            }
        }

        Ok(())
    }

    fn update_diagnostics(&mut self, iteration: usize, accepted: bool) -> Result<(), String> {
        self.diagnostics.total_iterations = iteration;
        if accepted {
            self.diagnostics.total_acceptances += 1;
        }

        // Monitor condition number periodically
        if iteration % 100 == 0 {
            let cond_num = self.state.compute_condition_number();
            self.diagnostics.condition_numbers.push(cond_num);

            // Warn if condition number becomes too large
            if cond_num > 1e12 {
                let warning = format!("High condition number {} at iteration {}",
                                    cond_num, iteration);
                self.diagnostics.numerical_warnings.push(warning);
            }
        }

        Ok(())
    }

    fn perform_stability_checks(&mut self) -> Result<(), String> {
        // Validate matrix structure
        if !self.state.validate_matrix_condition() {
            self.state.ensure_positive_definite();
            self.diagnostics.numerical_warnings.push(
                "Applied regularization to maintain positive definiteness".to_string()
            );
        }

        // Check acceptance rate and suggest parameter adjustments
        let recent_window = 1000.min(self.acceptance_history.len());
        let recent_rate = self.acceptance_history.iter()
            .rev().take(recent_window)
            .map(|&x| if x { 1.0 } else { 0.0 })
            .sum::<f64>() / recent_window as f64;

        if (recent_rate - self.state.alpha_star).abs() > 0.1 {
            let warning = format!(
                "Acceptance rate {:.3} deviates significantly from target {:.3}",
                recent_rate, self.state.alpha_star
            );
            self.diagnostics.numerical_warnings.push(warning);
        }

        Ok(())
    }

    pub fn get_diagnostics(&self) -> &RAMDiagnostics {
        &self.diagnostics
    }

    pub fn current_acceptance_rate(&self) -> f64 {
        if self.acceptance_history.is_empty() {
            return 0.0;
        }

        self.diagnostics.total_acceptances as f64 /
        self.diagnostics.total_iterations as f64
    }

    pub fn effective_sample_size(&self) -> f64 {
        // Estimate ESS using autocorrelation (simplified)
        if self.samples.len() < 100 {
            return self.samples.len() as f64;
        }

        // This would require implementing autocorrelation calculation
        // For now, return a conservative estimate
        self.samples.len() as f64 / 2.0
    }
}

// Usage example
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Define target distribution (e.g., multivariate normal)
    let target = Box::new(|x: &Vec<f64>| {
        // Example: standard multivariate normal
        -0.5 * x.iter().map(|&xi| xi * xi).sum::<f64>()
    });

    let initial_x = vec![0.0; 10]; // 10-dimensional problem
    let mut sampler = RobustAdaptiveMetropolis::new(
        initial_x,
        None, // Use identity initial scaling
        target,
        Some(0.234), // Target acceptance rate
        Some(2.0 / 3.0), // Gamma parameter
    );

    // Run sampler
    sampler.sample(50000)?;

    // Check diagnostics
    println!("Final acceptance rate: {:.3}", sampler.current_acceptance_rate());
    println!("Effective sample size: {:.0}", sampler.effective_sample_size());

    let diagnostics = sampler.get_diagnostics();
    for warning in &diagnostics.numerical_warnings {
        println!("Warning: {}", warning);
    }

    Ok(())
}
```

## Algorithm Complexity and Performance Analysis

### Computational Complexity per Iteration

| Operation                    | Complexity        | Notes                              |
| ---------------------------- | ----------------- | ---------------------------------- |
| Proposal generation          | $O(d^2)$          | Matrix-vector multiply $S \cdot u$ |
| Log density evaluation       | Problem-dependent | Often dominates                    |
| Acceptance decision          | $O(1)$            | Simple comparison                  |
| **Cholesky update/downdate** | $O(d^2)$          | **Key efficiency gain**            |
| Full Cholesky decomposition  | $O(d^3)$          | **Avoided by RAM**                 |

**Memory Requirements:** $O(d^2)$ for storing the lower triangular matrix $S$.

### Why This Approach is Efficient

1. **Avoids $O(d^3)$ matrix decompositions**: Uses rank-one updates instead of full recomputation
2. **Cache-friendly access patterns**: Cholesky factors have better locality than full covariance matrices
3. **Numerical stability**: Cholesky decomposition is inherently numerically stable without pivoting
4. **Adaptive convergence**: Robbins-Monro step size sequence ensures convergence while maintaining finite total adaptation

## Key Innovations Explained

### 1. Simultaneous Shape and Scale Adaptation

Traditional Adaptive Metropolis only learns covariance structure. RAM additionally controls acceptance rate, making it robust to heavy-tailed distributions where covariance estimates become unstable.

### 2. Efficient Matrix Updates

Rather than recomputing Cholesky decompositions, RAM uses Givens rotations to perform O(d²) rank-1 updates, achieving the same result with dramatically improved efficiency.

### 3. Robustness to Extreme Distributions

The algorithm shows promising behavior even for Student-t distributions with no finite second moment, where traditional methods fail.

### 4. Parameter-Free Operation

Default parameters (α\* = 0.234, γ = 2/3) work well across diverse problems, requiring minimal tuning.

## Implementation Best Practices

### 1. Initialization Strategy

```rust
// Initialize with problem-specific scaling if available
let initial_S = if let Some(prior_info) = problem_specific_scaling {
    Matrix::from_diagonal(&prior_info)
} else {
    // Conservative identity initialization
    Matrix::identity(dimension)
};
```

### 2. Warmup Period Management

```rust
const WARMUP_ITERATIONS: usize = 1000;

impl RobustAdaptiveMetropolis {
    fn is_warmup_period(&self, iteration: usize) -> bool {
        iteration <= WARMUP_ITERATIONS ||
        self.current_acceptance_rate() < 0.1 || // Too low acceptance
        self.current_acceptance_rate() > 0.8    // Too high acceptance
    }
}
```

### 3. Error Recovery Mechanisms

```rust
impl RAMState {
    fn handle_numerical_failure(&mut self, iteration: usize) -> Result<(), String> {
        // Strategy 1: Reset to identity with small perturbation
        self.S = Matrix::identity(self.dimension) * 0.1;

        // Strategy 2: Apply diagonal regularization
        for i in 0..self.dimension {
            self.S[(i, i)] = f64::max(self.S[(i, i)], MIN_SCALING_FACTOR);
        }

        println!("WARNING: Numerical instability detected at iteration {}.
                 Resetting scaling matrix.", iteration);

        Ok(())
    }
}
```

## When to Use RAM vs Alternatives

### RAM is Optimal for:

- **Unknown covariance structure** requiring adaptive learning
- **Heavy-tailed targets** where traditional AM fails
- **High-dimensional problems** (d > 50) where efficiency matters
- **Black-box inference** with expensive likelihood evaluations

### Consider Alternatives for:

- **Low-dimensional problems** (d < 10): Simple random-walk Metropolis
- **Known covariance structure**: Pre-conditioned proposals
- **Light-tailed, near-Gaussian targets**: HMC/NUTS may be superior
- **Extremely high dimensions** (d > 10,000): Consider gradient-based methods

## Theoretical Guarantees

Under regularity conditions, RAM satisfies ergodicity and convergence to the target distribution. The algorithm maintains:

1. **Diminishing Adaptation**: $\lim_{n \to \infty} \eta_n = 0$
2. **Sufficient Exploration**: $\sum_{n=1}^{\infty} \eta_n = \infty$
3. **Finite Total Variance**: $\sum_{n=1}^{\infty} \eta_n^2 < \infty$
4. **Positive Definiteness**: Matrix updates preserve covariance structure

The RAM algorithm represents a sophisticated balance of theoretical rigor and computational pragmatism, making it one of the most robust and efficient adaptive MCMC methods available for challenging Bayesian inference problems.
