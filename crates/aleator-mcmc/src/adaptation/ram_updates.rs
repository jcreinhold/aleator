//! RAM-specific Cholesky factor update algorithms.
//!
//! This module contains the matrix update logic specific to the Robust Adaptive
//! Metropolis (RAM) algorithm from Vihola (2012). These are not general linear
//! algebra operations but rather algorithm-specific adaptations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator_math::perf::packed_index;
use aleator_math::{CovarianceMatrix, LinalgError};
use tracing::instrument;

/// RAM-specific matrix update implementing Vihola (2012) algorithm.
///
/// Updates the Cholesky factor according to:
/// `S_n` `S_n^T` = S_{n-1} (I + `η_n(α_n` - α*) `U_n` `U_n^T` / ||`U_n||^2`) S_{n-1}^T
///
/// This is the core adaptation mechanism of the RAM algorithm, not a general
/// linear algebra operation.
#[instrument(level = "trace", skip_all)]
#[allow(clippy::indexing_slicing)]
pub fn ram_matrix_update(
    cholesky_factor: &mut CovarianceMatrix,
    u_vector: &[f64],
    alpha_n: f64,
    alpha_star: f64,
    eta_n: f64,
    temp_workspace: &mut [f64],
    _max_adaptation: f64,
) -> Result<(), LinalgError> {
    let dim = cholesky_factor.dim();

    // Compute adaptation strength
    let adaptation_factor = eta_n * (alpha_n - alpha_star);

    // Safety check: avoid zero/tiny proposals
    let u_norm_squared: f64 = u_vector.iter().map(|&x| x * x).sum();
    if u_norm_squared < 1e-24 {
        return Ok(()); // Skip adaptation for degenerate proposals
    }

    let u_norm = u_norm_squared.sqrt();

    if adaptation_factor.abs() < 1e-12 {
        return Ok(());
    }

    // Normalize direction vector
    let mut u_normalized = vec![0.0; dim];
    for (i, &u_val) in u_vector.iter().enumerate() {
        u_normalized[i] = u_val / u_norm;
    }

    // Transform to working space: v = S * u_normalized
    let mut v = vec![0.0; dim];
    apply_cholesky_to_vector(cholesky_factor, &u_normalized, &mut v)?;

    // Apply rank-1 update or downdate based on adaptation direction
    if adaptation_factor >= 0.0 {
        // Positive adaptation: rank-1 update
        cholesky_rank1_update(cholesky_factor, &v, adaptation_factor, temp_workspace)?;
    } else {
        // Negative adaptation: rank-1 downdate (with enhanced safety)
        let abs_factor = -adaptation_factor;

        // Check if matrix is already too small (escape mechanism)
        let current_scale = compute_matrix_scale(cholesky_factor);
        let min_scale = 0.01; // Prevent excessive shrinkage

        if current_scale > min_scale && can_safely_downdate(cholesky_factor, &v, abs_factor) {
            cholesky_rank1_downdate(cholesky_factor, &v, abs_factor, temp_workspace)?;
        } else {
            // Skip downdate to prevent death spiral
            return Ok(());
        }
    }

    // Final safety verification
    if !verify_matrix_properties(cholesky_factor) {
        return Err(LinalgError::InvalidOperation(
            "Matrix update failed safety verification".into(),
        ));
    }

    Ok(())
}

/// Apply Cholesky factor to a vector: result = L * input
fn apply_cholesky_to_vector(
    cholesky_factor: &mut CovarianceMatrix,
    input: &[f64],
    result: &mut [f64],
) -> Result<(), LinalgError> {
    // Use the new public apply_cholesky_mut method
    cholesky_factor.apply_cholesky_mut(input, result)
}

/// Verify matrix properties after update.
fn verify_matrix_properties(cholesky_factor: &mut CovarianceMatrix) -> bool {
    let dim = cholesky_factor.dim();

    // Determine type before borrowing
    let is_small = matches!(cholesky_factor, CovarianceMatrix::Small(_));

    // Get Cholesky factor
    let Ok(chol) = cholesky_factor.cholesky_factor() else {
        return false;
    };

    // Check diagonal elements are positive
    if is_small {
        for i in 0..dim {
            let idx = packed_index(i, i);
            if let Some(&diag) = chol.get(idx) {
                if diag <= 0.0 || !diag.is_finite() {
                    return false;
                }
            } else {
                return false;
            }
        }
    } else {
        for i in 0..dim {
            let idx = i * dim + i;
            if let Some(&diag) = chol.get(idx) {
                if diag <= 0.0 || !diag.is_finite() {
                    return false;
                }
            } else {
                return false;
            }
        }
    }

    true
}

/// Check if downdate can be performed safely.
fn can_safely_downdate(cholesky_factor: &mut CovarianceMatrix, v: &[f64], alpha: f64) -> bool {
    let dim = cholesky_factor.dim();

    // Compute v^T v
    let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();

    // Safety threshold: downdate should not exceed current scale
    if alpha * v_norm_sq > 0.99 {
        return false; // Would make matrix nearly singular
    }

    // Determine type before borrowing
    let is_small = matches!(cholesky_factor, CovarianceMatrix::Small(_));

    // Additional check: ensure diagonal elements remain positive
    let Ok(chol) = cholesky_factor.cholesky_factor() else {
        return false;
    };

    if is_small {
        for i in 0..dim {
            let idx = packed_index(i, i);
            if let Some(&l_ii) = chol.get(idx) {
                // Approximate check: diagonal shouldn't become too small
                let v_i = v.get(i).copied().unwrap_or(0.0);
                let new_diag_sq = l_ii * l_ii * (1.0 - alpha * v_i * v_i / (l_ii * l_ii));
                if new_diag_sq < 1e-10 {
                    return false;
                }
            }
        }
    } else {
        for i in 0..dim {
            let idx = i * dim + i;
            if let Some(&l_ii) = chol.get(idx) {
                let v_i = v.get(i).copied().unwrap_or(0.0);
                let new_diag_sq = l_ii * l_ii * (1.0 - alpha * v_i * v_i / (l_ii * l_ii));
                if new_diag_sq < 1e-10 {
                    return false;
                }
            }
        }
    }

    true
}

/// Perform rank-1 Cholesky update: L L^T + α v v^T
fn cholesky_rank1_update(
    cholesky_factor: &mut CovarianceMatrix,
    v: &[f64],
    alpha: f64,
    workspace: &mut [f64],
) -> Result<(), LinalgError> {
    let dim = cholesky_factor.dim();
    let beta = alpha.sqrt();

    // Copy v to workspace
    workspace[..dim].copy_from_slice(v);
    let w = &mut workspace[..dim];

    // Get mutable access to Cholesky factor
    // For now, we'll work with a copy and update the matrix
    // This is inefficient but safe until we have proper API
    let mut updated_matrix = cholesky_factor.clone();

    // Perform the update algorithm
    for j in 0..dim {
        let w_j = w[j];

        // Update diagonal element
        match &mut updated_matrix {
            CovarianceMatrix::Small(c) => {
                let idx_jj = packed_index(j, j);
                if let Some(l_jj) = c.data.get_mut(idx_jj) {
                    let old_l_jj = *l_jj;
                    let new_l_jj = old_l_jj.mul_add(old_l_jj, beta * beta * w_j * w_j).sqrt();
                    *l_jj = new_l_jj;

                    // Update column below diagonal
                    if new_l_jj > 1e-10 {
                        let scale = beta * w_j / new_l_jj;
                        for (i, w_i) in w.iter_mut().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = packed_index(i, j);
                            if let Some(l_ij) = c.data.get_mut(idx_ij) {
                                *l_ij += scale * *w_i;
                            }
                        }

                        // Update w vector
                        let factor = old_l_jj / new_l_jj;
                        for (i, w_i) in w.iter_mut().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = packed_index(i, j);
                            if let Some(&l_ij) = c.data.get(idx_ij) {
                                *w_i = factor.mul_add(*w_i, -((beta * w_j * l_ij) / (old_l_jj * new_l_jj)));
                            }
                        }
                    }
                }
            }
            CovarianceMatrix::Large(c) => {
                let idx_jj = j * dim + j;
                if let Some(l_jj) = c.data.get_mut(idx_jj) {
                    let old_l_jj = *l_jj;
                    let new_l_jj = old_l_jj.mul_add(old_l_jj, beta * beta * w_j * w_j).sqrt();
                    *l_jj = new_l_jj;

                    if new_l_jj > 1e-10 {
                        let scale = beta * w_j / new_l_jj;
                        for (i, w_i) in w.iter().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = i * dim + j;
                            if let Some(l_ij) = c.data.get_mut(idx_ij) {
                                *l_ij += scale * *w_i;
                            }
                        }

                        let factor = old_l_jj / new_l_jj;
                        for (i, w_i) in w.iter_mut().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = i * dim + j;
                            if let Some(&l_ij) = c.data.get(idx_ij) {
                                *w_i = factor.mul_add(*w_i, -((beta * w_j * l_ij) / (old_l_jj * new_l_jj)));
                            }
                        }
                    }
                }
            }
        }
    }

    // Update the original matrix
    *cholesky_factor = updated_matrix;

    Ok(())
}

/// Perform rank-1 Cholesky downdate: L L^T - α v v^T
fn cholesky_rank1_downdate(
    cholesky_factor: &mut CovarianceMatrix,
    v: &[f64],
    alpha: f64,
    workspace: &mut [f64],
) -> Result<(), LinalgError> {
    let dim = cholesky_factor.dim();
    let beta = alpha.sqrt();

    // Copy v to workspace
    workspace[..dim].copy_from_slice(v);
    let w = &mut workspace[..dim];

    // Get mutable access to Cholesky factor
    let mut updated_matrix = cholesky_factor.clone();

    // Perform the downdate algorithm
    for j in 0..dim {
        let w_j = w[j];

        match &mut updated_matrix {
            CovarianceMatrix::Small(c) => {
                let idx_jj = packed_index(j, j);
                if let Some(l_jj) = c.data.get_mut(idx_jj) {
                    let old_l_jj = *l_jj;
                    let new_l_jj_sq = old_l_jj.mul_add(old_l_jj, -(beta * beta * w_j * w_j));

                    if new_l_jj_sq < 1e-10 {
                        return Err(LinalgError::InvalidOperation(
                            "Downdate would make matrix non-positive definite".into(),
                        ));
                    }

                    let new_l_jj = new_l_jj_sq.sqrt();
                    *l_jj = new_l_jj;

                    // Update column below diagonal
                    if new_l_jj > 1e-10 {
                        let scale = -beta * w_j / new_l_jj;
                        for (i, w_i) in w.iter().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = packed_index(i, j);
                            if let Some(l_ij) = c.data.get_mut(idx_ij) {
                                *l_ij += scale * *w_i;
                            }
                        }

                        // Update w vector
                        let factor = old_l_jj / new_l_jj;
                        for (i, w_i) in w.iter_mut().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = packed_index(i, j);
                            if let Some(&l_ij) = c.data.get(idx_ij) {
                                *w_i = factor.mul_add(*w_i, (beta * w_j * l_ij) / (old_l_jj * new_l_jj));
                            }
                        }
                    }
                }
            }
            CovarianceMatrix::Large(c) => {
                let idx_jj = j * dim + j;
                if let Some(l_jj) = c.data.get_mut(idx_jj) {
                    let old_l_jj = *l_jj;
                    let new_l_jj_sq = old_l_jj.mul_add(old_l_jj, -(beta * beta * w_j * w_j));

                    if new_l_jj_sq < 1e-10 {
                        return Err(LinalgError::InvalidOperation(
                            "Downdate would make matrix non-positive definite".into(),
                        ));
                    }

                    let new_l_jj = new_l_jj_sq.sqrt();
                    *l_jj = new_l_jj;

                    if new_l_jj > 1e-10 {
                        let scale = -beta * w_j / new_l_jj;
                        for (i, w_i) in w.iter().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = i * dim + j;
                            if let Some(l_ij) = c.data.get_mut(idx_ij) {
                                *l_ij += scale * *w_i;
                            }
                        }

                        let factor = old_l_jj / new_l_jj;
                        for (i, w_i) in w.iter_mut().enumerate().skip(j + 1).take(dim - j - 1) {
                            let idx_ij = i * dim + j;
                            if let Some(&l_ij) = c.data.get(idx_ij) {
                                *w_i = factor.mul_add(*w_i, (beta * w_j * l_ij) / (old_l_jj * new_l_jj));
                            }
                        }
                    }
                }
            }
        }
    }

    // Update the original matrix
    *cholesky_factor = updated_matrix;

    Ok(())
}

/// Compute matrix scale to detect excessive shrinkage.
fn compute_matrix_scale(cholesky_factor: &mut CovarianceMatrix) -> f64 {
    let dim = cholesky_factor.dim();

    // Get diagonal elements from Cholesky factor
    let mut log_scale_sum = 0.0;

    match cholesky_factor {
        CovarianceMatrix::Small(c) => {
            // Get Cholesky factor and sum log of diagonal elements
            if let Ok(cholesky_data) = c.cholesky_factor() {
                for i in 0..dim {
                    let idx = packed_index(i, i);
                    if let Some(&diag_val) = cholesky_data.get(idx)
                        && diag_val > 0.0
                    {
                        log_scale_sum += diag_val.ln();
                    }
                }
            }
        }
        CovarianceMatrix::Large(c) => {
            // Get Cholesky factor and sum log of diagonal elements
            if let Ok(cholesky_data) = c.cholesky_factor() {
                for i in 0..dim {
                    let idx = i.saturating_mul(dim).saturating_add(i);
                    if let Some(&diag_val) = cholesky_data.get(idx)
                        && diag_val > 0.0
                    {
                        log_scale_sum += diag_val.ln();
                    }
                }
            }
        }
    }

    // Return geometric mean of diagonal elements
    (log_scale_sum / dim as f64).exp()
}
