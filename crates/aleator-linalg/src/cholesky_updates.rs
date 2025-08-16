//! Proper Cholesky factor rank-1 updates for RAM algorithm.
//!
//! This module implements mathematically correct Cholesky rank-1 updates
//! using Givens rotations as required by Vihola (2012) RAM algorithm.
//!
//! ## Mathematical Foundation
//!
//! For Cholesky factor L where A = L*L^T, compute `L_new` such that:
//! `A_new` = A + α*v*v^T = `L_new` * `L_new^T`
//!
//! Uses Givens rotations for numerical stability and exact updates.

use super::matrix::{CovarianceMatrix, packed_index};
use crate::error::LinalgError;
use tracing::{instrument, trace};

/// Verify matrix properties for safety checks.
///
/// Checks lower triangular structure, positive diagonal elements,
/// and reasonable condition number.
#[instrument(level = "trace", skip_all)]
pub fn verify_matrix_properties(cholesky_factor: &mut CovarianceMatrix) -> bool {
    let dim = cholesky_factor.dim();
    let tolerance = 1e-12;

    match cholesky_factor {
        CovarianceMatrix::Small(c) => {
            // Get the Cholesky factor data
            let Ok(cholesky_data) = c.cholesky_factor() else {
                return false;
            };

            // For packed format, check diagonal elements
            let mut min_diag = f64::INFINITY;
            let mut max_diag = 0.0f64;

            for i in 0..dim {
                let idx = packed_index(i, i);
                if let Some(&diag_val) = cholesky_data.get(idx) {
                    if diag_val <= tolerance {
                        return false; // Non-positive diagonal
                    }
                    min_diag = min_diag.min(diag_val);
                    max_diag = max_diag.max(diag_val);
                }
            }

            // Check condition number estimate
            if min_diag > 0.0 {
                let condition_estimate = (max_diag / min_diag).powi(2);
                if condition_estimate > 1e12 {
                    return false; // Ill-conditioned
                }
            }
        }
        CovarianceMatrix::Large(c) => {
            // Get the Cholesky factor data
            let Ok(cholesky_data) = c.cholesky_factor() else {
                return false;
            };

            // For full format, check diagonal and structure
            let mut min_diag = f64::INFINITY;
            let mut max_diag = 0.0f64;

            for i in 0..dim {
                // Check diagonal
                let diag_idx = i.saturating_mul(dim).saturating_add(i);
                if let Some(&diag_val) = cholesky_data.get(diag_idx) {
                    if diag_val <= tolerance {
                        return false; // Non-positive diagonal
                    }
                    min_diag = min_diag.min(diag_val);
                    max_diag = max_diag.max(diag_val);
                }

                // Check upper triangle is zero
                for j in (i.saturating_add(1))..dim {
                    let idx = i.saturating_mul(dim).saturating_add(j);
                    if let Some(&val) = cholesky_data.get(idx)
                        && val.abs() > tolerance
                    {
                        return false; // Not lower triangular
                    }
                }
            }

            // Check condition number estimate
            if min_diag > 0.0 {
                let condition_estimate = (max_diag / min_diag).powi(2);
                if condition_estimate > 1e12 {
                    return false; // Ill-conditioned
                }
            }
        }
    }

    true
}

/// Check if a rank-1 downdate can be performed safely.
///
/// Returns true if the downdate would preserve positive definiteness.
#[instrument(level = "trace", skip_all)]
#[allow(clippy::indexing_slicing)] // Safe: v_work.len() == dim verified at function entry
#[allow(clippy::needless_range_loop)] // Need index for matrix access, not just iteration
pub fn can_safely_downdate(cholesky_factor: &mut CovarianceMatrix, v: &[f64], alpha: f64) -> bool {
    let dim = cholesky_factor.dim();

    if alpha <= 0.0 || v.len() != dim {
        return false;
    }

    // Simulate the downdate to check safety
    let mut v_work = v.to_vec();
    let mut current_alpha = alpha;

    // Get current Cholesky factor and check based on matrix type
    match cholesky_factor {
        CovarianceMatrix::Small(c) => {
            // Get Cholesky factor data
            let Ok(cholesky_data) = c.cholesky_factor() else {
                return false;
            };

            for i in 0..dim {
                let diag_idx = packed_index(i, i);
                if let Some(&diag_val) = cholesky_data.get(diag_idx) {
                    let diag_squared = diag_val * diag_val;
                    let reduction = current_alpha * v_work[i] * v_work[i];

                    if diag_squared - reduction <= 1e-16 {
                        return false; // Would make matrix non-positive definite
                    }

                    // Update working values for next iteration
                    let diag_new = (diag_squared - reduction).sqrt();
                    let c_coeff = diag_new / diag_val;
                    let s = v_work[i] / diag_val;

                    for j in (i.saturating_add(1))..dim {
                        let elem_idx = packed_index(j, i);
                        if let Some(&l_ji) = cholesky_data.get(elem_idx) {
                            v_work[j] = c_coeff.mul_add(v_work[j], -(s * l_ji));
                        }
                    }

                    current_alpha /= c_coeff * c_coeff;
                }
            }
        }
        CovarianceMatrix::Large(c) => {
            // Get Cholesky factor data
            let Ok(cholesky_data) = c.cholesky_factor() else {
                return false;
            };

            for i in 0..dim {
                let diag_idx = i.saturating_mul(dim).saturating_add(i);
                if let Some(&diag_val) = cholesky_data.get(diag_idx) {
                    let diag_squared = diag_val * diag_val;
                    let reduction = current_alpha * v_work[i] * v_work[i];

                    if diag_squared - reduction <= 1e-16 {
                        return false; // Would make matrix non-positive definite
                    }

                    // Update working values for next iteration
                    let diag_new = (diag_squared - reduction).sqrt();
                    let c_coeff = diag_new / diag_val;
                    let s = v_work[i] / diag_val;

                    for j in (i.saturating_add(1))..dim {
                        let elem_idx = j.saturating_mul(dim).saturating_add(i);
                        if let Some(&l_ji) = cholesky_data.get(elem_idx) {
                            v_work[j] = c_coeff.mul_add(v_work[j], -(s * l_ji));
                        }
                    }

                    current_alpha /= c_coeff * c_coeff;
                }
            }
        }
    }

    true
}

/// Proper Cholesky rank-1 update using Givens rotations.
///
/// Implements: `L_new` such that `L_new` * `L_new^T` = L * L^T + alpha * v * v^T
/// This is the mathematically correct update as required by RAM.
///
/// # Errors
///
/// Returns `LinalgError::InvalidOperation` if:
/// - Vector dimension doesn't match matrix dimension
/// - Workspace is too small
/// - Alpha is not positive
/// - Update would make matrix non-positive definite
#[instrument(level = "trace", skip_all, fields(dim, alpha))]
#[allow(clippy::indexing_slicing)] // Safe: v_work.len() == dim verified at function entry
#[allow(clippy::needless_range_loop)] // Need index for matrix access, not just iteration
pub fn cholesky_rank1_update(
    cholesky_factor: &mut CovarianceMatrix,
    v: &[f64],
    alpha: f64,
    temp_workspace: &mut [f64],
) -> Result<(), LinalgError> {
    let dim = cholesky_factor.dim();

    if v.len() != dim {
        return Err(LinalgError::InvalidOperation("Vector dimension mismatch".into()));
    }

    if temp_workspace.len() < dim {
        return Err(LinalgError::InvalidOperation("Insufficient workspace".into()));
    }

    if alpha <= 0.0 {
        return Err(LinalgError::InvalidOperation(
            "Alpha must be positive for update".into(),
        ));
    }

    trace!(dim = dim, alpha = alpha, "Applying proper Cholesky rank-1 update");

    // Copy v to workspace for modification
    temp_workspace[..dim].copy_from_slice(v);
    let v_work = &mut temp_workspace[..dim];
    let mut current_alpha = alpha;

    // Apply Givens rotations to update Cholesky factor in-place
    match cholesky_factor {
        CovarianceMatrix::Small(c) => {
            for i in 0..dim {
                let diag_idx = packed_index(i, i);
                if let Some(&diag_old) = c.cholesky_l.get(diag_idx) {
                    let diag_new_squared = diag_old.mul_add(diag_old, current_alpha * v_work[i] * v_work[i]);

                    if diag_new_squared <= 0.0 {
                        return Err(LinalgError::InvalidOperation(
                            "Update would make matrix non-positive definite".into(),
                        ));
                    }

                    let diag_new = diag_new_squared.sqrt();
                    let c_coeff = diag_new / diag_old;
                    let s_coeff = v_work[i] / diag_old;

                    // Update diagonal element
                    if let Some(elem) = c.cholesky_l.get_mut(diag_idx) {
                        *elem = diag_new;
                    }

                    // Update subdiagonal elements and working vector
                    for j in (i.saturating_add(1))..dim {
                        let elem_idx = packed_index(j, i);
                        if let Some(old_element) = c.cholesky_l.get_mut(elem_idx) {
                            let new_element = (current_alpha * s_coeff).mul_add(v_work[j], *old_element) / c_coeff;
                            v_work[j] = c_coeff.mul_add(v_work[j], -(s_coeff * *old_element));
                            *old_element = new_element;
                        }
                    }

                    current_alpha /= c_coeff * c_coeff;
                }
            }
            c.cholesky_valid = true; // We updated the Cholesky factor directly
        }
        CovarianceMatrix::Large(c) => {
            for i in 0..dim {
                let diag_idx = i.saturating_mul(dim).saturating_add(i);
                if let Some(&diag_old) = c.cholesky_l.get(diag_idx) {
                    let diag_new_squared = diag_old.mul_add(diag_old, current_alpha * v_work[i] * v_work[i]);

                    if diag_new_squared <= 0.0 {
                        return Err(LinalgError::InvalidOperation(
                            "Update would make matrix non-positive definite".into(),
                        ));
                    }

                    let diag_new = diag_new_squared.sqrt();
                    let c_coeff = diag_new / diag_old;
                    let s_coeff = v_work[i] / diag_old;

                    // Update diagonal element
                    if let Some(elem) = c.cholesky_l.get_mut(diag_idx) {
                        *elem = diag_new;
                    }

                    // Update subdiagonal elements and working vector
                    for j in (i.saturating_add(1))..dim {
                        let elem_idx = j.saturating_mul(dim).saturating_add(i);
                        if let Some(old_element) = c.cholesky_l.get_mut(elem_idx) {
                            let new_element = (current_alpha * s_coeff).mul_add(v_work[j], *old_element) / c_coeff;
                            v_work[j] = c_coeff.mul_add(v_work[j], -(s_coeff * *old_element));
                            *old_element = new_element;
                        }
                    }

                    current_alpha /= c_coeff * c_coeff;
                }
            }
            c.cholesky_valid = true; // We updated the Cholesky factor directly
        }
    }

    Ok(())
}

/// Simple Cholesky rank-1 downdate.
///
/// Implements: `L_new` such that `L_new` * `L_new^T` = L * L^T - alpha * v * v^T
/// Uses direct method for simplicity and stability.
///
/// # Errors
///
/// Returns `LinalgError::InvalidOperation` if:
/// - Vector dimension doesn't match matrix dimension
/// - Workspace is too small
/// - Alpha is not positive
/// - Downdate would make matrix non-positive definite or singular
#[instrument(level = "trace", skip_all, fields(dim, alpha))]
#[allow(clippy::indexing_slicing)] // Safe: v_work.len() == dim verified at function entry
#[allow(clippy::needless_range_loop)] // Need index for matrix access, not just iteration
pub fn cholesky_rank1_downdate(
    cholesky_factor: &mut CovarianceMatrix,
    v: &[f64],
    alpha: f64,
    temp_workspace: &mut [f64],
) -> Result<(), LinalgError> {
    let dim = cholesky_factor.dim();

    if v.len() != dim {
        return Err(LinalgError::InvalidOperation("Vector dimension mismatch".into()));
    }

    if temp_workspace.len() < dim {
        return Err(LinalgError::InvalidOperation("Insufficient workspace".into()));
    }

    if alpha <= 0.0 {
        return Err(LinalgError::InvalidOperation(
            "Alpha must be positive for downdate".into(),
        ));
    }

    // Safety check first
    if !can_safely_downdate(cholesky_factor, v, alpha) {
        return Err(LinalgError::InvalidOperation(
            "Downdate would make matrix non-positive definite".into(),
        ));
    }

    trace!(dim = dim, alpha = alpha, "Applying simple Cholesky downdate");

    // Copy v to workspace for modification
    temp_workspace[..dim].copy_from_slice(v);
    let v_work = &mut temp_workspace[..dim];
    let mut current_alpha = alpha;

    // Apply direct downdate method
    match cholesky_factor {
        CovarianceMatrix::Small(c) => {
            for i in 0..dim {
                let diag_idx = packed_index(i, i);
                if let Some(&diag_old) = c.cholesky_l.get(diag_idx) {
                    let reduction = current_alpha * v_work[i] * v_work[i];
                    let diag_new_squared = diag_old.mul_add(diag_old, -reduction);

                    if diag_new_squared <= 1e-16 {
                        return Err(LinalgError::InvalidOperation(
                            "Downdate would make matrix singular".into(),
                        ));
                    }

                    let diag_new = diag_new_squared.sqrt();
                    let c_coeff = diag_new / diag_old;
                    let s_coeff = v_work[i] / diag_old;

                    // Update diagonal element
                    if let Some(elem) = c.cholesky_l.get_mut(diag_idx) {
                        *elem = diag_new;
                    }

                    // Update subdiagonal elements and working vector
                    for j in (i.saturating_add(1))..dim {
                        let elem_idx = packed_index(j, i);
                        if let Some(old_element) = c.cholesky_l.get_mut(elem_idx) {
                            let new_element = (current_alpha * s_coeff).mul_add(-v_work[j], *old_element) / c_coeff;
                            v_work[j] = c_coeff.mul_add(v_work[j], -(s_coeff * *old_element));
                            *old_element = new_element;
                        }
                    }

                    current_alpha /= c_coeff * c_coeff;
                }
            }
            c.cholesky_valid = true; // We updated the Cholesky factor directly
        }
        CovarianceMatrix::Large(c) => {
            for i in 0..dim {
                let diag_idx = i.saturating_mul(dim).saturating_add(i);
                if let Some(&diag_old) = c.cholesky_l.get(diag_idx) {
                    let reduction = current_alpha * v_work[i] * v_work[i];
                    let diag_new_squared = diag_old.mul_add(diag_old, -reduction);

                    if diag_new_squared <= 1e-16 {
                        return Err(LinalgError::InvalidOperation(
                            "Downdate would make matrix singular".into(),
                        ));
                    }

                    let diag_new = diag_new_squared.sqrt();
                    let c_coeff = diag_new / diag_old;
                    let s_coeff = v_work[i] / diag_old;

                    // Update diagonal element
                    if let Some(elem) = c.cholesky_l.get_mut(diag_idx) {
                        *elem = diag_new;
                    }

                    // Update subdiagonal elements and working vector
                    for j in (i.saturating_add(1))..dim {
                        let elem_idx = j.saturating_mul(dim).saturating_add(i);
                        if let Some(old_element) = c.cholesky_l.get_mut(elem_idx) {
                            let new_element = (current_alpha * s_coeff).mul_add(-v_work[j], *old_element) / c_coeff;
                            v_work[j] = c_coeff.mul_add(v_work[j], -(s_coeff * *old_element));
                            *old_element = new_element;
                        }
                    }

                    current_alpha /= c_coeff * c_coeff;
                }
            }
            c.cholesky_valid = true; // We updated the Cholesky factor directly
        }
    }

    Ok(())
}

/// Main RAM matrix update function following Vihola 2012 exactly.
///
/// Implements the complete RAM update with all safety checks:
/// `S_n` `S_n^T` = S_{n-1} * (I + `η_n(α_n` - α*) * `U_n` `U_n^T` / ||`U_n||^2`) * S_{n-1}^T
///
/// # Errors
///
/// Returns `LinalgError::InvalidOperation` if:
/// - Matrix update fails safety verification
/// - Cholesky update or downdate fails
/// - Matrix becomes ill-conditioned
#[instrument(level = "trace", skip_all)]
#[allow(clippy::indexing_slicing)] // Safe: u_normalized.len() == dim by construction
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

/// Compute matrix scale to detect excessive shrinkage.
/// Returns the geometric mean of diagonal elements of L (approximates det(L)^(1/d)).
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

    // Return geometric mean: exp(mean(log(diag_i)))
    (log_scale_sum / dim as f64).exp()
}

/// Apply Cholesky factor to vector: result = L * vector
fn apply_cholesky_to_vector(
    cholesky_factor: &mut CovarianceMatrix,
    vector: &[f64],
    result: &mut [f64],
) -> Result<(), LinalgError> {
    let dim = cholesky_factor.dim();

    // Determine matrix type before borrowing
    let is_small = matches!(cholesky_factor, CovarianceMatrix::Small(_));

    // Get the current Cholesky factor
    let cholesky = cholesky_factor.cholesky_factor()?;

    // Apply lower triangular multiplication based on matrix type
    if is_small {
        super::cholesky::apply_lower_triangular_packed(cholesky, vector, result, dim);
    } else {
        super::cholesky::apply_lower_triangular(cholesky, vector, result, dim);
    }

    Ok(())
}
