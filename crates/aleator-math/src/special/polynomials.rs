/// Rational approximation for trigamma on [1,2] interval.
///
/// Uses a simpler but more accurate approach: linear interpolation with corrections.
/// Since we know the exact values at key points and the recurrence relation must hold,
/// we use a method that preserves mathematical consistency.
/// Evaluate polynomial using Horner's method: a₀ + a₁x + a₂x² + ...
///
/// This implementation matches Boost's `evaluate_polynomial` function exactly.
#[allow(clippy::arithmetic_side_effects)]
#[allow(clippy::indexing_slicing)]
pub(super) fn evaluate_polynomial(coeffs: &[f64], x: f64) -> f64 {
    if coeffs.is_empty() {
        return 0.0;
    }

    // Start from the highest degree coefficient and work backwards
    let mut result = coeffs[coeffs.len() - 1];
    for &coeff in coeffs.iter().rev().skip(1) {
        result = result.mul_add(x, coeff);
    }
    result
}
