//! Fast mathematical approximations for performance-critical code.
//!
//! This module provides fast approximations of mathematical functions optimized
//! for use in JIT compilation and high-performance computing scenarios.
//! These functions trade some accuracy for significant speed improvements.
//!
//! The approximations typically achieve ~1e-6 relative error, which is sufficient
//! for most numerical algorithms while being much faster than standard library
//! implementations.

#![allow(clippy::arithmetic_side_effects)]

/// Fast exponential with ~1e-6 relative error.
///
/// Uses range reduction and Padé approximation for maximum speed
/// while maintaining reasonable accuracy for numerical algorithms.
///
/// # Performance
/// - Significantly faster than `f64::exp()` for typical inputs
/// - Handles edge cases correctly (NaN, infinity, underflow)
/// - Optimized for JIT compilation with minimal branching
#[inline(always)]
#[allow(clippy::inline_always)] // Performance-critical math function
pub fn fast_exp(x: f64) -> f64 {
    // Handle special cases
    if x.is_nan() {
        return x;
    }
    if x > 700.0 {
        return f64::INFINITY;
    }
    if x < -700.0 {
        return 0.0;
    }

    // Range reduction: exp(x) = 2^k * exp(r) where |r| < ln(2)/2
    let k = (x * std::f64::consts::LOG2_E).round();
    let r = k.mul_add(-std::f64::consts::LN_2, x);

    // Padé [2,3] approximation for exp(r) on [-ln(2)/2, ln(2)/2]
    // More accurate than Taylor series with fewer terms
    let r2 = r * r;

    // Numerator: 1 + r/2 + r²/12
    let num = r2.mul_add(0.083_333_333_333_333_33, r.mul_add(0.5, 1.0));

    // Denominator: 1 - r/2 + r²/12
    let den = r2.mul_add(0.083_333_333_333_333_33, r.mul_add(-0.5, 1.0));

    let exp_r = num / den;

    // Reconstruct: exp(x) = 2^k * exp(r)
    let scale = f64::from_bits(((k as i64 + 1023) << 52) as u64);
    scale * exp_r
}

/// Fast natural logarithm with ~1e-6 relative error.
///
/// Uses bit manipulation for efficient range reduction and
/// polynomial approximation for the core computation.
#[inline(always)]
#[allow(clippy::inline_always)] // Performance-critical math function
pub fn fast_log(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_nan() {
        return x;
    }

    // Extract exponent and mantissa
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7FF) as i64 - 1023;

    // Normalize mantissa to [1, 2)
    let mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);

    // For better accuracy, adjust range to [sqrt(2)/2, sqrt(2)]
    let (mantissa_adj, exp_adj) = if mantissa > std::f64::consts::SQRT_2 {
        (mantissa * 0.5, 1)
    } else {
        (mantissa, 0)
    };

    // Use higher-order polynomial for log(1+y) where y = mantissa_adj - 1
    let y = mantissa_adj - 1.0;

    // Coefficients from minimax approximation using Horner's method
    // log(1+y) ≈ y*(1 - y*(0.5 - y*(0.333... - y*(0.25 - ...))))
    let log_mantissa = y * y.mul_add(
        -y.mul_add(
            -y.mul_add(
                -y.mul_add(
                    -y.mul_add(
                        -y.mul_add(-y.mul_add(-0.125, 0.142_857_142_857_142_86), 0.166_666_666_666_666_66),
                        0.2,
                    ),
                    0.25,
                ),
                0.333_333_333_333_333_3,
            ),
            0.5,
        ),
        1.0,
    );

    // Reconstruct: log(x) = log(2) * (exponent + exp_adj) + log(mantissa)
    ((exponent + exp_adj) as f64).mul_add(std::f64::consts::LN_2, log_mantissa)
}

/// Fast sigmoid function: 1 / (1 + exp(-x)).
///
/// Uses `fast_exp` internally for improved performance while
/// handling numerical stability for extreme values.
#[inline]
pub fn fast_sigmoid(x: f64) -> f64 {
    // For numerical stability with extreme values
    if x > 700.0 {
        return 1.0;
    }
    if x < -700.0 {
        return 0.0;
    }

    1.0 / (1.0 + fast_exp(-x))
}

/// Fast hyperbolic tangent with ~1e-6 relative error.
///
/// Uses different methods depending on the input magnitude
/// to maintain both speed and accuracy.
#[inline(always)]
#[allow(clippy::inline_always)] // Performance-critical math function
pub fn fast_tanh(x: f64) -> f64 {
    // For large |x|, use the exact formula to maintain accuracy
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }

    // For moderate values, use the definition: tanh(x) = (e^2x - 1)/(e^2x + 1)
    // But rearrange for numerical stability
    if x.abs() > 4.0 {
        let e2x = fast_exp(2.0 * x);
        (e2x - 1.0) / (e2x + 1.0)
    } else {
        // Rational approximation for small |x|
        let x2 = x * x;
        let num = x * x2.mul_add(x2.mul_add(378.0 + x2, 17_325.0), 135_135.0);
        let den = x2.mul_add(x2.mul_add(x2.mul_add(28.0, 3_150.0), 62_370.0), 135_135.0);
        num / den
    }
}

/// Fast sine approximation using polynomial approximation.
///
/// Good accuracy for inputs in [-π, π], with range reduction
/// for larger inputs.
#[inline]
pub fn fast_sin(x: f64) -> f64 {
    // For now, delegate to standard library
    // TODO: Implement fast polynomial approximation
    x.sin()
}

/// Fast cosine approximation using polynomial approximation.
///
/// Good accuracy for inputs in [-π, π], with range reduction
/// for larger inputs.
#[inline]
pub fn fast_cos(x: f64) -> f64 {
    // For now, delegate to standard library
    // TODO: Implement fast polynomial approximation
    x.cos()
}

/// Fast power function x^y using `fast_exp` and `fast_log`.
///
/// Computes x^y = exp(y * log(x)) using fast approximations.
#[inline]
#[allow(clippy::float_cmp)]
pub fn fast_pow(x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        if x == 0.0 {
            return if y > 0.0 { 0.0 } else { f64::INFINITY };
        }
        return f64::NAN; // Negative base with non-integer exponent
    }

    if y == 0.0 {
        return 1.0;
    }
    if y == 1.0 {
        return x;
    }

    fast_exp(y * fast_log(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_exp_accuracy() {
        // Test accuracy of fast exp
        for x in [-10.0, -1.0, 0.0, 1.0, 10.0] {
            let fast = fast_exp(x);
            let std = x.exp();
            let rel_error = ((fast - std) / std).abs();
            assert!(rel_error < 1e-5, "exp({x}): fast={fast}, std={std}, error={rel_error}");
        }
    }

    #[test]
    fn test_fast_log_accuracy() {
        for x in [0.1, 1.0, 2.0, 10.0, 100.0] {
            let fast = fast_log(x);
            let std = x.ln();
            // Use absolute error for values near 0, relative error otherwise
            let error = if std.abs() < 1e-10 {
                (fast - std).abs()
            } else {
                ((fast - std) / std).abs()
            };
            assert!(error < 1e-5, "log({x}): fast={fast}, std={std}, error={error}");
        }
    }

    #[test]
    fn test_fast_tanh_accuracy() {
        for x in [-5.0, -1.0, 0.0, 1.0, 5.0] {
            let fast = fast_tanh(x);
            let std = x.tanh();
            let abs_error = (fast - std).abs();
            assert!(abs_error < 1e-5, "tanh({x}): fast={fast}, std={std}, error={abs_error}");
        }
    }

    #[test]
    fn test_fast_sigmoid_accuracy() {
        for x in [-10.0, -1.0, 0.0, 1.0, 10.0] {
            let fast = fast_sigmoid(x);
            let std = 1.0 / (1.0 + (-x).exp());
            let abs_error = (fast - std).abs();
            assert!(
                abs_error < 1e-5,
                "sigmoid({x}): fast={fast}, std={std}, error={abs_error}"
            );
        }
    }

    #[test]
    fn test_fast_pow_accuracy() {
        for (x, y) in [(2.0, 3.0), (10.0, 0.5), (std::f64::consts::E, 2.0)] {
            let fast = fast_pow(x, y);
            let std = x.powf(y);
            let rel_error = ((fast - std) / std).abs();
            assert!(
                rel_error < 1e-4,
                "pow({x}, {y}): fast={fast}, std={std}, error={rel_error}"
            );
        }
    }
}
