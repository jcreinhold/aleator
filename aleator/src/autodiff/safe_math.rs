//! Safe mathematical operations for automatic differentiation.
//!
//! This module provides safe implementations of mathematical operations that
//! handle edge cases gracefully (e.g., log(0), division by zero) to prevent
//! NaN/Inf propagation in gradient computations.

#![allow(clippy::missing_safety_doc)]

#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicU64, Ordering};

/// Global counter for mathematical errors in debug mode.
#[cfg(debug_assertions)]
pub static ERROR_COUNT: AtomicU64 = AtomicU64::new(0);

// Note: Debug context functionality has been moved to the debug module
// to better organize responsibilities. The safe_math module now focuses
// solely on safe mathematical operations.

/// Safe logarithm that handles non-positive inputs.
///
/// # Safety
///
/// This function is marked `extern "C"` for JIT compilation but is safe to call.
pub extern "C" fn safe_log(x: f64) -> f64 {
    if x > 0.0 {
        x.ln()
    } else {
        #[cfg(debug_assertions)]
        {
            ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
            eprintln!("[aleator] safe_log({x}): non-positive input");
        }
        f64::NEG_INFINITY
    }
}

/// Safe exponential that prevents overflow.
///
/// # Safety
///
/// This function is marked `extern "C"` for JIT compilation but is safe to call.
pub extern "C" fn safe_exp(x: f64) -> f64 {
    // Clamp to prevent overflow (exp(709) ≈ 8e307 is near f64::MAX)
    const MAX_EXP: f64 = 700.0;
    const MIN_EXP: f64 = -700.0;

    if x > MAX_EXP {
        #[cfg(debug_assertions)]
        {
            ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
            eprintln!("[aleator] safe_exp({x}): would overflow, clamping to exp(700)");
        }
        MAX_EXP.exp() // Return exp(700) instead of infinity
    } else if x < MIN_EXP {
        0.0
    } else {
        x.exp()
    }
}

/// Safe division that handles division by zero.
///
/// # Safety
///
/// This function is marked `extern "C"` for JIT compilation but is safe to call.
pub extern "C" fn safe_div(numerator: f64, denominator: f64) -> f64 {
    if denominator.abs() < f64::EPSILON {
        #[cfg(debug_assertions)]
        {
            ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
            eprintln!("[aleator] safe_div({numerator}, {denominator}): division by near-zero");
        }
        if numerator.abs() < f64::EPSILON {
            f64::NAN
        } else if numerator.is_sign_positive() == denominator.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        numerator / denominator
    }
}

/// Safe square root that handles negative inputs.
///
/// # Safety
///
/// This function is marked `extern "C"` for JIT compilation but is safe to call.
pub extern "C" fn safe_sqrt(x: f64) -> f64 {
    if x >= 0.0 {
        x.sqrt()
    } else {
        #[cfg(debug_assertions)]
        {
            ERROR_COUNT.fetch_add(1, Ordering::Relaxed);
            eprintln!("[aleator] safe_sqrt({x}): negative input");
        }
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact comparisons for special values (infinity, NaN) are intended

    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_safe_log() {
        assert_relative_eq!(safe_log(2.0), 2_f64.ln());
        assert_eq!(safe_log(0.0), f64::NEG_INFINITY);
        assert_eq!(safe_log(-1.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_safe_exp() {
        assert_relative_eq!(safe_exp(0.0), 1.0);
        assert_relative_eq!(safe_exp(1.0), std::f64::consts::E);
        // safe_exp now clamps to exp(700) instead of returning infinity
        assert!(safe_exp(800.0).is_finite());
        assert!(safe_exp(800.0) > 1e300); // Very large but finite
        assert_eq!(safe_exp(-800.0), 0.0);
    }

    #[test]
    fn test_safe_div() {
        assert_relative_eq!(safe_div(6.0, 2.0), 3.0);
        assert_eq!(safe_div(1.0, 0.0), f64::INFINITY);
        assert_eq!(safe_div(-1.0, 0.0), f64::NEG_INFINITY);
        assert!(safe_div(0.0, 0.0).is_nan());
    }

    #[test]
    fn test_safe_sqrt() {
        assert_relative_eq!(safe_sqrt(4.0), 2.0);
        assert_relative_eq!(safe_sqrt(0.0), 0.0);
        assert!(safe_sqrt(-1.0).is_nan());
    }
}
