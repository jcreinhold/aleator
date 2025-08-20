//! Fast polynomial approximations for mathematical functions.
//!
//! These approximations trade small amounts of accuracy for significant
//! performance improvements, particularly useful in gradient computation
//! where many function evaluations are needed.

/// Fast exponential approximation.
///
/// For now, uses standard exp. A proper fast approximation would use
/// techniques like range reduction and polynomial approximation.
pub fn fast_exp(x: f64) -> f64 {
    x.exp()
}

/// Fast logarithm approximation.
///
/// For now, uses standard ln. A proper fast approximation would use
/// techniques like range reduction and polynomial approximation.
pub fn fast_log(x: f64) -> f64 {
    x.ln()
}

/// Fast sine approximation.
///
/// For now, uses standard sin.
pub fn fast_sin(x: f64) -> f64 {
    x.sin()
}

/// Fast cosine approximation.
///
/// For now, uses standard cos.
pub fn fast_cos(x: f64) -> f64 {
    x.cos()
}

/// Fast sigmoid approximation.
///
/// Uses numerically stable sigmoid computation.
pub fn fast_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exp_x = x.exp();
        exp_x / (1.0 + exp_x)
    }
}

/// Fast approximation of log(1 + exp(x)) (softplus function).
///
/// Uses numerical stability tricks for large |x|.
pub fn fast_softplus(x: f64) -> f64 {
    if x > 20.0 {
        x // For large x, log(1 + exp(x)) ≈ x
    } else if x < -20.0 {
        x.exp() // For small x, log(1 + exp(x)) ≈ exp(x)
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Fast approximation of the error function erf(x).
///
/// Uses Abramowitz and Stegun approximation.
pub fn fast_erf(x: f64) -> f64 {
    // Constants for the approximation
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;
    const P: f64 = 0.3275911;
    
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    
    let t = 1.0 / (1.0 + P * x);
    let t2 = t * t;
    let t3 = t2 * t;
    let t4 = t2 * t2;
    let t5 = t3 * t2;
    
    let y = 1.0 - ((((A5 * t5 + A4 * t4) + A3 * t3) + A2 * t2) + A1 * t) * t * fast_exp(-x * x);
    
    sign * y
}

/// Fast approximation of the gamma function.
///
/// Uses Stirling's approximation with corrections.
pub fn fast_gamma(x: f64) -> f64 {
    if x <= 0.0 && x == x.floor() {
        return f64::INFINITY; // Gamma undefined at negative integers
    }
    
    if x < 0.5 {
        // Use reflection formula: Γ(x)Γ(1-x) = π/sin(πx)
        std::f64::consts::PI / (fast_sin(std::f64::consts::PI * x) * fast_gamma(1.0 - x))
    } else {
        // Stirling's approximation with corrections
        let coeffs = [
            1.0,
            1.0 / 12.0,
            1.0 / 288.0,
            -139.0 / 51840.0,
            -571.0 / 2488320.0,
        ];
        
        let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
        let e = std::f64::consts::E;
        
        let mut sum = coeffs[0];
        let mut x_power = 1.0;
        for &coeff in &coeffs[1..] {
            x_power *= x;
            sum += coeff / x_power;
        }
        
        sqrt_2pi * (x / e).powf(x) * x.sqrt() * sum
    }
}

/// Fast approximation of the digamma function (logarithmic derivative of gamma).
pub fn fast_digamma(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NAN;
    }
    
    if x < 6.0 {
        // Use recurrence relation to shift to larger values
        fast_digamma(x + 1.0) - 1.0 / x
    } else {
        // Asymptotic expansion
        let x2 = x * x;
        let x4 = x2 * x2;
        let x6 = x4 * x2;
        
        x.ln() - 0.5 / x - 1.0 / (12.0 * x2) + 1.0 / (120.0 * x4) - 1.0 / (252.0 * x6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relative_error(approx: f64, exact: f64) -> f64 {
        if exact.abs() < 1e-10 {
            (approx - exact).abs()
        } else {
            ((approx - exact) / exact).abs()
        }
    }

    #[test]
    fn test_fast_exp() {
        for x in [-5.0, -1.0, 0.0, 1.0, 5.0] {
            let approx = fast_exp(x);
            let exact = x.exp();
            assert!(relative_error(approx, exact) < 1e-8, "exp({x}): {approx} vs {exact}");
        }
    }

    #[test]
    fn test_fast_log() {
        for x in [0.5, 0.75, 1.0, 1.5, 2.0] {
            let approx = fast_log(x);
            let exact = x.ln();
            assert!(relative_error(approx, exact) < 1e-6, "log({x}): {approx} vs {exact}");
        }
    }

    #[test]
    fn test_fast_sigmoid() {
        for x in [-10.0, -1.0, 0.0, 1.0, 10.0] {
            let approx = fast_sigmoid(x);
            let exact = 1.0 / (1.0 + (-x).exp());
            assert!(relative_error(approx, exact) < 1e-8, "sigmoid({x}): {approx} vs {exact}");
        }
    }

    #[test]
    fn test_fast_trig() {
        for x in [-3.0, -1.0, 0.0, 1.0, 3.0] {
            let sin_approx = fast_sin(x);
            let sin_exact = x.sin();
            assert!(
                (sin_approx - sin_exact).abs() < 1e-10,
                "sin({x}): {sin_approx} vs {sin_exact}"
            );

            let cos_approx = fast_cos(x);
            let cos_exact = x.cos();
            assert!(
                (cos_approx - cos_exact).abs() < 1e-10,
                "cos({x}): {cos_approx} vs {cos_exact}"
            );
        }
    }

    #[test]
    fn test_fast_softplus() {
        for x in [-30.0, -10.0, 0.0, 10.0, 30.0] {
            let approx = fast_softplus(x);
            let exact = (1.0 + x.exp()).ln();
            // For extreme values, we need higher tolerance
            let tolerance = if x.abs() > 20.0 { 1e-6 } else { 1e-10 };
            assert!(
                relative_error(approx, exact) < tolerance,
                "softplus({x}): {approx} vs {exact}"
            );
        }
    }
}