//! Beta function and related computations.

use super::gamma::log_gamma;

/// Log beta function.
///
/// B(a, b) = Γ(a)Γ(b) / Γ(a+b)
/// ln B(a, b) = ln Γ(a) + ln Γ(b) - ln Γ(a+b)
pub fn log_beta(a: f64, b: f64) -> f64 {
    log_gamma(a) + log_gamma(b) - log_gamma(a + b)
}

/// Beta function.
///
/// B(a, b) = Gamma(a)*Gamma(b) / Gamma(a+b)
pub fn beta(a: f64, b: f64) -> f64 {
    log_beta(a, b).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_beta() {
        // B(1, 1) = 1, so ln B(1, 1) = 0
        assert!((log_beta(1.0, 1.0) - 0.0).abs() < 1e-10);

        // B(2, 2) = 1/6
        let expected = (1.0_f64 / 6.0).ln();
        assert!((log_beta(2.0, 2.0) - expected).abs() < 1e-10);
    }

    #[test]
    fn test_beta() {
        // B(1, 1) = 1
        assert!((beta(1.0, 1.0) - 1.0).abs() < 1e-10);

        // B(2, 2) = 1/6
        assert!((beta(2.0, 2.0) - 1.0 / 6.0).abs() < 1e-10);

        // B(2, 3) = 1/12
        assert!((beta(2.0, 3.0) - 1.0 / 12.0).abs() < 1e-10);
    }

    #[test]
    fn test_beta_symmetry() {
        // Beta function is symmetric: B(a, b) = B(b, a)
        let a = 2.5;
        let b = 3.7;
        assert!((beta(a, b) - beta(b, a)).abs() < 1e-10);
    }
}
