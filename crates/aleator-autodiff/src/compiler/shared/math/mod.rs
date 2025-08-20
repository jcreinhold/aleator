//! Shared mathematical functions for automatic differentiation.
//!
//! This module provides mathematical operations and special functions
//! used across all differentiation slices.

pub mod approximations;
pub mod distributions;
pub mod special;

use std::f64::consts;

/// Core mathematical functions with their derivatives.
pub trait MathFunction {
    /// Evaluate the function at a point.
    fn eval(&self, x: f64) -> f64;
    
    /// Compute the derivative at a point.
    fn derivative(&self, x: f64) -> f64;
    
    /// Check if the function is defined at a point.
    fn is_defined(&self, x: f64) -> bool {
        x.is_finite()
    }
}

/// Special mathematical functions (gamma, digamma, etc.).
pub trait SpecialFunction: MathFunction {
    /// Get the name of this special function.
    fn name(&self) -> &'static str;
    
    /// Check if fast approximation is available.
    fn has_fast_approximation(&self) -> bool {
        false
    }
}

/// Elementary function implementations.
pub mod elementary {
    use super::MathFunction;

    /// Exponential function.
    pub struct Exp;

    impl MathFunction for Exp {
        fn eval(&self, x: f64) -> f64 {
            x.exp()
        }

        fn derivative(&self, x: f64) -> f64 {
            x.exp()
        }

        fn is_defined(&self, x: f64) -> bool {
            x.is_finite() && x < 700.0 // Avoid overflow
        }
    }

    /// Natural logarithm.
    pub struct Log;

    impl MathFunction for Log {
        fn eval(&self, x: f64) -> f64 {
            x.ln()
        }

        fn derivative(&self, x: f64) -> f64 {
            1.0 / x
        }

        fn is_defined(&self, x: f64) -> bool {
            x > 0.0 && x.is_finite()
        }
    }

    /// Square root.
    pub struct Sqrt;

    impl MathFunction for Sqrt {
        fn eval(&self, x: f64) -> f64 {
            x.sqrt()
        }

        fn derivative(&self, x: f64) -> f64 {
            0.5 / x.sqrt()
        }

        fn is_defined(&self, x: f64) -> bool {
            x >= 0.0 && x.is_finite()
        }
    }

    /// Sigmoid function.
    pub struct Sigmoid;

    impl Sigmoid {
        /// Compute sigmoid in a numerically stable way.
        pub fn stable_sigmoid(x: f64) -> f64 {
            if x >= 0.0 {
                let exp_neg_x = (-x).exp();
                1.0 / (1.0 + exp_neg_x)
            } else {
                let exp_x = x.exp();
                exp_x / (1.0 + exp_x)
            }
        }
    }

    impl MathFunction for Sigmoid {
        fn eval(&self, x: f64) -> f64 {
            Self::stable_sigmoid(x)
        }

        fn derivative(&self, x: f64) -> f64 {
            let s = self.eval(x);
            s * (1.0 - s)
        }
    }
}

/// Trigonometric function implementations.
pub mod trigonometric {
    use super::MathFunction;

    /// Sine function.
    pub struct Sin;

    impl MathFunction for Sin {
        fn eval(&self, x: f64) -> f64 {
            x.sin()
        }

        fn derivative(&self, x: f64) -> f64 {
            x.cos()
        }
    }

    /// Cosine function.
    pub struct Cos;

    impl MathFunction for Cos {
        fn eval(&self, x: f64) -> f64 {
            x.cos()
        }

        fn derivative(&self, x: f64) -> f64 {
            -x.sin()
        }
    }

    /// Tangent function.
    pub struct Tan;

    impl MathFunction for Tan {
        fn eval(&self, x: f64) -> f64 {
            x.tan()
        }

        fn derivative(&self, x: f64) -> f64 {
            let cos_x = x.cos();
            1.0 / (cos_x * cos_x)
        }

        fn is_defined(&self, x: f64) -> bool {
            // Undefined at odd multiples of π/2
            let normalized = (x / std::f64::consts::PI + 0.5).floor();
            let near_pole = (x - normalized * std::f64::consts::PI).abs() < 1e-10;
            x.is_finite() && !near_pole
        }
    }
}

/// Numerical utilities.
pub mod numerical {
    /// Check if two floating point values are approximately equal.
    pub fn approx_equal(a: f64, b: f64, epsilon: f64) -> bool {
        (a - b).abs() < epsilon
    }

    /// Compute finite difference approximation of derivative.
    pub fn finite_difference<F>(f: F, x: f64, h: f64) -> f64
    where
        F: Fn(f64) -> f64,
    {
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    /// Check gradient correctness using finite differences.
    pub fn check_gradient<F, G>(f: F, grad: G, x: f64, epsilon: f64) -> bool
    where
        F: Fn(f64) -> f64,
        G: Fn(f64) -> f64,
    {
        let fd_grad = finite_difference(f, x, 1e-8);
        let analytical_grad = grad(x);
        approx_equal(fd_grad, analytical_grad, epsilon)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::elementary::*;
    use super::trigonometric::*;

    #[test]
    fn test_exp_function() {
        let exp = Exp;
        assert!((exp.eval(0.0) - 1.0).abs() < 1e-10);
        assert!((exp.eval(1.0) - std::f64::consts::E).abs() < 1e-10);
        assert_eq!(exp.derivative(0.0), 1.0);
    }

    #[test]
    fn test_log_function() {
        let log = Log;
        assert!((log.eval(1.0) - 0.0).abs() < 1e-10);
        assert!((log.eval(std::f64::consts::E) - 1.0).abs() < 1e-10);
        assert_eq!(log.derivative(1.0), 1.0);
        assert!(!log.is_defined(-1.0));
    }

    #[test]
    fn test_sigmoid_function() {
        let sigmoid = Sigmoid;
        assert!((sigmoid.eval(0.0) - 0.5).abs() < 1e-10);
        assert!(sigmoid.eval(10.0) > 0.999);
        assert!(sigmoid.eval(-10.0) < 0.001);
        
        // Test derivative at x=0: sigmoid'(0) = 0.25
        assert!((sigmoid.derivative(0.0) - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_trig_functions() {
        let sin = Sin;
        let cos = Cos;
        
        assert!((sin.eval(0.0) - 0.0).abs() < 1e-10);
        assert!((cos.eval(0.0) - 1.0).abs() < 1e-10);
        
        // Test derivatives
        assert!((sin.derivative(0.0) - 1.0).abs() < 1e-10); // cos(0) = 1
        assert!((cos.derivative(0.0) - 0.0).abs() < 1e-10); // -sin(0) = 0
    }

    #[test]
    fn test_gradient_checking() {
        use numerical::check_gradient;
        
        let exp = Exp;
        let f = |x| exp.eval(x);
        let grad = |x| exp.derivative(x);
        
        assert!(check_gradient(f, grad, 1.0, 1e-6));
        assert!(check_gradient(f, grad, -1.0, 1e-6));
        assert!(check_gradient(f, grad, 0.0, 1e-6));
    }
}