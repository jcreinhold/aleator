//! Macros for generating distribution implementations without type conversions.
//!
//! Design rationale: This macro eliminates needless conversions by calling the
//! appropriate fastrand method (f32() or f64()) based on the type parameter.
//! Rather than duplicating code, we use a single generic implementation with
//! a helper trait that provides the right sampling method.

/// Helper trait for type-specific uniform sampling (internal use only).
pub trait UniformSample: num_traits::Float {
    fn uniform(rng: &mut fastrand::Rng) -> Self;
}

impl UniformSample for f32 {
    #[inline(always)]
    fn uniform(rng: &mut fastrand::Rng) -> Self {
        rng.f32()
    }
}

impl UniformSample for f64 {
    #[inline(always)]
    fn uniform(rng: &mut fastrand::Rng) -> Self {
        rng.f64()
    }
}

/// Generate a generic distribution implementation that works with f32 and f64.
///
/// This macro takes a single generic implementation and ensures it uses the
/// correct fastrand method for the type. No code duplication, no conversions.
///
/// # Example
/// ```ignore
/// use crate::macros::impl_distribution;
/// 
/// impl_distribution! {
///     impl<F: Float + UniformSample> Distribution for Uniform<F> {
///         type Value = F;
///         type Params = (F, F);
///         type LogProb = F;
///         
///         fn sample(&self, rng: &mut fastrand::Rng) -> F {
///             let u = F::uniform(rng);  // Calls rng.f32() or rng.f64()
///             self.min + u * self.width
///         }
///         
///         fn log_prob(&self, value: F) -> F {
///             if value >= self.min && value < self.max {
///                 self.neg_log_width
///             } else {
///                 F::neg_infinity()
///             }
///         }
///     }
/// }
/// ```
#[macro_export]
macro_rules! impl_distribution {
    (
        impl<F: Float + UniformSample> Distribution for $name:ident<F> {
            type Value = F;
            type Params = $params:ty;
            type LogProb = F;
            
            fn sample(&$self:ident, $rng:ident: &mut fastrand::Rng) -> F $sample_body:block
            
            fn log_prob(&$self2:ident, $value:ident: F) -> F $log_prob_body:block
            
            $(fn $method:ident(&$self3:ident $(, $arg:ident: $arg_ty:ty)*) -> $ret:ty $method_body:block)*
        }
    ) => {
        // Single implementation that works for both f32 and f64
        impl<F> Distribution for $name<F>
        where
            F: num_traits::Float + num_traits::FloatConst + Send + Sync + 'static + $crate::macros::UniformSample,
        {
            type Value = F;
            type Params = $params;
            type LogProb = F;
            
            fn sample(&$self, $rng: &mut fastrand::Rng) -> F {
                $sample_body
            }
            
            fn log_prob(&$self2, $value: F) -> F {
                $log_prob_body
            }
            
            $(
                fn $method(&$self3 $(, $arg: $arg_ty)*) -> $ret {
                    $method_body
                }
            )*
        }
    };
}