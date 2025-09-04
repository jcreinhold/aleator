//! Generate Program implementations for generic models.
//!
//! ## Design Philosophy
//!
//! Models should be generic over float types, just like distributions. This enables:
//! - Native f32 operations for GPU/embedded systems
//! - Native f64 operations for scientific computing
//! - Zero conversion overhead
//!
//! The macro simplifies implementing Program for generic models by handling
//! the boilerplate while preserving type safety and performance.

/// Implement Program for a generic model.
///
/// This macro generates a Program implementation for models that are generic
/// over float types. It follows the same pattern as aleator-distributions:
/// the model struct itself is generic, enabling native operations without
/// conversions.
///
/// # Examples
///
/// ```rust
/// use aleator_model::{impl_program, Program, Context};
/// use aleator_distributions::Normal;
/// use num_traits::{Float, FloatConst};
///
/// // Model is generic over the float type
/// struct SimpleModel<F: Float> {
///     mean: F,
///     std: F,
/// }
///
/// // Implement Program for all suitable float types
/// impl_program! {
///     SimpleModel<F>;
///     |self, ctx| {
///         // No conversions needed - use F directly
///         ctx.sample(&Normal::new(self.mean, self.std))
///     }
/// }
/// ```
#[macro_export]
macro_rules! impl_program {
    // Generic model with default output type (matches float type)
    ($type:ident < $f:ident > ; |$self:ident, $ctx:ident| $body:expr) => {
        impl<$f> $crate::Program<$f> for $type<$f>
        where
            $f: num_traits::Float + num_traits::FloatConst + Send + Sync + 'static,
        {
            type Output = $f;

            fn run<C: $crate::Context<Float = $f>>(&$self, $ctx: &mut C) -> Result<$f, $crate::ContextError> {
                $body
            }
        }
    };

    // Generic model with custom output type
    ($type:ident < $f:ident > ; Output = $output:ty ; |$self:ident, $ctx:ident| $body:expr) => {
        impl<$f> $crate::Program<$f> for $type<$f>
        where
            $f: num_traits::Float + num_traits::FloatConst + Send + Sync + 'static,
        {
            type Output = $output;

            fn run<C: $crate::Context<Float = $f>>(&$self, $ctx: &mut C) -> Result<$output, $crate::ContextError> {
                $body
            }
        }
    };

    // Non-generic model that works with any float type (rare case)
    // The model contains no float data, just logic
    ($type:ty ; forall $f:ident ; |$self:ident, $ctx:ident| $body:expr) => {
        impl<$f> $crate::Program<$f> for $type
        where
            $f: num_traits::Float + num_traits::FloatConst + Send + Sync + 'static,
        {
            type Output = $f;

            fn run<C: $crate::Context<Float = $f>>(&$self, $ctx: &mut C) -> Result<$f, $crate::ContextError> {
                $body
            }
        }
    };

    // Non-generic model with custom output
    ($type:ty ; forall $f:ident ; Output = $output:ty ; |$self:ident, $ctx:ident| $body:expr) => {
        impl<$f> $crate::Program<$f> for $type
        where
            $f: num_traits::Float + num_traits::FloatConst + Send + Sync + 'static,
        {
            type Output = $output;

            fn run<C: $crate::Context<Float = $f>>(&$self, $ctx: &mut C) -> Result<$output, $crate::ContextError> {
                $body
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::Program;
    use num_traits::Float;

    // Generic model - the common case
    struct SimpleModel<F: Float> {
        mean: F,
        std: F,
    }

    impl_program! {
        SimpleModel<F>;
        |self, ctx| {
            use aleator_distributions::Normal;

            // Direct use of native types - no conversion!
            ctx.sample(&Normal::new(self.mean, self.std))
        }
    }

    // Model with vector output
    struct BatchModel<F: Float> {
        data: Vec<F>,
    }

    impl_program! {
        BatchModel<F>;
        Output = Vec<F>;
        |self, ctx| {
            use aleator_distributions::Normal;

            let mut results = Vec::new();
            for &value in &self.data {
                // Native operations throughout
                let std = F::one();
                results.push(ctx.sample(&Normal::new(value, std))?);
            }
            Ok(results)
        }
    }

    // Logic-only model (no float data)
    struct CounterModel {
        iterations: usize,
    }

    impl_program! {
        CounterModel;
        forall F;
        |self, ctx| {
            use aleator_distributions::Uniform;

            let mut sum = F::zero();
            for _ in 0..self.iterations {
                sum = sum + ctx.sample(&Uniform::new(F::zero(), F::one()))?;
            }
            Ok(sum / F::from(self.iterations).unwrap())
        }
    }

    #[test]
    fn verify_generic_implementations() {
        // Models are now generic, so we create instances with specific types
        let simple_f32 = SimpleModel::<f32> { mean: 0.0, std: 1.0 };
        let simple_f64 = SimpleModel::<f64> { mean: 0.0, std: 1.0 };

        fn accepts_f32_program<P: Program<f32>>(_: &P) {}
        fn accepts_f64_program<P: Program<f64>>(_: &P) {}

        accepts_f32_program(&simple_f32);
        accepts_f64_program(&simple_f64);

        let batch_f32 = BatchModel::<f32> { data: vec![1.0, 2.0] };
        let batch_f64 = BatchModel::<f64> { data: vec![1.0, 2.0] };

        accepts_f32_program(&batch_f32);
        accepts_f64_program(&batch_f64);

        let counter = CounterModel { iterations: 10 };
        accepts_f32_program(&counter);
        accepts_f64_program(&counter);
    }

    #[test]
    fn native_operations_no_conversion() {
        // This test verifies we're using native types without conversion
        struct PrecisionTest<F: Float> {
            value: F,
        }

        impl_program! {
            PrecisionTest<F>;
            |self, _ctx| {
                // These operations use native F arithmetic
                let doubled = self.value + self.value;
                let squared = self.value * self.value;
                Ok(doubled + squared)
            }
        }

        let test_f32 = PrecisionTest::<f32> { value: 2.0 };
        let test_f64 = PrecisionTest::<f64> { value: 2.0 };

        // Both compile and run with their native types
        fn verify_f32<P: Program<f32, Output = f32>>(_: &P) {}
        fn verify_f64<P: Program<f64, Output = f64>>(_: &P) {}

        verify_f32(&test_f32);
        verify_f64(&test_f64);
    }

    #[test]
    fn example_real_world_model() {
        // A more realistic example showing the benefits

        struct LinearRegression<F: Float> {
            slope: F,
            intercept: F,
            noise_std: F,
        }

        impl_program! {
            LinearRegression<F>;
            |self, ctx| {
                use aleator_distributions::Normal;

                // Sample x value
                let x = ctx.sample(&Normal::new(F::zero(), F::one()))?;

                // Native arithmetic - no conversions!
                let y_mean = self.slope * x + self.intercept;

                // Sample y with noise
                ctx.sample(&Normal::new(y_mean, self.noise_std))
            }
        }

        // Can create f32 version for embedded/GPU
        let model_f32 = LinearRegression::<f32> {
            slope: 2.5,
            intercept: -1.0,
            noise_std: 0.1,
        };

        // Or f64 version for scientific computing
        let model_f64 = LinearRegression::<f64> {
            slope: 2.5,
            intercept: -1.0,
            noise_std: 0.1,
        };

        fn check_f32<P: Program<f32>>(_: &P) {}
        fn check_f64<P: Program<f64>>(_: &P) {}

        check_f32(&model_f32);
        check_f64(&model_f64);
    }
}
