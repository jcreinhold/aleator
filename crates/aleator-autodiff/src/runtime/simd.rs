//! Portable SIMD-optimized gradient accumulation for maximum performance.
//!
//! This module provides vectorized operations that work across different architectures.

#![allow(clippy::inline_always)]

/// Process gradients efficiently using auto-vectorization hints.
///
/// Modern compilers can auto-vectorize this code effectively when compiled
/// with appropriate flags (-C target-cpu=native).
#[inline(always)]
pub fn accumulate_gradients(gradients: &mut [f64], values: &[f64], scale: f64) {
    debug_assert_eq!(gradients.len(), values.len());

    // Process in chunks of 8 for better auto-vectorization
    let chunks = gradients.len() / 8;
    let remainder = gradients.len() % 8;

    // Main loop - compiler can vectorize this
    for i in 0..chunks {
        let base = i * 8;
        // Unroll manually to help the compiler vectorize
        gradients[base] += values[base] * scale;
        gradients[base + 1] += values[base + 1] * scale;
        gradients[base + 2] += values[base + 2] * scale;
        gradients[base + 3] += values[base + 3] * scale;
        gradients[base + 4] += values[base + 4] * scale;
        gradients[base + 5] += values[base + 5] * scale;
        gradients[base + 6] += values[base + 6] * scale;
        gradients[base + 7] += values[base + 7] * scale;
    }

    // Handle remaining elements
    let base = chunks * 8;
    for i in 0..remainder {
        gradients[base + i] += values[base + i] * scale;
    }
}

/// Compute dot product efficiently.
#[inline(always)]
pub fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());

    let mut sum = 0.0;
    let chunks = a.len() / 8;
    let remainder = a.len() % 8;

    // Process in chunks for better vectorization
    for i in 0..chunks {
        let base = i * 8;
        // Accumulate in parallel - compiler can use FMA instructions
        sum += a[base] * b[base];
        sum += a[base + 1] * b[base + 1];
        sum += a[base + 2] * b[base + 2];
        sum += a[base + 3] * b[base + 3];
        sum += a[base + 4] * b[base + 4];
        sum += a[base + 5] * b[base + 5];
        sum += a[base + 6] * b[base + 6];
        sum += a[base + 7] * b[base + 7];
    }

    // Handle remaining elements
    let base = chunks * 8;
    for i in 0..remainder {
        sum += a[base + i] * b[base + i];
    }

    sum
}

/// Compute L2 norm squared efficiently.
#[inline(always)]
pub fn norm_squared(values: &[f64]) -> f64 {
    dot_product(values, values)
}

/// Apply element-wise linear transformation: output = input * scale + offset
#[inline(always)]
pub fn transform_linear(output: &mut [f64], input: &[f64], scale: f64, offset: f64) {
    debug_assert_eq!(output.len(), input.len());

    let chunks = input.len() / 8;
    let remainder = input.len() % 8;

    // Main vectorizable loop
    for i in 0..chunks {
        let base = i * 8;
        output[base] = input[base].mul_add(scale, offset);
        output[base + 1] = input[base + 1].mul_add(scale, offset);
        output[base + 2] = input[base + 2].mul_add(scale, offset);
        output[base + 3] = input[base + 3].mul_add(scale, offset);
        output[base + 4] = input[base + 4].mul_add(scale, offset);
        output[base + 5] = input[base + 5].mul_add(scale, offset);
        output[base + 6] = input[base + 6].mul_add(scale, offset);
        output[base + 7] = input[base + 7].mul_add(scale, offset);
    }

    // Handle remaining elements
    let base = chunks * 8;
    for i in 0..remainder {
        output[base + i] = input[base + i].mul_add(scale, offset);
    }
}

/// Batch exponential transformation for positive constraint.
#[inline(always)]
pub fn exp_batch(output: &mut [f64], input: &[f64]) {
    debug_assert_eq!(output.len(), input.len());

    // Use chunks for better cache usage
    for (out, inp) in output.iter_mut().zip(input.iter()) {
        *out = inp.exp();
    }
}

/// Batch sigmoid transformation for unit interval constraint.
#[inline(always)]
pub fn sigmoid_batch(output: &mut [f64], input: &[f64]) {
    debug_assert_eq!(output.len(), input.len());

    for (out, inp) in output.iter_mut().zip(input.iter()) {
        *out = 1.0 / (1.0 + (-inp).exp());
    }
}

/// Gradient accumulator with optimized operations.
pub struct SimdGradientAccumulator;

impl SimdGradientAccumulator {
    /// Create a new accumulator.
    pub fn new() -> Self {
        Self
    }

    /// Accumulate gradients efficiently.
    #[inline]
    pub fn accumulate(&self, gradients: &mut [f64], values: &[f64], scale: f64) {
        accumulate_gradients(gradients, values, scale);
    }

    /// Compute dot product efficiently.
    #[inline]
    pub fn dot_product(&self, a: &[f64], b: &[f64]) -> f64 {
        dot_product(a, b)
    }

    /// Compute L2 norm squared efficiently.
    #[inline]
    pub fn norm_squared(&self, values: &[f64]) -> f64 {
        norm_squared(values)
    }

    /// Apply linear transformation efficiently.
    #[inline]
    pub fn transform(&self, output: &mut [f64], input: &[f64], scale: f64, offset: f64) {
        transform_linear(output, input, scale, offset);
    }
}

impl Default for SimdGradientAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// SIMD-aligned buffer for better performance.
#[repr(C, align(64))]
pub struct AlignedBuffer<const N: usize> {
    data: [f64; N],
}

impl<const N: usize> AlignedBuffer<N> {
    /// Create a new zero-initialized buffer.
    pub const fn new() -> Self {
        Self { data: [0.0; N] }
    }

    /// Get a mutable slice to the buffer.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Get an immutable slice to the buffer.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }
}

impl<const N: usize> Default for AlignedBuffer<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]

    use super::*;

    #[test]
    fn test_gradient_accumulation() {
        let mut gradients = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let values = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let scale = 2.0;

        accumulate_gradients(&mut gradients, &values, scale);

        for i in 0..8 {
            let expected = values[i].mul_add(scale, (i + 1) as f64);
            assert!((gradients[i] - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn test_dot_product() {
        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![2.0, 3.0, 4.0, 5.0];

        let result = dot_product(&a, &b);

        // Expected: 1*2 + 2*3 + 3*4 + 4*5 = 2 + 6 + 12 + 20 = 40
        assert_eq!(result, 40.0);
    }

    #[test]
    fn test_norm_squared() {
        let values = vec![3.0, 4.0]; // 3-4-5 triangle

        let result = norm_squared(&values);

        // Expected: 3^2 + 4^2 = 9 + 16 = 25
        assert_eq!(result, 25.0);
    }

    #[test]
    fn test_transform() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let mut output = vec![0.0; 4];

        transform_linear(&mut output, &input, 2.0, 1.0);

        assert_eq!(output, vec![3.0, 5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_large_vectors() {
        let size = 1000;
        let mut gradients = vec![1.0; size];
        let values = vec![0.1; size];

        accumulate_gradients(&mut gradients, &values, 2.0);

        for grad in &gradients {
            assert!((grad - 1.2).abs() < 1e-10);
        }
    }

    #[test]
    fn test_accumulator() {
        let accumulator = SimdGradientAccumulator::new();

        let mut gradients = vec![1.0, 2.0, 3.0, 4.0];
        let values = vec![0.1, 0.2, 0.3, 0.4];

        accumulator.accumulate(&mut gradients, &values, 2.0);

        assert_eq!(gradients[0], 0.1f64.mul_add(2.0, 1.0));
        assert_eq!(gradients[1], 0.2f64.mul_add(2.0, 2.0));
    }

    #[test]
    fn test_aligned_buffer() {
        let buffer = AlignedBuffer::<8>::new();
        assert_eq!(buffer.as_slice().len(), 8);

        // Check alignment
        let ptr = buffer.as_slice().as_ptr() as usize;
        assert_eq!(ptr % 64, 0, "Buffer should be 64-byte aligned");
    }
}
