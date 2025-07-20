//! Adapter that allows new ComputeBackend implementations to work with old ComputationBackend trait
//!
//! This provides a migration path where new backends can be used with existing code
//! that expects the old dual scalar/tensor API.

use crate::backend::{ComputationBackend, ComputeBackend, TensorOps};
#[allow(unused_imports)]
use num_traits::{Float, FloatConst, FromPrimitive, Signed, ToPrimitive};
use std::fmt::Debug;
use std::marker::PhantomData;

/// Adapter that makes a ComputeBackend work as a ComputationBackend.
///
/// This wrapper allows new tensor-only backends to be used with code that
/// expects the old scalar/tensor dual API.
pub struct NewToOldAdapter<B>
where
    B: ComputeBackend,
{
    backend: B,
}

impl<B> NewToOldAdapter<B>
where
    B: ComputeBackend,
{
    /// Create a new adapter wrapping the given backend.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B> Clone for NewToOldAdapter<B>
where
    B: ComputeBackend + Clone,
{
    fn clone(&self) -> Self {
        Self {
            backend: self.backend.clone(),
        }
    }
}

impl<B> Debug for NewToOldAdapter<B>
where
    B: ComputeBackend + Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NewToOldAdapter")
            .field("backend", &self.backend)
            .finish()
    }
}

/// Helper struct that represents a scalar extracted from a 0D tensor.
///
/// This is needed because the old API expects scalar types to implement
/// various numeric traits, but tensors don't implement those directly.
#[derive(Debug)]
pub struct ExtractedScalar<B: ComputeBackend> {
    value: f64,
    _phantom: PhantomData<B>,
}

impl<B: ComputeBackend> ExtractedScalar<B> {
    fn new(value: f64) -> Self {
        Self {
            value,
            _phantom: PhantomData,
        }
    }
}

impl<B: ComputeBackend> Clone for ExtractedScalar<B> {
    fn clone(&self) -> Self {
        Self {
            value: self.value,
            _phantom: PhantomData,
        }
    }
}

impl<B: ComputeBackend> Copy for ExtractedScalar<B> {}

// Implement numeric traits for ExtractedScalar
impl<B: ComputeBackend> PartialEq for ExtractedScalar<B> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<B: ComputeBackend> PartialOrd for ExtractedScalar<B> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<B: ComputeBackend> num_traits::Zero for ExtractedScalar<B> {
    fn zero() -> Self {
        Self::new(0.0)
    }

    fn is_zero(&self) -> bool {
        self.value == 0.0
    }
}

impl<B: ComputeBackend> num_traits::One for ExtractedScalar<B> {
    fn one() -> Self {
        Self::new(1.0)
    }
}

impl<B: ComputeBackend> num_traits::Num for ExtractedScalar<B> {
    type FromStrRadixErr = num_traits::ParseFloatError;

    fn from_str_radix(str: &str, radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        match f64::from_str_radix(str, radix) {
            Ok(value) => Ok(Self::new(value)),
            Err(_) => Err(num_traits::ParseFloatError {
                kind: num_traits::FloatErrorKind::Invalid,
            }),
        }
    }
}

impl<B: ComputeBackend> num_traits::NumCast for ExtractedScalar<B> {
    fn from<T: num_traits::ToPrimitive>(n: T) -> Option<Self> {
        n.to_f64().map(Self::new)
    }
}

impl<B: ComputeBackend> num_traits::ToPrimitive for ExtractedScalar<B> {
    fn to_i64(&self) -> Option<i64> {
        self.value.to_i64()
    }

    fn to_u64(&self) -> Option<u64> {
        self.value.to_u64()
    }

    fn to_f64(&self) -> Option<f64> {
        Some(self.value)
    }
}

impl<B: ComputeBackend> num_traits::FromPrimitive for ExtractedScalar<B> {
    fn from_i64(n: i64) -> Option<Self> {
        Some(Self::new(n as f64))
    }

    fn from_u64(n: u64) -> Option<Self> {
        Some(Self::new(n as f64))
    }

    fn from_f64(n: f64) -> Option<Self> {
        Some(Self::new(n))
    }
}

impl<B: ComputeBackend> num_traits::Float for ExtractedScalar<B> {
    fn nan() -> Self {
        Self::new(f64::NAN)
    }

    fn infinity() -> Self {
        Self::new(f64::INFINITY)
    }

    fn neg_infinity() -> Self {
        Self::new(f64::NEG_INFINITY)
    }

    fn neg_zero() -> Self {
        Self::new(-0.0)
    }

    fn min_value() -> Self {
        Self::new(f64::MIN)
    }

    fn min_positive_value() -> Self {
        Self::new(f64::MIN_POSITIVE)
    }

    fn max_value() -> Self {
        Self::new(f64::MAX)
    }

    fn is_nan(self) -> bool {
        self.value.is_nan()
    }

    fn is_infinite(self) -> bool {
        self.value.is_infinite()
    }

    fn is_finite(self) -> bool {
        self.value.is_finite()
    }

    fn is_normal(self) -> bool {
        self.value.is_normal()
    }

    fn classify(self) -> std::num::FpCategory {
        self.value.classify()
    }

    fn floor(self) -> Self {
        Self::new(self.value.floor())
    }

    fn ceil(self) -> Self {
        Self::new(self.value.ceil())
    }

    fn round(self) -> Self {
        Self::new(self.value.round())
    }

    fn trunc(self) -> Self {
        Self::new(self.value.trunc())
    }

    fn fract(self) -> Self {
        Self::new(self.value.fract())
    }

    fn abs(self) -> Self {
        Self::new(self.value.abs())
    }

    fn signum(self) -> Self {
        Self::new(self.value.signum())
    }

    fn is_sign_positive(self) -> bool {
        self.value.is_sign_positive()
    }

    fn is_sign_negative(self) -> bool {
        self.value.is_sign_negative()
    }

    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::new(self.value.mul_add(a.value, b.value))
    }

    fn recip(self) -> Self {
        Self::new(self.value.recip())
    }

    fn powi(self, n: i32) -> Self {
        Self::new(self.value.powi(n))
    }

    fn powf(self, n: Self) -> Self {
        Self::new(self.value.powf(n.value))
    }

    fn sqrt(self) -> Self {
        Self::new(self.value.sqrt())
    }

    fn exp(self) -> Self {
        Self::new(self.value.exp())
    }

    fn exp2(self) -> Self {
        Self::new(self.value.exp2())
    }

    fn ln(self) -> Self {
        Self::new(self.value.ln())
    }

    fn log(self, base: Self) -> Self {
        Self::new(self.value.log(base.value))
    }

    fn log2(self) -> Self {
        Self::new(self.value.log2())
    }

    fn log10(self) -> Self {
        Self::new(self.value.log10())
    }

    fn max(self, other: Self) -> Self {
        Self::new(self.value.max(other.value))
    }

    fn min(self, other: Self) -> Self {
        Self::new(self.value.min(other.value))
    }

    fn abs_sub(self, other: Self) -> Self {
        Self::new((self.value - other.value).abs())
    }

    fn cbrt(self) -> Self {
        Self::new(self.value.cbrt())
    }

    fn hypot(self, other: Self) -> Self {
        Self::new(self.value.hypot(other.value))
    }

    fn sin(self) -> Self {
        Self::new(self.value.sin())
    }

    fn cos(self) -> Self {
        Self::new(self.value.cos())
    }

    fn tan(self) -> Self {
        Self::new(self.value.tan())
    }

    fn asin(self) -> Self {
        Self::new(self.value.asin())
    }

    fn acos(self) -> Self {
        Self::new(self.value.acos())
    }

    fn atan(self) -> Self {
        Self::new(self.value.atan())
    }

    fn atan2(self, other: Self) -> Self {
        Self::new(self.value.atan2(other.value))
    }

    fn sin_cos(self) -> (Self, Self) {
        let (sin, cos) = self.value.sin_cos();
        (Self::new(sin), Self::new(cos))
    }

    fn exp_m1(self) -> Self {
        Self::new(self.value.exp_m1())
    }

    fn ln_1p(self) -> Self {
        Self::new(self.value.ln_1p())
    }

    fn sinh(self) -> Self {
        Self::new(self.value.sinh())
    }

    fn cosh(self) -> Self {
        Self::new(self.value.cosh())
    }

    fn tanh(self) -> Self {
        Self::new(self.value.tanh())
    }

    fn asinh(self) -> Self {
        Self::new(self.value.asinh())
    }

    fn acosh(self) -> Self {
        Self::new(self.value.acosh())
    }

    fn atanh(self) -> Self {
        Self::new(self.value.atanh())
    }

    fn integer_decode(self) -> (u64, i16, i8) {
        self.value.integer_decode()
    }
}

impl<B: ComputeBackend> num_traits::FloatConst for ExtractedScalar<B> {
    fn E() -> Self {
        Self::new(std::f64::consts::E)
    }

    fn FRAC_1_PI() -> Self {
        Self::new(std::f64::consts::FRAC_1_PI)
    }

    fn FRAC_1_SQRT_2() -> Self {
        Self::new(std::f64::consts::FRAC_1_SQRT_2)
    }

    fn FRAC_2_PI() -> Self {
        Self::new(std::f64::consts::FRAC_2_PI)
    }

    fn FRAC_2_SQRT_PI() -> Self {
        Self::new(std::f64::consts::FRAC_2_SQRT_PI)
    }

    fn FRAC_PI_2() -> Self {
        Self::new(std::f64::consts::FRAC_PI_2)
    }

    fn FRAC_PI_3() -> Self {
        Self::new(std::f64::consts::FRAC_PI_3)
    }

    fn FRAC_PI_4() -> Self {
        Self::new(std::f64::consts::FRAC_PI_4)
    }

    fn FRAC_PI_6() -> Self {
        Self::new(std::f64::consts::FRAC_PI_6)
    }

    fn FRAC_PI_8() -> Self {
        Self::new(std::f64::consts::FRAC_PI_8)
    }

    fn LN_10() -> Self {
        Self::new(std::f64::consts::LN_10)
    }

    fn LN_2() -> Self {
        Self::new(std::f64::consts::LN_2)
    }

    fn LOG10_E() -> Self {
        Self::new(std::f64::consts::LOG10_E)
    }

    fn LOG2_E() -> Self {
        Self::new(std::f64::consts::LOG2_E)
    }

    fn PI() -> Self {
        Self::new(std::f64::consts::PI)
    }

    fn SQRT_2() -> Self {
        Self::new(std::f64::consts::SQRT_2)
    }
}

impl<B: ComputeBackend> num_traits::Signed for ExtractedScalar<B> {
    fn abs(&self) -> Self {
        Self::new(self.value.abs())
    }

    fn abs_sub(&self, other: &Self) -> Self {
        Self::new((self.value - other.value).abs())
    }

    fn signum(&self) -> Self {
        Self::new(self.value.signum())
    }

    fn is_positive(&self) -> bool {
        self.value > 0.0
    }

    fn is_negative(&self) -> bool {
        self.value < 0.0
    }
}

// Implement arithmetic operators
impl<B: ComputeBackend> std::ops::Add for ExtractedScalar<B> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.value + rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Sub for ExtractedScalar<B> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.value - rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Mul for ExtractedScalar<B> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(self.value * rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Div for ExtractedScalar<B> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        Self::new(self.value / rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Rem for ExtractedScalar<B> {
    type Output = Self;

    fn rem(self, rhs: Self) -> Self::Output {
        Self::new(self.value % rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Neg for ExtractedScalar<B> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.value)
    }
}

// Implement reference operators
impl<B: ComputeBackend> std::ops::Add<&ExtractedScalar<B>> for ExtractedScalar<B> {
    type Output = Self;

    fn add(self, rhs: &Self) -> Self::Output {
        Self::new(self.value + rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Sub<&ExtractedScalar<B>> for ExtractedScalar<B> {
    type Output = Self;

    fn sub(self, rhs: &Self) -> Self::Output {
        Self::new(self.value - rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Mul<&ExtractedScalar<B>> for ExtractedScalar<B> {
    type Output = Self;

    fn mul(self, rhs: &Self) -> Self::Output {
        Self::new(self.value * rhs.value)
    }
}

impl<B: ComputeBackend> std::ops::Div<&ExtractedScalar<B>> for ExtractedScalar<B> {
    type Output = Self;

    fn div(self, rhs: &Self) -> Self::Output {
        Self::new(self.value / rhs.value)
    }
}

// Implement assign operators
impl<B: ComputeBackend> std::ops::AddAssign for ExtractedScalar<B> {
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
    }
}

impl<B: ComputeBackend> std::ops::SubAssign for ExtractedScalar<B> {
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;
    }
}

impl<B: ComputeBackend> std::ops::MulAssign for ExtractedScalar<B> {
    fn mul_assign(&mut self, rhs: Self) {
        self.value *= rhs.value;
    }
}

impl<B: ComputeBackend> std::ops::DivAssign for ExtractedScalar<B> {
    fn div_assign(&mut self, rhs: Self) {
        self.value /= rhs.value;
    }
}

impl<B: ComputeBackend> Default for ExtractedScalar<B> {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl<B: ComputeBackend> std::iter::Sum for ExtractedScalar<B> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::new(0.0), |acc, x| acc + x)
    }
}

impl<B> ComputationBackend for NewToOldAdapter<B>
where
    B: ComputeBackend,
    B::Tensor: Clone + Send + Sync + Debug + 'static,
{
    type Scalar = ExtractedScalar<B>;
    type Tensor = B::Tensor;

    // === Conversion functions ===

    fn from_f64(x: f64) -> Self::Scalar {
        ExtractedScalar::new(x)
    }

    fn to_f64(x: &Self::Scalar) -> f64 {
        x.value
    }

    // === Scalar arithmetic ===

    fn add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        // Since these are static methods, we need to use pure arithmetic
        ExtractedScalar::new(a.value + b.value)
    }

    fn sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(a.value - b.value)
    }

    fn mul(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(a.value * b.value)
    }

    fn div(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(a.value / b.value)
    }

    fn neg(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(-x.value)
    }

    // === Scalar mathematical functions ===

    fn exp(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(x.value.exp())
    }

    fn log(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(x.value.ln())
    }

    fn sqrt(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(x.value.sqrt())
    }

    fn pow(base: &Self::Scalar, exp: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(base.value.powf(exp.value))
    }

    fn abs(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(x.value.abs())
    }

    fn sin(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(x.value.sin())
    }

    fn cos(x: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(x.value.cos())
    }

    // === Scalar utility functions ===

    fn is_finite(x: &Self::Scalar) -> bool {
        x.value.is_finite()
    }

    fn is_nan(x: &Self::Scalar) -> bool {
        x.value.is_nan()
    }

    fn max(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(a.value.max(b.value))
    }

    fn min(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        ExtractedScalar::new(a.value.min(b.value))
    }

    // === Tensor operations ===

    fn scalars_to_tensor(scalars: &[Self::Scalar]) -> Self::Tensor {
        let values: Vec<f64> = scalars.iter().map(|s| s.value).collect();
        B::Tensor::from_data(&values, &[values.len()])
    }

    fn tensor_to_scalars(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        tensor.to_vec().into_iter().map(ExtractedScalar::new).collect()
    }

    fn broadcast_scalar(scalar: &Self::Scalar, count: usize) -> Self::Tensor {
        let values = vec![scalar.value; count];
        B::Tensor::from_data(&values, &[count])
    }

    fn tensor_len(tensor: &Self::Tensor) -> usize {
        tensor.shape().iter().product()
    }

    fn tensor_add(_a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
        // Since the actual backend operations require an instance,
        // and ComputationBackend methods are static, we need to implement
        // these operations differently. For now, we'll panic with a message
        // indicating this adapter limitation.
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }

    fn tensor_mul(_a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }

    fn tensor_mul_scalar(_tensor: &Self::Tensor, _scalar: &Self::Scalar) -> Self::Tensor {
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }

    fn tensor_add_scalar(_tensor: &Self::Tensor, _scalar: &Self::Scalar) -> Self::Tensor {
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }

    fn tensor_sum(_tensor: &Self::Tensor) -> Self::Scalar {
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }

    fn tensor_exp(_tensor: &Self::Tensor) -> Self::Tensor {
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }

    fn tensor_log(_tensor: &Self::Tensor) -> Self::Tensor {
        unimplemented!("NewToOldAdapter requires backend instance for tensor operations")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Simple test backend for testing the adapter
    #[derive(Clone, Debug)]
    struct TestBackend;

    #[derive(Clone, Debug)]
    struct TestTensor {
        data: Vec<f64>,
        shape: Vec<usize>,
    }

    impl TensorOps for TestTensor {
        fn scalar(value: f64) -> Self {
            Self {
                data: vec![value],
                shape: vec![],
            }
        }

        fn as_scalar(&self) -> f64 {
            assert!(self.is_scalar(), "Tensor is not a scalar");
            self.data[0]
        }

        fn shape(&self) -> &[usize] {
            &self.shape
        }

        fn from_data(data: &[f64], shape: &[usize]) -> Self {
            Self {
                data: data.to_vec(),
                shape: shape.to_vec(),
            }
        }

        fn to_vec(&self) -> Vec<f64> {
            self.data.clone()
        }
    }

    impl ComputeBackend for TestBackend {
        type Tensor = TestTensor;

        fn add(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn sub(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn mul(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn div(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn neg(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn exp(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn log(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn sqrt(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn pow(&self, _base: &Self::Tensor, _exp: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn abs(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn sin(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn cos(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn gt(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn lt(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn eq(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn sum(&self, _x: &Self::Tensor, _axis: Option<usize>) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn mean(&self, _x: &Self::Tensor, _axis: Option<usize>) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn max(&self, _x: &Self::Tensor, _axis: Option<usize>) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn min(&self, _x: &Self::Tensor, _axis: Option<usize>) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn reshape(&self, _x: &Self::Tensor, _shape: &[usize]) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn broadcast(&self, _x: &Self::Tensor, _shape: &[usize]) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn squeeze(&self, _x: &Self::Tensor, _axis: Option<usize>) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn unsqueeze(&self, _x: &Self::Tensor, _axis: usize) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn matmul(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn transpose(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn cholesky(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Test backend")
        }

        fn is_finite(&self, _x: &Self::Tensor) -> bool {
            unimplemented!("Test backend")
        }

        fn has_nan(&self, _x: &Self::Tensor) -> bool {
            unimplemented!("Test backend")
        }
    }

    #[test]
    fn test_scalar_operations() {
        let x = <NewToOldAdapter<TestBackend> as ComputationBackend>::from_f64(2.0);
        let y = <NewToOldAdapter<TestBackend> as ComputationBackend>::from_f64(3.0);

        let sum = <NewToOldAdapter<TestBackend> as ComputationBackend>::add(&x, &y);
        assert_eq!(<NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&sum), 5.0);

        let prod = <NewToOldAdapter<TestBackend> as ComputationBackend>::mul(&x, &y);
        assert_eq!(<NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&prod), 6.0);

        let diff = <NewToOldAdapter<TestBackend> as ComputationBackend>::sub(&x, &y);
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&diff),
            -1.0
        );

        let quotient = <NewToOldAdapter<TestBackend> as ComputationBackend>::div(&x, &y);
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&quotient),
            2.0 / 3.0
        );
    }

    #[test]
    fn test_scalar_math_functions() {
        let x = <NewToOldAdapter<TestBackend> as ComputationBackend>::from_f64(2.0);

        let exp_x = <NewToOldAdapter<TestBackend> as ComputationBackend>::exp(&x);
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&exp_x),
            2.0_f64.exp()
        );

        let log_x = <NewToOldAdapter<TestBackend> as ComputationBackend>::log(&x);
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&log_x),
            2.0_f64.ln()
        );

        let sqrt_x = <NewToOldAdapter<TestBackend> as ComputationBackend>::sqrt(&x);
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&sqrt_x),
            2.0_f64.sqrt()
        );
    }

    #[test]
    fn test_tensor_creation() {
        let data = vec![
            <NewToOldAdapter<TestBackend> as ComputationBackend>::from_f64(1.0),
            <NewToOldAdapter<TestBackend> as ComputationBackend>::from_f64(2.0),
            <NewToOldAdapter<TestBackend> as ComputationBackend>::from_f64(3.0),
        ];
        let tensor = <NewToOldAdapter<TestBackend> as ComputationBackend>::scalars_to_tensor(&data);

        let scalars = <NewToOldAdapter<TestBackend> as ComputationBackend>::tensor_to_scalars(&tensor);
        assert_eq!(scalars.len(), 3);
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&scalars[0]),
            1.0
        );
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&scalars[1]),
            2.0
        );
        assert_eq!(
            <NewToOldAdapter<TestBackend> as ComputationBackend>::to_f64(&scalars[2]),
            3.0
        );
    }
}
