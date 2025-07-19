//! Arithmetic operators and operations for `BurnScalar`
//!
//! This module implements all the standard arithmetic operators for `BurnScalar`,
//! including both owned and borrowed versions for efficiency.

use super::types::BurnScalar;
use burn::prelude::*;

// Implement arithmetic operators for BurnScalar

impl<B: Backend> std::ops::Add for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn add(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor + other.tensor)
    }
}

impl<B: Backend> std::ops::Sub for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn sub(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor - other.tensor)
    }
}

impl<B: Backend> std::ops::Mul for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn mul(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor * other.tensor)
    }
}

impl<B: Backend> std::ops::Div for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn div(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor / other.tensor)
    }
}

// Implement reference arithmetic operators for BurnScalar
impl<'a, B: Backend> std::ops::Add<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn add(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor + other.tensor.clone())
    }
}

impl<'a, B: Backend> std::ops::Sub<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn sub(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor - other.tensor.clone())
    }
}

impl<'a, B: Backend> std::ops::Mul<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn mul(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor * other.tensor.clone())
    }
}

impl<'a, B: Backend> std::ops::Div<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn div(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor / other.tensor.clone())
    }
}
