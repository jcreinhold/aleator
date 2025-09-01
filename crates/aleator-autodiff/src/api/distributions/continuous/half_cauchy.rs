//! Half-Cauchy distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::HalfCauchyFamily;
pub use aleator_distributions::HalfCauchyParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct HalfCauchy {
    pub scale: TrackedValue,
}

impl HalfCauchy {
    #[must_use]
    pub fn new(scale: impl Into<TrackedValue>) -> Self {
        let scale = scale.into();
        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            panic!("Scale must be positive, got {}", scale.as_f64());
        }
        Self { scale }
    }

    pub fn try_new(scale: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let scale = scale.into();
        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {}",
                scale.as_f64()
            )));
        }
        Ok(Self { scale })
    }
}

impl HasDistributionFamily for HalfCauchy {
    type Family = HalfCauchyFamily;
}

impl Distribution for HalfCauchy {
    type Value = TrackedValue;
    type Params = HalfCauchyParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let scale = self.scale.as_f64();
        let u = rng.f64();
        let sample = scale * (PI * u / 2.0).tan();
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.scale.is_immediate() {
            let x = value.as_f64();
            let scale = self.scale.as_f64();
            if x < 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }
            let z = x / scale;
            let log_prob = -(PI * scale / 2.0).ln() - (1.0 + z * z).ln();
            TrackedValue::immediate(log_prob)
        } else {
            let z = value / self.scale;
            let z_squared = z * z;
            let one_plus_z_squared = TrackedValue::immediate(1.0) + z_squared;
            let pi_scale_over_2 = TrackedValue::immediate(PI / 2.0) * self.scale;
            let log_pi_scale_over_2 = pi_scale_over_2.unary_op(&crate::infrastructure::ir::Expr::Log);
            let log_one_plus_z_squared = one_plus_z_squared.unary_op(&crate::infrastructure::ir::Expr::Log);
            -log_pi_scale_over_2 - log_one_plus_z_squared
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(scale) = self.scale.0 {
            let parameters = HalfCauchyParams::try_new(scale)?;
            Ok(DistributionInfo {
                type_name: "HalfCauchy",
                parameters,
                type_id: Some(type_ids::HALF_CAUCHY),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "HalfCauchy"
    }
}

pub fn half_cauchy(scale: impl Into<TrackedValue>) -> HalfCauchy {
    HalfCauchy::new(scale)
}
