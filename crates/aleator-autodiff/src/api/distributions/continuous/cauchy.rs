//! Continuous distributions that work with Value types.

use crate::api::values::TrackedValue;
use crate::api::{distributions::HasDistributionFamily, values::TrackedValueImpl};
use crate::infrastructure::distributions::CauchyFamily;
pub use aleator_distributions::CauchyParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;
use std::f64::consts::PI;

/// Cauchy distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Cauchy {
    /// Location parameter (x₀)
    pub location: TrackedValue,
    /// Scale parameter (γ > 0)
    pub scale: TrackedValue,
}

impl Cauchy {
    /// Create a new Cauchy distribution.
    pub fn new(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        Self {
            location: location.into(),
            scale: scale.into(),
        }
    }
}

impl HasDistributionFamily for Cauchy {
    type Family = CauchyFamily;
}

impl Distribution for Cauchy {
    type Value = TrackedValue;
    type Params = CauchyParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let location = self.location.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method
        let u = rng.f64();
        let sample = scale.mul_add((PI * (u - 0.5)).tan(), location);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let location = self.location.as_f64();
            let scale = self.scale.as_f64();

            let z = (x - location) / scale;
            let log_prob = -(PI * scale).ln() - z.mul_add(z, 1.0).ln();
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let diff = value - self.location;
            let z = diff / self.scale;
            let z_squared = z * z;
            let one_plus_z_squared = TrackedValue::immediate(1.0) + z_squared;

            let log_pi_scale = (TrackedValue::immediate(PI) * self.scale).ln();
            -log_pi_scale - one_plus_z_squared.ln()
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<CauchyParams>, DistributionError> {
        if let (TrackedValueImpl::Immediate(location), TrackedValueImpl::Immediate(scale)) =
            (self.location.0, self.scale.0)
        {
            let parameters = CauchyParams::try_new(location, scale)?;
            Ok(DistributionInfo {
                type_name: "Cauchy",
                parameters,
                type_id: Some(type_ids::CAUCHY),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Cauchy"
    }
}

/// Factory function for creating a Cauchy distribution.
pub fn cauchy(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Cauchy {
    Cauchy::new(location, scale)
}
