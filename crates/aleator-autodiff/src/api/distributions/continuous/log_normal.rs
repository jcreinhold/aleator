//! Log-normal distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::LognormalFamily;
pub use aleator_distributions::LogNormalParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct LogNormal {
    pub mu: TrackedValue,
    pub sigma: TrackedValue,
}

impl LogNormal {
    #[must_use]
    pub fn new(mu: impl Into<TrackedValue>, sigma: impl Into<TrackedValue>) -> Self {
        let mu = mu.into();
        let sigma = sigma.into();

        if sigma.is_immediate() && sigma.as_f64() <= 0.0 {
            panic!("Sigma must be positive, got {}", sigma.as_f64());
        }

        Self { mu, sigma }
    }

    pub fn try_new(mu: impl Into<TrackedValue>, sigma: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let mu = mu.into();
        let sigma = sigma.into();

        if sigma.is_immediate() && sigma.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Sigma must be positive, got {}",
                sigma.as_f64()
            )));
        }

        Ok(Self { mu, sigma })
    }
}

impl HasDistributionFamily for LogNormal {
    type Family = LognormalFamily;
}

impl Distribution for LogNormal {
    type Value = TrackedValue;
    type Params = LogNormalParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let mu = self.mu.as_f64();
        let sigma = self.sigma.as_f64();
        let normal = aleator_distributions::sampling::ziggurat_normal(rng);
        let sample = (mu + sigma * normal).exp();
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.mu.is_immediate() && self.sigma.is_immediate() {
            let x = value.as_f64();
            let mu = self.mu.as_f64();
            let sigma = self.sigma.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_x = x.ln();
            let z = (log_x - mu) / sigma;
            let log_prob = -log_x - 0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z;
            TrackedValue::immediate(log_prob)
        } else {
            let log_x = value.unary_op(&crate::infrastructure::ir::Expr::Log);
            let z = (log_x - self.mu) / self.sigma;
            let z_squared = z * z;
            let log_2pi = TrackedValue::immediate((2.0 * PI).ln());
            let log_sigma = self.sigma.unary_op(&crate::infrastructure::ir::Expr::Log);

            -log_x - TrackedValue::immediate(0.5) * log_2pi - log_sigma - TrackedValue::immediate(0.5) * z_squared
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(mu), TrackedValueImpl::Immediate(sigma)) = (self.mu.0, self.sigma.0) {
            let parameters = LogNormalParams::try_new(mu, sigma)?;
            Ok(DistributionInfo {
                type_name: "LogNormal",
                parameters,
                type_id: Some(type_ids::LOGNORMAL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "LogNormal"
    }
}

pub fn lognormal(mu: impl Into<TrackedValue>, sigma: impl Into<TrackedValue>) -> LogNormal {
    LogNormal::new(mu, sigma)
}
