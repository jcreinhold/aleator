//! Builder API for dynamic model construction.
//!
//! This module implements a type-state pattern to ensure models are
//! constructed correctly at compile time.

use crate::backend::{ComputationBackend, NativeBackend};
use crate::distributions::Distribution;
use std::collections::HashMap;
use std::marker::PhantomData;

use super::types::{DynamicModel, ProbabilisticModel};
use super::{ModelError, ModelParam, Plate, Posterior, SamplingConfig};

/// Type state: Model needs parameters to be defined.
#[derive(Debug)]
pub struct NeedsParams;

/// Type state: Model has parameters defined.
#[derive(Debug)]
pub struct HasParams;

/// Type state: Model is complete and ready to use.
#[derive(Debug)]
pub struct Complete;

/// Builder for constructing models dynamically.
#[derive(Debug)]
pub struct ModelBuilder<State, B: ComputationBackend = NativeBackend> {
    model: DynamicModel<B>,
    config: Option<SamplingConfig>,
    _state: PhantomData<State>,
}

/// Type alias for a compiled model.
pub type CompiledModel<B = NativeBackend> = ModelBuilder<Complete, B>;

/// Extension trait for creating model builders
pub trait ModelBuilderExt {
    /// Create a new model builder.
    fn builder<B: ComputationBackend>() -> ModelBuilder<NeedsParams, B> {
        ModelBuilder::new()
    }
}

/// Factory for creating model builders.
pub struct ModelFactory;

impl ModelBuilderExt for ModelFactory {
    fn builder<B: ComputationBackend>() -> ModelBuilder<NeedsParams, B> {
        ModelBuilder::new()
    }
}

impl<B: ComputationBackend> Default for ModelBuilder<NeedsParams, B> {
    fn default() -> Self {
        Self {
            model: DynamicModel::default(),
            config: None,
            _state: PhantomData,
        }
    }
}

impl<B: ComputationBackend> ModelBuilder<NeedsParams, B> {
    /// Create a new model builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a parameter to the model.
    #[allow(clippy::needless_pass_by_value)] // We consume dist for Debug formatting
    pub fn param<D>(mut self, name: impl Into<String>, dist: D) -> ModelBuilder<HasParams, B>
    where
        D: Distribution<B> + 'static + std::fmt::Debug,
    {
        let name = name.into();
        let prior = format!("{dist:?}"); // TODO: Better serialization

        self.model.params.insert(name.clone(), ModelParam::new(name, prior));

        ModelBuilder {
            model: self.model,
            config: self.config,
            _state: PhantomData,
        }
    }
}

impl<B: ComputationBackend> ModelBuilder<HasParams, B> {
    /// Add another parameter to the model.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)] // We consume dist for Debug formatting
    pub fn param<D>(mut self, name: impl Into<String>, dist: D) -> Self
    where
        D: Distribution<B> + 'static + std::fmt::Debug,
    {
        let name = name.into();
        let prior = format!("{dist:?}"); // TODO: Better serialization

        self.model.params.insert(name.clone(), ModelParam::new(name, prior));

        self
    }

    /// Add a plate (repeated sampling) to the model.
    #[must_use]
    pub fn plate<F>(mut self, name: impl Into<String>, size: usize, f: F) -> Self
    where
        F: FnOnce(PlateBuilder<B>) -> PlateBuilder<B>,
    {
        let plate_name = name.into();
        let mut plate = Plate::new(plate_name.clone(), size);

        // Create plate builder and apply function
        let plate_builder = PlateBuilder {
            plate: &mut plate,
            model: &mut self.model,
            index: 0,
        };

        f(plate_builder);

        self.model.plates.insert(plate_name, plate);
        self
    }

    /// Add data to the model.
    #[must_use]
    pub fn data(mut self, name: impl Into<String>, values: Vec<f64>) -> Self {
        let values_b = values.into_iter().map(B::from_f64).collect();
        self.model.data.insert(name.into(), values_b);
        self
    }

    /// Add an observation.
    #[must_use]
    pub fn observe<D>(mut self, name: impl Into<String>, _dist: D, value: f64) -> Self
    where
        D: Distribution<B> + 'static,
    {
        self.model.observations.insert(name.into(), B::from_f64(value));
        self
    }

    /// Add multiple observations.
    #[must_use]
    pub fn observe_each<F, D>(self, _data_name: &str, _f: F) -> Self
    where
        F: Fn(usize) -> D,
        D: Distribution<B> + 'static,
    {
        // This would iterate over data and add observations
        // Implementation depends on how we handle dynamic observations
        self
    }

    /// Use a sub-model.
    #[must_use]
    pub fn submodel(self, _name: impl Into<String>, _model: CompiledModel<B>) -> Self {
        // Integrate sub-model parameters and structure
        self
    }

    /// Set the sampling configuration.
    #[must_use]
    pub const fn with_config(mut self, config: SamplingConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// Build the model.
    ///
    /// # Errors
    ///
    /// Returns an error if the model structure is invalid.
    pub fn build(self) -> Result<CompiledModel<B>, ModelError> {
        // Validate model structure
        self.model.validate()?;

        Ok(ModelBuilder {
            model: self.model,
            config: self.config,
            _state: PhantomData,
        })
    }
}

impl<B: ComputationBackend> CompiledModel<B> {
    /// Sample from the model.
    ///
    /// # Errors
    ///
    /// Returns an error if sampling fails.
    pub fn sample<R: rand::Rng>(&self, rng: &mut R) -> Result<HashMap<String, B::Scalar>, ModelError> {
        let mut samples = HashMap::new();

        // Sample each parameter according to its prior
        for name in self.model.params.keys() {
            // Parse prior and sample
            // This is simplified - real implementation would parse prior string
            let value = B::from_f64(rng.random::<f64>());
            samples.insert(name.clone(), value);
        }

        Ok(samples)
    }

    /// Run inference on the model.
    ///
    /// # Errors
    ///
    /// Returns an error if inference fails.
    pub fn infer(self) -> Result<Posterior<DynamicModel<B>>, ModelError> {
        let config = self.config.unwrap_or_default();

        // Run inference algorithm
        // This would use the existing inference infrastructure

        // Placeholder implementation
        let samples = vec![HashMap::new(); config.num_samples];
        let log_probs = vec![0.0; config.num_samples];

        Ok(Posterior {
            model: self.model,
            samples,
            config,
            log_probs,
        })
    }

    /// Validate the model structure.
    ///
    /// # Errors
    ///
    /// Returns an error if the model structure is invalid.
    pub fn validate(&self) -> Result<(), ModelError> {
        self.model.validate()
    }
}

/// Builder for plate (repeated) structures.
pub struct PlateBuilder<'a, B: ComputationBackend = NativeBackend> {
    plate: &'a mut Plate,
    model: &'a mut DynamicModel<B>,
    index: usize,
}

impl<B: ComputationBackend> PlateBuilder<'_, B> {
    /// Add a parameter within the plate.
    #[must_use]
    #[allow(clippy::needless_pass_by_value)] // We consume dist for Debug formatting
    pub fn param<D>(self, name: String, dist: D) -> Self
    where
        D: Distribution<B> + 'static + std::fmt::Debug,
    {
        let param_name = format!("{name}[{}]", self.index);
        let prior = format!("{dist:?}");

        self.model
            .params
            .insert(param_name.clone(), ModelParam::new(param_name.clone(), prior));

        self.plate.add_variable(param_name);
        self
    }

    /// Add an observation within the plate.
    #[must_use]
    pub fn observe<D>(self, name: &str, _dist: D, value: B::Scalar) -> Self
    where
        D: Distribution<B> + 'static,
    {
        let obs_name = format!("{name}[{}]", self.index);
        self.model.observations.insert(obs_name.clone(), value);
        self.plate.add_variable(obs_name);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributions::*;

    #[test]
    fn test_builder_type_states() {
        // Can't build without parameters
        // let model = ModelFactory::builder().build(); // This should not compile

        // Must have at least one parameter
        let model = ModelFactory::builder().param("rate", gamma(2.0, 1.0)).build();

        assert!(model.is_ok());
    }

    #[test]
    fn test_builder_with_plate() {
        let model = ModelFactory::builder()
            .param("global_rate", gamma(2.0, 1.0))
            .plate("items", 5, |p| p.param("item_rate".to_string(), exponential(0.1)))
            .build();

        assert!(model.is_ok());
    }
}
