//! Builder API for dynamic model construction.
//!
//! This module implements a type-state pattern to ensure models are
//! constructed correctly at compile time.

use crate::backend::{ComputationBackend, SimpleBackend};
use crate::distributions::Distribution;
use std::collections::HashMap;
use std::marker::PhantomData;

use super::{ModelError, ModelParam, Plate, Posterior, SamplingConfig};
use super::types::{DynamicModel, Model};

/// Type state: Model needs parameters to be defined.
pub struct NeedsParams;

/// Type state: Model has parameters defined.
pub struct HasParams;

/// Type state: Model is complete and ready to use.
pub struct Complete;

/// Builder for constructing models dynamically.
pub struct ModelBuilder<State, B: ComputationBackend = SimpleBackend> {
    model: DynamicModel<B>,
    config: Option<SamplingConfig>,
    _state: PhantomData<State>,
}

/// Type alias for a new model builder.
pub type NewModel<B = SimpleBackend> = ModelBuilder<NeedsParams, B>;

/// Type alias for a model with parameters.
pub type ConfiguredModel<B = SimpleBackend> = ModelBuilder<HasParams, B>;

/// Type alias for a compiled model.
pub type CompiledModel<B = SimpleBackend> = ModelBuilder<Complete, B>;

/// Extension trait for creating model builders
pub trait ModelBuilderExt {
    /// Create a new model builder.
    fn builder<B: ComputationBackend>() -> ModelBuilder<NeedsParams, B> {
        ModelBuilder::new()
    }
}

/// Implement the extension for a marker type
pub struct Model;

impl ModelBuilderExt for Model {
    fn builder<B: ComputationBackend>() -> ModelBuilder<NeedsParams, B> {
        ModelBuilder::new()
    }
}

impl<B: ComputationBackend> ModelBuilder<NeedsParams, B> {
    /// Create a new model builder.
    pub fn new() -> Self {
        Self {
            model: DynamicModel::default(),
            config: None,
            _state: PhantomData,
        }
    }

    /// Add a parameter to the model.
    pub fn param<D>(mut self, name: impl Into<String>, dist: D) -> ModelBuilder<HasParams, B>
    where
        D: Distribution<B> + 'static + std::fmt::Debug,
    {
        let name = name.into();
        let prior = format!("{:?}", dist); // TODO: Better serialization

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
    pub fn param<D>(mut self, name: impl Into<String>, dist: D) -> Self
    where
        D: Distribution<B> + 'static + std::fmt::Debug,
    {
        let name = name.into();
        let prior = format!("{:?}", dist); // TODO: Better serialization

        self.model.params.insert(name.clone(), ModelParam::new(name, prior));

        self
    }

    /// Add a plate (repeated sampling) to the model.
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
    pub fn data(mut self, name: impl Into<String>, values: Vec<f64>) -> Self {
        let values_b = values.into_iter().map(B::from_f64).collect();
        self.model.data.insert(name.into(), values_b);
        self
    }

    /// Add an observation.
    pub fn observe<D>(mut self, name: impl Into<String>, _dist: D, value: f64) -> Self
    where
        D: Distribution<B> + 'static,
    {
        self.model.observations.insert(name.into(), B::from_f64(value));
        self
    }

    /// Add multiple observations.
    pub fn observe_each<F, D>(self, _data_name: &str, _f: F) -> Self
    where
        F: Fn(usize) -> D,
        D: Distribution<B> + 'static,
    {
        // This would iterate over data and add observations
        // Implementation depends on how we handle dynamic observations
        self
    }

    /// Add a conditional structure.
    pub fn conditional<F>(self, _name: impl Into<String>, _f: F) -> Self
    where
        F: Fn(&mut ConditionBuilder<B>) -> Result<(), ModelError> + 'static,
    {
        // Store conditional logic for execution
        self
    }

    /// Use a sub-model.
    pub fn submodel(self, _name: impl Into<String>, _model: CompiledModel<B>) -> Self {
        // Integrate sub-model parameters and structure
        self
    }

    /// Set the sampling configuration.
    pub fn with_config(mut self, config: SamplingConfig) -> Self {
        self.config = Some(config);
        self
    }

    /// Build the model.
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
    pub fn sample<R: rand::Rng>(&self, rng: &mut R) -> Result<HashMap<String, B::Scalar>, ModelError> {

        let mut samples = HashMap::new();

        // Sample each parameter according to its prior
        for (name, param) in &self.model.params {
            // Parse prior and sample
            // This is simplified - real implementation would parse prior string
            let value = B::from_f64(rng.random::<f64>());
            samples.insert(name.clone(), value);
        }

        Ok(samples)
    }

    /// Run inference on the model.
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
    pub fn validate(&self) -> Result<(), ModelError> {
        self.model.validate()
    }
}

/// Builder for plate (repeated) structures.
pub struct PlateBuilder<'a, B: ComputationBackend = SimpleBackend> {
    plate: &'a mut Plate,
    model: &'a mut DynamicModel<B>,
    index: usize,
}

impl<'a, B: ComputationBackend> PlateBuilder<'a, B> {
    /// Add a parameter within the plate.
    pub fn param<D>(self, name: String, dist: D) -> Self
    where
        D: Distribution<B> + 'static + std::fmt::Debug,
    {
        let param_name = format!("{}[{}]", name, self.index);
        let prior = format!("{:?}", dist);

        self.model
            .params
            .insert(param_name.clone(), ModelParam::new(param_name.clone(), prior));

        self.plate.add_variable(param_name);
        self
    }

    /// Add an observation within the plate.
    pub fn observe<D>(self, name: String, _dist: D, value: B::Scalar) -> Self
    where
        D: Distribution<B> + 'static,
    {
        let obs_name = format!("{}[{}]", name, self.index);
        self.model.observations.insert(obs_name.clone(), value);
        self.plate.add_variable(obs_name);
        self
    }
}

/// Builder for conditional structures.
pub struct ConditionBuilder<'a, B: ComputationBackend = SimpleBackend> {
    model: &'a mut DynamicModel<B>,
}

impl<'a, B: ComputationBackend> ConditionBuilder<'a, B> {
    /// Sample conditionally.
    pub fn sample<D>(&mut self, _name: &str, _dist: D) -> Result<B::Scalar, ModelError>
    where
        D: Distribution<B> + 'static,
    {
        // This would integrate with the executor
        Ok(B::from_f64(0.5)) // Placeholder
    }
}

// Helper functions for ergonomic API
pub mod dsl {
    use super::*;

    /// Create a parameter specification.
    pub fn param<B: ComputationBackend, D: Distribution<B>>(name: impl Into<String>, dist: D) -> (String, D) {
        (name.into(), dist)
    }

    /// Create an observation specification.
    pub fn observe<B: ComputationBackend, D: Distribution<B>>(
        name: impl Into<String>,
        dist: D,
        value: B::Scalar,
    ) -> (String, D, B::Scalar) {
        (name.into(), dist, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributions::*;

    #[test]
    fn test_builder_type_states() {
        // Can't build without parameters
        // let model = Model::builder().build(); // This should not compile

        // Must have at least one parameter
        let model = Model::builder().param("rate", gamma(2.0, 1.0)).build();

        assert!(model.is_ok());
    }

    #[test]
    fn test_builder_with_plate() {
        let model = Model::builder()
            .param("global_rate", gamma(2.0, 1.0))
            .plate("items", 5, |p| p.param("item_rate".to_string(), exponential(0.1)))
            .build();

        assert!(model.is_ok());
    }
}
