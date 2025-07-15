//! Core types for model definition.

use crate::backend::ComputationBackend;
use std::collections::HashMap;

/// Trait for probabilistic models.
pub trait Model {
    /// The type of parameters in this model.
    type Params;

    /// Get the names of all parameters in this model.
    fn param_names(&self) -> Vec<&str>;

    /// Validate the model structure.
    fn validate(&self) -> Result<(), super::ModelError>;
}

/// A model parameter with metadata.
#[derive(Debug, Clone)]
pub struct ModelParam<B: ComputationBackend = crate::backend::SimpleBackend> {
    /// Parameter name.
    pub name: String,
    /// Prior distribution specification.
    pub prior: String,
    /// Current value (if sampled).
    pub value: Option<B::Scalar>,
}

impl<B: ComputationBackend> ModelParam<B> {
    /// Create a new parameter.
    pub fn new(name: impl Into<String>, prior: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            prior: prior.into(),
            value: None,
        }
    }

    /// Set the parameter value.
    pub fn with_value(mut self, value: B::Scalar) -> Self {
        self.value = Some(value);
        self
    }
}

/// Plate notation for repeated sampling.
#[derive(Debug, Clone)]
pub struct Plate {
    /// Plate name.
    pub name: String,
    /// Size of the plate.
    pub size: usize,
    /// Variables within this plate.
    pub variables: Vec<String>,
}

impl Plate {
    /// Create a new plate.
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        Self {
            name: name.into(),
            size,
            variables: Vec::new(),
        }
    }

    /// Add a variable to this plate.
    pub fn add_variable(&mut self, var: impl Into<String>) {
        self.variables.push(var.into());
    }
}

/// A dynamic model that can be built at runtime.
#[derive(Debug)]
pub struct DynamicModel<B: ComputationBackend = crate::backend::SimpleBackend> {
    /// Model parameters.
    pub params: HashMap<String, ModelParam<B>>,
    /// Plates (for repeated sampling).
    pub plates: HashMap<String, Plate>,
    /// Data fields.
    pub data: HashMap<String, Vec<B::Scalar>>,
    /// Observations.
    pub observations: HashMap<String, B::Scalar>,
}

impl<B: ComputationBackend> Default for DynamicModel<B> {
    fn default() -> Self {
        Self {
            params: HashMap::new(),
            plates: HashMap::new(),
            data: HashMap::new(),
            observations: HashMap::new(),
        }
    }
}

impl<B: ComputationBackend> Model for DynamicModel<B> {
    type Params = HashMap<String, B::Scalar>;

    fn param_names(&self) -> Vec<&str> {
        self.params.keys().map(|s| s.as_str()).collect()
    }

    fn validate(&self) -> Result<(), super::ModelError> {
        // Ensure all parameters have valid priors
        for (name, param) in &self.params {
            if param.prior.is_empty() {
                return Err(super::ModelError::InvalidModel(format!(
                    "Parameter '{}' has no prior distribution",
                    name
                )));
            }
        }

        // Ensure plates reference valid data
        for (plate_name, plate) in &self.plates {
            if plate.size == 0 {
                return Err(super::ModelError::InvalidModel(format!(
                    "Plate '{}' has size 0",
                    plate_name
                )));
            }
        }

        Ok(())
    }
}
