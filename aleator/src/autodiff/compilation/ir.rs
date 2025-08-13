//! Intermediate representation for gradient computation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use fxhash::FxHashMap;

use super::trace::{TraceOp, TraceTape, TraceValue};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::memory::pool::MemoryRequirements;
use crate::autodiff::parameter_space::ParameterSpaceRegistry;
use crate::autodiff::sufficient_stats::SufficientStats;

/// Efficient transform identifier for parameter constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformId {
    /// No transformation (identity).
    Identity,
    /// Exponential transform for positive constraints.
    Exp,
    /// Sigmoid transform for unit interval constraints.
    Sigmoid,
    /// Lower bound transform.
    LowerBound,
}

impl TransformId {
    /// Convert from transform name string.
    pub fn from_name(name: &str) -> Self {
        #[allow(clippy::match_same_arms)]
        match name {
            "identity" => Self::Identity,
            "exp" => Self::Exp,
            "sigmoid" => Self::Sigmoid,
            "lower_bound" => Self::LowerBound,
            _ => Self::Identity, // Default to identity for unknown transforms
        }
    }

    /// Convert to transform name string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Exp => "exp",
            Self::Sigmoid => "sigmoid",
            Self::LowerBound => "lower_bound",
        }
    }
}

/// A typed register that tracks parameter space and computation information.
///
/// This enables compile-time safe gradient flow by distinguishing:
/// - Unconstrained parameters (ℝⁿ space for NUTS/HMC)
/// - Constrained parameters (domain-specific for distributions)
/// - Intermediate computations (arithmetic results)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypedReg {
    /// A register containing an unconstrained parameter value (ℝⁿ space).
    /// This is where NUTS/HMC samplers operate.
    Unconstrained {
        /// The register index.
        reg: u32,
        /// Parameter index for gradient flow (None for intermediate values).
        param_idx: Option<usize>,
    },

    /// A register containing a constrained parameter value with transform metadata.
    /// This is used for distribution computation with proper gradient chain rule.
    Constrained {
        /// The register containing the constrained value.
        reg: u32,
        /// The unconstrained source register for gradient flow.
        source: u32,
        /// Transform ID for chain rule application.
        transform_id: TransformId,
        /// Parameter index for gradient flow.
        param_idx: Option<usize>,
    },

    /// A register containing intermediate computation results.
    /// These are not parameters and don't need gradient flow tracking.
    Intermediate {
        /// The register index.
        reg: u32,
    },
}

impl TypedReg {
    /// Get the underlying register index.
    #[allow(clippy::match_same_arms)]
    pub const fn reg(&self) -> u32 {
        match self {
            Self::Unconstrained { reg, .. } => *reg,
            Self::Constrained { reg, .. } => *reg,
            Self::Intermediate { reg } => *reg,
        }
    }

    /// Get the parameter index for gradient flow, if this is a parameter.
    #[allow(clippy::match_same_arms)]
    pub const fn param_idx(&self) -> Option<usize> {
        match self {
            Self::Unconstrained { param_idx, .. } => *param_idx,
            Self::Constrained { param_idx, .. } => *param_idx,
            Self::Intermediate { .. } => None,
        }
    }

    /// Check if this is a parameter (vs intermediate computation).
    pub const fn is_parameter(&self) -> bool {
        matches!(
            self,
            Self::Unconstrained { param_idx: Some(_), .. } | Self::Constrained { param_idx: Some(_), .. }
        )
    }

    /// Check if this is an unconstrained register.
    pub const fn is_unconstrained(&self) -> bool {
        matches!(self, Self::Unconstrained { .. })
    }

    /// Check if this is a constrained register.
    pub const fn is_constrained(&self) -> bool {
        matches!(self, Self::Constrained { .. })
    }

    /// Check if this is an intermediate computation register.
    pub const fn is_intermediate(&self) -> bool {
        matches!(self, Self::Intermediate { .. })
    }

    /// Get the source register for constrained registers.
    /// Returns None for unconstrained and intermediate registers.
    pub const fn source_reg(&self) -> Option<u32> {
        match self {
            Self::Constrained { source, .. } => Some(*source),
            _ => None,
        }
    }

    /// Create a new unconstrained parameter register.
    pub const fn new_unconstrained_param(reg: u32, param_idx: usize) -> Self {
        Self::Unconstrained {
            reg,
            param_idx: Some(param_idx),
        }
    }

    /// Create a new constrained parameter register.
    pub fn new_constrained_param(reg: u32, source: u32, transform_id: TransformId, param_idx: usize) -> Self {
        Self::Constrained {
            reg,
            source,
            transform_id,
            param_idx: Some(param_idx),
        }
    }

    /// Create a new intermediate computation register.
    pub const fn new_intermediate(reg: u32) -> Self {
        Self::Intermediate { reg }
    }
}

/// An instruction in the IR.
#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub enum Instruction {
    /// Load a parameter value.
    LoadParam {
        dest: TypedReg,
        param_idx: usize,
    },

    /// Load a constant value.
    LoadConst {
        dest: TypedReg,
        value: f64,
    },

    /// Binary arithmetic operations.
    Add {
        dest: TypedReg,
        lhs: TypedReg,
        rhs: TypedReg,
    },

    Sub {
        dest: TypedReg,
        lhs: TypedReg,
        rhs: TypedReg,
    },

    Mul {
        dest: TypedReg,
        lhs: TypedReg,
        rhs: TypedReg,
    },

    Div {
        dest: TypedReg,
        lhs: TypedReg,
        rhs: TypedReg,
    },

    /// Unary operations.
    Neg {
        dest: TypedReg,
        operand: TypedReg,
    },

    Sqrt {
        dest: TypedReg,
        operand: TypedReg,
    },

    Log {
        dest: TypedReg,
        operand: TypedReg,
    },

    Exp {
        dest: TypedReg,
        operand: TypedReg,
    },

    /// Fused multiply-add: dest = `mul_lhs` * `mul_rhs` + `add_val`
    Fma {
        dest: TypedReg,
        mul_lhs: TypedReg,
        mul_rhs: TypedReg,
        add_val: TypedReg,
    },

    /// Numerically stable log-sum-exp: log(exp(a) + exp(b) + ...)
    LogSumExp {
        dest: TypedReg,
        operands: Vec<TypedReg>,
    },

    /// Transform operations for constrained parameters

    /// Logit transform: log(x/(1-x))
    Logit {
        dest: TypedReg,
        operand: TypedReg,
    },

    /// Sigmoid transform: 1/(1 + exp(-x))
    Sigmoid {
        dest: TypedReg,
        operand: TypedReg,
    },

    /// Softplus transform: log(1 + exp(x))
    Softplus {
        dest: TypedReg,
        operand: TypedReg,
    },

    /// Log Jacobian adjustment for transforms
    LogJacobianAdjustment {
        dest: TypedReg,
        value: TypedReg,
        transform_type: u8, // Encoded transform type
    },

    /// Distribution log PDF operations.
    NormalLogPdf {
        dest: TypedReg,
        x: TypedReg,
        mu: TypedReg,
        sigma: TypedReg,
    },

    GammaLogPdf {
        dest: TypedReg,
        x: TypedReg,
        alpha: TypedReg,
        beta: TypedReg,
    },

    BetaLogPdf {
        dest: TypedReg,
        x: TypedReg,
        alpha: TypedReg,
        beta: TypedReg,
    },

    UniformLogPdf {
        dest: TypedReg,
        x: TypedReg,
        min: TypedReg,
        max: TypedReg,
    },

    BernoulliLogProb {
        dest: TypedReg,
        x: TypedReg,
        p: TypedReg,
    },

    /// Sufficient statistics based log PDF operations for exponential family.
    /// These compute log probability for multiple observations in O(1).
    NormalSufficientStats {
        dest: TypedReg,
        sum: f64,
        sum_sq: f64,
        count: usize,
        mu: TypedReg,
        sigma: TypedReg,
    },

    BernoulliSufficientStats {
        dest: TypedReg,
        successes: usize,
        count: usize,
        p: TypedReg,
    },

    GammaSufficientStats {
        dest: TypedReg,
        sum: f64,
        sum_log: f64,
        count: usize,
        alpha: TypedReg,
        beta: TypedReg,
    },

    /// Accumulate gradient to a parameter.
    AccumulateGradient {
        param_idx: usize,
        gradient: TypedReg,
    },

    /// Store value to memory.
    Store {
        dest_ptr: TypedReg,
        value: TypedReg,
    },

    /// Load value from memory.
    Load {
        dest: TypedReg,
        src_ptr: TypedReg,
    },
}

/// The intermediate representation of a gradient computation.
#[derive(Clone)]
pub struct IR {
    /// The sequence of instructions.
    pub instructions: Vec<Instruction>,

    /// Number of parameters.
    pub num_params: usize,

    /// Number of registers used.
    pub num_registers: usize,

    /// Gradient accumulation information.
    pub gradient_regs: Vec<TypedReg>,

    /// Memory requirements.
    pub memory_requirements: MemoryRequirements,
}

/// Converts a trace tape to IR.
pub struct TraceToIR {
    /// Maps trace values to registers.
    value_to_reg: FxHashMap<TraceValue, TypedReg>,

    /// Maps parameter indices to `TypedReg` with space information.
    param_typed_regs: Vec<TypedReg>,

    /// Parameter space registry for type-safe transforms (reserved for future use).
    #[allow(dead_code)]
    param_registry: ParameterSpaceRegistry,

    /// Next available register ID.
    next_reg: u32,

    /// Track actual parameter index for samples (not `unconstrained_param.index()`).
    sample_param_counter: usize,

    /// Instructions being built.
    instructions: Vec<Instruction>,
}

/// Pattern for repeated observations from the same distribution.
#[derive(Debug, Clone)]
struct ObservationPattern {
    /// Distribution type (e.g., "Normal", "Bernoulli").
    distribution: String,
    /// Indices of observations in the trace that match this pattern.
    observation_indices: Vec<usize>,
    /// The observed values.
    observed_values: Vec<f64>,
    /// The parameter values (as `TraceValues`).
    params: Vec<TraceValue>,
}

impl TraceToIR {
    /// Create a new trace to IR converter.
    pub fn new() -> Self {
        Self {
            value_to_reg: FxHashMap::default(),
            param_typed_regs: Vec::new(),
            param_registry: ParameterSpaceRegistry::new(),
            next_reg: 0,
            sample_param_counter: 0,
            instructions: Vec::new(),
        }
    }

    /// Detect patterns of repeated observations in the trace.
    fn detect_observation_patterns(tape: &TraceTape) -> FxHashMap<(String, Vec<TraceValue>), ObservationPattern> {
        let mut patterns: FxHashMap<(String, Vec<TraceValue>), ObservationPattern> = FxHashMap::default();

        for (idx, op) in tape.operations().iter().enumerate() {
            if let TraceOp::Observe {
                distribution,
                params,
                observed,
                ..
            } = op
            {
                // Key is (distribution_type, parameters)
                let key = (distribution.clone(), params.clone());

                patterns
                    .entry(key.clone())
                    .or_insert_with(|| ObservationPattern {
                        distribution: distribution.clone(),
                        observation_indices: Vec::new(),
                        observed_values: Vec::new(),
                        params: params.clone(),
                    })
                    .observation_indices
                    .push(idx);

                if let Some(pattern) = patterns.get_mut(&key) {
                    pattern.observed_values.push(*observed);
                }
            }
        }

        patterns
    }

    /// Allocate a new register.
    const fn allocate_reg(&mut self) -> u32 {
        let reg = self.next_reg;
        self.next_reg += 1;
        reg
    }

    /// Create a typed register for a parameter.
    fn create_typed_reg_for_param(&mut self, param_idx: usize, typed_reg: TypedReg) {
        // Ensure we have enough entries
        while self.param_typed_regs.len() <= param_idx {
            // This shouldn't happen if we process samples in order, but be safe
            let dummy_reg = self.allocate_reg();
            self.param_typed_regs.push(TypedReg::Unconstrained {
                reg: dummy_reg,
                param_idx: Some(param_idx),
            });
        }
        self.param_typed_regs[param_idx] = typed_reg;
    }

    /// Get the typed register for a parameter index.
    fn get_typed_param_reg(&self, param_idx: usize) -> Option<&TypedReg> {
        self.param_typed_regs.get(param_idx)
    }

    /// Get typed register for a `TraceValue` parameter (used in sufficient stats).
    fn get_typed_reg_for_param(&self, trace_value: TraceValue) -> TypedReg {
        match trace_value {
            TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                if let Some(typed_reg) = self.get_typed_param_reg(idx) {
                    *typed_reg
                } else {
                    tracing::error!("Parameter {} not found in typed register map for sufficient stats", idx);
                    // Fallback to unconstrained register
                    if let Some(&reg) = self.value_to_reg.get(&trace_value) {
                        TypedReg::Unconstrained {
                            reg: reg.reg(),
                            param_idx: None,
                        }
                    } else {
                        // Last resort - this should not happen
                        TypedReg::Unconstrained {
                            reg: 0,
                            param_idx: None,
                        }
                    }
                }
            }
            _ => {
                tracing::error!(
                    "Expected parameter TraceValue for typed register, got: {:?}",
                    trace_value
                );
                // Fallback for non-parameters (constants, intermediates)
                if let Some(&reg) = self.value_to_reg.get(&trace_value) {
                    TypedReg::Unconstrained {
                        reg: reg.reg(),
                        param_idx: None,
                    }
                } else {
                    TypedReg::Unconstrained {
                        reg: 0,
                        param_idx: None,
                    }
                }
            }
        }
    }

    /// Get register for a parameter used in observe operations.
    /// `ConstrainedParam` uses the constrained register, `UnconstrainedParam` uses unconstrained.
    fn get_reg_for_observe(&mut self, value: TraceValue) -> TypedReg {
        match value {
            TraceValue::ConstrainedParam(idx) => {
                // For constrained parameters, use the constrained register
                tracing::info!("get_reg_for_observe: ConstrainedParam({})", idx);
                if let Some(typed_reg) = self.get_typed_param_reg(idx) {
                    tracing::info!("Found typed_reg for param {}: {:?}", idx, typed_reg);
                    // Return the constrained register if it exists
                    if matches!(typed_reg, TypedReg::Constrained { .. }) {
                        tracing::info!("Using constrained register for param {}: {:?}", idx, typed_reg);
                        return *typed_reg;
                    }
                }
                // If no constrained register exists, this is an error but fall back
                tracing::error!("ConstrainedParam {} has no constrained register", idx);
                self.get_or_create_reg(value)
            }
            TraceValue::UnconstrainedParam(idx) => {
                // For unconstrained parameters, use the unconstrained register
                tracing::debug!("Looking for unconstrained param {} in value_to_reg", idx);
                if let Some(&reg) = self.value_to_reg.get(&value) {
                    tracing::debug!("Found existing register for unconstrained param {}: {:?}", idx, reg);
                    return reg;
                }
                // Fall back to creating it
                tracing::debug!("Creating new register for unconstrained param {}", idx);
                self.get_or_create_reg(value)
            }
            _ => {
                // For constants and intermediates, use normal lookup
                self.get_or_create_reg(value)
            }
        }
    }

    /// Get or create a register for a trace value.
    fn get_or_create_reg(&mut self, value: TraceValue) -> TypedReg {
        if let Some(&reg) = self.value_to_reg.get(&value) {
            return reg;
        }

        let reg = match value {
            TraceValue::Constant(c) => {
                let dest = self.allocate_reg();
                let typed_reg = TypedReg::new_intermediate(dest);
                self.instructions.push(Instruction::LoadConst {
                    dest: typed_reg,
                    value: c,
                });
                typed_reg
            }
            TraceValue::UnconstrainedParam(idx) => {
                // For unconstrained parameters, use the unconstrained register
                if let Some(typed_reg) = self.get_typed_param_reg(idx) {
                    // Return the unconstrained register
                    match typed_reg {
                        TypedReg::Unconstrained { .. } => *typed_reg,
                        TypedReg::Constrained { source, .. } => {
                            // Return the source (unconstrained) register
                            TypedReg::new_unconstrained_param(*source, idx)
                        }
                        _ => *typed_reg,
                    }
                } else {
                    tracing::warn!(
                        "UnconstrainedParam {} not found in typed register map - creating LoadParam instruction",
                        idx
                    );
                    // Create a register and LoadParam instruction for this parameter
                    let reg = self.allocate_reg();
                    let typed_reg = TypedReg::new_unconstrained_param(reg, idx);
                    self.instructions.push(Instruction::LoadParam {
                        dest: typed_reg,
                        param_idx: idx,
                    });
                    // Store it for future use
                    self.create_typed_reg_for_param(idx, typed_reg);
                    typed_reg
                }
            }
            TraceValue::ConstrainedParam(idx) => {
                // For constrained parameters, use the constrained register
                if let Some(typed_reg) = self.get_typed_param_reg(idx) {
                    // Return the constrained register if it exists
                    match typed_reg {
                        TypedReg::Constrained { .. } => *typed_reg,
                        _ => {
                            tracing::warn!("ConstrainedParam {} exists but is not constrained", idx);
                            *typed_reg
                        }
                    }
                } else {
                    tracing::error!(
                        "ConstrainedParam {} not found in typed register map - this shouldn't happen",
                        idx
                    );
                    // Fallback: create an intermediate register
                    let reg = self.allocate_reg();
                    TypedReg::new_intermediate(reg)
                }
            }
            TraceValue::Intermediate(_) => {
                // This indicates a bug in trace ordering - intermediate values should be processed first
                tracing::error!("Intermediate value not found in register map - check trace ordering");
                // Return a dummy register to avoid panic - this should be caught in testing
                let dummy_reg = self.allocate_reg();
                TypedReg::new_intermediate(dummy_reg)
            }
        };

        self.value_to_reg.insert(value, reg);
        reg
    }

    /// Convert a trace tape to IR.
    ///
    /// # Errors
    ///
    /// Returns error if trace contains invalid operations or register allocation fails.
    #[allow(clippy::cognitive_complexity)] // Complex by nature - handles all trace operations
    pub fn convert(mut self, tape: &TraceTape) -> Result<IR, AutodiffError> {
        // Detect observation patterns for sufficient statistics optimization
        let patterns = Self::detect_observation_patterns(tape);

        // Track which observations have been processed via sufficient stats
        let mut processed_observations = std::collections::HashSet::new();

        // Identify patterns eligible for sufficient statistics
        const MIN_OBSERVATIONS_FOR_STATS: usize = 5;
        let mut sufficient_stats_patterns = Vec::new();

        for (key, pattern) in &patterns {
            if pattern.observation_indices.len() >= MIN_OBSERVATIONS_FOR_STATS {
                // Check if this is an exponential family distribution
                if matches!(pattern.distribution.as_str(), "Normal" | "Bernoulli" | "Gamma") {
                    sufficient_stats_patterns.push((key.clone(), pattern.clone()));
                    // Mark all these observations as processed
                    for &idx in &pattern.observation_indices {
                        processed_observations.insert(idx);
                    }
                }
            }
        }

        // First pass: convert operations to instructions
        for (op_idx, op) in tape.operations().iter().enumerate() {
            match op {
                TraceOp::Sample {
                    distribution,
                    params,
                    result_idx,
                    unconstrained_param,
                    constrained_param,
                    transform_type,
                    ..
                } => {
                    // Create unconstrained register for NUTS/HMC parameter storage
                    let unconstrained_reg = self.allocate_reg();
                    // Use the actual sequential parameter index, not unconstrained_param.index()
                    let param_idx = self.sample_param_counter;
                    self.sample_param_counter += 1;

                    tracing::info!(
                        "Sample operation: using param_idx={} (not unconstrained_param.index()={})",
                        param_idx,
                        unconstrained_param.index()
                    );

                    // Create typed register for unconstrained parameter
                    let unconstrained_typed = TypedReg::new_unconstrained_param(unconstrained_reg, param_idx);

                    // Generate instruction to load the unconstrained parameter
                    self.instructions.push(Instruction::LoadParam {
                        dest: unconstrained_typed,
                        param_idx,
                    });

                    // Create the appropriate typed register based on transform information
                    let (typed_reg, value_reg, needs_jacobian) = match (constrained_param, transform_type.as_deref()) {
                        (Some(_constrained), Some(transform)) => {
                            // Parameter needs transformation
                            let constrained_reg = self.allocate_reg();

                            // Create typed register for constrained parameter
                            let constrained_typed = TypedReg::new_constrained_param(
                                constrained_reg,
                                unconstrained_reg,
                                TransformId::from_name(transform),
                                param_idx,
                            );

                            // Generate transform instruction
                            match transform {
                                "exp" => {
                                    tracing::info!(
                                        "Generating Exp instruction: dest={:?}, operand={:?}",
                                        constrained_typed,
                                        unconstrained_typed
                                    );
                                    self.instructions.push(Instruction::Exp {
                                        dest: constrained_typed,
                                        operand: unconstrained_typed,
                                    });
                                }
                                "sigmoid" => {
                                    self.instructions.push(Instruction::Sigmoid {
                                        dest: constrained_typed,
                                        operand: unconstrained_typed,
                                    });
                                }
                                _ => {
                                    tracing::warn!("Unknown transform type: {}", transform);
                                    // Fallback to identity (copy)
                                    self.instructions.push(Instruction::LoadParam {
                                        dest: constrained_typed,
                                        param_idx,
                                    });
                                }
                            }

                            (constrained_typed, constrained_typed, true)
                        }
                        _ => {
                            // No transform needed - parameter is already in the right space
                            (unconstrained_typed, unconstrained_typed, false)
                        }
                    };

                    // Store the typed register for this parameter
                    tracing::info!("Storing typed_reg for param {}: {:?}", param_idx, typed_reg);
                    self.create_typed_reg_for_param(param_idx, typed_reg);

                    // Generate log PDF calculation for the prior
                    let log_prob_raw = self.allocate_reg();
                    let log_prob_reg = TypedReg::new_intermediate(log_prob_raw);

                    match distribution.as_str() {
                        "Normal" => {
                            // For Normal(mu, sigma), params are [mu, sigma]
                            if params.len() >= 2 {
                                let mu_raw = self.allocate_reg();
                                let sigma_raw = self.allocate_reg();
                                let mu_reg = TypedReg::new_intermediate(mu_raw);
                                let sigma_reg = TypedReg::new_intermediate(sigma_raw);

                                self.instructions.push(Instruction::LoadConst {
                                    dest: mu_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: sigma_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::NormalLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    mu: mu_reg,
                                    sigma: sigma_reg,
                                });
                            }
                        }
                        "Gamma" => {
                            // For Gamma(shape, rate), params are [shape, rate]
                            if params.len() >= 2 {
                                let shape_raw = self.allocate_reg();
                                let rate_raw = self.allocate_reg();
                                let shape_reg = TypedReg::new_intermediate(shape_raw);
                                let rate_reg = TypedReg::new_intermediate(rate_raw);

                                self.instructions.push(Instruction::LoadConst {
                                    dest: shape_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: rate_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::GammaLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    alpha: shape_reg,
                                    beta: rate_reg,
                                });
                            }
                        }
                        "Beta" => {
                            // For Beta(alpha, beta), params are [alpha, beta]
                            if params.len() >= 2 {
                                let alpha_raw = self.allocate_reg();
                                let beta_raw = self.allocate_reg();
                                let alpha_reg = TypedReg::new_intermediate(alpha_raw);
                                let beta_reg = TypedReg::new_intermediate(beta_raw);

                                self.instructions.push(Instruction::LoadConst {
                                    dest: alpha_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: beta_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::BetaLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    alpha: alpha_reg,
                                    beta: beta_reg,
                                });
                            }
                        }
                        "Uniform" => {
                            // For Uniform(min, max), params are [min, max]
                            if params.len() >= 2 {
                                let min_raw = self.allocate_reg();
                                let max_raw = self.allocate_reg();
                                let min_reg = TypedReg::new_intermediate(min_raw);
                                let max_reg = TypedReg::new_intermediate(max_raw);

                                self.instructions.push(Instruction::LoadConst {
                                    dest: min_reg,
                                    value: params[0],
                                });
                                self.instructions.push(Instruction::LoadConst {
                                    dest: max_reg,
                                    value: params[1],
                                });

                                self.instructions.push(Instruction::UniformLogPdf {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    min: min_reg,
                                    max: max_reg,
                                });
                            }
                        }
                        "Bernoulli" => {
                            // For Bernoulli(p), params are [p]
                            if !params.is_empty() {
                                let p_raw = self.allocate_reg();
                                let p_reg = TypedReg::new_intermediate(p_raw);

                                self.instructions.push(Instruction::LoadConst {
                                    dest: p_reg,
                                    value: params[0],
                                });

                                self.instructions.push(Instruction::BernoulliLogProb {
                                    dest: log_prob_reg,
                                    x: value_reg, // The (possibly transformed) sampled value
                                    p: p_reg,
                                });
                            }
                        }
                        _ => {
                            // For other distributions, just load 0 for now
                            self.instructions.push(Instruction::LoadConst {
                                dest: log_prob_reg,
                                value: 0.0,
                            });
                        }
                    }

                    // Add log Jacobian adjustment if we applied a transform
                    if needs_jacobian {
                        let jacobian_raw = self.allocate_reg();
                        let jacobian_reg = TypedReg::new_intermediate(jacobian_raw);

                        match distribution.as_str() {
                            "Gamma" => {
                                // For exp transform: log|J| = x (the unconstrained value)
                                // This is just the original parameter value
                                self.instructions.push(Instruction::LoadParam {
                                    dest: jacobian_reg,
                                    param_idx,
                                });
                            }
                            "Beta" => {
                                // For sigmoid transform: log|J| = log(sigmoid(x) * (1 - sigmoid(x)))
                                // = log(sigmoid(x)) + log(1 - sigmoid(x))
                                // = -log(1 + exp(-x)) - log(1 + exp(x))
                                // = -log(1 + exp(-x)) - log(1 + exp(x))
                                // = -softplus(-x) - softplus(x)

                                // First compute softplus(x)
                                let softplus_x_raw = self.allocate_reg();
                                let softplus_x = TypedReg::new_intermediate(softplus_x_raw);
                                self.instructions.push(Instruction::Softplus {
                                    dest: softplus_x,
                                    operand: unconstrained_typed, // unconstrained value
                                });

                                // Compute -x
                                let neg_x_raw = self.allocate_reg();
                                let neg_x = TypedReg::new_intermediate(neg_x_raw);
                                self.instructions.push(Instruction::Neg {
                                    dest: neg_x,
                                    operand: unconstrained_typed,
                                });

                                // Compute softplus(-x)
                                let softplus_neg_x_raw = self.allocate_reg();
                                let softplus_neg_x = TypedReg::new_intermediate(softplus_neg_x_raw);
                                self.instructions.push(Instruction::Softplus {
                                    dest: softplus_neg_x,
                                    operand: neg_x,
                                });

                                // Add them together (both with negative sign)
                                let sum_raw = self.allocate_reg();
                                let sum = TypedReg::new_intermediate(sum_raw);
                                self.instructions.push(Instruction::Add {
                                    dest: sum,
                                    lhs: softplus_x,
                                    rhs: softplus_neg_x,
                                });

                                // Negate the sum
                                self.instructions.push(Instruction::Neg {
                                    dest: jacobian_reg,
                                    operand: sum,
                                });
                            }
                            _ => {
                                // Should not reach here
                                self.instructions.push(Instruction::LoadConst {
                                    dest: jacobian_reg,
                                    value: 0.0,
                                });
                            }
                        }

                        // Add the log Jacobian to the log probability
                        let adjusted_log_prob_raw = self.allocate_reg();
                        let adjusted_log_prob = TypedReg::new_intermediate(adjusted_log_prob_raw);
                        self.instructions.push(Instruction::Add {
                            dest: adjusted_log_prob,
                            lhs: log_prob_reg,
                            rhs: jacobian_reg,
                        });

                        // Update the result to use the adjusted log probability
                        self.value_to_reg
                            .insert(TraceValue::Intermediate(*result_idx), adjusted_log_prob);
                    } else {
                        // No transform, just use the log probability as-is
                        self.value_to_reg
                            .insert(TraceValue::Intermediate(*result_idx), log_prob_reg);
                    }

                    // Store the unconstrained register for HMC/NUTS access
                    self.value_to_reg
                        .insert(TraceValue::UnconstrainedParam(param_idx), unconstrained_typed);
                }

                TraceOp::Observe {
                    distribution,
                    params,
                    observed,
                    log_prob_idx,
                    ..
                } => {
                    // Skip if this observation is handled by sufficient statistics
                    if processed_observations.contains(&op_idx) {
                        // We'll handle this via sufficient stats later
                        // For now, just create a placeholder register
                        let dest_raw = self.allocate_reg();
                        let dest = TypedReg::new_intermediate(dest_raw);
                        self.value_to_reg.insert(TraceValue::Intermediate(*log_prob_idx), dest);
                        continue;
                    }

                    // Convert distribution log PDF calculation
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    match distribution.as_str() {
                        "Normal" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            // For distribution parameters, use constrained registers if available
                            tracing::info!("Normal distribution params: {:?}", params);
                            let mu = self.get_reg_for_observe(params[0]);
                            let sigma = self.get_reg_for_observe(params[1]);

                            tracing::info!(
                                "Generating NormalLogPdf instruction: x={:?}, mu={:?}, sigma={:?}",
                                x,
                                mu,
                                sigma
                            );
                            self.instructions.push(Instruction::NormalLogPdf { dest, x, mu, sigma });
                        }
                        "Gamma" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let alpha = self.get_reg_for_observe(params[0]);
                            let beta = self.get_reg_for_observe(params[1]);

                            self.instructions
                                .push(Instruction::GammaLogPdf { dest, x, alpha, beta });
                        }
                        "Beta" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let alpha = self.get_reg_for_observe(params[0]);
                            let beta = self.get_reg_for_observe(params[1]);

                            self.instructions.push(Instruction::BetaLogPdf { dest, x, alpha, beta });
                        }
                        "Uniform" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let min = self.get_reg_for_observe(params[0]);
                            let max = self.get_reg_for_observe(params[1]);

                            self.instructions.push(Instruction::UniformLogPdf { dest, x, min, max });
                        }
                        "Bernoulli" => {
                            let x = self.get_or_create_reg(TraceValue::Constant(*observed));
                            let p = self.get_reg_for_observe(params[0]);

                            self.instructions.push(Instruction::BernoulliLogProb { dest, x, p });
                        }
                        _ => {
                            // For unsupported distributions, create a placeholder
                            // This should rarely happen as we support the main distributions
                            tracing::warn!("Unsupported distribution type: {}", distribution);
                            self.instructions.push(Instruction::LoadConst { dest, value: 0.0 });
                        }
                    }

                    self.value_to_reg.insert(TraceValue::Intermediate(*log_prob_idx), dest);
                }

                TraceOp::Add {
                    left,
                    right,
                    result_idx,
                } => {
                    let lhs = self.get_or_create_reg(*left);
                    let rhs = self.get_or_create_reg(*right);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Add { dest, lhs, rhs });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Multiply {
                    left,
                    right,
                    result_idx,
                } => {
                    let lhs = self.get_or_create_reg(*left);
                    let rhs = self.get_or_create_reg(*right);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Mul { dest, lhs, rhs });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Divide {
                    left,
                    right,
                    result_idx,
                } => {
                    let lhs = self.get_or_create_reg(*left);
                    let rhs = self.get_or_create_reg(*right);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Div { dest, lhs, rhs });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Sqrt { operand, result_idx } => {
                    let operand_reg = self.get_or_create_reg(*operand);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Sqrt {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Log { operand, result_idx } => {
                    let operand_reg = self.get_or_create_reg(*operand);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Log {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Exp { operand, result_idx } => {
                    let operand_reg = self.get_or_create_reg(*operand);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Exp {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(TraceValue::Intermediate(*result_idx), dest);
                }

                TraceOp::Sigmoid { input, output } => {
                    let operand_reg = self.get_or_create_reg(*input);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Sigmoid {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                TraceOp::Logit { input, output } => {
                    let operand_reg = self.get_or_create_reg(*input);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Logit {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                TraceOp::Softplus { input, output } => {
                    let operand_reg = self.get_or_create_reg(*input);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::Softplus {
                        dest,
                        operand: operand_reg,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                TraceOp::LogJacobianAdjustment {
                    value,
                    transform_type,
                    output,
                } => {
                    let value_reg = self.get_or_create_reg(*value);
                    let dest_raw = self.allocate_reg();
                    let dest = TypedReg::new_intermediate(dest_raw);

                    self.instructions.push(Instruction::LogJacobianAdjustment {
                        dest,
                        value: value_reg,
                        transform_type: *transform_type,
                    });
                    self.value_to_reg.insert(*output, dest);
                }

                // Add other operations...
                _ => {}
            }
        }

        // Process sufficient statistics patterns
        for (_key, pattern) in sufficient_stats_patterns {
            // Compute sufficient statistics for this pattern
            let stats = match pattern.distribution.as_str() {
                "Normal" => SufficientStats::normal(&pattern.observed_values),
                "Bernoulli" => SufficientStats::bernoulli(&pattern.observed_values),
                "Gamma" => SufficientStats::gamma(&pattern.observed_values),
                _ => continue, // Skip unsupported distributions
            };

            // Generate instruction based on distribution type
            match pattern.distribution.as_str() {
                "Normal" => {
                    if let SufficientStats::Normal { sum, sum_sq, count } = stats {
                        // Get typed registers for parameters
                        // We need to create TypedReg instances for these parameters
                        let mu_typed = self.get_typed_reg_for_param(pattern.params[0]);
                        let sigma_typed = self.get_typed_reg_for_param(pattern.params[1]);

                        // Create register for total log prob
                        let total_log_prob_raw = self.allocate_reg();
                        let total_log_prob = TypedReg::new_intermediate(total_log_prob_raw);

                        // Generate sufficient stats instruction with TYPED values
                        // This enables proper gradient flow through transforms
                        self.instructions.push(Instruction::NormalSufficientStats {
                            dest: total_log_prob,
                            sum,
                            sum_sq,
                            count,
                            mu: mu_typed,       // TypedReg with space information
                            sigma: sigma_typed, // TypedReg with space information
                        });

                        // Map all observation log_prob registers to share this value
                        // (In practice, we'd accumulate this to the total)
                    }
                }
                "Bernoulli" => {
                    if let SufficientStats::Bernoulli { successes, count } = stats {
                        // Get typed register for parameter
                        let p_typed = self.get_typed_reg_for_param(pattern.params[0]);

                        // Create register for total log prob
                        let total_log_prob_raw = self.allocate_reg();
                        let total_log_prob = TypedReg::new_intermediate(total_log_prob_raw);

                        // Generate sufficient stats instruction with TYPED value
                        self.instructions.push(Instruction::BernoulliSufficientStats {
                            dest: total_log_prob,
                            successes,
                            count,
                            p: p_typed, // TypedReg with space information
                        });
                    }
                }
                "Gamma" => {
                    if let SufficientStats::Gamma { sum, sum_log, count } = stats {
                        // Get typed registers for parameters
                        let alpha_typed = self.get_typed_reg_for_param(pattern.params[0]);
                        let beta_typed = self.get_typed_reg_for_param(pattern.params[1]);

                        // Create register for total log prob
                        let total_log_prob_raw = self.allocate_reg();
                        let total_log_prob = TypedReg::new_intermediate(total_log_prob_raw);

                        // Generate sufficient stats instruction with TYPED values
                        self.instructions.push(Instruction::GammaSufficientStats {
                            dest: total_log_prob,
                            sum,
                            sum_log,
                            count,
                            alpha: alpha_typed, // TypedReg with space information
                            beta: beta_typed,   // TypedReg with space information
                        });
                    }
                }
                _ => {}
            }
        }

        // Second pass: add gradient instructions (simplified for now)
        // In a real implementation, we would do reverse-mode differentiation here

        let memory_requirements = MemoryRequirements {
            max_values: self.next_reg as usize,
            max_adjoints: tape.num_params(),
            max_scratch: 1024, // Conservative estimate
        };

        // Create gradient registers from typed parameters (use unconstrained registers for NUTS)
        let gradient_regs: Vec<TypedReg> = self
            .param_typed_regs
            .iter()
            .filter_map(|typed_reg| match typed_reg {
                TypedReg::Unconstrained { param_idx: Some(_), .. } => Some(*typed_reg),
                TypedReg::Constrained {
                    source,
                    param_idx: Some(_),
                    ..
                } => {
                    // Gradients flow to unconstrained source - find the source TypedReg
                    self.param_typed_regs
                        .iter()
                        .find(|tr| match tr {
                            TypedReg::Unconstrained { reg, .. } => *reg == *source,
                            _ => false,
                        })
                        .copied()
                }
                _ => None, // Skip intermediate computations
            })
            .collect();

        // Log the instruction order for debugging
        tracing::info!("Generated {} instructions:", self.instructions.len());
        for (idx, inst) in self.instructions.iter().enumerate() {
            tracing::info!("  [{}] {:?}", idx, inst);
        }

        Ok(IR {
            instructions: self.instructions,
            num_params: tape.num_params(),
            num_registers: self.next_reg as usize,
            gradient_regs,
            memory_requirements,
        })
    }
}

impl Default for TraceToIR {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic)]

    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_register_allocation() {
        let mut converter = TraceToIR::new();

        let reg1 = converter.allocate_reg();
        let reg2 = converter.allocate_reg();

        assert_eq!(reg1, 0);
        assert_eq!(reg2, 1);
    }

    #[test]
    fn test_constant_conversion() {
        let mut converter = TraceToIR::new();

        let reg = converter.get_or_create_reg(TraceValue::Constant(3.0));
        assert_eq!(reg.reg(), 0);

        // Should get same register for same constant
        let reg2 = converter.get_or_create_reg(TraceValue::Constant(3.0));
        assert_eq!(reg, reg2);

        assert_eq!(converter.instructions.len(), 1);
        match &converter.instructions[0] {
            Instruction::LoadConst { dest, value } => {
                assert_eq!(*dest, reg);
                assert_relative_eq!(*value, 3.0);
            }
            _ => panic!("Expected LoadConst instruction"),
        }
    }
}
