use crate::Address;
use crate::Distribution;
use crate::trace::{SampleSite, Trace, TraceError, TraceReplay};
use rand::Rng;
// use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

/// Error type for program execution.
#[derive(Debug, thiserror::Error)]
pub enum ProgramError {
    /// Error in trace operations.
    #[error("Trace error: {0}")]
    Trace(#[from] TraceError),

    /// Error in distribution operations.
    #[error("Distribution error: {0}")]
    Distribution(String),

    /// Program execution error.
    #[error("Execution error: {0}")]
    Execution(String),

    /// Type mismatch error.
    #[error("Type mismatch: expected {expected}, got {actual}")]
    TypeMismatch {
        /// Expected type.
        expected: String,
        /// Actual type.
        actual: String,
    },
}

/// State of the program executor.
#[derive(Debug, Clone)]
pub enum ExecutorState {
    /// Normal forward execution.
    Forward,

    /// Replaying from a trace.
    Replay(TraceReplay<'static>),
}

/// Executes probabilistic programs and manages sampling/conditioning.
///
/// The executor maintains a trace of all random choices made during
/// program execution, enabling inference algorithms to manipulate
/// and replay program runs.
#[derive(Clone)]
pub struct Executor<R: Rng> {
    /// Current execution trace.
    trace: Rc<RefCell<Trace>>,

    /// Random number generator.
    rng: Rc<RefCell<R>>,

    /// Current execution state.
    state: ExecutorState,

    /// Stack of address contexts for hierarchical addressing.
    address_stack: Vec<String>,
}

impl<R: Rng> Executor<R> {
    /// Creates a new executor with the given RNG.
    pub fn new(rng: R) -> Self {
        Self {
            trace: Rc::new(RefCell::new(Trace::new())),
            rng: Rc::new(RefCell::new(rng)),
            state: ExecutorState::Forward,
            address_stack: Vec::new(),
        }
    }

    /// Creates an executor that replays from an existing trace.
    pub fn replay(rng: R, trace: &Trace) -> Self {
        let replay = trace.replay();
        Self {
            trace: Rc::new(RefCell::new(Trace::new())),
            rng: Rc::new(RefCell::new(rng)),
            state: ExecutorState::Replay(unsafe {
                // SAFETY: This is a workaround for the lifetime issue.
                // In practice, the trace should outlive the replay.
                std::mem::transmute::<TraceReplay<'_>, TraceReplay<'_>>(replay)
            }),
            address_stack: Vec::new(),
        }
    }

    /// Samples from a distribution at the given address.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::{Executor, Program};
    /// use aleator::normal;
    /// use rand::rng;
    ///
    /// let mut exec = Executor::new(rng());
    /// let x = exec.sample("x", &normal(0.0, 1.0)).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling operation fails.
    pub fn sample<D>(&mut self, name: &str, dist: &D) -> Result<f64, ProgramError>
    where
        D: Distribution,
    {
        let address = self.make_address(name);

        let (value, log_prob) = match &self.state {
            ExecutorState::Forward => {
                use crate::{ComputationBackend, SimpleBackend};
                let scalar = dist.sample(&mut *self.rng.borrow_mut());
                let value = SimpleBackend::to_f64(scalar);
                let log_prob_scalar = dist.log_prob(scalar);
                let log_prob = SimpleBackend::to_f64(log_prob_scalar);
                (value, log_prob)
            }
            ExecutorState::Replay(replay) => {
                if let Some(site) = replay.get_site(&address) {
                    // Use replay value
                    use crate::{ComputationBackend, SimpleBackend};
                    let scalar_value = SimpleBackend::from_f64(site.value);
                    let log_prob_scalar = dist.log_prob(scalar_value);
                    let log_prob = SimpleBackend::to_f64(log_prob_scalar);
                    (site.value, log_prob)
                } else {
                    // Not in replay trace, sample fresh
                    use crate::{ComputationBackend, SimpleBackend};
                    let scalar = dist.sample(&mut *self.rng.borrow_mut());
                    let value = SimpleBackend::to_f64(scalar);
                    let log_prob_scalar = dist.log_prob(scalar);
                    let log_prob = SimpleBackend::to_f64(log_prob_scalar);
                    (value, log_prob)
                }
            }
        };

        // Record in trace
        // For now, we'll use simple type names for dist_type
        let dist_type = std::any::type_name::<D>().split("::").last().unwrap_or("Unknown");
        let site = SampleSite::new(address, value, log_prob, dist_type, vec![]);

        self.trace.borrow_mut().add_site(site)?;

        Ok(value)
    }

    /// Observes a value from a distribution (conditioning).
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::{Executor, Program};
    /// use aleator::normal;
    /// use rand::rng;
    ///
    /// let mut exec = Executor::new(rng());
    /// exec.observe("obs", &normal(0.0, 1.0), 2.5).unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the observation operation fails.
    pub fn observe<D>(&mut self, name: &str, dist: &D, observed: f64) -> Result<(), ProgramError>
    where
        D: Distribution,
    {
        let address = self.make_address(name);
        
        use crate::{ComputationBackend, SimpleBackend};
        let scalar_value = SimpleBackend::from_f64(observed);
        let log_prob_scalar = dist.log_prob(scalar_value);
        let log_prob = SimpleBackend::to_f64(log_prob_scalar);

        let dist_type = std::any::type_name::<D>().split("::").last().unwrap_or("Unknown");
        let site = SampleSite::observed(address, observed, log_prob, dist_type, vec![]);

        self.trace.borrow_mut().add_site(site)?;

        Ok(())
    }

    /// Enters a new address context.
    ///
    /// This is useful for creating hierarchical addresses in loops or functions.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::{Executor, Program};
    /// use aleator::normal;
    /// use rand::rng;
    ///
    /// let mut exec = Executor::new(rng());
    /// exec.enter_context("loop");
    /// for i in 0..3 {
    ///     exec.enter_context(&i.to_string());
    ///     let x = exec.sample("x", &normal(0.0, 1.0)).unwrap();
    ///     exec.exit_context();
    /// }
    /// exec.exit_context();
    /// ```
    pub fn enter_context(&mut self, name: &str) {
        self.address_stack.push(name.to_string());
    }

    /// Exits the current address context.
    pub fn exit_context(&mut self) {
        self.address_stack.pop();
    }

    /// Gets the current trace.
    #[must_use]
    pub fn trace(&self) -> Trace {
        self.trace.borrow().clone()
    }

    /// Gets the total log probability of the current trace.
    #[must_use]
    pub fn log_prob(&self) -> f64 {
        self.trace.borrow().log_prob()
    }

    /// Creates an address from the current context stack and name.
    fn make_address(&self, name: &str) -> Address {
        if self.address_stack.is_empty() {
            Address::new(name)
        } else {
            #[allow(clippy::indexing_slicing)]
            let mut addr = Address::new(&self.address_stack[0]);
            #[allow(clippy::indexing_slicing)]
            for segment in &self.address_stack[1..] {
                addr = addr.extend(segment);
            }
            addr.extend(name)
        }
    }
}

/// Represents a probabilistic program.
///
/// Programs are functions that use an executor to make random choices
/// and condition on observations.
pub struct Program<T, R: Rng> {
    /// The program function.
    pub run: Box<dyn Fn(&mut Executor<R>) -> Result<T, ProgramError>>,
}

impl<T, R: Rng> Program<T, R> {
    /// Creates a new program from a function.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::program::{Program, Executor};
    /// use aleator::normal;
    /// use rand::{rng, SeedableRng};
    /// use rand::rngs::StdRng;
    ///
    /// let _program: Program<f64, StdRng> = Program::new(|exec: &mut Executor<StdRng>| {
    ///     let x = exec.sample("x", &normal(0.0, 1.0))?;
    ///     let y = exec.sample("y", &normal(x, 1.0))?;
    ///     Ok(x + y)
    /// });
    /// ```
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(&mut Executor<R>) -> Result<T, ProgramError> + 'static,
    {
        Self { run: Box::new(f) }
    }
}

impl<R: Rng> fmt::Debug for Executor<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Executor")
            .field("trace_len", &self.trace.borrow().len())
            .field("state", &self.state)
            .field("address_stack", &self.address_stack)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normal;
    use approx::assert_relative_eq;
    use rand::rng;

    #[test]
    fn test_basic_sampling() {
        let mut exec = Executor::new(rng());
        let x = exec.sample("x", &normal(0.0, 1.0)).unwrap();

        assert!(x.is_finite());
        assert_eq!(exec.trace().len(), 1);
        assert!(exec.trace().contains(&Address::new("x")));
    }

    #[test]
    fn test_observation() {
        let mut exec = Executor::new(rng());
        exec.observe("obs", &normal(0.0, 1.0), 2.5).unwrap();

        let trace = exec.trace();
        assert_eq!(trace.len(), 1);

        let site = trace.get(&Address::new("obs")).unwrap();
        assert!(site.is_observed());
        assert_relative_eq!(site.value, 2.5);
    }

    #[test]
    fn test_hierarchical_addressing() {
        let mut exec = Executor::new(rng());

        exec.enter_context("model");
        let x = exec.sample("x", &normal(0.0, 1.0)).unwrap();

        exec.enter_context("layer");
        let _y = exec.sample("y", &normal(x, 1.0)).unwrap();
        exec.exit_context();

        exec.exit_context();

        let trace = exec.trace();
        assert_eq!(trace.len(), 2);
        assert!(trace.contains(&Address::from("model.x")));
        assert!(trace.contains(&Address::from("model.layer.y")));
    }
}
