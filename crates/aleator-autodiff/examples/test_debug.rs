#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::{
    GradientContext,
    api::Value,
    api::distributions::{gamma, normal},
};
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
    tau_shape: f64,
    tau_rate: f64,
    mu_mean: f64,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Hyperprior on precision
        let tau = ctx.sample("tau", &gamma(self.tau_shape, self.tau_rate))?;

        // Prior on mean given precision
        let std_mu = (Value::immediate(1.0) / tau).sqrt(None);
        let mu = ctx.sample("mu", &normal(Value::immediate(self.mu_mean), std_mu))?;

        // Likelihood
        let std_obs = (Value::immediate(1.0) / tau).sqrt(None);
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mu, std_obs), obs)?;
        }

        Ok(())
    }
}

fn main() {
    // Initialize tracing
    tracing_subscriber::fmt().with_max_level(tracing::Level::TRACE).init();

    let observations = vec![1.0, 1.2, 0.8, 1.1];
    let model = HierarchicalModel {
        observations,
        tau_shape: 2.0,
        tau_rate: 2.0,
        mu_mean: 0.0,
    };

    // Test recording - need to wrap with builder context
    let mut ctx = GradientContext::new_recording();

    // Get the builder pointer - we need unsafe here because Rust can't prove
    // that the builder reference remains valid while we also have a mutable reference to ctx
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    // Run the model with the builder context set
    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    println!("\n=== Building graph ===");
    let graph = ctx.build_graph().unwrap();

    println!("\nGraph info:");
    println!("  Nodes: {}", graph.nodes.len());
    println!("  Parameters: {}", graph.num_parameters);
    let output_count = match &graph.pattern {
        aleator_autodiff::compiler::shared::ir::ComputationPattern::DirectOutput { .. } => 1,
        aleator_autodiff::compiler::shared::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            log_pdf_terms.len()
        }
    };
    println!("  Outputs: {output_count}");

    println!("\nNodes:");
    for (id, node) in &graph.nodes {
        println!("  {id:?}: {node:?}");
    }

    println!("\nPattern: {:?}", graph.pattern);

    println!("\n=== Validating graph ===");
    match graph.validate() {
        Ok(()) => println!("Graph validation successful!"),
        Err(e) => println!("Graph validation failed: {e}"),
    }
}
