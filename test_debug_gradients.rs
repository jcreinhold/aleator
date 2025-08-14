use aleator::autodiff::GradientContext;
use aleator::autodiff::graph::{Compiler, record_program_with_dimension};
use aleator_core::{Context, ContextError, Program, auto, distributions::normal};

#[derive(Clone)]
struct DebugModel {
    observed_value: f64,
}

impl Program<GradientContext> for DebugModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample mu from standard normal prior
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observe data point from Normal(mu, 1.0)
        ctx.observe(auto(), &normal(mu, 1.0), self.observed_value)?;

        Ok(mu)
    }
}

fn main() {
    let model = DebugModel { observed_value: 1.5 };
    
    // Record program to trace
    let (graph, dimension) = record_program_with_dimension(&model, 0).expect("Failed to record program");

    println!("Graph has {} nodes and {} parameters", graph.num_nodes(), dimension);
    println!("Output nodes: {:?}", graph.output_nodes());
    
    // Print all nodes
    for i in 0..graph.num_nodes() {
        let node_id = aleator::autodiff::graph::node::NodeId(i);
        if let Some(node) = graph.get_node(node_id) {
            println!("Node {}: {:?}", i, node);
        }
    }
    
    // Check topological order
    let order = graph.topological_order().expect("Failed to get topological order");
    println!("Topological order: {:?}", order);

    // Compile the graph
    let mut compiler = Compiler::new();
    let compiled = compiler.compile(&graph).expect("Failed to compile graph");

    // Test gradient at mu=0
    let params = vec![0.0];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("At μ=0.0: log_prob={:.4}, gradient={:.4}", log_prob, gradients[0]);
    
    // Expected calculation:
    // Prior: Normal(0,1) -> log p(μ) = -0.5*μ² -> d/dμ = -μ
    // Likelihood: Normal(μ,1) with obs=1.5 -> log p(1.5|μ) = -0.5*(1.5-μ)² -> d/dμ = (1.5-μ)  
    // Total: d/dμ = -μ + (1.5-μ) = 1.5 - 2*μ
    // At μ=0: d/dμ = 1.5
    println!("Expected gradient at μ=0: 1.5");
    println!("Error: {:.6}", (gradients[0] - 1.5).abs());
}