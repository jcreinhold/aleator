#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_nuts::{NutsConfig, integration::NUTSAutodiffAdapter};

// Simple Gaussian model
#[derive(Clone)]
struct GaussianModel {
    observations: Vec<f64>,
    prior_mean: f64,
    prior_std: f64,
    likelihood_std: f64,
}

impl Program<GradientContext> for GaussianModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior on mean
        let mu = ctx.sample("mu", &normal(self.prior_mean, self.prior_std))?;

        // Likelihood
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mu, self.likelihood_std), obs)?;
        }

        Ok(())
    }
}

fn sample_mean(samples: &[f64]) -> f64 {
    samples.iter().sum::<f64>() / samples.len() as f64
}

fn sample_std(samples: &[f64]) -> f64 {
    let mean = sample_mean(samples);
    let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (samples.len() - 1) as f64;
    var.sqrt()
}

fn main() {
    println!("=== Testing Initial Position Effects ===\n");

    // Same setup as failing test
    let observations = vec![1.0, 1.5, 2.0, 2.5, 3.0];
    let prior_mean = 0.0;
    let prior_std = 2.0;
    let likelihood_std = 1.0;

    // Analytical posterior
    let n = observations.len() as f64;
    let x_bar = sample_mean(&observations);
    let prior_var = prior_std * prior_std;
    let likelihood_var = likelihood_std * likelihood_std;

    let posterior_var = 1.0 / (1.0 / prior_var + n / likelihood_var);
    let posterior_mean = posterior_var * (prior_mean / prior_var + n * x_bar / likelihood_var);
    let posterior_std = posterior_var.sqrt();

    println!("Analytical posterior: N({posterior_mean:.4}, {posterior_std:.4}²)\n");

    let model = GaussianModel {
        observations,
        prior_mean,
        prior_std,
        likelihood_std,
    };

    // Test different initial positions
    let initial_positions = vec![-2.0, -1.0, 0.0, 1.0, 1.9048, 2.0, 3.0];

    println!("Testing different initial positions:");
    println!(
        "{:^12} | {:^12} | {:^12} | {:^12}",
        "Initial", "Final Mean", "Final Std", "Accept Rate"
    );
    println!("{}", "-".repeat(56));

    for init_pos in initial_positions {
        let adapter = NUTSAutodiffAdapter::new(model.clone(), 1);
        let config = NutsConfig::default().with_warmup(1000).with_samples(2000).with_seed(42);

        let initial = ParameterVector::from_slice(&[init_pos]);

        let results = adapter
            .sample(initial, 1000, 2000, config)
            .expect("NUTS sampling failed");

        let samples: Vec<f64> = results.samples().iter().map(|v| v[0]).collect();
        let empirical_mean = sample_mean(&samples);
        let empirical_std = sample_std(&samples);
        let accept_rate = results.diagnostics().mean_accept_stat;

        println!(
            "{:12.4} | {:12.4} | {:12.4} | {:12.2}%",
            init_pos,
            empirical_mean,
            empirical_std,
            accept_rate * 100.0
        );
    }

    println!("\n=== Testing different warmup lengths ===\n");

    let warmup_lengths = vec![200, 500, 1000, 2000, 4000];

    println!(
        "{:^12} | {:^12} | {:^12} | {:^12}",
        "Warmup", "Final Mean", "Final Std", "Accept Rate"
    );
    println!("{}", "-".repeat(56));

    for warmup in warmup_lengths {
        let adapter = NUTSAutodiffAdapter::new(model.clone(), 1);
        let config = NutsConfig::default()
            .with_warmup(warmup)
            .with_samples(2000)
            .with_seed(42);

        let initial = ParameterVector::from_slice(&[0.0]);

        let results = adapter
            .sample(initial, warmup, 2000, config)
            .expect("NUTS sampling failed");

        let samples: Vec<f64> = results.samples().iter().map(|v| v[0]).collect();
        let empirical_mean = sample_mean(&samples);
        let empirical_std = sample_std(&samples);
        let accept_rate = results.diagnostics().mean_accept_stat;

        println!(
            "{:12} | {:12.4} | {:12.4} | {:12.2}%",
            warmup,
            empirical_mean,
            empirical_std,
            accept_rate * 100.0
        );
    }
}
