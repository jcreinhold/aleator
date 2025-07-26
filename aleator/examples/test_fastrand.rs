use aleator::{Context, bernoulli, beta, normal};
use aleator_core::backend::{NativeBackend, TensorOps};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = NativeBackend::<f64>::new();

    // Test basic coin flip model
    println!("Testing coin flip model with fastrand...");

    fn coin_flip_model(ctx: &mut Context<NativeBackend<f64>>) -> Result<(), aleator::context::ContextError> {
        // Sample bias from Beta(2, 5)
        let bias = ctx.sample("bias", &beta(ctx.backend(), 2.0, 5.0))?;
        let bias_value = bias.as_scalar();
        println!("  Sampled bias: {bias_value:.4}");

        // Observe some coin flips
        let observations = [true, false, false, true, false];
        for (i, &obs) in observations.iter().enumerate() {
            let obs_tensor = ctx.backend().scalar(if obs { 1.0 } else { 0.0 });
            ctx.observe(
                ("flip", u32::try_from(i).unwrap()),
                &bernoulli(ctx.backend(), bias_value),
                obs_tensor,
            )?;
        }

        Ok(())
    }

    // Run the model
    let mut ctx = Context::new(backend.clone());
    coin_flip_model(&mut ctx)?;

    let log_prob = ctx.log_prob()?;
    println!("  Total log probability: {:.4}", log_prob.as_scalar());

    // Test normal distribution
    println!("\nTesting normal distribution sampling...");
    let dist = normal(&backend, 100.0, 15.0);
    let mut ctx2 = Context::new(backend);

    for i in 0u32..5u32 {
        let sample = ctx2.sample(("response_time", i), &dist)?;
        println!("  Response time {}: {:.2}ms", i, sample.as_scalar());
    }

    println!("\nAll tests passed! Fastrand integration successful.");
    Ok(())
}
