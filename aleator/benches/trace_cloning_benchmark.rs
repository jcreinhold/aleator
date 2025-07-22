//! Benchmark comparing trace cloning performance between regular and COW traces.

use aleator::context::{Context, MCMCContext};
use aleator::{bernoulli, beta, normal};
use aleator_core::backend::{NativeBackend, TensorOps};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn benchmark_regular_trace_cloning(c: &mut Criterion) {
    let backend = NativeBackend::<f64>::new();

    c.bench_function("regular_trace_clone_small", |b| {
        // Small trace (5 sites)
        let mut ctx = Context::new(backend.clone());
        for i in 0..5 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();
        let trace_ref = trace.read().unwrap();

        b.iter(|| black_box(trace_ref.propose_copy()));
    });

    c.bench_function("regular_trace_clone_medium", |b| {
        // Medium trace (50 sites)
        let mut ctx = Context::new(backend.clone());
        for i in 0..50 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();
        let trace_ref = trace.read().unwrap();

        b.iter(|| black_box(trace_ref.propose_copy()));
    });

    c.bench_function("regular_trace_clone_large", |b| {
        // Large trace (500 sites)
        let mut ctx = Context::new(backend.clone());
        for i in 0..500 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();
        let trace_ref = trace.read().unwrap();

        b.iter(|| black_box(trace_ref.propose_copy()));
    });
}

fn benchmark_cow_trace_cloning(c: &mut Criterion) {
    let backend = NativeBackend::<f64>::new();

    c.bench_function("cow_trace_clone_small", |b| {
        // Small trace (5 sites)
        let mut ctx = MCMCContext::new(backend.clone());
        for i in 0..5 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();

        b.iter(|| black_box(trace.propose_copy()));
    });

    c.bench_function("cow_trace_clone_medium", |b| {
        // Medium trace (50 sites)
        let mut ctx = MCMCContext::new(backend.clone());
        for i in 0..50 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();

        b.iter(|| black_box(trace.propose_copy()));
    });

    c.bench_function("cow_trace_clone_large", |b| {
        // Large trace (500 sites)
        let mut ctx = MCMCContext::new(backend.clone());
        for i in 0..500 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();

        b.iter(|| black_box(trace.propose_copy()));
    });
}

fn benchmark_cow_trace_update(c: &mut Criterion) {
    let backend = NativeBackend::<f64>::new();

    c.bench_function("cow_trace_update_after_clone", |b| {
        // Create a trace with 50 sites
        let mut ctx = MCMCContext::new(backend.clone());
        for i in 0..50 {
            let _ = ctx.sample(&format!("param_{i}"), &normal(&backend, 0.0, 1.0)).unwrap();
        }
        let trace = ctx.trace();

        b.iter(|| {
            let mut clone = trace.propose_copy();
            // Update one site (triggers COW for that site only)
            clone
                .update_site(
                    &aleator::address::Address::static_addr("param_25"),
                    backend.scalar(1.5),
                    backend.scalar(-2.0),
                    &backend,
                )
                .unwrap();
            black_box(clone)
        });
    });
}

fn benchmark_mcmc_iteration(c: &mut Criterion) {
    let backend = NativeBackend::<f64>::new();

    // Simple model for benchmarking
    let model = |ctx: &mut Context<NativeBackend<f64>>| {
        let theta = ctx.sample("theta", &beta(&backend, 2.0, 2.0))?;
        for i in 0..10 {
            ctx.observe(
                &format!("obs_{i}"),
                &bernoulli(&backend, theta.as_scalar()),
                backend.scalar(1.0),
            )?;
        }
        Ok(theta.as_scalar())
    };

    let model_mcmc = |ctx: &mut MCMCContext<NativeBackend<f64>>| {
        let theta = ctx.sample("theta", &beta(&backend, 2.0, 2.0))?;
        for i in 0..10 {
            ctx.observe(
                &format!("obs_{i}"),
                &bernoulli(&backend, theta.as_scalar()),
                backend.scalar(1.0),
            )?;
        }
        Ok(theta.as_scalar())
    };

    c.bench_function("mcmc_iteration_regular_context", |b| {
        use aleator::inference::MCMCConfig;
        use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(0).samples(1);

        b.iter(|| {
            let result = mcmc.sample(model, config.clone()).unwrap();
            black_box(result)
        });
    });

    c.bench_function("mcmc_iteration_optimized_context", |b| {
        use aleator::inference::MCMCConfig;
        use aleator::inference::mcmc::MetropolisHastings;

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(0).samples(1);

        b.iter(|| {
            let result = mcmc.sample_optimized(model_mcmc, &config).unwrap();
            black_box(result)
        });
    });
}

criterion_group!(
    benches,
    benchmark_regular_trace_cloning,
    benchmark_cow_trace_cloning,
    benchmark_cow_trace_update,
    benchmark_mcmc_iteration
);
criterion_main!(benches);
