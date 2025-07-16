use aleator::context::Context;
use aleator::scalar::{Scalar, SimpleScalar};
use aleator::{
    inference::{InferenceConfig, infer},
    normal,
};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_forward_sampling(c: &mut Criterion) {
    c.bench_function("forward_sample_normal", |b| {
        b.iter(|| {
            infer(
                |ctx: &mut Context<SimpleScalar>| {
                    let x = ctx.sample("x", &normal(0.0, 1.0))?;
                    Ok(x.to_f64())
                },
                InferenceConfig::new(black_box(100)),
            )
            .unwrap()
        });
    });
}

fn bench_hierarchical_model(c: &mut Criterion) {
    c.bench_function("hierarchical_model", |b| {
        b.iter(|| {
            infer(
                |ctx: &mut Context<SimpleScalar>| {
                    ctx.with_scope("model", |ctx| {
                        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
                        let sigma = ctx.sample("sigma", &normal(1.0, 1.0))?;

                        ctx.with_scope("observations", |ctx| {
                            let mut sum = 0.0;
                            for i in 0..5 {
                                let x = ctx.with_scope(&i.to_string(), |ctx| {
                                    ctx.sample("x", &normal(mu.to_f64(), sigma.to_f64().abs()))
                                })?;
                                sum += x.to_f64();
                            }
                            Ok(sum / 5.0)
                        })
                    })
                },
                InferenceConfig::new(black_box(50)),
            )
            .unwrap()
        });
    });
}

criterion_group!(benches, bench_forward_sampling, bench_hierarchical_model);
criterion_main!(benches);
