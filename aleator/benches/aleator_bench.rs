use aleator::address::Address;
use aleator::context::{Context, ProbabilisticContext};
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
                |ctx: &mut Context| {
                    let x = ctx.sample("x", &normal(0.0, 1.0))?;
                    Ok(x)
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
                |ctx: &mut Context| {
                    ctx.with_scope(Address::static_addr("model"), |ctx| {
                        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
                        let sigma = ctx.sample("sigma", &normal(1.0, 1.0))?;

                        ctx.with_scope(Address::static_addr("observations"), |ctx| {
                            let mut sum = 0.0;
                            for i in 0..5 {
                                let x = ctx.with_scope(Address::dynamic(i.to_string()), |ctx| {
                                    ctx.sample("x", &normal(mu, sigma.abs()))
                                })?;
                                sum += x;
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
