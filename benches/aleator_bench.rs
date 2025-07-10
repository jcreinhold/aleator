use aleator::distributions::Normal;
use aleator::inference::forward_sample;
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use rand::thread_rng;

fn bench_forward_sampling(c: &mut Criterion) {
    c.bench_function("forward_sample_normal", |b| {
        b.iter(|| {
            forward_sample(thread_rng(), black_box(100), |exec| {
                let x = exec.sample("x", &Normal::new(0.0, 1.0).unwrap())?;
                Ok(x)
            })
            .unwrap()
        });
    });
}

fn bench_hierarchical_model(c: &mut Criterion) {
    c.bench_function("hierarchical_model", |b| {
        b.iter(|| {
            forward_sample(thread_rng(), black_box(50), |exec| {
                exec.enter_context("model");

                let mu = exec.sample("mu", &Normal::new(0.0, 10.0).unwrap())?;
                let sigma = exec.sample("sigma", &Normal::new(1.0, 1.0).unwrap())?;

                exec.enter_context("observations");
                let mut sum = 0.0;
                for i in 0..5 {
                    exec.enter_context(&i.to_string());
                    let x = exec.sample("x", &Normal::new(mu, sigma.abs()).unwrap())?;
                    sum += x;
                    exec.exit_context();
                }
                exec.exit_context();
                exec.exit_context();

                Ok(sum / 5.0)
            })
            .unwrap()
        });
    });
}

criterion_group!(benches, bench_forward_sampling, bench_hierarchical_model);
criterion_main!(benches);
