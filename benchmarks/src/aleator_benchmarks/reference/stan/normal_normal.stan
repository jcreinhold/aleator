// Normal-Normal conjugate model (known variance)
data {
  int<lower=0> N;                           // number of observations
  array[N] real y;                          // observations
  real prior_mean;                          // prior mean
  real<lower=0> prior_std;                  // prior standard deviation
  real<lower=0> sigma;                      // known likelihood standard deviation
}
parameters {
  real mu;                                  // unknown mean parameter
}
model {
  // Normal prior
  mu ~ normal(prior_mean, prior_std);

  // Normal likelihood with known variance
  y ~ normal(mu, sigma);
}
generated quantities {
  // Posterior predictive
  array[N] real y_rep;
  for (n in 1:N) {
    y_rep[n] = normal_rng(mu, sigma);
  }

  // Log likelihood
  real log_likelihood = 0;
  for (n in 1:N) {
    log_likelihood += normal_lpdf(y[n] | mu, sigma);
  }
}
