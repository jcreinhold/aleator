// Beta-Bernoulli conjugate model
data {
  int<lower=0> N;                           // number of observations
  array[N] int<lower=0,upper=1> y;          // binary outcomes
  real<lower=0> alpha_prior;                // Beta prior alpha parameter
  real<lower=0> beta_prior;                 // Beta prior beta parameter
}
parameters {
  real<lower=0,upper=1> theta;              // probability parameter
}
model {
  // Beta prior
  theta ~ beta(alpha_prior, beta_prior);

  // Bernoulli likelihood
  y ~ bernoulli(theta);
}
generated quantities {
  // Posterior predictive
  array[N] int<lower=0,upper=1> y_rep;
  for (n in 1:N) {
    y_rep[n] = bernoulli_rng(theta);
  }

  // Log likelihood for model comparison
  real log_likelihood = 0;
  for (n in 1:N) {
    log_likelihood += bernoulli_lpmf(y[n] | theta);
  }
}
