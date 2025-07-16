// Gamma-Exponential conjugate model
data {
  int<lower=0> N;                           // number of observations
  array[N] real<lower=0> y;                 // positive real observations
  real<lower=0> alpha_prior;                // Gamma prior shape parameter
  real<lower=0> beta_prior;                 // Gamma prior rate parameter
}
parameters {
  real<lower=0> rate;                       // exponential rate parameter
}
model {
  // Gamma prior
  rate ~ gamma(alpha_prior, beta_prior);

  // Exponential likelihood
  y ~ exponential(rate);
}
generated quantities {
  // Posterior predictive
  array[N] real y_rep;
  for (n in 1:N) {
    y_rep[n] = exponential_rng(rate);
  }

  // Log likelihood
  real log_likelihood = 0;
  for (n in 1:N) {
    log_likelihood += exponential_lpdf(y[n] | rate);
  }
}
