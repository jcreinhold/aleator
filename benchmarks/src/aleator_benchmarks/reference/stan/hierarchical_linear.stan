// Hierarchical linear model (mixed effects)
// Tests multiple variance components and partial pooling
data {
  int<lower=1> N;                    // total number of observations
  int<lower=1> J;                    // number of groups
  array[N] int<lower=1, upper=J> group; // group indicator
  vector[N] X;                       // predictor
  vector[N] y;                       // outcomes
}
parameters {
  real alpha;                        // global intercept
  real beta;                         // global slope
  real<lower=0> tau;                 // group-level standard deviation
  real<lower=0> sigma;               // residual standard deviation
  vector[J] u_raw;                   // standardized group effects
}
transformed parameters {
  vector[J] u;                       // actual group effects
  u = tau * u_raw;                   // non-centered parameterization
}
model {
  // Priors
  alpha ~ normal(0, 5);
  beta ~ normal(0, 2);
  tau ~ gamma(2, 2);
  sigma ~ gamma(2, 2);
  u_raw ~ std_normal();              // implies u ~ normal(0, tau)

  // Likelihood
  for (n in 1:N) {
    y[n] ~ normal(alpha + u[group[n]] + beta * X[n], sigma);
  }
}
