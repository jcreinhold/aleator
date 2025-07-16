// Eight Schools hierarchical model (Rubin 1981)
data {
  int<lower=0> J;              // number of schools
  real y[J];                   // estimated treatment effects
  real<lower=0> sigma[J];      // standard error of effect estimates
}
parameters {
  real mu;                     // population treatment effect
  real<lower=0> tau;           // population standard deviation
  vector[J] theta_raw;         // raw (before transformation) school-level effects
}
transformed parameters {
  vector[J] theta = mu + tau * theta_raw;  // school-level treatment effects
}
model {
  // Priors
  mu ~ normal(0, 5);           // weakly informative prior
  tau ~ cauchy(0, 5);          // weakly informative prior, half-cauchy due to constraint
  theta_raw ~ normal(0, 1);    // non-centered parameterization
  
  // Likelihood
  y ~ normal(theta, sigma);
}
generated quantities {
  // Posterior predictive checks and derived quantities
  real y_rep[J];
  for (j in 1:J) {
    y_rep[j] = normal_rng(theta[j], sigma[j]);
  }
}