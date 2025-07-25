// Banana-shaped distribution (Rosenbrock)
// A curved, narrow posterior that challenges MCMC samplers
data {
  real<lower=0> curvature;    // curvature parameter
  real<lower=0> scale;        // scale parameter
}
parameters {
  real x1;                    // first dimension
  real x2;                    // second dimension
}
model {
  // Banana-shaped posterior
  x1 ~ normal(0, scale);
  x2 ~ normal(curvature * (square(x1) - square(scale)), 1);
}
