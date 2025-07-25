// Neal's funnel model
// A challenging hierarchical model with extreme scale variation
data {
  int<lower=1> D;  // number of dimensions
}
parameters {
  real v;                     // log-scale parameter
  vector[D] x;                // D-dimensional vector
}
model {
  // Prior on v
  v ~ normal(0, 3);

  // Prior on x with scale depending on v
  x ~ normal(0, exp(v / 2));
}
