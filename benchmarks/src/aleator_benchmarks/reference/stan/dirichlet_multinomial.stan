// Dirichlet-Multinomial conjugate model
// Tests multivariate discrete distributions with simplex constraint
data {
  int<lower=1> K;                    // number of categories
  int<lower=0> N;                    // total number of trials
  array[K] int<lower=0> y;           // observed counts
  vector<lower=0>[K] alpha;          // Dirichlet prior parameters
}
parameters {
  simplex[K] theta;                  // category probabilities
}
model {
  // Dirichlet prior
  theta ~ dirichlet(alpha);

  // Multinomial likelihood
  y ~ multinomial(theta);
}
