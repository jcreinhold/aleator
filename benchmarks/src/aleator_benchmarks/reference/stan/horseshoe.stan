// Horseshoe prior for sparse regression
// Heavy-tailed shrinkage prior for sparse signal recovery
data {
  int<lower=1> N;              // number of observations
  int<lower=1> P;              // number of predictors
  matrix[N, P] X;              // design matrix
  vector[N] y;                 // outcomes
}
parameters {
  vector[P] beta_raw;          // regression coefficients (raw)
  vector<lower=0>[P] lambda;   // local shrinkage parameters
  real<lower=0> tau;           // global shrinkage parameter
  real<lower=0> sigma;         // noise scale
}
transformed parameters {
  vector[P] beta;              // actual coefficients
  beta = beta_raw .* lambda * tau;
}
model {
  // Horseshoe prior
  lambda ~ cauchy(0, 1);       // local shrinkage
  tau ~ cauchy(0, 1);          // global shrinkage
  beta_raw ~ std_normal();     // standardized coefficients

  // Noise prior
  sigma ~ gamma(2, 2);

  // Likelihood
  y ~ normal(X * beta, sigma);
}
