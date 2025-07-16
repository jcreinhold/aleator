// Bayesian logistic regression
data {
  int<lower=0> N;                    // number of observations
  int<lower=0> K;                    // number of features
  matrix[N, K] X;                    // feature matrix
  int<lower=0,upper=1> y[N];         // binary outcomes
}
parameters {
  vector[K] beta;                    // regression coefficients
}
model {
  // Priors
  beta ~ normal(0, 2.5);             // weakly informative priors

  // Likelihood
  y ~ bernoulli_logit(X * beta);
}
generated quantities {
  // Posterior predictive
  int<lower=0,upper=1> y_rep[N];
  vector[N] log_likelihood;

  for (n in 1:N) {
    real logit_p = dot_product(X[n], beta);
    y_rep[n] = bernoulli_logit_rng(logit_p);
    log_likelihood[n] = bernoulli_logit_lpmf(y[n] | logit_p);
  }
}
