// High-dimensional correlated Gaussian
// Tests scaling with dimensionality and correlated parameters
data {
  int<lower=1> D;                    // number of dimensions
  int<lower=1> N;                    // number of observations
  matrix[N, D] y;                    // observations
  real<lower=0, upper=1> correlation; // correlation coefficient
}
parameters {
  vector[D] theta;                   // D-dimensional parameter vector
}
model {
  // Construct correlation matrix
  matrix[D, D] Sigma;
  for (i in 1:D) {
    for (j in 1:D) {
      if (i == j) {
        Sigma[i, j] = 1.0;
      } else {
        Sigma[i, j] = correlation;
      }
    }
  }

  // Prior
  theta ~ multi_normal(rep_vector(0, D), Sigma);

  // Likelihood
  for (n in 1:N) {
    y[n] ~ multi_normal(theta, diag_matrix(rep_vector(1, D)));
  }
}
