//! Sufficient statistics for batch observations.
//!
//! This module provides efficient computation of log probabilities and gradients
//! for batch observations by using sufficient statistics instead of processing
//! each observation individually.

#![allow(clippy::arithmetic_side_effects)] // Arithmetic operations are bounded by problem domain
#![allow(clippy::indexing_slicing)] // Array access patterns are verified by construction

/// Sufficient statistics for different distribution families.
///
/// These capture the minimal information needed to compute log probabilities
/// and gradients for batch observations, enabling significant performance gains.
#[derive(Clone, Debug)]
pub enum SufficientStats {
    /// Normal distribution: (count, sum, `sum_of_squares`)
    /// For Normal(μ, σ²): sufficient for computing likelihood of n observations
    Normal {
        /// Number of observations
        count: usize,
        /// Sum of all observations: Σxᵢ
        sum: f64,
        /// Sum of squares: Σxᵢ²
        sum_of_squares: f64,
    },

    /// Gamma distribution: (count, sum, `sum_of_logs`)
    /// For Gamma(α, β): sufficient for computing likelihood
    Gamma {
        /// Number of observations
        count: usize,
        /// Sum of all observations: Σxᵢ
        sum: f64,
        /// Sum of log observations: Σlog(xᵢ)
        sum_of_logs: f64,
    },

    /// Beta distribution: (count, `sum_of_logs`, `sum_of_log_complements`)
    /// For Beta(α, β): sufficient for computing likelihood
    Beta {
        /// Number of observations
        count: usize,
        /// Sum of log observations: Σlog(xᵢ)
        sum_of_logs: f64,
        /// Sum of log complements: Σlog(1-xᵢ)
        sum_of_log_complements: f64,
    },

    /// Bernoulli distribution: (count, successes)
    /// For Bernoulli(p): sufficient for computing likelihood
    Bernoulli {
        /// Number of observations
        count: usize,
        /// Number of successes (observations = 1)
        successes: usize,
    },

    /// Uniform distribution: (count, min, max)
    /// For Uniform(a, b): sufficient for checking bounds
    Uniform {
        /// Number of observations
        count: usize,
        /// Minimum observed value
        min_observed: f64,
        /// Maximum observed value
        max_observed: f64,
    },

    /// Categorical distribution: (count, `category_counts`)
    /// For Categorical(p₁, ..., pₖ): sufficient for computing likelihood
    #[allow(dead_code)] // Future implementation for categorical distributions
    Categorical {
        /// Total number of observations
        count: usize,
        /// Count of observations for each category [count₁, count₂, ..., countₖ]
        category_counts: Vec<usize>,
    },
}

impl SufficientStats {
    /// Compute sufficient statistics for Normal distribution from observations.
    pub fn from_normal_observations(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum: f64 = observations.iter().sum();
        let sum_of_squares: f64 = observations.iter().map(|&x| x * x).sum();

        Self::Normal {
            count,
            sum,
            sum_of_squares,
        }
    }

    /// Compute sufficient statistics for Gamma distribution from observations.
    pub fn from_gamma_observations(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum: f64 = observations.iter().sum();
        let sum_of_logs: f64 = observations.iter().map(|&x| x.ln()).sum();

        Self::Gamma {
            count,
            sum,
            sum_of_logs,
        }
    }

    /// Compute sufficient statistics for Beta distribution from observations.
    pub fn from_beta_observations(observations: &[f64]) -> Self {
        let count = observations.len();
        let sum_of_logs: f64 = observations.iter().map(|&x| x.ln()).sum();
        let sum_of_log_complements: f64 = observations.iter().map(|&x| (1.0 - x).ln()).sum();

        Self::Beta {
            count,
            sum_of_logs,
            sum_of_log_complements,
        }
    }

    /// Compute sufficient statistics for Bernoulli distribution from observations.
    pub fn from_bernoulli_observations(observations: &[f64]) -> Self {
        let count = observations.len();
        let successes = observations.iter().filter(|&&x| x > 0.5).count();

        Self::Bernoulli { count, successes }
    }

    /// Compute sufficient statistics for Uniform distribution from observations.
    pub fn from_uniform_observations(observations: &[f64]) -> Self {
        let count = observations.len();
        let min_observed = observations.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max_observed = observations.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        Self::Uniform {
            count,
            min_observed,
            max_observed,
        }
    }

    /// Compute sufficient statistics for Categorical distribution from category observations.
    ///
    /// # Arguments
    /// * `observations` - Vector of category indices (0-based)
    /// * `num_categories` - Total number of possible categories
    #[allow(dead_code)] // Future implementation for categorical distributions
    pub fn from_categorical_observations(observations: &[usize], num_categories: usize) -> Self {
        let count = observations.len();
        let mut category_counts = vec![0; num_categories];

        for &category in observations {
            if category < num_categories {
                #[allow(clippy::arithmetic_side_effects)] // Bounded by number of observations
                #[allow(clippy::indexing_slicing)] // Category index validated above
                {
                    category_counts[category] += 1;
                }
            }
        }

        Self::Categorical { count, category_counts }
    }

    /// Get the number of observations in this sufficient statistic.
    #[allow(dead_code)] // Future implementation for batch statistics
    pub fn count(&self) -> usize {
        match self {
            Self::Normal { count, .. }
            | Self::Gamma { count, .. }
            | Self::Beta { count, .. }
            | Self::Bernoulli { count, .. }
            | Self::Uniform { count, .. }
            | Self::Categorical { count, .. } => *count,
        }
    }

    /// Combine two sufficient statistics of the same type.
    ///
    /// This is useful for incrementally building batch statistics
    /// or combining statistics from different data sources.
    ///
    /// # Errors
    /// Returns error if statistics are of different types or incompatible
    #[allow(dead_code)] // Future implementation for batch statistics
    pub fn combine(self, other: Self) -> Result<Self, &'static str> {
        match (self, other) {
            (
                Self::Normal {
                    count: c1,
                    sum: s1,
                    sum_of_squares: ss1,
                },
                Self::Normal {
                    count: c2,
                    sum: s2,
                    sum_of_squares: ss2,
                },
            ) => Ok(Self::Normal {
                count: c1 + c2,
                sum: s1 + s2,
                sum_of_squares: ss1 + ss2,
            }),
            (
                Self::Gamma {
                    count: c1,
                    sum: s1,
                    sum_of_logs: sl1,
                },
                Self::Gamma {
                    count: c2,
                    sum: s2,
                    sum_of_logs: sl2,
                },
            ) => Ok(Self::Gamma {
                count: c1 + c2,
                sum: s1 + s2,
                sum_of_logs: sl1 + sl2,
            }),
            (
                Self::Beta {
                    count: c1,
                    sum_of_logs: sl1,
                    sum_of_log_complements: slc1,
                },
                Self::Beta {
                    count: c2,
                    sum_of_logs: sl2,
                    sum_of_log_complements: slc2,
                },
            ) => Ok(Self::Beta {
                count: c1 + c2,
                sum_of_logs: sl1 + sl2,
                sum_of_log_complements: slc1 + slc2,
            }),
            (
                Self::Bernoulli {
                    count: c1,
                    successes: s1,
                },
                Self::Bernoulli {
                    count: c2,
                    successes: s2,
                },
            ) => Ok(Self::Bernoulli {
                count: c1 + c2,
                successes: s1 + s2,
            }),
            (
                Self::Uniform {
                    count: c1,
                    min_observed: min1,
                    max_observed: max1,
                },
                Self::Uniform {
                    count: c2,
                    min_observed: min2,
                    max_observed: max2,
                },
            ) => Ok(Self::Uniform {
                count: c1 + c2,
                min_observed: min1.min(min2),
                max_observed: max1.max(max2),
            }),
            (
                Self::Categorical {
                    count: c1,
                    category_counts: cc1,
                },
                Self::Categorical {
                    count: c2,
                    category_counts: cc2,
                },
            ) => {
                if cc1.len() != cc2.len() {
                    return Err("Cannot combine categorical statistics with different number of categories");
                }
                let mut combined_counts = vec![0; cc1.len()];
                for i in 0..cc1.len() {
                    combined_counts[i] = cc1[i] + cc2[i];
                }
                Ok(Self::Categorical {
                    count: c1 + c2,
                    category_counts: combined_counts,
                })
            }
            _ => Err("Cannot combine different types of sufficient statistics"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_normal_sufficient_stats() {
        let observations = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let stats = SufficientStats::from_normal_observations(&observations);

        if let SufficientStats::Normal {
            count,
            sum,
            sum_of_squares,
        } = stats
        {
            assert_eq!(count, 5);
            assert_relative_eq!(sum, 15.0);
            assert_relative_eq!(sum_of_squares, 55.0); // 1² + 2² + 3² + 4² + 5² = 1 + 4 + 9 + 16 + 25
        } else {
            panic!("Expected Normal sufficient statistics");
        }
    }

    #[test]
    fn test_bernoulli_sufficient_stats() {
        let observations = vec![0.0, 1.0, 1.0, 0.0, 1.0];
        let stats = SufficientStats::from_bernoulli_observations(&observations);

        if let SufficientStats::Bernoulli { count, successes } = stats {
            assert_eq!(count, 5);
            assert_eq!(successes, 3);
        } else {
            panic!("Expected Bernoulli sufficient statistics");
        }
    }

    #[test]
    fn test_combine_normal_stats() {
        let stats1 = SufficientStats::Normal {
            count: 3,
            sum: 6.0,
            sum_of_squares: 14.0,
        };
        let stats2 = SufficientStats::Normal {
            count: 2,
            sum: 9.0,
            sum_of_squares: 41.0,
        };

        let combined = stats1.combine(stats2).expect("Should combine successfully");

        if let SufficientStats::Normal {
            count,
            sum,
            sum_of_squares,
        } = combined
        {
            assert_eq!(count, 5);
            assert_relative_eq!(sum, 15.0);
            assert_relative_eq!(sum_of_squares, 55.0);
        } else {
            panic!("Expected Normal sufficient statistics");
        }
    }

    #[test]
    fn test_combine_different_types_fails() {
        let normal_stats = SufficientStats::Normal {
            count: 3,
            sum: 6.0,
            sum_of_squares: 14.0,
        };
        let bernoulli_stats = SufficientStats::Bernoulli { count: 2, successes: 1 };

        assert!(normal_stats.combine(bernoulli_stats).is_err());
    }

    #[test]
    fn test_categorical_sufficient_stats() {
        let observations = vec![0, 1, 2, 1, 0, 2, 1]; // Categories 0, 1, 2
        let stats = SufficientStats::from_categorical_observations(&observations, 3);

        if let SufficientStats::Categorical { count, category_counts } = stats {
            assert_eq!(count, 7);
            assert_eq!(category_counts, vec![2, 3, 2]); // 2 zeros, 3 ones, 2 twos
        } else {
            panic!("Expected Categorical sufficient statistics");
        }
    }

    #[test]
    fn test_combine_categorical_stats() {
        let stats1 = SufficientStats::Categorical {
            count: 4,
            category_counts: vec![2, 1, 1],
        };
        let stats2 = SufficientStats::Categorical {
            count: 3,
            category_counts: vec![1, 2, 0],
        };

        let combined = stats1.combine(stats2).expect("Should combine successfully");

        if let SufficientStats::Categorical { count, category_counts } = combined {
            assert_eq!(count, 7);
            assert_eq!(category_counts, vec![3, 3, 1]);
        } else {
            panic!("Expected Categorical sufficient statistics");
        }
    }
}
