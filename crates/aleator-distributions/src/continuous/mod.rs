pub mod beta;
pub mod cauchy;
pub mod chi_square;
pub mod f_distribution;
pub mod gamma;
pub mod half_cauchy;
pub mod inverse_gamma;
pub mod laplace;
pub mod log_normal;
pub mod logistic;
pub mod normal;
pub mod student_t;
pub mod uniform;
pub mod weibull;

pub use beta::Beta;
pub use cauchy::Cauchy;
pub use chi_square::ChiSquare;
pub use f_distribution::FDistribution;
pub use gamma::Gamma;
pub use half_cauchy::HalfCauchy;
pub use inverse_gamma::InverseGamma;
pub use laplace::Laplace;
pub use log_normal::LogNormal;
pub use logistic::Logistic;
pub use normal::Normal;
pub use student_t::StudentT;
pub use uniform::Uniform;
pub use weibull::Weibull;

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::Distribution;
    use crate::sampling::new_rng;

    #[test]
    fn test_normal_standard() {
        let dist = Normal::standard();
        assert!((dist.mean() - 0.0).abs() < f64::EPSILON);
        assert!((dist.std() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!(sample.is_finite());

        // Log prob at mean should be highest
        let log_prob_mean = dist.log_prob(0.0);
        let log_prob_away = dist.log_prob(2.0);
        assert!(log_prob_mean > log_prob_away);
    }

    #[test]
    fn test_uniform_standard() {
        let dist = Uniform::standard();
        assert!((dist.min() - 0.0).abs() < f64::EPSILON);
        assert!((dist.max() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample >= 0.0);
            assert!(sample < 1.0);
        }

        // Log prob inside range
        assert!((dist.log_prob(0.5) - 0.0).abs() < f64::EPSILON); // -ln(1) = 0

        // Log prob outside range
        assert!((dist.log_prob(-0.1)).is_infinite() && (dist.log_prob(-0.1)).is_sign_negative());
        assert!((dist.log_prob(1.0)).is_infinite() && (dist.log_prob(1.0)).is_sign_negative());
    }

    #[test]
    fn test_beta_uniform() {
        let dist = Beta::uniform();
        assert!((dist.alpha() - 1.0).abs() < f64::EPSILON);
        assert!((dist.beta() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!((0.0..=1.0).contains(&sample));
        }
    }

    #[test]
    fn test_gamma_exponential() {
        let dist = Gamma::exponential(2.0);
        assert!((dist.shape() - 1.0).abs() < f64::EPSILON);
        assert!((dist.rate() - 2.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample > 0.0);
        }
    }

    #[test]
    #[should_panic(expected = "Standard deviation must be positive")]
    fn test_normal_invalid_std() {
        let _ = Normal::new(0.0, -1.0);
    }

    #[test]
    #[should_panic(expected = "min must be less than max")]
    fn test_uniform_invalid_range() {
        let _ = Uniform::new(1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "Alpha must be positive")]
    fn test_beta_invalid_alpha() {
        let _ = Beta::new(-1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "Shape must be positive")]
    fn test_gamma_invalid_shape() {
        let _ = Gamma::new(-1.0, 1.0);
    }
}
