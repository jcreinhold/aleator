#[macro_use]
extern crate doc_comment;

#[cfg(test)]
mod tests {

    #[test]
    fn test_readme() {
        doc_comment!(include_str!("../../README.md"));
    }

    #[test]
    fn test_tutorials() {
        doc_comment!(include_str!("../../TUTORIALS.md"));
    }

    #[test]
    fn test_claude() {
        doc_comment!(include_str!("../../CLAUDE.md"));
    }

    #[test]
    fn test_docs_readme() {
        doc_comment!(include_str!("../../docs/README.md"));
    }

    #[test]
    fn test_about_probabilistic_programming() {
        doc_comment!(include_str!("../../docs/about-probabilistic-programming.md"));
    }

    #[test]
    fn test_about_aleator_architecture() {
        doc_comment!(include_str!("../../docs/about-aleator-architecture.md"));
    }

    #[test]
    fn test_about_bayesian_inference() {
        doc_comment!(include_str!("../../docs/about-bayesian-inference.md"));
    }

    #[test]
    fn test_about_forward_and_inverse_problems() {
        doc_comment!(include_str!("../../docs/about-forward-and-inverse-problems.md"));
    }

    #[test]
    fn test_about_uncertainty_quantification() {
        doc_comment!(include_str!("../../docs/about-uncertainty-quantification.md"));
    }

    #[test]
    fn test_about_performance_and_scalability() {
        doc_comment!(include_str!("../../docs/about-performance-and-scalability.md"));
    }
}
