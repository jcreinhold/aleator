#[macro_use]
extern crate doc_comment;

#[cfg(test)]
mod tests {

    #[test]
    fn test_readme() {
        doc_comment!(include_str!("../../README.md"));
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
    fn test_probabilistic_programming() {
        doc_comment!(include_str!("../../docs/concepts/probabilistic-programming.md"));
    }

    #[test]
    fn test_architecture_guide() {
        doc_comment!(include_str!("../../docs/guides/architecture-guide.md"));
    }

    #[test]
    fn test_bayesian_inference() {
        doc_comment!(include_str!("../../docs/concepts/bayesian-inference.md"));
    }

    #[test]
    fn test_forward_and_inverse_problems() {
        doc_comment!(include_str!("../../docs/concepts/forward-inverse-problems.md"));
    }

    #[test]
    fn test_uncertainty_quantification() {
        doc_comment!(include_str!("../../docs/concepts/uncertainty-quantification.md"));
    }

    #[test]
    fn test_performance_optimization() {
        doc_comment!(include_str!("../../docs/guides/performance-optimization.md"));
    }
}
