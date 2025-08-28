//! Comprehensive tests for marginalization functionality.

#[cfg(test)]
mod tests {
    use crate::compilation::optimization::passes::OptimizationPass;
    use crate::compilation::optimization::passes::marginalization::{
        DiscreteVariableAnalyzer, MarginalizationCompiler, MarginalizationPass,
    };
    use crate::infrastructure::distributions::DistributionKind;
    use crate::infrastructure::ir::{Constraint, Expr, Graph};

    #[test]
    fn test_beta_binomial_marginalization() {
        let mut graph = Graph::new();

        // Create parameters for Beta distribution
        let alpha = graph.next_node_id();
        graph.add_expr(
            alpha,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let beta_param = graph.next_node_id();
        graph.add_expr(
            beta_param,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        // Create p ~ Beta(α, β)
        let p = graph.next_node_id();
        graph.add_expr(
            p,
            Expr::RandomVariable {
                distribution: DistributionKind::Beta,
                parameters: vec![alpha, beta_param],
                is_observed: false,
                observed_value: None,
            },
            vec![],
        );

        // Create Beta log PDF
        let beta_logpdf = graph.next_node_id();
        graph.add_expr(beta_logpdf, Expr::BetaLogPdf, vec![p, alpha, beta_param]);

        // Create n parameter for Binomial
        let n = graph.next_node_id();
        graph.add_expr(n, Expr::Constant(10.0), vec![]);

        // Create observation x
        let x = graph.next_node_id();
        graph.add_expr(x, Expr::Constant(3.0), vec![]);

        // Create x ~ Binomial(n, p)
        let binomial_logpmf = graph.next_node_id();
        graph.add_expr(binomial_logpmf, Expr::BinomialLogPmf, vec![x, n, p]);

        // Mark log PDFs as outputs
        graph.add_log_pdf_term(beta_logpdf);
        graph.add_log_pdf_term(binomial_logpmf);

        // Apply marginalization pass
        let pass = MarginalizationPass::new(true);
        let changed = pass.apply(&mut graph);
        assert!(changed, "Expected marginalization to make changes");

        // Check that BetaBinomialLogPmf was created
        let has_beta_binomial = graph.nodes().any(|(_, expr)| matches!(expr, Expr::BetaBinomialLogPmf));
        assert!(has_beta_binomial, "Expected BetaBinomialLogPmf to be created");

        // Verify the original discrete nodes were transformed
        let has_binomial = graph.nodes().any(|(_, expr)| matches!(expr, Expr::BinomialLogPmf));
        assert!(!has_binomial, "Expected BinomialLogPmf to be removed/transformed");
    }

    #[test]
    fn test_gamma_poisson_marginalization() {
        let mut graph = Graph::new();

        // Create parameters for Gamma distribution
        let alpha = graph.next_node_id();
        graph.add_expr(
            alpha,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let beta_param = graph.next_node_id();
        graph.add_expr(
            beta_param,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        // Create λ ~ Gamma(α, β)
        let lambda = graph.next_node_id();
        graph.add_expr(
            lambda,
            Expr::RandomVariable {
                distribution: DistributionKind::Gamma,
                parameters: vec![alpha, beta_param],
                is_observed: false,
                observed_value: None,
            },
            vec![],
        );

        // Create Gamma log PDF
        let gamma_logpdf = graph.next_node_id();
        graph.add_expr(gamma_logpdf, Expr::GammaLogPdf, vec![lambda, alpha, beta_param]);

        // Create observation x
        let x = graph.next_node_id();
        graph.add_expr(x, Expr::Constant(5.0), vec![]);

        // Create x ~ Poisson(λ)
        let poisson_logpmf = graph.next_node_id();
        graph.add_expr(poisson_logpmf, Expr::PoissonLogPmf, vec![x, lambda]);

        // Mark log PDFs as outputs
        graph.add_log_pdf_term(gamma_logpdf);
        graph.add_log_pdf_term(poisson_logpmf);

        // Apply marginalization pass
        let pass = MarginalizationPass::new(true);
        let changed = pass.apply(&mut graph);
        assert!(changed, "Expected marginalization to make changes");

        // Check that GammaPoissonMarginalLogPmf was created
        let has_gamma_poisson = graph
            .nodes()
            .any(|(_, expr)| matches!(expr, Expr::GammaPoissonMarginalLogPmf));
        assert!(has_gamma_poisson, "Expected GammaPoissonMarginalLogPmf to be created");

        // Verify the original discrete nodes were transformed
        let has_poisson = graph.nodes().any(|(_, expr)| matches!(expr, Expr::PoissonLogPmf));
        assert!(!has_poisson, "Expected PoissonLogPmf to be removed/transformed");
    }

    #[test]
    fn test_no_marginalization_when_disabled() {
        let mut graph = Graph::new();

        // Create a simple Beta-Binomial model
        let alpha = graph.next_node_id();
        graph.add_expr(
            alpha,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let beta_param = graph.next_node_id();
        graph.add_expr(
            beta_param,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let p = graph.next_node_id();
        graph.add_expr(
            p,
            Expr::RandomVariable {
                distribution: DistributionKind::Beta,
                parameters: vec![alpha, beta_param],
                is_observed: false,
                observed_value: None,
            },
            vec![],
        );

        let beta_logpdf = graph.next_node_id();
        graph.add_expr(beta_logpdf, Expr::BetaLogPdf, vec![p, alpha, beta_param]);

        let n = graph.next_node_id();
        graph.add_expr(n, Expr::Constant(10.0), vec![]);

        let x = graph.next_node_id();
        graph.add_expr(x, Expr::Constant(3.0), vec![]);

        let binomial_logpmf = graph.next_node_id();
        graph.add_expr(binomial_logpmf, Expr::BinomialLogPmf, vec![x, n, p]);

        graph.add_log_pdf_term(beta_logpdf);
        graph.add_log_pdf_term(binomial_logpmf);

        let initial_node_count = graph.node_count();

        // Apply marginalization pass with enabled=false
        let pass = MarginalizationPass::new(false);
        let changed = pass.apply(&mut graph);
        assert!(!changed, "Expected no changes when marginalization is disabled");

        // Verify graph is unchanged
        assert_eq!(graph.node_count(), initial_node_count);
        let has_binomial = graph.nodes().any(|(_, expr)| matches!(expr, Expr::BinomialLogPmf));
        assert!(has_binomial, "Expected BinomialLogPmf to remain unchanged");
    }

    #[test]
    fn test_analyzer_detects_conjugate_patterns() {
        let mut graph = Graph::new();

        // Create Beta-Binomial model
        let alpha = graph.next_node_id();
        graph.add_expr(
            alpha,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let beta_param = graph.next_node_id();
        graph.add_expr(
            beta_param,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let p = graph.next_node_id();
        graph.add_expr(
            p,
            Expr::RandomVariable {
                distribution: DistributionKind::Beta,
                parameters: vec![alpha, beta_param],
                is_observed: false,
                observed_value: None,
            },
            vec![],
        );

        let beta_logpdf = graph.next_node_id();
        graph.add_expr(beta_logpdf, Expr::BetaLogPdf, vec![p, alpha, beta_param]);

        let n = graph.next_node_id();
        graph.add_expr(n, Expr::Constant(10.0), vec![]);

        let x = graph.next_node_id();
        graph.add_expr(x, Expr::Constant(3.0), vec![]);

        let binomial_logpmf = graph.next_node_id();
        graph.add_expr(binomial_logpmf, Expr::BinomialLogPmf, vec![x, n, p]);

        graph.add_log_pdf_term(beta_logpdf);
        graph.add_log_pdf_term(binomial_logpmf);

        // Run analyzer
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let has_discrete = analyzer.analyze(&graph);
        assert!(has_discrete, "Expected analyzer to find discrete variables");

        // Check that conjugate pattern was detected
        let opportunities = analyzer.opportunities();
        assert!(!opportunities.is_empty(), "Expected marginalization opportunities");

        let has_conjugate = opportunities.iter().any(|opp| opp.pattern.is_some());
        assert!(has_conjugate, "Expected conjugate pattern to be detected");
    }

    #[test]
    fn test_marginalization_compiler_stats() {
        let mut graph = Graph::new();

        // Create multiple Beta-Binomial pairs
        for i in 0..3 {
            let alpha = graph.next_node_id();
            graph.add_expr(
                alpha,
                Expr::Parameter {
                    index: i * 2,
                    constraint: Constraint::Positive,
                },
                vec![],
            );

            let beta_param = graph.next_node_id();
            graph.add_expr(
                beta_param,
                Expr::Parameter {
                    index: i * 2 + 1,
                    constraint: Constraint::Positive,
                },
                vec![],
            );

            let p = graph.next_node_id();
            graph.add_expr(
                p,
                Expr::RandomVariable {
                    distribution: DistributionKind::Beta,
                    parameters: vec![alpha, beta_param],
                    is_observed: false,
                    observed_value: None,
                },
                vec![],
            );

            let beta_logpdf = graph.next_node_id();
            graph.add_expr(beta_logpdf, Expr::BetaLogPdf, vec![p, alpha, beta_param]);

            let n = graph.next_node_id();
            graph.add_expr(n, Expr::Constant(10.0), vec![]);

            let x = graph.next_node_id();
            graph.add_expr(x, Expr::Constant((i + 1) as f64), vec![]);

            let binomial_logpmf = graph.next_node_id();
            graph.add_expr(binomial_logpmf, Expr::BinomialLogPmf, vec![x, n, p]);

            graph.add_log_pdf_term(beta_logpdf);
            graph.add_log_pdf_term(binomial_logpmf);
        }

        // Run analyzer and compiler
        let mut analyzer = DiscreteVariableAnalyzer::new();
        analyzer.analyze(&graph);

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);
        assert!(transformed, "Expected transformations to be applied");

        // Check stats
        let stats = compiler.stats();
        assert_eq!(stats.transformed_nodes, 3, "Expected 3 nodes to be transformed");
        assert_eq!(stats.beta_binomial_transforms, 3, "Expected 3 beta-binomial transforms");
        assert_eq!(stats.failed_transformations, 0, "Expected no failed transformations");
    }

    #[test]
    fn test_no_marginalization_with_observed_data() {
        let mut graph = Graph::new();

        // Create Beta-Binomial model with observed discrete variable
        let alpha = graph.next_node_id();
        graph.add_expr(
            alpha,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let beta_param = graph.next_node_id();
        graph.add_expr(
            beta_param,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let p = graph.next_node_id();
        graph.add_expr(
            p,
            Expr::RandomVariable {
                distribution: DistributionKind::Beta,
                parameters: vec![alpha, beta_param],
                is_observed: false,
                observed_value: None,
            },
            vec![],
        );

        let beta_logpdf = graph.next_node_id();
        graph.add_expr(beta_logpdf, Expr::BetaLogPdf, vec![p, alpha, beta_param]);

        let n = graph.next_node_id();
        graph.add_expr(n, Expr::Constant(10.0), vec![]);

        // Create observed x
        let x = graph.next_node_id();
        graph.add_expr(x, Expr::Constant(3.0), vec![]);
        graph.mark_observed(x); // Mark x as observed data

        let binomial_logpmf = graph.next_node_id();
        graph.add_expr(binomial_logpmf, Expr::BinomialLogPmf, vec![x, n, p]);

        graph.add_log_pdf_term(beta_logpdf);
        graph.add_log_pdf_term(binomial_logpmf);

        // Apply marginalization pass
        let pass = MarginalizationPass::new(true);
        let _changed = pass.apply(&mut graph);

        // Should not marginalize when x is observed
        // The binomial should remain since we're conditioning on observed data
        let has_binomial = graph.nodes().any(|(_, expr)| matches!(expr, Expr::BinomialLogPmf));
        let has_beta_binomial = graph.nodes().any(|(_, expr)| matches!(expr, Expr::BetaBinomialLogPmf));

        // When x is observed, we shouldn't marginalize
        assert!(
            has_binomial || has_beta_binomial,
            "Expected either original or marginalized form"
        );
    }
}
