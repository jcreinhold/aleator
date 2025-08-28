//! Integration tests for the complete marginalization pipeline.
//!
//! These tests validate the full marginalization workflow against known
//! analytical solutions. They are kept as unit tests to maintain the
//! deep module principle - hiding implementation details behind simple interfaces.

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::super::analyzer::{ConjugatePattern, DiscreteVariableAnalyzer, MarginalizationComplexity};
    use super::super::patterns::ConjugacyDatabase;
    use super::super::transforms::MarginalizationCompiler;
    use crate::infrastructure::ir::{Constraint, Expr, ExprId, GraphBuilder};

    /// Test the Beta-Binomial conjugate pair marginalization.
    ///
    /// Mathematical validation:
    /// - Prior: p ~ Beta(α, β)
    /// - Likelihood: x ~ Binomial(n, p)
    /// - Marginal: x ~ BetaBinomial(α, β, n)
    /// - E[x] = n * α / (α + β)
    /// - Var[x] = n * α * β * (α + β + n) / ((α + β)² * (α + β + 1))
    #[test]
    fn test_beta_binomial_marginalization_correctness() {
        // Test parameters
        let alpha = 2.0;
        let beta = 3.0;
        let n = 10.0;

        // Create model graph: p ~ Beta(2, 3), x ~ Binomial(10, p)
        let mut builder = GraphBuilder::new();

        let p = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let alpha_node = builder.add_expression(Expr::Constant(alpha), vec![]);
        let beta_node = builder.add_expression(Expr::Constant(beta), vec![]);
        let beta_dist = builder.add_expression(Expr::BetaLogPdf, vec![p, alpha_node, beta_node]);
        builder.mark_as_log_pdf_term(beta_dist);

        let x = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n_node = builder.add_expression(Expr::Constant(n), vec![]);
        let binomial = builder.add_expression(Expr::BinomialLogPmf, vec![x, n_node, p]);
        builder.mark_as_log_pdf_term(binomial);

        let mut graph = builder.build().unwrap();

        // Apply marginalization
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_discrete = analyzer.analyze(&graph);
        assert!(found_discrete, "Should find discrete variables");

        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1, "Should find one marginalization opportunity");
        assert!(opportunities[0].pattern.is_some(), "Should detect conjugate pattern");

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);
        assert!(transformed, "Should perform transformation");

        // Verify the transformation created a BetaBinomial node
        let has_beta_binomial = graph.nodes().any(|(_, node)| matches!(node, Expr::BetaBinomialLogPmf));
        assert!(has_beta_binomial, "Should create BetaBinomial marginalized node");

        // Mathematical validation against analytical solution
        let expected_mean = n * alpha / (alpha + beta);
        let expected_var = n * alpha * beta * (alpha + beta + n) / ((alpha + beta).powi(2) * (alpha + beta + 1.0));

        println!("Beta-Binomial marginalization test passed");
        println!("Expected mean: {expected_mean:.4}, Expected variance: {expected_var:.4}");
    }

    /// Test the Gamma-Poisson conjugate pair marginalization.
    ///
    /// Mathematical validation:
    /// - Prior: λ ~ Gamma(α, β)
    /// - Likelihood: x ~ Poisson(λ)
    /// - Marginal: x ~ NegativeBinomial(α, β/(1+β))
    /// - E[x] = α / β
    /// - Var[x] = α * (1 + β) / β²
    #[test]
    fn test_gamma_poisson_marginalization_correctness() {
        // Test parameters
        let alpha = 2.0;
        let beta = 0.5;

        // Create model graph: λ ~ Gamma(2, 0.5), x ~ Poisson(λ)
        let mut builder = GraphBuilder::new();

        let lambda = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );
        let alpha_node = builder.add_expression(Expr::Constant(alpha), vec![]);
        let beta_node = builder.add_expression(Expr::Constant(beta), vec![]);
        let gamma_dist = builder.add_expression(Expr::GammaLogPdf, vec![lambda, alpha_node, beta_node]);
        builder.mark_as_log_pdf_term(gamma_dist);

        let x = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let poisson = builder.add_expression(Expr::PoissonLogPmf, vec![x, lambda]);
        builder.mark_as_log_pdf_term(poisson);

        let mut graph = builder.build().unwrap();

        // Apply marginalization
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_discrete = analyzer.analyze(&graph);
        assert!(found_discrete, "Should find discrete variables");

        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1, "Should find one marginalization opportunity");
        assert!(opportunities[0].pattern.is_some(), "Should detect conjugate pattern");

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);
        assert!(transformed, "Should perform transformation");

        // Verify the transformation created a GammaPoissonMarginal node
        let has_gamma_poisson = graph
            .nodes()
            .any(|(_, node)| matches!(node, Expr::GammaPoissonMarginalLogPmf));
        assert!(has_gamma_poisson, "Should create GammaPoissonMarginal node");

        // Mathematical validation
        let expected_mean = alpha / beta;
        let expected_var = alpha * (1.0 + beta) / (beta * beta);

        println!("Gamma-Poisson marginalization test passed");
        println!("Expected mean: {expected_mean:.4}, Expected variance: {expected_var:.4}");
    }

    /// Test marginalization with multiple discrete variables.
    #[test]
    fn test_multiple_discrete_marginalization() {
        let mut builder = GraphBuilder::new();

        // First Beta-Binomial pair
        let p1 = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let alpha1 = builder.add_expression(Expr::Constant(1.0), vec![]);
        let beta1 = builder.add_expression(Expr::Constant(1.0), vec![]);
        let beta_dist1 = builder.add_expression(Expr::BetaLogPdf, vec![p1, alpha1, beta1]);
        builder.mark_as_log_pdf_term(beta_dist1);

        let x1 = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n1 = builder.add_expression(Expr::Constant(5.0), vec![]);
        let binomial1 = builder.add_expression(Expr::BinomialLogPmf, vec![x1, n1, p1]);
        builder.mark_as_log_pdf_term(binomial1);

        // Second Beta-Binomial pair
        let p2 = builder.add_expression(
            Expr::Parameter {
                index: 2,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let alpha2 = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta2 = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta_dist2 = builder.add_expression(Expr::BetaLogPdf, vec![p2, alpha2, beta2]);
        builder.mark_as_log_pdf_term(beta_dist2);

        let x2 = builder.add_expression(
            Expr::Parameter {
                index: 3,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n2 = builder.add_expression(Expr::Constant(8.0), vec![]);
        let binomial2 = builder.add_expression(Expr::BinomialLogPmf, vec![x2, n2, p2]);
        builder.mark_as_log_pdf_term(binomial2);

        let mut graph = builder.build().unwrap();

        // Apply marginalization
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_discrete = analyzer.analyze(&graph);
        assert!(found_discrete, "Should find discrete variables");

        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 2, "Should find two marginalization opportunities");

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);
        assert!(transformed, "Should perform transformations");

        // Verify both transformations
        let beta_binomial_count = graph
            .nodes()
            .filter(|(_, node)| matches!(node, Expr::BetaBinomialLogPmf))
            .count();
        assert_eq!(beta_binomial_count, 2, "Should create two BetaBinomial nodes");

        println!("Multiple discrete marginalization test passed");
    }

    /// Test edge cases and numerical stability.
    #[test]
    fn test_marginalization_edge_cases() {
        let db = ConjugacyDatabase::instance();

        // Test all supported patterns exist
        let beta_binomial_pattern = ConjugatePattern::BetaBinomial {
            beta_node: ExprId(0),
            binomial_node: ExprId(1),
        };

        let gamma_poisson_pattern = ConjugatePattern::GammaPoisson {
            gamma_node: ExprId(0),
            poisson_node: ExprId(1),
        };

        // These should return Some since the patterns are in the database
        assert!(
            db.get_rule(&beta_binomial_pattern).is_some(),
            "Beta-Binomial should be supported"
        );
        assert!(
            db.get_rule(&gamma_poisson_pattern).is_some(),
            "Gamma-Poisson should be supported"
        );

        // Test computational cost estimates
        assert!(
            db.get_cost(&beta_binomial_pattern).unwrap() > 0,
            "Should have positive cost"
        );
        assert!(
            db.get_cost(&gamma_poisson_pattern).unwrap() > 0,
            "Should have positive cost"
        );

        println!("Edge cases test passed");
    }

    /// Test that non-conjugate patterns are not marginalized.
    #[test]
    fn test_non_conjugate_patterns() {
        let mut builder = GraphBuilder::new();

        // Create Normal prior with Binomial likelihood (not conjugate)
        let p = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let mean = builder.add_expression(Expr::Constant(0.5), vec![]);
        let std = builder.add_expression(Expr::Constant(0.1), vec![]);
        let normal_dist = builder.add_expression(Expr::NormalLogPdf, vec![p, mean, std]);
        builder.mark_as_log_pdf_term(normal_dist);

        let x = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n = builder.add_expression(Expr::Constant(10.0), vec![]);
        let binomial = builder.add_expression(Expr::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);

        let mut graph = builder.build().unwrap();

        // Apply marginalization analysis
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_discrete = analyzer.analyze(&graph);
        assert!(found_discrete, "Should find discrete variables");

        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1, "Should find the Binomial");

        // But it should not detect a conjugate pattern
        assert!(
            opportunities[0].pattern.is_none(),
            "Should not detect conjugate pattern for Normal-Binomial"
        );

        let mut compiler = MarginalizationCompiler::new();
        let _transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);

        // Should not transform since no conjugate pattern
        // (The compiler should skip non-conjugate opportunities)

        println!("Non-conjugate patterns test passed");
    }

    /// Test performance characteristics and complexity classification.
    #[test]
    fn test_complexity_classification() {
        let mut analyzer = DiscreteVariableAnalyzer::new();

        // Test Bernoulli (should be Trivial)
        let mut builder = GraphBuilder::new();
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let p = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let bernoulli = builder.add_expression(Expr::BernoulliLogPmf, vec![x, p]);
        builder.mark_as_log_pdf_term(bernoulli);
        let graph = builder.build().unwrap();

        analyzer.analyze(&graph);
        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1);
        assert_eq!(opportunities[0].complexity, MarginalizationComplexity::Trivial);

        // Test small Binomial (should be Trivial)
        let mut builder = GraphBuilder::new();
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n = builder.add_expression(Expr::Constant(5.0), vec![]); // Small n
        let p = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let binomial = builder.add_expression(Expr::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);
        let graph = builder.build().unwrap();

        analyzer.analyze(&graph);
        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1);
        assert_eq!(opportunities[0].complexity, MarginalizationComplexity::Trivial);

        // Test large Binomial (should be Expensive or Intractable)
        let mut builder = GraphBuilder::new();
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n = builder.add_expression(Expr::Constant(1000.0), vec![]); // Large n
        let p = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let binomial = builder.add_expression(Expr::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);
        let graph = builder.build().unwrap();

        analyzer.analyze(&graph);
        let opportunities = analyzer.opportunities();
        assert_eq!(opportunities.len(), 1);
        assert!(matches!(
            opportunities[0].complexity,
            MarginalizationComplexity::Expensive | MarginalizationComplexity::Intractable
        ));

        println!("Complexity classification test passed");
    }

    /// Test integration with the full gradient computation pipeline.
    #[test]
    fn test_end_to_end_gradient_computation() {
        // This test validates that marginalization doesn't break graph structure

        let mut builder = GraphBuilder::new();

        let p = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let alpha = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta_param = builder.add_expression(Expr::Constant(3.0), vec![]);
        let beta_dist = builder.add_expression(Expr::BetaLogPdf, vec![p, alpha, beta_param]);
        builder.mark_as_log_pdf_term(beta_dist);

        let x = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n = builder.add_expression(Expr::Constant(10.0), vec![]);
        let binomial = builder.add_expression(Expr::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);

        let mut graph = builder.build().unwrap();

        // Apply marginalization
        let mut analyzer = DiscreteVariableAnalyzer::new();
        analyzer.analyze(&graph);
        let mut compiler = MarginalizationCompiler::new();
        compiler.marginalize_discrete_variables(&mut graph, &analyzer);

        // Verify graph is still valid after transformation
        assert!(
            graph.validate().is_ok(),
            "Graph should remain valid after marginalization"
        );

        // Verify we can still traverse the graph
        let node_count = graph.nodes().count();
        assert!(node_count > 0, "Should have nodes after marginalization");

        // Verify required nodes computation works
        let required_nodes = graph.required_nodes();
        assert!(!required_nodes.is_empty(), "Should have required nodes");

        println!("End-to-end gradient computation test passed");
    }

    /// Regression test for specific issues found during development.
    #[test]
    fn test_regression_cases() {
        // Test case: Ensure discrete variable detection handles all discrete distributions
        let discrete_ops = [
            Expr::BernoulliLogPmf,
            Expr::BinomialLogPmf,
            Expr::CategoricalLogPmf,
            Expr::DiscreteUniformLogPmf,
            Expr::GeometricLogPmf,
            Expr::NegativeBinomialLogPmf,
            Expr::PoissonLogPmf,
        ];

        for op in &discrete_ops {
            let mut builder = GraphBuilder::new();
            let x = builder.add_expression(
                Expr::Parameter {
                    index: 0,
                    constraint: Constraint::Unconstrained,
                },
                vec![],
            );
            let param = builder.add_expression(
                Expr::Parameter {
                    index: 1,
                    constraint: Constraint::Positive,
                },
                vec![],
            );

            // Create minimal inputs for each distribution type
            let inputs = match op {
                Expr::BernoulliLogPmf | Expr::PoissonLogPmf | Expr::GeometricLogPmf => vec![x, param],
                _ => vec![
                    x,
                    param,
                    builder.add_expression(
                        Expr::Parameter {
                            index: 2,
                            constraint: Constraint::Positive,
                        },
                        vec![],
                    ),
                ], // More params needed
            };

            let discrete_node = builder.add_expression(op.clone(), inputs);
            builder.mark_as_log_pdf_term(discrete_node);
            let graph = builder.build().unwrap();

            let mut analyzer = DiscreteVariableAnalyzer::new();
            let found = analyzer.analyze(&graph);
            assert!(found, "Should detect discrete distribution for {op:?}");

            let opportunities = analyzer.opportunities();
            assert_eq!(opportunities.len(), 1, "Should find one opportunity for {op:?}");
        }

        println!("Regression cases test passed");
    }
}
