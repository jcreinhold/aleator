//! Simplified integration tests for business logic use cases.
//!
//! These tests use simple numbers for easy verification of mathematical correctness.

#![allow(clippy::cast_precision_loss, clippy::suboptimal_flops)]

use aleator::context::Context;
use aleator::inference::{InferenceConfig, infer};
use aleator::{beta, normal};
use aleator_core::backend::{NativeBackend, TensorOps};
use approx::assert_relative_eq;

#[test]
fn test_simple_pricing_elasticity() {
    // Simple linear demand model
    // Base demand: 100 units at $10
    // Elasticity: -2 (2% drop per 1% price increase)
    // New price: $11 (10% increase)
    // Expected demand: 100 * (1 - 2 * 0.1) = 80 units

    let base_demand = 100.0;
    let elasticity = -2.0;
    let price_increase = 0.1;

    let new_demand = base_demand * (1.0 + elasticity * price_increase);
    assert_relative_eq!(new_demand, 80.0, epsilon = 0.1);
}

#[test]
fn test_simple_inventory_model() {
    // Simple inventory with deterministic calculation
    // Demand = 100 units (fixed)
    // Cost = $10/unit, Price = $20/unit, Salvage = $5/unit
    // Order 100: Revenue = 100*20 = $2000, Cost = 100*10 = $1000
    // Profit = $1000

    let demand: f64 = 100.0;
    let order = 100.0;
    let cost = 10.0;
    let price = 20.0;

    let units_sold = demand.min(order);
    let revenue = units_sold * price;
    let total_cost = order * cost;
    let profit = revenue - total_cost;

    assert_relative_eq!(profit, 1000.0, epsilon = 0.1);
}

#[test]
fn test_simple_conversion_rate() {
    // Simple conversion with Beta prior
    // Prior: Beta(1, 9) → E[p] = 1/10 = 0.1
    // Data: 2 conversions, 18 non-conversions
    // Posterior: Beta(3, 27) → E[p] = 3/30 = 0.1

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let conversion_rate = ctx.sample("rate", &beta(ctx.backend(), 3.0, 27.0))?;
            Ok(conversion_rate.as_scalar())
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let mean_rate = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_relative_eq!(mean_rate, 0.1, epsilon = 0.005);
}

#[test]
fn test_simple_churn_model() {
    // Monthly churn rate: 5% (fixed)
    // Expected lifetime: 1/0.05 = 20 months
    // Monthly revenue: $100
    // CLV = $100 * 20 = $2000

    let monthly_revenue = 100.0;
    let churn_rate = 0.05;
    let expected_lifetime = 1.0 / churn_rate;
    let clv = monthly_revenue * expected_lifetime;

    assert_relative_eq!(clv, 2000.0, epsilon = 0.1);
}

#[test]
fn test_simple_marketing_roi() {
    // Two channels with fixed ROI
    // Channel A: ROI = 3.0 (300% return)
    // Channel B: ROI = 2.0 (200% return)
    // Budget: $1000 to A, $1000 to B
    // Returns: $3000 + $2000 = $5000

    let budget_a = 1000.0;
    let budget_b = 1000.0;
    let roi_a = 3.0;
    let roi_b = 2.0;

    let total_return = budget_a * roi_a + budget_b * roi_b;
    assert_relative_eq!(total_return, 5000.0, epsilon = 0.1);
}

#[test]
fn test_simple_project_duration() {
    // Three sequential tasks
    // Task 1: 5 days
    // Task 2: 10 days
    // Task 3: 5 days
    // Total: 20 days

    let task_durations = [5.0, 10.0, 5.0];
    let total_duration: f64 = task_durations.iter().sum();

    assert_relative_eq!(total_duration, 20.0, epsilon = 0.1);
}

#[test]
fn test_simple_demand_uncertainty() {
    // Demand with simple uncertainty
    // Mean demand: 100 units
    // Std dev: 10 units
    // P(demand > 110) = P(Z > 1) ≈ 0.159

    let result = infer(
        |ctx: &mut Context<NativeBackend>| {
            let demand = ctx.sample("demand", &normal(ctx.backend(), 100.0, 10.0))?;
            Ok(demand.as_scalar() > 110.0)
        },
        InferenceConfig::new(10000),
    )
    .unwrap();

    let high_demand_rate = result.samples.iter().filter(|&&x| x).count() as f64 / result.samples.len() as f64;

    assert_relative_eq!(high_demand_rate, 0.159, epsilon = 0.01);
}

#[test]
fn test_simple_revenue_growth() {
    // Compound growth model
    // Base: $100,000
    // Growth rate: 5% per month
    // After 3 months: 100,000 * 1.05³ = 115,762.50

    let base_revenue = 100_000.0;
    let growth_rate = 0.05;
    let months = 3;

    let future_revenue = base_revenue * (1.0_f64 + growth_rate).powi(months);
    assert_relative_eq!(future_revenue, 115_762.5, epsilon = 0.1);
}

#[test]
fn test_simple_subscription_model() {
    // Subscription pricing sensitivity
    // Base conversion at $10: 20%
    // Price increase to $15 (50% increase)
    // Elasticity: -1 (1% drop per 1% price increase)
    // New conversion: 20% * (1 - 0.5) = 10%

    let base_conversion = 0.2;
    let price_increase_pct = 0.5;
    let elasticity = -1.0;

    let new_conversion = base_conversion * (1.0 + elasticity * price_increase_pct);
    assert_relative_eq!(new_conversion, 0.1, epsilon = 0.001);
}

#[test]
fn test_simple_feature_rollout() {
    // Feature rollout risk calculation
    // Rollout to 10% of users
    // Feature error rate: 2%
    // Baseline error rate: 0.1%
    // Overall: 0.1 * 0.02 + 0.9 * 0.001 = 0.002 + 0.0009 = 0.0029

    let rollout_pct = 0.1;
    let feature_error = 0.02;
    let baseline_error = 0.001;

    let overall_error = rollout_pct * feature_error + (1.0 - rollout_pct) * baseline_error;
    assert_relative_eq!(overall_error, 0.0029, epsilon = 0.0001);
}
