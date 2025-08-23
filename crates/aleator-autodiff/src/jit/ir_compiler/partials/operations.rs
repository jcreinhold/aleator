//! Partial derivatives for mathematical operations.
//!
//! Each function returns the partial derivatives of the operation with respect
//! to its inputs. These are the building blocks for the chain rule in both
//! forward and reverse mode automatic differentiation.

use cranelift::prelude::*;

use crate::jit::ir_compiler::math::{
    emit_cos_approx, emit_digamma_approx, emit_exp_approx, emit_log_approx, emit_sin_approx, emit_trigamma_approx,
};

/// Compute partial derivatives for unary operations.
pub fn unary_operation_partials(
    builder: &mut FunctionBuilder,
    op: &crate::infrastructure::ir::OpType,
    x: Value,
) -> Value {
    use crate::infrastructure::ir::OpType;

    match op {
        OpType::Neg => {
            // ∂(-x)/∂x = -1
            builder.ins().f64const(-1.0)
        }
        OpType::Exp => {
            // ∂(exp(x))/∂x = exp(x)
            emit_exp_approx(builder, x)
        }
        OpType::Log => {
            // ∂(log(x))/∂x = 1/x
            let one = builder.ins().f64const(1.0);
            builder.ins().fdiv(one, x)
        }
        OpType::Sqrt => {
            // ∂(√x)/∂x = 1/(2√x)
            let two = builder.ins().f64const(2.0);
            let sqrt_x = builder.ins().sqrt(x);
            let two_sqrt_x = builder.ins().fmul(two, sqrt_x);
            let one = builder.ins().f64const(1.0);
            builder.ins().fdiv(one, two_sqrt_x)
        }
        OpType::Inv => {
            // ∂(1/x)/∂x = -1/x²
            let x_squared = builder.ins().fmul(x, x);
            let neg_one = builder.ins().f64const(-1.0);
            builder.ins().fdiv(neg_one, x_squared)
        }
        OpType::Exp2 => {
            // ∂(2^x)/∂x = ln(2) * 2^x
            let ln2 = builder.ins().f64const(0.6931471805599453); // ln(2)
            let exp2_x = builder.ins().fexp2(x);
            builder.ins().fmul(ln2, exp2_x)
        }
        OpType::ExpM1 => {
            // ∂(exp(x) - 1)/∂x = exp(x)
            emit_exp_approx(builder, x)
        }
        OpType::Log2 => {
            // ∂(log₂(x))/∂x = 1/(x * ln(2))
            let one = builder.ins().f64const(1.0);
            let ln2 = builder.ins().f64const(0.6931471805599453);
            let x_ln2 = builder.ins().fmul(x, ln2);
            builder.ins().fdiv(one, x_ln2)
        }
        OpType::Log10 => {
            // ∂(log₁₀(x))/∂x = 1/(x * ln(10))
            let one = builder.ins().f64const(1.0);
            let ln10 = builder.ins().f64const(2.302585092994046);
            let x_ln10 = builder.ins().fmul(x, ln10);
            builder.ins().fdiv(one, x_ln10)
        }
        OpType::Ln1p => {
            // ∂(ln(1 + x))/∂x = 1/(1 + x)
            let one = builder.ins().f64const(1.0);
            let one_plus_x = builder.ins().fadd(one, x);
            builder.ins().fdiv(one, one_plus_x)
        }
        OpType::Cbrt => {
            // ∂(∛x)/∂x = 1/(3 * ∛(x²))
            let three = builder.ins().f64const(3.0);
            let x_squared = builder.ins().fmul(x, x);
            let cbrt_x_squared = builder.ins().fcbrt(x_squared);
            let three_cbrt = builder.ins().fmul(three, cbrt_x_squared);
            let one = builder.ins().f64const(1.0);
            builder.ins().fdiv(one, three_cbrt)
        }
        OpType::Signum => {
            // ∂(sign(x))/∂x = 0 (almost everywhere)
            builder.ins().f64const(0.0)
        }
        OpType::Sin => {
            // ∂(sin(x))/∂x = cos(x)
            emit_cos_approx(builder, x)
        }
        OpType::Cos => {
            // ∂(cos(x))/∂x = -sin(x)
            let sin_x = emit_sin_approx(builder, x);
            builder.ins().fneg(sin_x)
        }
        OpType::Tan => {
            // ∂(tan(x))/∂x = sec²(x) = 1/cos²(x)
            let cos_x = emit_cos_approx(builder, x);
            let cos_squared = builder.ins().fmul(cos_x, cos_x);
            let one = builder.ins().f64const(1.0);
            builder.ins().fdiv(one, cos_squared)
        }
        OpType::Sinh => {
            // ∂(sinh(x))/∂x = cosh(x)
            builder.ins().fcosh(x)
        }
        OpType::Cosh => {
            // ∂(cosh(x))/∂x = sinh(x)
            builder.ins().fsinh(x)
        }
        OpType::Tanh => {
            // ∂(tanh(x))/∂x = sech²(x) = 1 - tanh²(x)
            let tanh_x = builder.ins().ftanh(x);
            let tanh_squared = builder.ins().fmul(tanh_x, tanh_x);
            let one = builder.ins().f64const(1.0);
            builder.ins().fsub(one, tanh_squared)
        }
        OpType::Floor | OpType::Ceil | OpType::Round | OpType::Trunc => {
            // These operations have zero derivative almost everywhere
            builder.ins().f64const(0.0)
        }
        OpType::Fract => {
            // ∂(fract(x))/∂x = 1 (except at integer values)
            builder.ins().f64const(1.0)
        }
        OpType::LogGamma => {
            // ∂(ln(Γ(x)))/∂x = ψ(x) (digamma function)
            emit_digamma_approx(builder, x)
        }
        OpType::Sigmoid => {
            // ∂(σ(x))/∂x = σ(x) * (1 - σ(x))
            let one = builder.ins().f64const(1.0);
            let neg_x = builder.ins().fneg(x);
            let exp_neg_x = emit_exp_approx(builder, neg_x);
            let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
            let sigmoid = builder.ins().fdiv(one, one_plus_exp);
            let one_minus_sigmoid = builder.ins().fsub(one, sigmoid);
            builder.ins().fmul(sigmoid, one_minus_sigmoid)
        }
        OpType::Digamma => {
            // ∂(ψ(x))/∂x = ψ'(x) (trigamma function)
            emit_trigamma_approx(builder, x)
        }
        OpType::Abs => {
            // ∂(|x|)/∂x = sign(x)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);

            // Create sign(x) using comparisons
            let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, x, zero);
            let is_negative = builder.ins().fcmp(FloatCC::LessThan, x, zero);
            let pos_val = builder.ins().select(is_positive, one, zero);
            let neg_val = builder.ins().select(is_negative, neg_one, zero);
            builder.ins().fadd(pos_val, neg_val)
        }
        _ => {
            // For any unimplemented operations, return 0
            builder.ins().f64const(0.0)
        }
    }
}

/// Compute partial derivatives for binary operations.
///
/// Returns (∂f/∂x, ∂f/∂y)
pub fn binary_operation_partials(
    builder: &mut FunctionBuilder,
    op: &crate::infrastructure::ir::OpType,
    x: Value,
    y: Value,
) -> (Value, Value) {
    use crate::infrastructure::ir::OpType;

    match op {
        OpType::Add => {
            // ∂(x + y)/∂x = 1, ∂(x + y)/∂y = 1
            let one = builder.ins().f64const(1.0);
            (one, one)
        }
        OpType::Sub => {
            // ∂(x - y)/∂x = 1, ∂(x - y)/∂y = -1
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);
            (one, neg_one)
        }
        OpType::Mul => {
            // ∂(x * y)/∂x = y, ∂(x * y)/∂y = x
            (y, x)
        }
        OpType::Div => {
            // ∂(x / y)/∂x = 1/y, ∂(x / y)/∂y = -x/y²
            let one = builder.ins().f64const(1.0);
            let one_over_y = builder.ins().fdiv(one, y);
            let y_squared = builder.ins().fmul(y, y);
            let neg_x = builder.ins().fneg(x);
            let neg_x_over_y_squared = builder.ins().fdiv(neg_x, y_squared);
            (one_over_y, neg_x_over_y_squared)
        }
        OpType::Pow => {
            // ∂(x^y)/∂x = y * x^(y-1)
            // ∂(x^y)/∂y = x^y * ln(x)
            let one = builder.ins().f64const(1.0);
            let y_minus_1 = builder.ins().fsub(y, one);
            let x_pow_y_minus_1 = builder.ins().fpow(x, y_minus_1);
            let partial_x = builder.ins().fmul(y, x_pow_y_minus_1);

            let x_pow_y = builder.ins().fpow(x, y);
            let ln_x = emit_log_approx(builder, x);
            let partial_y = builder.ins().fmul(x_pow_y, ln_x);

            (partial_x, partial_y)
        }
        OpType::Max => {
            // ∂max(x, y)/∂x = 1 if x > y, 0 otherwise
            // ∂max(x, y)/∂y = 1 if y > x, 0 otherwise
            let one = builder.ins().f64const(1.0);
            let zero = builder.ins().f64const(0.0);
            let x_greater = builder.ins().fcmp(FloatCC::GreaterThan, x, y);
            let y_greater = builder.ins().fcmp(FloatCC::GreaterThan, y, x);
            let partial_x = builder.ins().select(x_greater, one, zero);
            let partial_y = builder.ins().select(y_greater, one, zero);
            (partial_x, partial_y)
        }
        OpType::Min => {
            // ∂min(x, y)/∂x = 1 if x < y, 0 otherwise
            // ∂min(x, y)/∂y = 1 if y < x, 0 otherwise
            let one = builder.ins().f64const(1.0);
            let zero = builder.ins().f64const(0.0);
            let x_less = builder.ins().fcmp(FloatCC::LessThan, x, y);
            let y_less = builder.ins().fcmp(FloatCC::LessThan, y, x);
            let partial_x = builder.ins().select(x_less, one, zero);
            let partial_y = builder.ins().select(y_less, one, zero);
            (partial_x, partial_y)
        }
        OpType::Atan2 => {
            // ∂atan2(y, x)/∂y = x/(x² + y²)
            // ∂atan2(y, x)/∂x = -y/(x² + y²)
            let x_squared = builder.ins().fmul(x, x);
            let y_squared = builder.ins().fmul(y, y);
            let sum_squares = builder.ins().fadd(x_squared, y_squared);
            let partial_y = builder.ins().fdiv(x, sum_squares);
            let neg_y = builder.ins().fneg(y);
            let partial_x = builder.ins().fdiv(neg_y, sum_squares);
            (partial_x, partial_y)
        }
        OpType::Copysign => {
            // ∂copysign(x, y)/∂x = sign(y)
            // ∂copysign(x, y)/∂y = 0 (discontinuous)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);

            // sign(y)
            let is_positive = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, y, zero);
            let sign_y = builder.ins().select(is_positive, one, neg_one);

            (sign_y, zero)
        }
        _ => {
            // For any unimplemented operations, return 0
            let zero = builder.ins().f64const(0.0);
            (zero, zero)
        }
    }
}

/// Compute partial derivatives for ternary operations.
///
/// Returns (∂f/∂x, ∂f/∂y, ∂f/∂z)
pub fn ternary_operation_partials(
    builder: &mut FunctionBuilder,
    op: &crate::infrastructure::ir::OpType,
    x: Value,
    y: Value,
    z: Value,
) -> (Value, Value, Value) {
    use crate::infrastructure::ir::OpType;

    match op {
        OpType::MulAdd => {
            // ∂(x*y + z)/∂x = y
            // ∂(x*y + z)/∂y = x
            // ∂(x*y + z)/∂z = 1
            let one = builder.ins().f64const(1.0);
            (y, x, one)
        }
        _ => {
            // For any unimplemented operations, return 0
            let zero = builder.ins().f64const(0.0);
            (zero, zero, zero)
        }
    }
}
