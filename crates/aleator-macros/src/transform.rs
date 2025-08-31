//! AST transformation for parameter naming.
//!
//! We use the visitor pattern to traverse the syntax tree and
//! rewrite sampling calls. This approach handles nested expressions
//! and preserves all other code unchanged.

use syn::{
    Expr, ExprMethodCall, ItemFn, Local, Pat, PatIdent,
    visit_mut::{self, VisitMut},
};

pub struct ModelTransformer;

impl ModelTransformer {
    pub fn transform(mut func: ItemFn) -> ItemFn {
        let mut visitor = SampleVisitor;
        visitor.visit_item_fn_mut(&mut func);
        func
    }
}

struct SampleVisitor;

impl VisitMut for SampleVisitor {
    fn visit_local_mut(&mut self, local: &mut Local) {
        // Only transform let bindings with simple identifiers
        if let Pat::Ident(PatIdent { ident, .. }) = &local.pat {
            if let Some(init) = &mut local.init {
                transform_expr(&mut init.expr, &ident.to_string());
            }
        }

        // Continue traversing
        visit_mut::visit_local_mut(self, local);
    }
}

/// Transform sampling expressions to include parameter name.
///
/// We handle both direct calls and try expressions:
/// - `ctx.sample(&dist)` → `ctx.sample_named("name", &dist)`
/// - `ctx.sample(&dist)?` → `ctx.sample_named("name", &dist)?`
fn transform_expr(expr: &mut Expr, param_name: &str) {
    match expr {
        Expr::Try(try_expr) => {
            // Recurse into the inner expression
            transform_expr(&mut try_expr.expr, param_name);
        }
        Expr::MethodCall(call) => {
            transform_method_call(call, param_name);
        }
        _ => {}
    }
}

fn transform_method_call(call: &mut ExprMethodCall, param_name: &str) {
    // Only transform sample and observe calls
    let method_name = call.method.to_string();

    match method_name.as_str() {
        "sample" => {
            // Change to sample_named
            call.method = syn::Ident::new("sample_named", call.method.span());

            // Insert name as first argument
            let name_lit = syn::LitStr::new(param_name, call.method.span());
            let name_expr: Expr = syn::parse_quote!(#name_lit);
            call.args.insert(0, name_expr);
        }
        "observe" if has_variable_name(param_name) => {
            // For observations with meaningful names
            call.method = syn::Ident::new("observe_named", call.method.span());

            let name_lit = syn::LitStr::new(param_name, call.method.span());
            let name_expr: Expr = syn::parse_quote!(#name_lit);
            call.args.insert(0, name_expr);
        }
        _ => {}
    }
}

/// Check if this looks like a meaningful variable name.
///
/// We skip transforming observations only for the single underscore `_`,
/// which is Rust's explicit "ignore this" pattern. Names like `_theta`
/// are still valid parameter names that should be transformed.
fn has_variable_name(name: &str) -> bool {
    name != "_"
}
