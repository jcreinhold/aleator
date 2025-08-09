//! Math library function integration.
//!
//! This module manages the integration of external math library functions
//! (libcalls) with the JIT compiler. These functions provide mathematical
//! operations that are more efficient or accurate when implemented in
//! optimized system libraries (libm) rather than compiled inline.
//!
//! Design rationale: Math functions like log() and exp() require careful
//! numerical implementation with proper handling of edge cases. Rather than
//! implement these ourselves, we delegate to proven system math libraries
//! and manage the FFI integration here.

use cranelift_codegen::ir::{AbiParam, Signature, types};
use cranelift_codegen::isa::CallConv;
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module};
use std::collections::HashMap;

use crate::autodiff::error::AutodiffError;

/// Registry of math library functions available for JIT compilation.
///
/// This manages the declaration and lookup of external math functions,
/// providing a clean interface for instruction compilers to call
/// mathematical operations implemented in system libraries.
#[derive(Debug, Clone)]
pub struct LibcallRegistry {
    /// Registered function signatures and metadata
    functions: HashMap<MathFunction, LibcallInfo>,
}

/// Available math library functions.
///
/// This enum represents the mathematical functions we can call from
/// generated code. Each function maps to a standard library implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathFunction {
    /// Natural logarithm: log(x)
    Log,
    /// Exponential function: exp(x) = e^x
    Exp,
    /// Square root: sqrt(x)
    Sqrt,
    /// Sine: sin(x)
    Sin,
    /// Cosine: cos(x)
    Cos,
    /// Tangent: tan(x)
    Tan,
}

/// Information about a declared libcall function.
#[derive(Debug, Clone)]
struct LibcallInfo {
    /// Function ID in the JIT module
    func_id: Option<FuncId>,
    /// Function signature for calls
    signature: Signature,
    /// External symbol name
    symbol_name: &'static str,
}

impl LibcallRegistry {
    /// Create a new libcall registry.
    ///
    /// This initializes the registry with standard mathematical functions
    /// but doesn't declare them in any module yet. Declaration happens
    /// later when `register_with_module` is called.
    pub fn new() -> Self {
        let mut functions = HashMap::new();

        // Register standard mathematical functions
        functions.insert(MathFunction::Log, LibcallInfo::new("log", Self::f64_to_f64_signature()));
        functions.insert(MathFunction::Exp, LibcallInfo::new("exp", Self::f64_to_f64_signature()));
        functions.insert(
            MathFunction::Sqrt,
            LibcallInfo::new("sqrt", Self::f64_to_f64_signature()),
        );
        functions.insert(MathFunction::Sin, LibcallInfo::new("sin", Self::f64_to_f64_signature()));
        functions.insert(MathFunction::Cos, LibcallInfo::new("cos", Self::f64_to_f64_signature()));
        functions.insert(MathFunction::Tan, LibcallInfo::new("tan", Self::f64_to_f64_signature()));

        Self { functions }
    }

    /// Register all libcalls with a JIT module.
    ///
    /// This declares external functions in the module, making them available
    /// for calling from generated code. Must be called during module setup
    /// before any functions that use libcalls are compiled.
    ///
    /// # Errors
    ///
    /// Returns error if function declaration fails. This typically indicates
    /// a problem with the JIT module or incompatible function signatures.
    pub fn register_with_module(&mut self, module: &mut JITModule) -> Result<(), AutodiffError> {
        for (math_func, info) in &mut self.functions {
            let func_id = module
                .declare_function(info.symbol_name, Linkage::Import, &info.signature)
                .map_err(|e| {
                    AutodiffError::Compilation(format!("Failed to declare libcall {}: {e}", info.symbol_name))
                })?;

            info.func_id = Some(func_id);

            tracing::debug!("Registered libcall: {} -> {:?}", info.symbol_name, func_id);
        }

        tracing::debug!("Registered {} math libcalls", self.functions.len());
        Ok(())
    }

    /// Get the function ID for a math function.
    ///
    /// Returns the Cranelift function ID that can be used to generate
    /// call instructions. The function must have been registered with
    /// a module first.
    ///
    /// # Returns
    ///
    /// - `Some(func_id)` if the function is available and registered
    /// - `None` if the function hasn't been registered or isn't available
    pub fn get_function_id(&self, func: MathFunction) -> Option<FuncId> {
        self.functions.get(&func)?.func_id
    }

    /// Check if a math function is available.
    ///
    /// This checks whether the function has been successfully registered
    /// with a JIT module and is ready for use in generated code.
    pub fn is_available(&self, func: MathFunction) -> bool {
        self.get_function_id(func).is_some()
    }

    /// Get the signature for a math function.
    ///
    /// This returns the function signature needed to generate correct
    /// call instructions. Useful for instruction compilers that need
    /// to verify parameter types.
    pub fn get_signature(&self, func: MathFunction) -> Option<&Signature> {
        self.functions.get(&func).map(|info| &info.signature)
    }

    /// List all available math functions.
    ///
    /// Returns a vector of all math functions that have been successfully
    /// registered and are available for use.
    pub fn available_functions(&self) -> Vec<MathFunction> {
        self.functions
            .iter()
            .filter_map(|(func, info)| if info.func_id.is_some() { Some(*func) } else { None })
            .collect()
    }

    /// Create a signature for f64 -> f64 functions.
    ///
    /// Most mathematical functions take a single f64 parameter and return
    /// an f64 result. This helper creates the appropriate signature.
    fn f64_to_f64_signature() -> Signature {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(types::F64));
        sig.returns.push(AbiParam::new(types::F64));
        sig
    }
}

impl LibcallInfo {
    /// Create new libcall information.
    fn new(symbol_name: &'static str, signature: Signature) -> Self {
        Self {
            func_id: None,
            signature,
            symbol_name,
        }
    }
}

impl Default for LibcallRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MathFunction {
    /// Get the standard library symbol name for this function.
    ///
    /// This returns the symbol name that should be available in the
    /// system's math library (typically libm).
    pub fn symbol_name(self) -> &'static str {
        match self {
            MathFunction::Log => "log",
            MathFunction::Exp => "exp",
            MathFunction::Sqrt => "sqrt",
            MathFunction::Sin => "sin",
            MathFunction::Cos => "cos",
            MathFunction::Tan => "tan",
        }
    }

    /// Get a human-readable description of the function.
    ///
    /// This is useful for error messages and debugging output.
    pub fn description(self) -> &'static str {
        match self {
            MathFunction::Log => "natural logarithm",
            MathFunction::Exp => "exponential function",
            MathFunction::Sqrt => "square root",
            MathFunction::Sin => "sine",
            MathFunction::Cos => "cosine",
            MathFunction::Tan => "tangent",
        }
    }

    /// Check if this function requires special handling for edge cases.
    ///
    /// Some mathematical functions have special numerical considerations
    /// that instruction compilers should be aware of.
    pub fn has_edge_cases(self) -> bool {
        match self {
            MathFunction::Log => true,  // log(0) = -inf, log(negative) = NaN
            MathFunction::Exp => true,  // exp(large) = inf, exp(-large) = 0
            MathFunction::Sqrt => true, // sqrt(negative) = NaN
            MathFunction::Sin | MathFunction::Cos | MathFunction::Tan => false,
        }
    }

    /// Get all available math functions.
    ///
    /// This returns all math functions that can be registered with
    /// the libcall registry.
    pub fn all() -> &'static [MathFunction] {
        &[
            MathFunction::Log,
            MathFunction::Exp,
            MathFunction::Sqrt,
            MathFunction::Sin,
            MathFunction::Cos,
            MathFunction::Tan,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_jit::JITBuilder;

    #[test]
    fn test_registry_creation() {
        let registry = LibcallRegistry::new();

        // All standard functions should be registered but not yet available
        for &func in MathFunction::all() {
            assert!(!registry.is_available(func));
            assert!(registry.get_signature(func).is_some());
        }
    }

    #[test]
    fn test_function_metadata() {
        for &func in MathFunction::all() {
            // All functions should have symbol names and descriptions
            assert!(!func.symbol_name().is_empty());
            assert!(!func.description().is_empty());

            // Edge case detection should be consistent
            let _has_edge_cases = func.has_edge_cases();
        }
    }

    #[test]
    fn test_signature_creation() {
        let sig = LibcallRegistry::f64_to_f64_signature();

        assert_eq!(sig.params.len(), 1);
        assert_eq!(sig.returns.len(), 1);
        assert_eq!(sig.params[0].value_type, types::F64);
        assert_eq!(sig.returns[0].value_type, types::F64);
    }

    #[test]
    fn test_module_registration() {
        let mut registry = LibcallRegistry::new();

        // Create a test JIT module
        let builder = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        let mut module = JITModule::new(builder);

        // Registration should succeed
        registry.register_with_module(&mut module).unwrap();

        // All functions should now be available
        for &func in MathFunction::all() {
            assert!(registry.is_available(func));
            assert!(registry.get_function_id(func).is_some());
        }

        // Available functions list should contain all functions
        let available = registry.available_functions();
        assert_eq!(available.len(), MathFunction::all().len());
    }

    #[test]
    fn test_edge_case_classification() {
        // Functions with known edge cases
        assert!(MathFunction::Log.has_edge_cases());
        assert!(MathFunction::Exp.has_edge_cases());
        assert!(MathFunction::Sqrt.has_edge_cases());

        // Trigonometric functions are generally well-behaved
        assert!(!MathFunction::Sin.has_edge_cases());
        assert!(!MathFunction::Cos.has_edge_cases());
        assert!(!MathFunction::Tan.has_edge_cases());
    }
}
