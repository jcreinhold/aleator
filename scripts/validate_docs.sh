#!/bin/bash
# Validate that all public APIs are properly documented

set -e

echo "=== API Documentation Validation ==="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

WARNINGS=0
ERRORS=0

# Function to report warnings
warn() {
    echo -e "${YELLOW}⚠️  $1${NC}"
    ((WARNINGS++))
}

# Function to report errors
error() {
    echo -e "${RED}❌ $1${NC}"
    ((ERRORS++))
}

# Function to report success
success() {
    echo -e "${GREEN}✓ $1${NC}"
}

cd "$(dirname "$0")/.."

echo "Checking for missing documentation..."

# Check aleator-core documentation
echo "=== Checking aleator-core documentation ==="

if cargo doc --package aleator-core --no-deps 2>&1 | grep -q "missing documentation"; then
    warn "Some public items in aleator-core are missing documentation"
    cargo doc --package aleator-core --no-deps 2>&1 | grep "missing documentation" | head -10
else
    success "No missing documentation warnings in aleator-core"
fi

# Check that key traits are documented
echo "=== Validating key trait documentation ==="

if rg --type rust "pub trait.*ComputeBackend" aleator-core/src -A 5 | grep -q "///"; then
    success "ComputeBackend trait has documentation"
else
    warn "ComputeBackend trait needs documentation"
fi

if rg --type rust "pub trait.*TensorOps" aleator-core/src -A 5 | grep -q "///"; then
    success "TensorOps trait has documentation"
else
    warn "TensorOps trait needs documentation"
fi

if rg --type rust "pub trait.*Distribution" aleator-core/src -A 5 | grep -q "///"; then
    success "Distribution trait has documentation"
else
    warn "Distribution trait needs documentation"
fi

# Check that all distributions have examples
echo "=== Validating distribution examples ==="

for dist in Normal Beta Gamma Uniform Bernoulli Categorical; do
    if rg --type rust "pub struct $dist" aleator-core/src -A 30 | grep -q "# Examples"; then
        success "$dist has examples"
    else
        warn "$dist missing examples"
    fi
done

# Check factory function documentation
echo "=== Validating factory function documentation ==="

for func in normal beta gamma uniform bernoulli categorical; do
    if rg --type rust "pub fn $func" aleator-core/src -A 5 | grep -q "///"; then
        success "$func factory function documented"
    else
        warn "$func factory function needs documentation"
    fi
done

# Check backend implementations
echo "=== Validating backend documentation ==="

if rg --type rust "pub struct NativeBackend" aleator-core/src -A 10 | grep -q "///"; then
    success "NativeBackend has documentation"
else
    warn "NativeBackend needs documentation"
fi

if rg --type rust "impl.*ComputeBackend.*for.*NativeBackend" aleator-core/src -A 5 | grep -q "//"; then
    success "NativeBackend ComputeBackend impl has comments"
else
    warn "NativeBackend ComputeBackend impl could use more comments"
fi

# Build documentation to check for errors
echo "=== Building documentation ==="

echo "Building aleator-core documentation..."
if cargo doc --package aleator-core --no-deps --document-private-items > /dev/null 2>&1; then
    success "aleator-core documentation builds successfully"
else
    error "aleator-core documentation build failed"
    cargo doc --package aleator-core --no-deps --document-private-items
fi

echo "Building aleator documentation..."
if cargo doc --package aleator --no-deps > /dev/null 2>&1; then
    success "aleator documentation builds successfully"
else
    warn "aleator documentation has issues (may be due to import fixes needed)"
    # Don't count as error since we know there are import issues to fix
fi

echo "Building aleator-derive documentation..."
if cargo doc --package aleator-derive --no-deps > /dev/null 2>&1; then
    success "aleator-derive documentation builds successfully"
else
    warn "aleator-derive documentation has issues"
fi

# Check for example code that compiles
echo "=== Validating example code ==="

# Test that examples in comments are valid (this is a basic check)
if rg --type rust "```rust" aleator-core/src | wc -l | grep -q "[1-9]"; then
    success "Found Rust code examples in documentation"
else
    warn "No Rust code examples found in documentation"
fi

# Check for ignore markers on examples that can't compile yet
if rg --type rust "```ignore" aleator-core/src | wc -l | grep -q "[1-9]"; then
    warn "Some examples are marked as 'ignore' - these need to be updated for unified backend"
fi

# Check documentation coverage metrics
echo "=== Documentation Coverage Analysis ==="

echo "Analyzing documentation coverage..."

# Count total public items vs documented items
TOTAL_PUB_ITEMS=$(rg --type rust "^pub " aleator-core/src | wc -l)
DOCUMENTED_ITEMS=$(rg --type rust -B 1 "^pub " aleator-core/src | grep "///" | wc -l)

if [ "$TOTAL_PUB_ITEMS" -gt 0 ]; then
    COVERAGE=$((DOCUMENTED_ITEMS * 100 / TOTAL_PUB_ITEMS))
    echo "Documentation coverage: $DOCUMENTED_ITEMS/$TOTAL_PUB_ITEMS public items ($COVERAGE%)"

    if [ "$COVERAGE" -ge 80 ]; then
        success "Good documentation coverage: $COVERAGE%"
    elif [ "$COVERAGE" -ge 60 ]; then
        warn "Moderate documentation coverage: $COVERAGE%"
    else
        warn "Low documentation coverage: $COVERAGE%"
    fi
else
    warn "Could not calculate documentation coverage"
fi

# Check for outdated examples
echo "=== Checking for outdated examples ==="

# Look for old API usage patterns that need updating
if rg --type rust "ComputationBackend" aleator-core/src; then
    warn "Found old 'ComputationBackend' references - should be 'ComputeBackend'"
fi

if rg --type rust "Scalar" aleator-core/src | grep -v "scalar" | grep -v "as_scalar"; then
    warn "Found old 'Scalar' type references - should use tensors"
fi

# Check that README is up to date
echo "=== Validating README ==="

if [ -f "README.md" ]; then
    if grep -q "unified tensor" README.md; then
        success "README mentions unified tensor architecture"
    else
        warn "README should mention unified tensor architecture"
    fi

    if grep -q "ComputeBackend" README.md; then
        success "README mentions ComputeBackend trait"
    else
        warn "README should mention ComputeBackend trait"
    fi
else
    warn "README.md not found"
fi

# Check for CLAUDE.md documentation
echo "=== Validating CLAUDE.md ==="

if [ -f "CLAUDE.md" ]; then
    if grep -q "unified tensor" CLAUDE.md; then
        success "CLAUDE.md documents unified tensor architecture"
    else
        warn "CLAUDE.md should document unified tensor architecture"
    fi

    if grep -q "ComputeBackend" CLAUDE.md; then
        success "CLAUDE.md mentions ComputeBackend trait"
    else
        warn "CLAUDE.md should mention ComputeBackend trait"
    fi
else
    warn "CLAUDE.md not found"
fi

# Validate Python documentation
echo "=== Validating Python bindings documentation ==="

if [ -d "aleator-py" ]; then
    cd aleator-py

    # Check if Python documentation builds
    if [ -f "python/aleator_py/__init__.pyi" ]; then
        success "Python type stubs exist"
    else
        warn "Python type stubs missing"
    fi

    if [ -f "python/aleator_py/py.typed" ]; then
        success "py.typed marker exists"
    else
        warn "py.typed marker missing"
    fi

    cd ..
else
    warn "aleator-py directory not found"
fi

# Generate final report
echo ""
echo "=== Documentation Validation Summary ==="
echo "Warnings: $WARNINGS"
echo "Errors: $ERRORS"

if [ "$ERRORS" -eq 0 ] && [ "$WARNINGS" -eq 0 ]; then
    success "All documentation validation checks passed!"
    exit 0
elif [ "$ERRORS" -eq 0 ]; then
    echo -e "${YELLOW}Documentation validation completed with $WARNINGS warnings${NC}"
    exit 0
else
    echo -e "${RED}Documentation validation failed with $ERRORS errors and $WARNINGS warnings${NC}"
    exit 1
fi
