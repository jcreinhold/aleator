# Lean 4 Documentation & Organization Guide for Mathematicians

## File Organization Philosophy

### Project Structure

```
MyProject/
├── lakefile.lean                    -- Build configuration
├── MyProject/
│   ├── Basic/                      -- Fundamental definitions
│   │   ├── Definitions.lean        -- Core mathematical objects
│   │   └── BasicProperties.lean    -- Elementary results
│   ├── Advanced/                   -- Complex theorems
│   │   ├── MainTheorem.lean        -- Major results
│   │   └── Applications.lean       -- Uses of main theorems
│   └── Utilities/                  -- Helper functions and tactics
│       ├── Tactics.lean           -- Custom proof strategies
│       └── Lemmas.lean            -- Supporting results
```

**Principle**: Organize by _mathematical complexity_, not implementation details. A mathematician browsing your code should immediately understand the conceptual hierarchy.

### File Naming Rules

- **Use mathematical concepts**: `GroupTheory.lean`, not `AbstractAlgebra.lean`
- **Be specific**: `CauchySequences.lean`, not `Sequences.lean`
- **Match namespace**: File `MyProject/Analysis/Limits.lean` → namespace `MyProject.Analysis.Limits`

## Documentation Standards

### Every Definition Needs Four Parts

```lean
/--
A Cauchy sequence is a sequence where terms become arbitrarily close together.

**Mathematical Context**: This captures the intuitive notion of convergence without
needing to know the limit point in advance.

**Why This Definition**: We use ε-δ formulation rather than metric-based because it
generalizes to uniform spaces.

**Usage**: Primary tool for proving completeness theorems in analysis.
-/
def CauchySequence (a : ℕ → ℝ) : Prop :=
  ∀ ε > 0, ∃ N, ∀ m n ≥ N, |a m - a n| < ε
```

1. **What it is** (one sentence, plain language)
2. **Mathematical context** (why this concept matters)
3. **Design choice** (why this formulation over alternatives)
4. **Usage** (when mathematicians should use this)

### Every Theorem Needs Mathematical Story

```lean
/--
**Theorem**: Every Cauchy sequence of real numbers converges.

**Mathematical Significance**: This is the completeness property that distinguishes
ℝ from ℚ. It's equivalent to saying ℝ has no "gaps".

**Proof Strategy**: We construct the limit using nested intervals, then show
convergence by controlling the error bounds.

**Prerequisites**: Requires understanding of supremum and infimum properties of ℝ.

**Applications**: Foundation for proving existence of solutions to differential
equations and optimization problems.
-/
theorem cauchy_sequence_converges (a : ℕ → ℝ) (h : CauchySequence a) :
  ∃ L, Tendsto a atTop (𝓝 L) := by
```

### Every Proof Needs Step-by-Step Commentary

```lean
theorem triangle_inequality (a b : ℝ) : |a + b| ≤ |a| + |b| := by
  -- **Strategy**: Case analysis on signs of a and b
  -- We'll show this directly in each of the four possible cases

  wlog h : 0 ≤ a
  · -- **Case**: a < 0
    -- Apply symmetry: |a + b| = |(-a) + (a + b)| and use inductive hypothesis
    sorry

  cases' le_or_gt 0 b with hb hb
  · -- **Case**: a ≥ 0, b ≥ 0
    -- Both terms positive, so |a + b| = a + b = |a| + |b|
    rw [abs_of_nonneg h, abs_of_nonneg hb, abs_of_nonneg (add_nonneg h hb)]

  · -- **Case**: a ≥ 0, b < 0
    -- **Key insight**: We need |a + b| ≤ a + |b| = a - b
    -- This reduces to showing -b ≤ a + b ≤ a - b
    sorry
```

**Rule**: Every significant step gets a comment explaining _why_ we do it, not _how_ Lean processes it.

## Code Organization Principles

### 1. Separate Mathematical Layers

```lean
-- ❌ Bad: Mixing complexity levels
namespace GroupTheory
  def Group := ...
  theorem lagrange_theorem := ...  -- Advanced result mixed with basics
  def group_homomorphism := ...
end GroupTheory

-- ✅ Good: Clear conceptual hierarchy
namespace GroupTheory.Basic
  def Group := ...
  def GroupHomomorphism := ...
  theorem basic_group_properties := ...
end GroupTheory.Basic

namespace GroupTheory.Advanced
  open GroupTheory.Basic
  theorem lagrange_theorem := ...
  theorem sylow_theorems := ...
end GroupTheory.Advanced
```

### 2. Use Mathematical Naming Conventions

```lean
-- ❌ Programming conventions
def isInjective (f : α → β) : Prop := ...
def checkConvergence (s : ℕ → ℝ) : Bool := ...

-- ✅ Mathematical conventions
def Injective (f : α → β) : Prop := ...
def Convergent (s : ℕ → ℝ) : Prop := ...
```

### 3. Group Related Results Together

```lean
namespace Limits

-- **Section**: Basic limit definitions and properties
section BasicLimits
  def Limit := ...
  def Continuous := ...
  theorem limit_unique := ...
end BasicLimits

-- **Section**: Arithmetic of limits
section LimitArithmetic
  theorem limit_add := ...
  theorem limit_mul := ...
  theorem limit_composition := ...
end LimitArithmetic

-- **Section**: Advanced limit theorems
section AdvancedLimits
  theorem intermediate_value := ...
  theorem mean_value := ...
end AdvancedLimits

end Limits
```

## Documentation Rules for Non-Experts

### 1. Explain Every Symbol

```lean
/--
The ε-δ definition of continuity at point c.

**Reading the formula**: f is continuous at c if:
- For any desired accuracy ε > 0 (how close we want f(x) to be to f(c))
- We can find a neighborhood size δ > 0 around c
- Such that whenever x is within δ of c (i.e., |x - c| < δ)
- Then f(x) is within ε of f(c) (i.e., |f(x) - f(c)| < ε)
-/
def ContinuousAt (f : ℝ → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, ∃ δ > 0, ∀ x, |x - c| < δ → |f x - f c| < ε
```

### 2. Explain Proof Tactics in Mathematical Terms

```lean
theorem sum_convergent_of_absolutely_convergent :
    (∑' n, |a n|) ≠ ∞ → Summable a := by
  intro h
  -- **Goal**: Show the series ∑ aₙ converges
  -- **Strategy**: Use Cauchy criterion - show partial sums form Cauchy sequence

  rw [Summable]
  -- **Translation**: "Summable a" means "∃ L, Tendsto (partial_sums a) atTop (𝓝 L)"
  -- i.e., the partial sums converge to some limit L

  apply cauchy_series_convergent
  -- **Mathematical step**: It suffices to show partial sums are Cauchy
  -- This uses the standard theorem: Cauchy sequences converge in complete spaces

  intro ε hε
  -- **Setup**: Given ε > 0, we must find N such that for all m,n ≥ N:
  -- |∑ᵢ₌ₘⁿ aᵢ| < ε
  sorry
```

### 3. Always Explain the Mathematical Intuition

```lean
/--
**Intuition**: Integration by parts transfers derivatives from one function to another.
This is useful when one function becomes simpler after differentiation, and the other
becomes simpler after integration.

**The Trade**: We trade ∫ u dv for ∫ v du, hoping the second integral is easier.

**Common Pattern**: Use when integrating products where one factor is a polynomial
(gets simpler when differentiated) and the other is exponential/trigonometric
(stays manageable when integrated).
-/
theorem integration_by_parts (u v : ℝ → ℝ) (a b : ℝ) :
    ∫ x in a..b, u x * (deriv v x) =
    u b * v b - u a * v a - ∫ x in a..b, (deriv u x) * v x := by
```

## Quick Reference Checklist

Before committing any mathematical code, ask:

**Organization**:

- [ ] Can a mathematician find this file based on the mathematical concept?
- [ ] Are basic definitions separated from advanced theorems?
- [ ] Do file names match mathematical terminology?

**Documentation**:

- [ ] Does every definition explain what mathematical object it represents?
- [ ] Does every theorem state its mathematical significance?
- [ ] Are all symbols and notation explained for non-Lean experts?
- [ ] Do proof comments explain mathematical strategy, not Lean syntax?

**Naming**:

- [ ] Would a mathematician recognize these names from textbooks?
- [ ] Are similar concepts grouped in the same namespace?
- [ ] Do names follow mathematical conventions rather than programming conventions?

**The Golden Rule**: A mathematician should be able to understand your mathematical content without knowing any Lean syntax.
