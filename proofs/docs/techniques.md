# Comprehensive Guide to Lean 4 Tactics and Techniques for Advanced Mathematical Proofs

## Core Tactics for All Mathematical Areas

### Essential Basic Tactics

#### `intro` / `intros`

- **Type**: `intro : Ident* → TacticM Unit`
- **Usage**: Introduces hypotheses from universal quantifiers or implications
- **Example**:

```lean
theorem example1 (p q : Prop) : p → q → p ∧ q := by
  intro hp hq  -- introduces hp : p and hq : q
  constructor
  · exact hp
  · exact hq
```

#### `apply` / `exact`

- **Type**: `apply : Expr → TacticM Unit` / `exact : Expr → TacticM Unit`
- **Usage**: `apply` creates subgoals for unresolved arguments; `exact` requires complete match
- **Tip**: Use `exact` when you have the precise term, `apply` when some arguments need to be inferred

#### `constructor`

- **Usage**: Applies the first applicable constructor of an inductive type
- **Example**: For `∧`, `∨`, `∃`, or custom inductive types

#### `cases` / `induction`

- **Type**: `cases : FVarId → TacticM Unit`
- **Usage**: `cases` splits on constructors; `induction` provides inductive hypotheses
- **Pattern matching**: `cases h with | inl hp => ... | inr hq => ...`
- **Tip**: In Lean 4, use `cases'` for the Lean 3 behavior

#### `split`

- **Usage**: Splits `if-then-else` and `match` expressions into cases
- **Example**:

```lean
def f (x : Nat) : Nat := if x < 5 then x else 5
theorem f_bound (x : Nat) : f x ≤ 5 := by
  simp [f]
  split <;> simp [*]
```

### Simplification and Normalization

#### `simp` / `simp_all`

- **Type**: `simp : (Config := {}) → (Only := [])? → (Location := .wildcard) → TacticM Unit`
- **Usage**: Simplifies using `@[simp]` lemmas
- **Variants**:
  - `simp only [lemmas]` - use only specified lemmas
  - `simp [*, h1, h2]` - include hypotheses
  - `simp at h` - simplify hypothesis `h`
  - `simp_all` - simplify everything multiple times
- **Tip**: Use `simp?` to see which lemmas would be applied

#### `norm_cast` / `push_cast`

- **Usage**: Normalizes type coercions
- **Example**:

```lean
example (a : ℤ) (h : a < 9) : (a : ℝ) < 10 := by
  norm_cast  -- removes coercions where possible
  linarith [h]
```

#### `norm_num`

- **Usage**: Evaluates numerical expressions
- **Example**: Proves `2 + 2 = 4`, `3 < 5`, etc.

### Equality and Congruence

#### `rw` / `rewrite`

- **Type**: `rw : (Config := {}) → RwRule* → (Location := .wildcard) → TacticM Unit`
- **Usage**: Rewrites using equations
- **Syntax**: `rw [h1, ←h2, h3 x]` (← for reverse direction)
- **Tip**: Use `rw?` to search for applicable rewrites

#### `congr` / `gcongr`

- **Usage**: `congr` applies congruence to break down equality goals
- **Depth control**: `congr n` limits recursion depth
- **`gcongr`**: Generalized congruence for inequalities
- **Example**:

```lean
example (f : ℕ → ℕ) (a b : ℕ) (h : a = b) : f a = f b := by
  congr  -- reduces to a = b
  exact h
```

#### `ext`

- **Usage**: Applies extensionality lemmas marked with `@[ext]`
- **Pattern support**: `ext x` names the introduced variable

### Control Flow

#### `by_cases` / `by_contra`

- **Usage**: Case split on decidable propositions / proof by contradiction
- **Syntax**: `by_cases h : p` creates `h : p` and `h : ¬p` branches

#### `calc`

- **Usage**: Structured calculation proofs using transitivity
- **Example**:

```lean
theorem example2 (a b c : ℝ) : a ≤ b → b < c → a < c := by
  intro hab hbc
  calc a ≤ b := hab
       _ < c := hbc
```

## Domain-Specific Tactics

### Algebra and Ring Theory

#### `ring` / `ring_nf`

- **Usage**: Proves equalities in commutative (semi)rings
- **Scope**: Handles `+`, `*`, `-`, `^` (with natural exponents)
- **Example**:

```lean
example (x y : ℝ) : (x + y)^2 = x^2 + 2*x*y + y^2 := by ring
```

#### `field_simp`

- **Usage**: Clears denominators in field expressions
- **Workflow**: Often followed by `ring` for algebraic identities
- **Example**:

```lean
example (x y : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) :
  1/x + 1/y = (x + y)/(x * y) := by field_simp
```

#### `abel`

- **Usage**: Simplifies expressions in abelian groups
- **Variants**: `abel1!` for aggressive reducibility

### Linear Arithmetic

#### `linarith` / `nlinarith`

- **Usage**: Solves linear (in)equalities over ordered rings
- **Configuration**:
  - `discharger`: tactic for side conditions (default: `ring`)
  - `split_hypotheses`: split conjunctions (default: true)
  - `transparency`: how hard to match atoms
- **`nlinarith`**: Handles some nonlinear cases (squares, products of inequalities)
- **Example**:

```lean
example (x y z : ℚ) (h1 : 2*x < 3*y) (h2 : -4*x + 2*z < 0)
  (h3 : 12*y - 4*z < 0) : False := by linarith
```

#### `omega`

- **Usage**: Decides linear arithmetic over ℤ and ℕ
- **Improvements in 4.7+**: Better error messages, canonicalization
- **Scope**: Handles `+`, `-`, `*` by constants, `<`, `≤`, `=`, `≠`

### Category Theory

#### `aesop_cat` / `cat_disch`

- **Usage**: Automated proving for category theory goals
- **Configuration**: Set `mathlib.tactic.category.grind` to use `grind` instead
- **Rules**: Uses CategoryTheory rule set plus default rules

#### `rfl_cat`

- **Usage**: Quick `intros; rfl` for simple category goals
- **Performance**: Faster than full `aesop_cat`

### Measure Theory and Probability

#### Measure notation and setup

```lean
open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {Ω : Type*} [MeasurableSpace Ω]
variable (P : Measure Ω) [IsProbabilityMeasure P]
```

#### Common patterns

- Use `simp` with `measure_ne_top` for finiteness
- Handle `ENNReal` with specialized lemmas (`ENNReal.lemma_name`)
- Use `MeasureSpace` for canonical measures with notation `ℙ`

### Topology and Analysis

#### `continuity`

- **Usage**: Proves continuity goals using `@[continuity]` lemmas
- **Combines well with**: `simp`, `ext`

## Advanced Automation

### `grind`

- **Usage**: SMT-inspired tactic using congruence closure and E-matching
- **Features**:
  - Tracks equalities automatically
  - Pattern matching with `@[grind =]` theorems
  - Integrated solvers for arithmetic and rings
- **Example**:

```lean
@[grind =] theorem custom_rule (x : Nat) : f (g x) = x := sorry
example (a b : Nat) (h : f b = a) : g a = b := by grind
```

### `aesop`

- **Usage**: Automated proof search with customizable rules
- **Rule types**:
  - `norm`: normalization rules (including `simp`)
  - `safe`: applied eagerly, never backtracked
  - `unsafe`: explored with best-first search
- **Configuration**:

```lean
@[aesop safe [constructors, cases]]
inductive MyType : Type
```

### Library Search

#### `exact?` / `apply?`

- **Usage**: Searches library for applicable lemmas
- **Output**: Suggests exact tactic call
- **Performance**: Can be slow on large libraries

## Proof Structure Tactics

### Term Construction

#### `have` / `let`

- **Usage**: Intermediate assertions and definitions
- **Syntax**:
  - `have h : p := proof`
  - `let x := value`

#### `show`

- **Usage**: Changes goal to definitionally equal type
- **Helpful for**: Clarifying proof state

#### `suffices`

- **Usage**: "It suffices to show..."
- **Syntax**: `suffices h : p by tactic`

### Goal Management

#### `focus` / `all_goals` / `any_goals`

- **`all_goals`**: Apply tactic to all goals
- **`any_goals`**: Succeed if tactic works on at least one
- **`focus`**: Isolate current goal

#### `repeat` / `first`

- **`repeat`**: Apply until failure
- **`first`**: Try tactics until one succeeds

## Termination and Recursion

### `termination_by`

- **Syntax** (Lean 4.6+): `termination_by x => measure`
- **Usage**: Specifies decreasing measure for recursion
- **Example**:

```lean
def factorial : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * factorial n
termination_by n => n
```

### `decreasing_by`

- **Usage**: Custom proof of termination
- **Workflow**: Often `simp_wf` followed by specific tactics
- **Example**:

```lean
def gcd (m n : Nat) : Nat :=
  if m = 0 then n else gcd (n % m) m
termination_by m
decreasing_by
  simp_wf
  apply Nat.mod_lt
  omega
```

## Type Class and Definitional Equality

### `convert`

- **Usage**: Like `exact` but allows discrepancies
- **Control**: `convert e using n` limits matching depth

### `change`

- **Usage**: Replace goal with definitionally equal type
- **Syntax**: `change new_goal` or `change old with new at h`

### Type class instances

- **`haveI`**: Add instance to context
- **`resetI`**: Reset instance cache
- **`inferInstance`**: Find instance automatically

## Tips and Best Practices

### Performance Optimization

1. Use `simp only` with specific lemmas when possible
2. Prefer `exact` over `apply` when the term is complete
3. Use `omega` for arithmetic when possible (faster than `linarith`)
4. Generate tactic scripts with `simp?`, `aesop?` for repeated use

### Debugging

1. Use `trace_state` to see current proof state
2. Use `sorry` as placeholder while developing proofs
3. Use `#check` and `#print` to inspect terms and definitions
4. Watch for linter warnings about unused variables

### Common Patterns

1. **Clear denominators**: `field_simp` followed by `ring`
2. **Numerical goals**: `norm_num` or `decide`
3. **Set equalities**: `ext` followed by `simp` or `split_ifs`
4. **Inequalities**: Try `gcongr` before manual manipulation
5. **Category diagrams**: `aesop_cat` or `simp [*, cat_disch]`

### Proof Style

1. Use structured proofs (`have`, `show`) for clarity
2. Use `calc` for chains of equations/inequalities
3. Name hypotheses meaningfully in `intro`
4. Use `·` for structured case handling

### Advanced Techniques

1. **Custom automation**: Define domain-specific tactics using `macro`
2. **Simplification sets**: Create custom simp sets with `mk_simp_set`
3. **Pattern matching**: Use `match` in tactic mode for complex case analysis
4. **Well-founded recursion**: Combine `termination_by` with custom relations

## References for Further Learning

- [Mathematics in Lean](https://leanprover-community.github.io/mathematics_in_lean/)
- [Theorem Proving in Lean 4](https://leanprover.github.io/theorem_proving_in_lean4/)
- [Metaprogramming in Lean 4](https://leanprover-community.github.io/lean4-metaprogramming-book/)
- [Mathlib4 Documentation](https://leanprover-community.github.io/mathlib4_docs/)
- [Lean 4 Tactic Reference](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/)
