import Mathlib.CategoryTheory.Monoidal.Category

/-!
# Terms in Monoidal Categories

## Mathematical Context

In a monoidal category, tensor products are associative only up to isomorphism, not equality.
This means `(A ⊗ B) ⊗ C` and `A ⊗ (B ⊗ C)` are different objects, though canonically isomorphic.
Mac Lane's coherence theorem tells us there's exactly ONE isomorphism between any two
parenthesizations built from the basic structural isomorphisms.

## The Term Data Structure

We represent parenthesized expressions as an inductive type `Term`. This captures the
**syntax** of monoidal expressions - each constructor corresponds to a way of building
a compound expression from simpler ones.

## Why This Representation Matters

The `Term` type serves as the bridge between:
1. **Syntax**: How we write expressions (with explicit parentheses)
2. **Semantics**: What they mean in the category (actual objects)
3. **Computation**: How we normalize them (rewriting to canonical form)

The coherence theorem states that different syntactic representations of "the same"
expression have a unique canonical isomorphism between their semantic interpretations.

## Design Principles

- **Minimality**: Only three constructors needed (obj, unit, tensor)
- **Compositionality**: Terms build inductively from simpler terms
- **Decidability**: Equality of terms is decidable (important for computation)
-/

namespace CoherenceTheory.Basic

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

/--
**Definition**: A term representing a parenthesized tensor product expression.

**Reading the constructors**:
- `obj X`: A single object X from the category
- `unit`: The monoidal unit I
- `tensor s t`: The tensor product s ⊗ t (with explicit parenthesization)

**Mathematical Interpretation**: Each term represents a specific way of parenthesizing
a tensor product expression. Different terms may represent isomorphic objects.

**Example Terms**:
- `tensor (tensor (obj A) (obj B)) (obj C)` represents `(A ⊗ B) ⊗ C`
- `tensor (obj A) (tensor (obj B) (obj C))` represents `A ⊗ (B ⊗ C)`

**Usage**: Terms are the objects we rewrite to establish coherence.
-/
inductive Term (C : Type u) where
  | obj : C → Term C
  | unit : Term C
  | tensor : Term C → Term C → Term C
  deriving DecidableEq, Repr

namespace Term

/--
**Definition**: Interpret a syntactic term as an object in the monoidal category.

**Mathematical Meaning**: This evaluation function maps our syntactic representation
to actual mathematical objects in C.

**Properties**:
- Preserves structure: `interp (tensor s t) = interp s ⊗ interp t`
- Respects unit: `interp unit = 𝟙_ C`
- Different terms can have the same interpretation up to isomorphism

**Example**:
```
interp (tensor (tensor (obj A) (obj B)) (obj C)) = (A ⊗ B) ⊗ C
interp (tensor (obj A) (tensor (obj B) (obj C))) = A ⊗ (B ⊗ C)
```
These are different objects, but Mac Lane's theorem says they're canonically isomorphic.
-/
@[simp]
def interp [Category.{v} C] [MonoidalCategory C] : Term C → C
  | obj X => X
  | unit => 𝟙_ C
  | tensor s t => interp s ⊗ interp t

/--
**Definition**: Check if a term is in right-normal form.

**Mathematical Characterization**: A term is right-normal if:
- All tensor products associate to the right
- No left-associated patterns `(s ⊗ t) ⊗ u` appear

**Visual Example**:
```
Right-normal: A ⊗ (B ⊗ (C ⊗ D))    ✓
Not normal:   (A ⊗ B) ⊗ (C ⊗ D)    ✗ (left association at top level)
Not normal:   A ⊗ ((B ⊗ C) ⊗ D)    ✗ (left association inside)
```

**Why This Matters**: Every term can be rewritten to a unique right-normal form,
and this uniqueness is key to proving coherence.
-/
@[simp]
def isRightNormal : Term C → Bool
  | obj _ => true
  | unit => true
  | tensor (tensor _ _) _ => false  -- Left-associated pattern found
  | tensor s t => isRightNormal s && isRightNormal t

/--
**Definition**: Check if a term contains no unit objects.

**Mathematical Context**: Unit-free terms are simpler to analyze because:
- Only associativity matters (no unitor complications)
- Normal forms are purely about parenthesization
- The coherence proof is cleaner for this special case

**Usage**: We often prove results for unit-free terms first, then extend to general terms.
-/
@[simp]
def isUnitFree : Term C → Bool
  | obj _ => true
  | unit => false
  | tensor s t => isUnitFree s && isUnitFree t

/--
**Definition**: Count the number of atomic subterms (objects and units).

**Mathematical Meaning**: The size measures the "complexity" of a term in terms
of how many basic objects it contains.

**Properties**:
- `size (obj X) = 1`
- `size unit = 1`
- `size (tensor s t) = size s + size t`

**Usage**: Part of our complexity measure for proving termination.
-/
@[simp]
def size : Term C → ℕ
  | obj _ => 1
  | unit => 1
  | tensor s t => size s + size t

/--
**Definition**: Count the number of left-associated tensor products.

**Mathematical Interpretation**: This counts how many times the pattern `(s ⊗ t) ⊗ u`
appears in the term. Each such pattern will be eliminated by one associativity rewrite.

**Key Property**: When we apply the rewrite `(s ⊗ t) ⊗ u → s ⊗ (t ⊗ u)`,
the leftParenCount decreases by exactly 1.

**Example**:
```
leftParenCount ((A ⊗ B) ⊗ C) ⊗ D = 2
leftParenCount (A ⊗ B) ⊗ (C ⊗ D) = 1
leftParenCount A ⊗ (B ⊗ (C ⊗ D)) = 0  (right-normal form)
```

**Implementation Note**: When we find a left-associated pattern `(s ⊗ t) ⊗ u`,
we must recursively count patterns in the entire left subterm `(s ⊗ t)`, not just
in `s` and `t` separately, to catch nested left-associations.
-/
@[simp]
def leftParenCount : Term C → ℕ
  | obj _ => 0
  | unit => 0
  | tensor (tensor s t) u => 1 + leftParenCount (tensor s t) + leftParenCount u
  | tensor s t => leftParenCount s + leftParenCount t

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Lemma**: Right-normal terms have no left parentheses.

**Mathematical Insight**: A term is right-normal iff its leftParenCount is 0.
This gives us a numerical characterization of normality.
-/
theorem rightNormal_iff_zero_leftParen (t : Term C) :
    t.isRightNormal = true ↔ t.leftParenCount = 0 := by
  induction t with
  | obj _ => simp [isRightNormal, leftParenCount]
  | unit => simp [isRightNormal, leftParenCount]
  | tensor s t =>
    cases s with
    | tensor s' t' =>
      -- Left-associated case: not normal, positive count
      simp [isRightNormal, leftParenCount]
    | _ =>
      -- Other cases: check recursively
      simp [isRightNormal, leftParenCount, *]

end Term

/-! ## Standard Examples for Testing -/

section Examples

variable (W X Y Z : C)

/--
**Example**: Fully left-associated four-fold tensor.

Represents `((W ⊗ X) ⊗ Y) ⊗ Z` - requires maximum rewrites to normalize.
-/
def fourLeft : Term C :=
  Term.tensor (Term.tensor (Term.tensor (Term.obj W) (Term.obj X)) (Term.obj Y)) (Term.obj Z)

/--
**Example**: Fully right-associated four-fold tensor.

Represents `W ⊗ (X ⊗ (Y ⊗ Z))` - already in normal form.
-/
def fourRight : Term C :=
  Term.tensor (Term.obj W) (Term.tensor (Term.obj X) (Term.tensor (Term.obj Y) (Term.obj Z)))

/--
**Example**: Mixed association pattern.

Represents `(W ⊗ X) ⊗ (Y ⊗ Z)` - intermediate normalization complexity.
-/
def fourMixed : Term C :=
  Term.tensor (Term.tensor (Term.obj W) (Term.obj X)) (Term.tensor (Term.obj Y) (Term.obj Z))

/--
**Example**: Term with units requiring unitor applications.

Represents `(I ⊗ W) ⊗ X` - normalizes to `W ⊗ X` after unit elimination.
-/
def withUnit : Term C :=
  Term.tensor (Term.tensor Term.unit (Term.obj W)) (Term.obj X)

-- Verification lemmas
example : (fourLeft W X Y Z).leftParenCount = 2 := rfl
example : (fourRight W X Y Z).leftParenCount = 0 := rfl
example : (fourMixed W X Y Z).leftParenCount = 1 := rfl
example : (fourRight W X Y Z).isRightNormal = true := rfl
example : (fourLeft W X Y Z).isRightNormal = false := rfl

end Examples

end CoherenceTheory.Basic
