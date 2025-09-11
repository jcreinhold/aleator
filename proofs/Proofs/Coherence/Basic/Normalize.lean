import Proofs.Coherence.Basic.Terms

/-!
# Term Normalization via Structural Recursion

## Design Philosophy

**Why This Approach**: Instead of proving termination via complex measures,
we implement a structurally recursive normalization function that terminates
by construction. This follows the principle of "simple over complex" - the
algorithm IS the proof.

**Trade-offs Made**:
- We lose explicit visibility into individual rewrite steps
- We gain automatic termination and clearer correctness proofs
- The resulting code is more maintainable and easier to verify

**Alternative Rejected**: Measure-based termination proofs became too complex
and didn't clearly capture the algorithm's behavior. The leftParenCount measure
had edge cases where it didn't strictly decrease.

## Mathematical Context

In Mac Lane's coherence theorem, we need to show every term can be normalized
to a unique right-associated form. This file provides that normalization
algorithm with proofs of its key properties.
-/

namespace Coherence.Basic

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace Term

/--
**Helper**: Combine two normalized terms maintaining right-association.

**Key Insight**: When left is composite, we must recursively combine
to ensure full right-association.

**Example**:
- `combineNormal (A ⊗ B) C = A ⊗ (B ⊗ C)`
- `combineNormal (A ⊗ (B ⊗ C)) D = A ⊗ (B ⊗ (C ⊗ D))`
-/
def combineNormal : Term C → Term C → Term C
  | tensor s₁ s₂, t =>
    -- Left is composite: reassociate recursively
    -- (s₁ ⊗ s₂) ⊗ t → s₁ ⊗ (s₂ ⊗ t)
    -- But we must recursively combine s₂ and t!
    tensor s₁ (combineNormal s₂ t)
  | s, t =>
    -- Left is atomic: simple tensor
    tensor s t

/--
**Definition**: Normalize a term to right-associated form.

**Design Choice**: Use helper function to properly combine normalized terms.

**Why**: Ensures complete right-association through recursive combination.

**Algorithm**:
- Recursively normalize subterms
- Use combineNormal to maintain right-association

**Example**:
```
normalize ((A ⊗ B) ⊗ C) = A ⊗ (B ⊗ C)
normalize (((A ⊗ B) ⊗ C) ⊗ D) = A ⊗ (B ⊗ (C ⊗ D))
```
-/
def normalize : Term C → Term C
  | obj X => obj X
  | unit => unit
  | tensor s t =>
    -- Recursively normalize both sides
    let s' := normalize s
    let t' := normalize t
    -- Combine them maintaining right-association
    combineNormal s' t'

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Helper Lemma**: combineNormal preserves right-normality.

**Key**: When both inputs are right-normal, the output is right-normal.
-/
theorem combineNormal_preserves_right_normal (s t : Term C)
    (hs : s.isRightNormal = true) (ht : t.isRightNormal = true) :
    (combineNormal s t).isRightNormal = true := by
  induction s with
  | obj _ => simp [combineNormal, isRightNormal]; exact ht
  | unit => simp [combineNormal, isRightNormal]; exact ht
  | tensor s₁ s₂ ih₁ ih₂ =>
    simp only [combineNormal]
    -- Result is s₁ ⊗ (combineNormal s₂ t)
    -- We need to show this is right-normal
    -- For tensor s₁ s₂ to be right-normal, s₁ must be atomic
    -- Since hs says (tensor s₁ s₂).isRightNormal = true, by definition of isRightNormal,
    -- s₁ cannot be a tensor (it must be obj or unit)
    -- But this contradicts our case where s = tensor s₁ s₂
    -- Actually, if s = tensor s₁ s₂ is right-normal, then s₁ must be atomic
    -- Let's case split on s₁
    cases s₁ with
    | obj a =>
      simp [isRightNormal]
      -- Now we need (combineNormal s₂ t).isRightNormal = true
      -- s₂ is part of the right-normal tensor s₁ s₂, so s₂ is right-normal
      -- We can derive this from hs
      have hs₂ : s₂.isRightNormal = true := by
        simp [isRightNormal] at hs
        exact hs
      -- Apply the induction hypothesis
      apply ih₂
      · exact hs₂
    | unit =>
      simp [isRightNormal]
      -- Similar to obj case
      have hs₂ : s₂.isRightNormal = true := by
        simp [isRightNormal] at hs
        exact hs
      apply ih₂
      · exact hs₂
    | tensor s₁₁ s₁₂ =>
      -- This case is impossible if hs is true
      -- Because (tensor (tensor s₁₁ s₁₂) s₂).isRightNormal would be false
      simp [isRightNormal] at hs

/--
**Helper**: Check if a term is atomic (obj or unit).
-/
def isAtomic : Term C → Bool
  | obj _ => true
  | unit => true
  | tensor _ _ => false

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Helper Lemma**: combineNormal with atomic left argument is just tensor.
-/
lemma combineNormal_atomic_left (s t : Term C) (hs : s.isAtomic = true) :
    combineNormal s t = tensor s t := by
  cases s with
  | obj _ => simp [combineNormal]
  | unit => simp [combineNormal]
  | tensor _ _ => simp [isAtomic] at hs

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Helper Lemma**: Normalizing a right-normal term doesn't change it.

**Key Insight**: Right-normal terms are fixed points of normalize.
-/
lemma normalize_right_normal_unchanged (t : Term C) (ht : t.isRightNormal = true) :
    normalize t = t := by
  induction t with
  | obj _ => simp [normalize]
  | unit => simp [normalize]
  | tensor s₁ s₂ ih₁ ih₂ =>
    simp [normalize]
    -- t = tensor s₁ s₂ is right-normal means:
    -- 1. s₁ is atomic (not a tensor)
    -- 2. s₂ is right-normal
    have hs₁_atomic : s₁.isAtomic = true := by
      cases s₁ with
      | obj _ => simp [isAtomic]
      | unit => simp [isAtomic]
      | tensor _ _ =>
        -- This case is impossible since t wouldn't be right-normal
        simp [isRightNormal] at ht
    have hs₂_normal : s₂.isRightNormal = true := by
      -- When tensor s₁ s₂ is right-normal and s₁ is atomic, s₂ must be right-normal
      cases s₁ with
      | obj _ => simp [isRightNormal] at ht; exact ht
      | unit => simp [isRightNormal] at ht; exact ht
      | tensor _ _ => simp [isAtomic] at hs₁_atomic
    -- Since s₁ is atomic, normalize s₁ = s₁
    have normalize_s₁ : normalize s₁ = s₁ := by
      cases s₁ with
      | obj _ => simp [normalize]
      | unit => simp [normalize]
      | tensor _ _ => simp [isAtomic] at hs₁_atomic
    -- By IH, normalize s₂ = s₂ (since s₂ is right-normal)
    have normalize_s₂ : normalize s₂ = s₂ := ih₂ hs₂_normal
    -- Therefore: combineNormal (normalize s₁) (normalize s₂) = combineNormal s₁ s₂
    rw [normalize_s₁, normalize_s₂]
    -- Since s₁ is atomic, combineNormal s₁ s₂ = tensor s₁ s₂
    rw [combineNormal_atomic_left s₁ s₂ hs₁_atomic]

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Theorem**: normalize produces right-normal forms.

**Why This Matters**: This directly establishes that every term has a
normal form, which is essential for Mac Lane's coherence theorem.

**Proof Strategy**: Structural induction showing the output never has
left-associated patterns.
-/
theorem normalize_is_right_normal (t : Term C) :
    (normalize t).isRightNormal = true := by
  induction t with
  | obj _ => simp [normalize, isRightNormal]
  | unit => simp [normalize, isRightNormal]
  | tensor s t ih_s ih_t =>
    simp [normalize]
    -- Apply the helper lemma
    apply combineNormal_preserves_right_normal
    · exact ih_s
    · exact ih_t

/--
**Helper Definition**: combineNormal preserves interpretation up to isomorphism.

**Key Insight**: When reassociating, we use the associator isomorphism.
-/
def combineNormal_preserves_interp : (s t : Term C) →
  interp (combineNormal s t) ≅ interp (tensor s t)
  | obj a, t =>
    -- combineNormal (obj a) t = tensor (obj a) t
    Iso.refl _
  | unit, t =>
    -- combineNormal unit t = tensor unit t
    Iso.refl _
  | tensor s₁ s₂, t =>
    -- combineNormal (tensor s₁ s₂) t = tensor s₁ (combineNormal s₂ t)
    -- interp: s₁ ⊗ interp(combineNormal s₂ t) ≅ (s₁ ⊗ s₂) ⊗ t
    by
      simp [combineNormal, interp]
      -- Use associator: (s₁ ⊗ s₂) ⊗ t ≅ s₁ ⊗ (s₂ ⊗ t)
      -- Then use IH: interp(combineNormal s₂ t) ≅ s₂ ⊗ t
      calc interp s₁ ⊗ interp (combineNormal s₂ t)
        _ ≅ interp s₁ ⊗ (interp s₂ ⊗ interp t) :=
          tensorIso (Iso.refl _) (combineNormal_preserves_interp s₂ t)
        _ ≅ (interp s₁ ⊗ interp s₂) ⊗ interp t := (α_ _ _ _).symm

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Theorem**: normalize is idempotent.

**Why This Matters**: Shows that normal forms are fixed points,
confirming our normalization is complete.

**Proof Strategy**: Show that normalizing a normal form doesn't change it.
-/
theorem normalize_idempotent (t : Term C) :
    normalize (normalize t) = normalize t := by
  -- After one normalization, the result is right-normal
  have h : (normalize t).isRightNormal = true := normalize_is_right_normal t
  -- Normalizing a right-normal term doesn't change it
  exact normalize_right_normal_unchanged (normalize t) h

/--
**Definition**: normalize preserves interpretation up to isomorphism.

**Why This Matters**: The normalized term represents the same morphism
in the category, just with different parenthesization.

**Mathematical Meaning**: normalize only applies associators and unitors,
which are isomorphisms, so the interpretation is preserved up to isomorphism.
-/
def normalize_preserves_interp : (t : Term C) → interp (normalize t) ≅ interp t
  | obj _ =>
    -- normalize (obj X) = obj X, so interpretation is unchanged
    Iso.refl _
  | unit =>
    -- normalize unit = unit, so interpretation is unchanged
    Iso.refl _
  | tensor s t =>
    -- normalize (tensor s t) = combineNormal (normalize s) (normalize t)
    -- Use calc to compose isomorphisms step by step
    (combineNormal_preserves_interp (normalize s) (normalize t)).trans <|
      (Iso.refl _).trans <|
      (tensorIso (normalize_preserves_interp s) (normalize_preserves_interp t)).trans <|
      Iso.refl _

/-! ## Examples and Tests -/

section Examples

variable (W X Y Z : C)

/--
**Example**: Simple left-associated term normalizes correctly.
-/
example : normalize (Term.tensor (Term.tensor (obj W) (obj X)) (obj Y)) =
          Term.tensor (obj W) (Term.tensor (obj X) (obj Y)) := by
  -- Unfold and evaluate step by step
  unfold normalize
  simp only [normalize]
  unfold combineNormal
  simp only [combineNormal]

/--
**Example**: Already normal terms are unchanged.
-/
example : normalize (Term.tensor (obj W) (Term.tensor (obj X) (obj Y))) =
          Term.tensor (obj W) (Term.tensor (obj X) (obj Y)) := by
  -- Unfold the definition
  unfold normalize
  -- normalize (obj W) = obj W, and the right side normalizes to itself
  simp only [normalize]
  -- Since obj W is atomic, no reassociation needed
  rfl

/--
**Example**: Complex nested term normalizes correctly.
-/
example : normalize (fourLeft W X Y Z) = fourRight W X Y Z := by
  -- Expand the definitions
  simp only [fourLeft, fourRight]
  -- Step through the normalization
  unfold normalize
  simp only [normalize]
  -- The reassociations should produce the right-normal form
  rfl

end Examples

end Term

end Coherence.Basic
