import Proofs.Coherence.Basic.Expressions

/-!
# Normal Forms for Monoidal Expressions

This file defines what it means for a monoidal expression to be in "normal form"
and proves key properties about these normal forms.

## Main Definitions

* `isFullNormal` - Predicate for expressions with no units and right-associated structure
* `isRightAssociated` - Predicate for right-associated expressions (may contain units)

## Main Theorems

* `isFullNormal_implies_rightAssociated` - Full normal forms are right-associated
* `isFullNormal_implies_unitFree` - Full normal forms have no unit objects

## Mathematical Context

In the coherence theorem, we prove that every monoidal expression can be
transformed into a unique normal form. The normal form eliminates all unit
objects and uses a canonical right-associated parenthesization. This gives
us a decision procedure: two expressions are equivalent if they have the
same normal form.

## Design Choices

We define "full normal" to mean both unit-free and right-associated. This
combines two orthogonal normalizations:
1. Unit elimination (using unitor isomorphisms)
2. Association normalization (using associator isomorphisms)
-/

namespace Coherence.Basic

open CategoryTheory
open MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

/--
**Definition**: Predicate for expressions in full normal form.

**Mathematical Context**: An expression is in full normal form if it has:
1. No unit objects anywhere in the expression
2. Right-associated structure (no left-nested tensors)

**Why This Definition**: This captures Mac Lane's canonical form where all
structural isomorphisms have been applied to reach a unique representative.

**Reading the Cases**:
- `object X` is already normal (atomic case)
- `unit` is not normal (we eliminate all units)
- `tensor unit _` or `tensor _ unit` are not normal (no units allowed)
- `tensor (tensor _ _) _` is not normal (must be right-associated)
- `tensor s t` is normal if both components are normal

**Usage**: The normalization algorithm transforms any expression into one
satisfying this predicate.
-/
def isFullNormal : MonoidalExpr C → Bool
  | object _ => true
  | unit => false
  | tensor unit _ => false
  | tensor _ unit => false
  | tensor (tensor _ _) _ => false
  | tensor s t => isFullNormal s && isFullNormal t

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Helper Lemma**: Left-associated tensors are never in full normal form.

**Mathematical Context**: This captures the fact that `isFullNormal` explicitly
rejects left-associated patterns.
-/
-- We need to prove this without the simp attribute first
lemma isFullNormal_tensor_left (s₁ s₂ t : MonoidalExpr C) :
    isFullNormal (tensor (tensor s₁ s₂) t) = false := by
  -- The definition of isFullNormal pattern matches on the structure
  -- For tensor (tensor s₁ s₂) t, it matches the fifth case which returns false
  -- We can show this by cases on what isFullNormal returns
  generalize h : isFullNormal (tensor (tensor s₁ s₂) t) = b
  -- Now we need to show b = false
  -- By the definition of isFullNormal on this pattern, b must be false
  cases b
  · -- b = false, this is what we want to prove
    rfl
  · -- b = true, this should be impossible
    -- We need to derive a contradiction from h : isFullNormal (tensor (tensor s₁ s₂) t) = true
    unfold isFullNormal at h
    split at h
    -- Case 1: tensor (tensor s₁ s₂) t = object a - impossible by constructor injectivity
    · next a heq =>
      -- heq : tensor (tensor s₁ s₂) t = object a
      -- This is impossible - tensor constructor cannot equal object constructor
      cases heq
    -- Case 2: tensor (tensor s₁ s₂) t = unit - impossible
    · next heq =>
      -- heq : tensor (tensor s₁ s₂) t = unit
      -- This is impossible - tensor constructor cannot equal unit constructor
      cases heq
    -- Case 3: tensor (tensor s₁ s₂) t = tensor unit _ - impossible
    · next heq =>
      -- heq : tensor (tensor s₁ s₂) t = tensor unit _
      -- This would mean tensor s₁ s₂ = unit, which is impossible
      cases heq
    -- Case 4: tensor (tensor s₁ s₂) t = tensor _ unit - impossible
    · next a _ heq =>
      -- heq : tensor (tensor s₁ s₂) t = tensor a unit
      -- This would mean t = unit and tensor s₁ s₂ = a
      injection heq with h_left h_right
      -- h_right : t = unit, but t is just a variable, not necessarily unit
      -- We have h : false = true from the pattern match
      exact absurd h Bool.false_ne_true
    -- Case 5: tensor (tensor s₁ s₂) t = tensor (tensor _ _) _ - this is the actual case!
    · next a b c _ heq =>
      -- heq : tensor (tensor s₁ s₂) t = tensor (tensor a b) c
      -- The pattern match returns false for this case
      -- h : false = true (contradiction!)
      exact absurd h Bool.false_ne_true
    -- Case 6: tensor (tensor s₁ s₂) t = tensor s' t' where s' is not left-associated
    · next s' t' _ _ guard heq =>
      -- heq : tensor (tensor s₁ s₂) t = tensor s' t'
      -- guard : ∀ (a a_1 : MonoidalExpr C), s' = a.tensor a_1 → False
      -- By injectivity: tensor s₁ s₂ = s' and t = t'
      injection heq with h_left _
      -- h_left : tensor s₁ s₂ = s'
      -- Apply the guard with s₁ and s₂ to get a contradiction
      have contradiction : False := guard s₁ s₂ h_left.symm
      -- From False we can prove anything
      exact False.elim contradiction


omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Helper Lemma**: If a tensor is unit-free, both components are unit-free.

**Mathematical Context**: This is the boolean conjunction property for isUnitFree.
-/
lemma isUnitFree_tensor_iff (s t : MonoidalExpr C) :
    isUnitFree (tensor s t) = true ↔ isUnitFree s = true ∧ isUnitFree t = true := by
  simp only [isUnitFree]
  cases isUnitFree s <;> cases isUnitFree t <;> simp

/--
**Definition**: Predicate for right-associated expressions.

**Mathematical Context**: An expression is right-associated if all tensor
products associate to the right: A ⊗ (B ⊗ (C ⊗ D)) rather than ((A ⊗ B) ⊗ C) ⊗ D.

**Why This Definition**: Right association gives us a canonical parenthesization.
This is one component of the full normal form (the other being unit elimination).

**Design Choice**: We allow units in right-associated expressions. This separates
the concerns of association normalization from unit elimination.

**Reading the Cases**:
- Atomic expressions (`object`, `unit`) are trivially right-associated
- `tensor (tensor _ _) _` is left-associated, hence not right-associated
- `tensor s t` is right-associated if both components are
-/
def isRightAssociated : MonoidalExpr C → Bool
  | object _ => true
  | unit => true
  | tensor (tensor _ _) _ => false
  | tensor s t => isRightAssociated s && isRightAssociated t

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Theorem**: Full normal forms are right-associated.

**Mathematical Significance**: This shows that our full normal form is a
refinement of right association - it's right-associated with the additional
constraint of being unit-free.

**Proof Strategy**: By induction on the expression structure. The key insight
is that `isFullNormal` rules out left-associated tensors, so anything in full
normal form must be right-associated.
-/
theorem isFullNormal_implies_rightAssociated (e : MonoidalExpr C) :
    isFullNormal e = true → isRightAssociated e = true := by
  intro h
  induction e with
  | object X =>
    -- Objects are both full normal and right-associated
    rfl
  | unit =>
    -- Unit cannot be full normal, so hypothesis is false
    simp [isFullNormal] at h
  | tensor s t ih_s ih_t =>
    -- **Key step**: Analyze the structure of s
    cases s with
    | object _ =>
      -- s is an object, check if t satisfies the property
      cases t with
      | object _ =>
        -- Both s and t are objects: trivially right-associated
        simp [isRightAssociated]
      | unit =>
        -- tensor _ unit cannot be full normal
        simp [isFullNormal] at h
      | tensor t₁ t₂ =>
        -- tensor (object _) (tensor t₁ t₂) is right-associated if (tensor t₁ t₂) is
        -- h: isFullNormal (tensor (object _) (tensor t₁ t₂)) = true
        simp only [isFullNormal] at h
        -- This gives us isFullNormal (tensor t₁ t₂) = true
        simp at h
        -- Apply IH to tensor t₁ t₂
        simp only [isRightAssociated]
        simp [ih_t h]
    | unit =>
      -- tensor unit _ cannot be full normal
      simp [isFullNormal] at h
    | tensor s₁ s₂ =>
      -- tensor (tensor s₁ s₂) t cannot be full normal (left-associated)
      -- By our helper lemma, isFullNormal (tensor (tensor s₁ s₂) t) = false
      rw [isFullNormal_tensor_left] at h
      -- Now h : false = true, which is a contradiction
      exact absurd h Bool.false_ne_true

omit [Category.{v, u} C] [MonoidalCategory C] in
/--
**Theorem**: Full normal forms are unit-free.

**Mathematical Significance**: This confirms that our normal form eliminates
all unit objects, which is essential for the uniqueness of normal forms.

**Proof Strategy**: By case analysis. Since `isFullNormal` explicitly rejects
any expression containing units, the result follows directly.

**Note**: The theorem statement allows for `e = unit` as a degenerate case,
but `isFullNormal unit = false`, so only the left disjunct can hold.
-/
theorem isFullNormal_implies_unitFree (e : MonoidalExpr C) :
    isFullNormal e = true → isUnitFree e = true := by
  intro h
  induction e with
  | object X =>
    -- Objects are unit-free
    rfl
  | unit =>
    -- Unit is not full normal, contradiction
    simp [isFullNormal] at h
  | tensor s t ih_s ih_t =>
    -- **Strategy**: Show both s and t are unit-free
    simp [isUnitFree]

    -- First, rule out cases where s or t is unit
    cases s with
    | unit =>
      -- tensor unit _ is not full normal
      simp [isFullNormal] at h
    | object X =>
      cases t with
      | unit =>
        -- tensor _ unit is not full normal
        simp [isFullNormal] at h
      | object Y =>
        -- Both are objects, hence unit-free
        simp [isUnitFree]
      | tensor t₁ t₂ =>
        -- tensor (object X) (tensor t₁ t₂)
        -- h: isFullNormal (tensor (object X) (tensor t₁ t₂)) = true
        simp only [isFullNormal] at h
        -- This gives us isFullNormal (tensor t₁ t₂) = true
        simp at h
        -- Apply IH to get isUnitFree (tensor t₁ t₂) = true
        have ht_unitfree := ih_t h
        -- We need to show isUnitFree (object X) = true ∧ isUnitFree (tensor t₁ t₂) = true
        constructor
        · simp [isUnitFree]
        · exact ht_unitfree
    | tensor s₁ s₂ =>
      -- tensor (tensor s₁ s₂) t cannot be full normal (left-associated)
      -- By our helper lemma, isFullNormal (tensor (tensor s₁ s₂) t) = false
      rw [isFullNormal_tensor_left] at h
      -- Now h : false = true, which is a contradiction
      exact absurd h Bool.false_ne_true


end MonoidalExpr

end Coherence.Basic
