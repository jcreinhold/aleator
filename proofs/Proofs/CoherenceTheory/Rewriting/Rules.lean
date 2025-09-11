import Proofs.CoherenceTheory.Basic.Terms
import Proofs.CoherenceTheory.Basic.Measure
import Mathlib.Logic.Relation

/-!
# Rewriting Rules for Coherence

## Mathematical Overview

The coherence theorem proves that all structural morphisms with the same endpoints are equal.
Our proof strategy transforms this categorical question into a computational one: we define
rewriting rules that systematically normalize terms, then show that uniqueness of normal forms
implies uniqueness of morphisms.

## The Rewriting System

Each rewrite rule corresponds to applying a structural isomorphism:

1. **Associativity**: `(s ⊗ t) ⊗ u → s ⊗ (t ⊗ u)` (associator α)
2. **Left Unit**: `I ⊗ s → s` (left unitor λ)
3. **Right Unit**: `s ⊗ I → s` (right unitor ρ)
4. **Context Rules**: Apply rewrites within larger terms

## Directionality and Normalization

All rules go left-to-right, systematically:
- Pushing parentheses rightward (associativity)
- Eliminating units (unitors)
- Working towards right-normal form: `A ⊗ (B ⊗ (C ⊗ ...))`

## Why This Approach Works

The rewriting system is:
- **Terminating**: Each rule decreases our complexity measure
- **Confluent**: Different rewrite sequences reach the same normal form
- **Complete**: Every term can be normalized

These properties together establish that there's exactly one canonical form for each
equivalence class of terms, which translates to uniqueness of morphisms.
-/

namespace CoherenceTheory.Rewriting

open CategoryTheory MonoidalCategory
open CoherenceTheory.Basic

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

/-! ## Single-Step Rewriting -/

section RewriteStep

/--
**Definition**: A single-step rewrite relation on terms.

**Mathematical Interpretation**: Each constructor represents applying one structural
isomorphism from the monoidal category:

**The Five Constructors**:
1. `assoc`: Apply associator to reassociate a tensor product
2. `leftUnit`: Apply left unitor to eliminate `I ⊗ s`
3. `rightUnit`: Apply right unitor to eliminate `s ⊗ I`
4. `contextLeft`: Apply a rewrite to the left component of a tensor
5. `contextRight`: Apply a rewrite to the right component of a tensor

**Design Rationale**:
- Inductive type enables case analysis in confluence proofs
- Each constructor maps to a specific morphism in the category
- Context rules are essential for rewriting inside compound terms

**Visual Example**:
```
((A ⊗ B) ⊗ C) ⊗ D
    ↓ contextLeft (assoc)
(A ⊗ (B ⊗ C)) ⊗ D
    ↓ assoc
A ⊗ ((B ⊗ C) ⊗ D)
    ↓ contextRight (assoc)
A ⊗ (B ⊗ (C ⊗ D))
```
-/
inductive RewriteStep : Term C → Term C → Prop where
  | assoc {s t u : Term C} :
      -- **Rule**: (s ⊗ t) ⊗ u → s ⊗ (t ⊗ u)
      -- **Corresponds to**: Associator α_{s,t,u}
      RewriteStep (Term.tensor (Term.tensor s t) u) (Term.tensor s (Term.tensor t u))

  | leftUnit {s : Term C} :
      -- **Rule**: I ⊗ s → s
      -- **Corresponds to**: Left unitor λ_s
      RewriteStep (Term.tensor Term.unit s) s

  | rightUnit {s : Term C} :
      -- **Rule**: s ⊗ I → s
      -- **Corresponds to**: Right unitor ρ_s
      RewriteStep (Term.tensor s Term.unit) s

  | contextLeft {s s' t : Term C} :
      -- **Rule**: If s → s', then s ⊗ t → s' ⊗ t
      -- **Enables**: Rewriting inside the left component
      RewriteStep s s' → RewriteStep (Term.tensor s t) (Term.tensor s' t)

  | contextRight {s t t' : Term C} :
      -- **Rule**: If t → t', then s ⊗ t → s ⊗ t'
      -- **Enables**: Rewriting inside the right component
      RewriteStep t t' → RewriteStep (Term.tensor s t) (Term.tensor s t')

/--
**Notation**: We can write `s ⟶ t` for single-step rewrites.

**Usage**: Makes proofs more readable by using familiar arrow notation.
-/
notation:50 s:50 " ⟶ " t:50 => RewriteStep s t

end RewriteStep

/-! ## Properties of Single-Step Rewriting -/

section StepProperties

/--
**Theorem**: Every rewrite step decreases the complexity measure.

**Mathematical Significance**: This is the key to proving termination. Since the
measure is well-founded, and every step decreases it, rewriting must eventually stop.

**Proof Strategy**: By cases on the rewrite rule:
- `assoc`: Size stays same, leftParenCount decreases by 1
- `leftUnit`, `rightUnit`: Size strictly decreases
- `contextLeft`, `contextRight`: Inherit decrease from inner rewrite

**Consequence**: No infinite rewriting sequences exist.
-/
theorem rewriteStep_decreases_measure {s t : Term C} (h : s ⟶ t) :
    Term.measure t < Term.measure s := by
  induction h with
  | assoc =>
    -- **Associativity**: Removes one left parenthesis
    exact Term.measure_assoc_decrease _ _ _
  | leftUnit =>
    -- **Left unit**: Removes the unit and tensor
    exact Term.measure_leftUnit_decrease _
  | rightUnit =>
    -- **Right unit**: Removes the unit and tensor
    exact Term.measure_rightUnit_decrease _
  | contextLeft _ ih =>
    -- **Context left**: Decrease propagates through tensor
    exact Term.measure_contextLeft_decrease ih
  | contextRight _ ih =>
    -- **Context right**: Decrease propagates through tensor
    exact Term.measure_contextRight_decrease ih

/--
**Corollary**: The inverse rewrite relation is well-founded.

**Mathematical Meaning**: Starting from any term, we can only perform finitely
many rewrite steps before reaching a normal form.

**Technical Note**: Lean's well-founded recursion uses the inverse relation,
so this formulation is convenient for recursive definitions.
-/
theorem rewriteStep_wellFounded : WellFounded fun t s => s ⟶ t := by
  -- **Strategy**: Show it's a subrelation of the well-founded < on Terms
  apply Subrelation.wf
  · intro t s h
    exact rewriteStep_decreases_measure h
  · exact WellFoundedLT.wf

end StepProperties

/-! ## Multi-Step Rewriting -/

section MultiStep

/--
**Definition**: Multi-step rewrite relation (reflexive transitive closure).

**Mathematical Interpretation**:
- `refl`: Zero steps (s rewrites to itself)
- `step`: One step followed by more steps

**Properties**:
- Reflexive: `s ⟶* s` for all s
- Transitive: If `s ⟶* t` and `t ⟶* u`, then `s ⟶* u`
- Contains single steps: If `s ⟶ t`, then `s ⟶* t`

**Usage**: This is the relation we use for stating confluence and normalization.
-/
inductive Rewrite : Term C → Term C → Prop where
  | refl {s : Term C} :
      -- **Zero steps**: Every term rewrites to itself
      Rewrite s s
  | step {s t u : Term C} :
      -- **Step and continue**: s → t followed by t →* u
      RewriteStep s t → Rewrite t u → Rewrite s u

/--
**Notation**: We can write `s ⟶* t` for multi-step rewrites.

**Visual Meaning**: The star indicates "zero or more" steps, standard in rewriting theory.
-/
notation:50 s:50 " ⟶* " t:50 => Rewrite s t

/--
**Lemma**: Multi-step rewriting is transitive.

**Proof Strategy**: By induction on the first rewrite sequence, composing
with the second sequence at each step.
-/
theorem Rewrite.trans {s t u : Term C} : s ⟶* t → t ⟶* u → s ⟶* u := by
  intro hst htu
  induction hst with
  | refl =>
    -- **Base case**: 0 steps from s to t means s = t
    exact htu
  | step h _ ih =>
    -- **Inductive case**: Compose the step with the rest
    exact Rewrite.step h (ih htu)

/--
**Lemma**: A single step gives a multi-step rewrite.

**Usage**: Lifting results from RewriteStep to Rewrite.
-/
theorem RewriteStep.to_rewrite {s t : Term C} (h : s ⟶ t) : s ⟶* t :=
  Rewrite.step h Rewrite.refl

/--
**Lemma**: Context rules lift to multi-step rewriting (left).

**Mathematical Meaning**: If `s ⟶* s'`, then `s ⊗ t ⟶* s' ⊗ t`.

**Proof**: By induction, applying contextLeft at each step.
-/
theorem Rewrite.contextLeft {s s' t : Term C} (h : s ⟶* s') :
    Term.tensor s t ⟶* Term.tensor s' t := by
  induction h with
  | refl => exact Rewrite.refl
  | step hs _ ih =>
    exact Rewrite.step (RewriteStep.contextLeft hs) ih

/--
**Lemma**: Context rules lift to multi-step rewriting (right).

**Mathematical Meaning**: If `t ⟶* t'`, then `s ⊗ t ⟶* s ⊗ t'`.
-/
theorem Rewrite.contextRight {s t t' : Term C} (h : t ⟶* t') :
    Term.tensor s t ⟶* Term.tensor s t' := by
  induction h with
  | refl => exact Rewrite.refl
  | step ht _ ih =>
    exact Rewrite.step (RewriteStep.contextRight ht) ih

end MultiStep

/-! ## Examples and Visualization -/

section Examples

variable (A B C D : C)

/--
**Example**: One step of associativity normalization.

Shows the concrete rewrite `((A ⊗ B) ⊗ C) ⊗ D → (A ⊗ (B ⊗ C)) ⊗ D`.
-/
example :
    Term.tensor (Term.tensor (Term.tensor (Term.obj A) (Term.obj B)) (Term.obj C)) (Term.obj D) ⟶
    Term.tensor (Term.tensor (Term.obj A) (Term.tensor (Term.obj B) (Term.obj C))) (Term.obj D) := by
  -- **Apply**: contextLeft to rewrite inside the left component
  apply RewriteStep.contextLeft
  -- **Apply**: assoc to the innermost left association
  apply RewriteStep.assoc

/--
**Example**: Complete normalization sequence.

Shows how `((A ⊗ B) ⊗ C) ⊗ D` normalizes to `A ⊗ (B ⊗ (C ⊗ D))` in three steps.
-/
example :
    fourLeft A B C D ⟶* fourRight A B C D := by
  unfold fourLeft fourRight
  -- **Step 1**: ((A ⊗ B) ⊗ C) ⊗ D → (A ⊗ (B ⊗ C)) ⊗ D
  apply Rewrite.step (RewriteStep.contextLeft RewriteStep.assoc)
  -- **Step 2**: (A ⊗ (B ⊗ C)) ⊗ D → A ⊗ ((B ⊗ C) ⊗ D)
  apply Rewrite.step RewriteStep.assoc
  -- **Step 3**: A ⊗ ((B ⊗ C) ⊗ D) → A ⊗ (B ⊗ (C ⊗ D))
  apply Rewrite.step (RewriteStep.contextRight RewriteStep.assoc)
  -- **Done**: Reached normal form
  apply Rewrite.refl

/--
**Example**: Unit elimination.

Shows how `(I ⊗ A) ⊗ B` simplifies to `A ⊗ B`.
-/
example :
    Term.tensor (Term.tensor Term.unit (Term.obj A)) (Term.obj B) ⟶*
    Term.tensor (Term.obj A) (Term.obj B) := by
  -- **Step 1**: Apply leftUnit inside the left component
  apply Rewrite.step (RewriteStep.contextLeft RewriteStep.leftUnit)
  -- **Done**: I ⊗ A became A
  apply Rewrite.refl

/--
**Example**: Mixed normalization with units.

Shows a more complex example involving both association and unit elimination.
-/
example :
    Term.tensor (Term.tensor (Term.obj A) Term.unit) (Term.tensor Term.unit (Term.obj B)) ⟶*
    Term.tensor (Term.obj A) (Term.obj B) := by
  -- **Step 1**: Eliminate right unit in left component
  apply Rewrite.step (RewriteStep.contextLeft RewriteStep.rightUnit)
  -- **Step 2**: Eliminate left unit in right component
  apply Rewrite.step (RewriteStep.contextRight RewriteStep.leftUnit)
  -- **Done**: Both units eliminated
  apply Rewrite.refl

end Examples

end CoherenceTheory.Rewriting
