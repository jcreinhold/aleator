import Mathlib.CategoryTheory.Monoidal.Category

/-!
# Monoidal Category Structure for Coherence Theory

## Mathematical Context

This file provides the minimal monoidal category structure needed for our coherence theorem.
We leverage Mathlib's existing definitions and focus only on what's essential for proving
that all structural morphisms between the same endpoints are equal.

## Design Philosophy

Following the principle of "simple over complex", we:
- Use Mathlib's MonoidalCategory directly rather than recreating axioms
- Define only the structural morphism type needed for the coherence statement
- Keep this module focused on one concern: categorical structure
-/

namespace Coherence.Basic

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

/--
**Definition**: A structural morphism built from associators, unitors, and identities.

**Mathematical Meaning**: These are the morphisms whose uniqueness is guaranteed
by Mac Lane's coherence theorem.

**Design Choice**: We use an inductive type to make the structure explicit.
Each constructor represents a basic morphism or a way to compose them.

**Usage**: The coherence theorem will show that any two StructuralIso values
with the same source and target represent the same morphism.
-/
inductive StructuralIso : C → C → Type (max u v) where
  | id (X : C) : StructuralIso X X
  | assoc (X Y Z : C) : StructuralIso ((X ⊗ Y) ⊗ Z) (X ⊗ (Y ⊗ Z))
  | assoc_inv (X Y Z : C) : StructuralIso (X ⊗ (Y ⊗ Z)) ((X ⊗ Y) ⊗ Z)
  | left_unitor (X : C) : StructuralIso (𝟙_ C ⊗ X) X
  | left_unitor_inv (X : C) : StructuralIso X (𝟙_ C ⊗ X)
  | right_unitor (X : C) : StructuralIso (X ⊗ 𝟙_ C) X
  | right_unitor_inv (X : C) : StructuralIso X (X ⊗ 𝟙_ C)
  | tensor {W X Y Z : C} : StructuralIso W X → StructuralIso Y Z → StructuralIso (W ⊗ Y) (X ⊗ Z)
  | comp {X Y Z : C} : StructuralIso X Y → StructuralIso Y Z → StructuralIso X Z

/--
**Definition**: Convert a structural isomorphism to a morphism in the category.

**Mathematical Meaning**: This interpretation function connects our syntactic
representation to actual categorical morphisms.

**Design Choice**: Pattern matching makes the correspondence explicit and clear.
-/
def StructuralIso.toMorphism {X Y : C} : StructuralIso X Y → (X ⟶ Y)
  | StructuralIso.id _ => 𝟙 X
  | StructuralIso.assoc _ _ _ => (α_ _ _ _).hom
  | StructuralIso.assoc_inv _ _ _ => (α_ _ _ _).inv
  | StructuralIso.left_unitor _ => (λ_ _).hom
  | StructuralIso.left_unitor_inv _ => (λ_ _).inv
  | StructuralIso.right_unitor _ => (ρ_ _).hom
  | StructuralIso.right_unitor_inv _ => (ρ_ _).inv
  | StructuralIso.tensor f g => tensorHom f.toMorphism g.toMorphism
  | StructuralIso.comp f g => f.toMorphism ≫ g.toMorphism

end Coherence.Basic
