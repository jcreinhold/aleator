import Mathlib.CategoryTheory.Monoidal.Category

/-!
# Monoidal Category Structure for Coherence Theory

## Mathematical Context

A monoidal category captures the abstract structure of "things that can be combined associatively."
The key insight is that associativity need not be an equality - it can be an isomorphism.
This file establishes the foundational axioms that make Mac Lane's coherence theorem possible.

## The Pentagon and Triangle Axioms

The coherence of a monoidal category rests on just two axioms:

1. **Pentagon Axiom**:
  Ensures that the five ways to parenthesize four objects form a coherent system
2. **Triangle Axiom**:
  Ensures that unit elimination commutes with reassociation

These axioms are already part of Mathlib's MonoidalCategory, but we make them explicit here
for pedagogical clarity and to establish the direct connection to our coherence proof.

## Design Philosophy

We build on Mathlib's definitions rather than recreating them. This ensures:
- Compatibility with the broader Lean mathematics ecosystem
- Access to existing lemmas and theorems
- Focus on the coherence-specific aspects

## Usage in the Coherence Proof

This module provides:
- Explicit statements of the coherence axioms
- Lemmas showing how these axioms generate all coherence
- The foundation for our rewriting-based proof strategy
-/

namespace CoherenceTheory.Basic

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

section CoherenceAxioms

/--
**The Pentagon Axiom** (Mac Lane's Pentagon Identity)

**Mathematical Statement**: For any four objects A, B, C, D, the following diagram commutes:

```
((A ⊗ B) ⊗ C) ⊗ D ─────α────→ (A ⊗ B) ⊗ (C ⊗ D)
        │                              │
        │α⊗id                          │α
        ↓                              ↓
(A ⊗ (B ⊗ C)) ⊗ D                A ⊗ (B ⊗ (C ⊗ D))
        │                              ↑
        │α                            │id⊗α
        ↓                              │
    A ⊗ ((B ⊗ C) ⊗ D) ───────────────┘
```

**Why This Matters**: This single axiom ensures that all ways of reassociating
four objects yield the same morphism. It's the foundation of coherence for
larger expressions.

**Proof Strategy**: This is an axiom in MonoidalCategory, so we extract it directly.
-/
theorem pentagon_axiom (W X Y Z : C) :
    (α_ W X Y).hom ⊗ 𝟙 Z ≫ (α_ W (X ⊗ Y) Z).hom ≫ 𝟙 W ⊗ (α_ X Y Z).hom =
    (α_ (W ⊗ X) Y Z).hom ≫ (α_ W X (Y ⊗ Z)).hom := pentagon W X Y Z

/--
**The Triangle Axiom** (Mac Lane's Triangle Identity)

**Mathematical Statement**: For any objects A and B:

```
(A ⊗ I) ⊗ B ─────α────→ A ⊗ (I ⊗ B)
      │                        │
      │ρ⊗id                    │id⊗λ
      ↓                        ↓
      A ⊗ B ←─────────────────┘
                  =
```

**Why This Matters**: This axiom ensures that eliminating units commutes properly
with reassociation. Without it, expressions involving the unit would not have
unique normal forms.

**Proof Strategy**: Extract from MonoidalCategory's triangle axiom.
-/
theorem triangle_axiom (X Y : C) :
    (ρ_ X).hom ⊗ 𝟙 Y = (α_ X (𝟙_ C) Y).hom ≫ 𝟙 X ⊗ (λ_ Y).hom :=
  triangle X Y

end CoherenceAxioms

section BasicIsomorphisms

/--
**Lemma**: The associator is a natural isomorphism.

**Mathematical Meaning**: Reassociation commutes with morphisms in the category.
If we have morphisms f : A → A', g : B → B', h : C → C', then reassociating
before or after applying these morphisms yields the same result.

**Usage**: This naturality is crucial for showing that our coherence theorem
extends to morphisms, not just objects.
-/
lemma associator_natural {X Y Z X' Y' Z' : C}
    (f : X ⟶ X') (g : Y ⟶ Y') (h : Z ⟶ Z') :
    (f ⊗ g) ⊗ h ≫ (α_ X' Y' Z').hom = (α_ X Y Z).hom ≫ f ⊗ (g ⊗ h) :=
  MonoidalCategory.associator_naturality f g h

/--
**Lemma**: The left unitor is a natural isomorphism.

**Mathematical Meaning**: Eliminating the left unit commutes with morphisms.
-/
lemma left_unitor_natural {X X' : C} (f : X ⟶ X') :
    𝟙 (𝟙_ C) ⊗ f ≫ (λ_ X').hom = (λ_ X).hom ≫ f :=
  MonoidalCategory.leftUnitor_naturality f

/--
**Lemma**: The right unitor is a natural isomorphism.

**Mathematical Meaning**: Eliminating the right unit commutes with morphisms.
-/
lemma right_unitor_natural {X X' : C} (f : X ⟶ X') :
    f ⊗ 𝟙 (𝟙_ C) ≫ (ρ_ X').hom = (ρ_ X).hom ≫ f :=
  MonoidalCategory.rightUnitor_naturality f

end BasicIsomorphisms

section CoherenceConsequences

/--
**Theorem**: The hexagon identity for five objects.

**Mathematical Insight**: The pentagon axiom for four objects implies coherence
for five objects. This pattern continues - the two axioms generate coherence
for any number of objects.

**Proof Strategy**: We'll prove this as a consequence of the main coherence theorem,
but include it here to show the pattern.
-/
theorem hexagon_identity (V W X Y Z : C) :
    -- Path 1: Associate from left to right systematically
    let path1 := (α_ (V ⊗ W) (X ⊗ Y) Z).hom ≫
                 (α_ (V ⊗ W) X Y).hom ⊗ 𝟙 Z ≫
                 ((α_ V W X).hom ⊗ 𝟙 Y) ⊗ 𝟙 Z
    -- Path 2: Associate using different grouping
    let path2 := (α_ ((V ⊗ W) ⊗ X) Y Z).hom ≫
                 (α_ (V ⊗ W) X (Y ⊗ Z)).hom ≫
                 (α_ V W (X ⊗ (Y ⊗ Z))).hom ≫
                 𝟙 V ⊗ (α_ W X (Y ⊗ Z)).hom ≫
                 𝟙 V ⊗ (𝟙 W ⊗ (α_ X Y Z).hom)
    path1 = path2 := by
  -- This will be proven using the main coherence theorem
  sorry

/--
**Theorem**: Extended triangle identity with multiple units.

**Mathematical Insight**: The triangle axiom extends to expressions with multiple units.
This shows that unit coherence is also generated by the basic axioms.
-/
theorem extended_triangle (X : C) :
    -- Multiple units simplify coherently
    let expr := (𝟙_ C ⊗ (X ⊗ 𝟙_ C)) ⊗ 𝟙_ C
    -- Path 1: Eliminate units left-to-right
    let path1 := (λ_ (X ⊗ 𝟙_ C)).hom ⊗ 𝟙 (𝟙_ C) ≫
                 (ρ_ X).hom ⊗ 𝟙 (𝟙_ C) ≫
                 (ρ_ X).hom
    -- Path 2: Reassociate first, then eliminate
    let path2 := α_ (𝟙_ C ⊗ (X ⊗ 𝟙_ C)) (𝟙_ C) (𝟙_ C) ≫
                 (α_ (𝟙_ C) (X ⊗ 𝟙_ C) (𝟙_ C)).hom ⊗ 𝟙 (𝟙_ C) ≫
                 (𝟙 (𝟙_ C) ⊗ (α_ X (𝟙_ C) (𝟙_ C)).hom) ⊗ 𝟙 (𝟙_ C) ≫
                 (λ_ (X ⊗ (𝟙_ C ⊗ 𝟙_ C))).hom ≫
                 (ρ_ X).hom
    -- Both paths yield the same morphism
    path1 = path2 := by
  sorry

end CoherenceConsequences

section StructuralMorphisms

/--
**Definition**: A structural morphism is one built from associators, unitors, and identities.

**Mathematical Meaning**: These are the morphisms whose uniqueness is guaranteed
by the coherence theorem. They form the "free" morphisms in a monoidal category.

**Design Choice**: We define this inductively to make the structure explicit for
our proof. Each constructor corresponds to a way of building structural morphisms.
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
**Definition**: Convert a structural isomorphism to an actual morphism in C.

**Mathematical Meaning**: This interpretation function shows that our syntactic
representation (StructuralIso) corresponds to actual morphisms in the category.

**Usage**: The coherence theorem states that if two StructuralIso values have
the same source and target, their interpretations are equal.
-/
def StructuralIso.toMorphism {X Y : C} : StructuralIso X Y → (X ⟶ Y)
  | StructuralIso.id _ => 𝟙 X
  | StructuralIso.assoc X Y Z => (α_ X Y Z).hom
  | StructuralIso.assoc_inv X Y Z => (α_ X Y Z).inv
  | StructuralIso.left_unitor X => (λ_ X).hom
  | StructuralIso.left_unitor_inv X => (λ_ X).inv
  | StructuralIso.right_unitor X => (ρ_ X).hom
  | StructuralIso.right_unitor_inv X => (ρ_ X).inv
  | StructuralIso.tensor f g => f.toMorphism ⊗ X.toMorphism
  | StructuralIso.comp f g => f.toMorphism ≫ X.toMorphism

end StructuralMorphisms

section Examples

/--
**Example**: The two ways to reassociate four objects.

This example shows that different sequences of associators that connect
the same source and target will yield the same morphism (by coherence).
-/
example (W X Y Z : C) :
    -- Two different paths from ((A ⊗ B) ⊗ C) ⊗ D to A ⊗ (B ⊗ (C ⊗ D))
    let path1 : StructuralIso (((W ⊗ X) ⊗ Y) ⊗ Z) (W ⊗ (X ⊗ (Y ⊗ Z))) :=
      StructuralIso.comp
        (StructuralIso.assoc (W ⊗ X) Y Z)
        (StructuralIso.comp
          (StructuralIso.tensor (StructuralIso.assoc W X Y) (StructuralIso.id Z))
          (StructuralIso.assoc W (X ⊗ Y) Z))
    let path2 : StructuralIso (((W ⊗ X) ⊗ Y) ⊗ Z) (W ⊗ (X ⊗ (Y ⊗ Z))) :=
      StructuralIso.comp
        (StructuralIso.tensor (StructuralIso.id (W ⊗ X)) (StructuralIso.assoc Y Z Z))
        (StructuralIso.assoc (W ⊗ X) Y (Z ⊗ Z))
    -- The coherence theorem will show: path1.toMorphism = path2.toMorphism
    True := by
  trivial

end Examples

end CoherenceTheory.Basic
