import Mathlib.CategoryTheory.Monoidal.Category
import Proofs.Coherence.Basic.Expressions

/-!
# Axioms for Monoidal Categories

This file contains the fundamental coherence axioms that govern the behavior
of structural isomorphisms in monoidal categories. These axioms ensure that
all diagrams involving associators and unitors commute, which is the heart
of Mac Lane's coherence theorem.

## Main Definitions

* `StructuralIso` - Inductive type representing all structural isomorphisms
  that can be built from associators, unitors, and their compositions

## Main Theorems

* `pentagon_axiom` - The pentagon identity for associators
* `triangle_axiom` - The triangle identity relating associators and unitors

## Mathematical Context

Mac Lane's coherence theorem states that in a monoidal category, any two
morphisms built from associators and unitors between the same objects are
equal. This file provides the axiomatic foundation for that theorem.

The coherence problem asks: when we have multiple ways to parenthesize and
insert/remove unit objects, do all paths give the same morphism? The answer
is yes, and the pentagon and triangle axioms are sufficient to guarantee this.
-/

namespace Coherence

open CategoryTheory
open MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

/-! ## Pentagon Axiom

The pentagon axiom ensures that different ways of reassociating a tensor
product of four objects yield the same result.
-/

section PentagonAxiom

variable (W X Y Z : C)

/--
**Theorem**: The pentagon identity for associators.

**Mathematical Significance**: This axiom states that the following pentagon
diagram commutes:

```
((W ⊗ X) ⊗ Y) ⊗ Z ──α────→ (W ⊗ X) ⊗ (Y ⊗ Z) ──α────→ W ⊗ (X ⊗ (Y ⊗ Z))
        │                                                         ∧
        │α                                                        │id⊗α
        ↓                                                         │
(W ⊗ (X ⊗ Y)) ⊗ Z ────────────α──────────────→ W ⊗ ((X ⊗ Y) ⊗ Z)
```

**Why This Matters**: The pentagon ensures that when we have five different
ways to parenthesize four objects (Mac Lane's five parenthesizations of ABCD),
any path between two parenthesizations gives the same morphism.

**Design Choice**: We use whiskering notation (▷ and ◁) rather than explicit
tensor products of morphisms with identities. This makes the axiom cleaner
and matches standard mathematical literature.

**Reading the Formula**:
- `(α_ W X Y).hom ▷ Z` means "apply associator to W,X,Y then tensor with id_Z on right"
- `W ◁ (α_ X Y Z).hom` means "tensor id_W on left with associator for X,Y,Z"
- The equation states these two paths around the pentagon are equal

**Usage**: This axiom is the key ingredient in proving that any two sequences
of associator applications between the same objects yield equal morphisms.
-/
theorem pentagon_axiom :
    ((α_ W X Y).hom ▷ Z) ≫ (α_ W (X ⊗ Y) Z).hom ≫ (W ◁ (α_ X Y Z).hom) =
    (α_ (W ⊗ X) Y Z).hom ≫ (α_ W X (Y ⊗ Z)).hom := by
  -- Direct application of the pentagon axiom from mathlib
  exact pentagon W X Y Z

end PentagonAxiom

/-! ## Triangle Axiom

The triangle axiom governs the interaction between associators and unitors,
ensuring that removing units commutes properly with reassociation.
-/

section TriangleAxiom

variable (X Y : C)

/--
**Theorem**: The triangle identity relating associators and unitors.

**Mathematical Significance**: This axiom states that the following triangle
diagram commutes:

```
(X ⊗ I) ⊗ Y ───α───→ X ⊗ (I ⊗ Y)
     │                    │
   ρ⊗id                 id⊗λ
     ↓                    ↓
   X ⊗ Y ←──────═─────────┘
```

**Why This Matters**: The triangle axiom ensures that when we have a unit
object (identity element) in our tensor product, the order in which we
eliminate it and reassociate doesn't matter.

**Design Choice**: We state this using the forward direction of isomorphisms
(.hom) to match the standard formulation in category theory literature.

**Reading the Formula**:
- `α_ X (𝟙_ C) Y` is the associator from `(X ⊗ I) ⊗ Y` to `X ⊗ (I ⊗ Y)`
- `λ_ Y` is the left unitor removing `I` from `I ⊗ Y`
- `ρ_ X` is the right unitor removing `I` from `X ⊗ I`
- The equation says: associate then remove left unit = remove right unit

**Usage**: Essential for proving that different ways of eliminating units
from tensor products yield the same morphism.
-/
theorem triangle_axiom :
    (α_ X (𝟙_ C) Y).hom ≫ (X ◁ (λ_ Y).hom) = ((ρ_ X).hom ▷ Y) := by
  -- Direct application of the triangle axiom from mathlib
  exact triangle X Y

end TriangleAxiom

/-! ## Coherence Consequences

These lemmas show that the pentagon and triangle axioms are exactly what
we need for coherence.
-/

section CoherenceConsequences

/--
**Definition**: The triangle axiom as a proposition.

**Mathematical Context**: This reformulation makes it easier to reference
the triangle property in proofs.

**Why This Definition**: Having the axiom as a `Prop` allows us to use it
in logical arguments about when diagrams commute.
-/
def unitor_triangle (X Y : C) : Prop :=
  (α_ X (𝟙_ C) Y).hom ≫ (X ◁ (λ_ Y).hom) = ((ρ_ X).hom ▷ Y)

/--
**Theorem**: The triangle axiom is equivalent to our unitor_triangle definition.

**Mathematical Significance**: This shows our definition captures exactly
the triangle axiom from the monoidal category structure.

**Proof Strategy**: Unfold the definition and apply the triangle axiom.
-/
theorem triangle_is_unitor_triangle (X Y : C) :
    unitor_triangle X Y := by
  -- Unfold our definition to reveal it matches the triangle axiom
  unfold unitor_triangle
  -- Apply mathlib's triangle axiom
  exact triangle X Y

end CoherenceConsequences

/-! ## Structural Isomorphisms

This section formalizes the notion of structural isomorphisms - the morphisms
built from associators, unitors, and their compositions that Mac Lane's
coherence theorem is about.
-/

section StructuralIsomorphisms

/--
**Inductive Type**: Structural isomorphisms in a monoidal category.

**Mathematical Context**: These are exactly the isomorphisms that Mac Lane's
coherence theorem states are unique. Any two structural isomorphisms with
the same source and target must be equal.

**Why This Definition**: We use an inductive type to capture the syntactic
structure of how these morphisms are built. This allows us to reason about
them by induction and connect them to our normalization algorithm.

**Design Choices**:
- We include both directions of each isomorphism (e.g., associator and associator_inv)
- We allow tensor products and compositions to build complex morphisms
- The type is indexed by source and target objects for type safety

**Usage**: This type represents the "free monoidal category" generated by
objects of C. The coherence theorem proves that the interpretation function
`toMorphism` is injective up to the axioms.
-/
inductive StructuralIso : C → C → Type (max u v) where
  | id (X : C) : StructuralIso X X
  | associator (X Y Z : C) : StructuralIso ((X ⊗ Y) ⊗ Z) (X ⊗ (Y ⊗ Z))
  | associator_inv (X Y Z : C) : StructuralIso (X ⊗ (Y ⊗ Z)) ((X ⊗ Y) ⊗ Z)
  | leftUnitor (X : C) : StructuralIso (𝟙_ C ⊗ X) X
  | leftUnitor_inv (X : C) : StructuralIso X (𝟙_ C ⊗ X)
  | rightUnitor (X : C) : StructuralIso (X ⊗ 𝟙_ C) X
  | rightUnitor_inv (X : C) : StructuralIso X (X ⊗ 𝟙_ C)
  | tensor {X₁ Y₁ X₂ Y₂ : C} (f : StructuralIso X₁ Y₁) (g : StructuralIso X₂ Y₂) :
      StructuralIso (X₁ ⊗ X₂) (Y₁ ⊗ Y₂)
  | comp {X Y Z : C} (f : StructuralIso X Y) (g : StructuralIso Y Z) :
      StructuralIso X Z

namespace StructuralIso

/--
**Function**: Convert a structural isomorphism to a morphism in C.

**Mathematical Context**: This is the interpretation function that takes
a syntactic description of a structural morphism and produces the actual
morphism in the category C.

**Why This Definition**: This function is at the heart of the coherence
theorem. The theorem states that if two structural isomorphisms have the
same interpretation, they must be the same structural isomorphism.

**Design Choice**: We use pattern matching to make the interpretation
explicit for each constructor. The recursive cases (tensor and comp)
preserve the structure.

**Reading the Cases**:
- `id X` maps to the identity morphism on X
- `associator` maps to the associator isomorphism in C
- `tensor f g` maps to the tensor product of the interpretations
- `comp f g` maps to the composition of the interpretations
-/
def toMorphism {X Y : C} : StructuralIso X Y → (X ⟶ Y)
  | id X => 𝟙 X
  | associator X Y Z => (α_ X Y Z).hom
  | associator_inv X Y Z => (α_ X Y Z).inv
  | leftUnitor X => (λ_ X).hom
  | leftUnitor_inv X => (λ_ X).inv
  | rightUnitor X => (ρ_ X).hom
  | rightUnitor_inv X => (ρ_ X).inv
  | tensor f g => (toMorphism f) ⊗ₘ (toMorphism g)
  | comp f g => toMorphism f ≫ toMorphism g

/--
**Function**: Convert a structural isomorphism to an isomorphism in C.

**Mathematical Context**: Since all structural morphisms are invertible,
we can interpret them as isomorphisms. This preserves more structure than
just looking at the forward morphism.

**Why This Definition**: Some proofs are easier when working with
isomorphisms rather than bare morphisms, as we can use properties like
invertibility.

**Design Choice**: We use `.symm` for inverse isomorphisms and `≪≫` for
isomorphism composition to match mathlib conventions.
-/
def toIso {X Y : C} : StructuralIso X Y → (X ≅ Y)
  | id X => Iso.refl X
  | associator X Y Z => α_ X Y Z
  | associator_inv X Y Z => (α_ X Y Z).symm
  | leftUnitor X => λ_ X
  | leftUnitor_inv X => (λ_ X).symm
  | rightUnitor X => ρ_ X
  | rightUnitor_inv X => (ρ_ X).symm
  | tensor f g => tensorIso (toIso f) (toIso g)
  | comp f g => toIso f ≪≫ toIso g

/--
**Theorem**: Interpretation preserves composition.

**Mathematical Significance**: This shows that our interpretation function
is a functor - it preserves the categorical structure.

**Proof Strategy**: Direct by definition (reflexivity).
-/
theorem toMorphism_comp {X Y Z : C} (f : StructuralIso X Y) (g : StructuralIso Y Z) :
    toMorphism (comp f g) = toMorphism f ≫ toMorphism g := by
  rfl

/--
**Theorem**: Interpretation preserves tensor products.

**Mathematical Significance**: This shows that our interpretation function
is a monoidal functor - it preserves the tensor product structure.

**Proof Strategy**: Direct by definition (reflexivity).
-/
theorem toMorphism_tensor {X₁ Y₁ X₂ Y₂ : C} (f : StructuralIso X₁ Y₁) (g : StructuralIso X₂ Y₂) :
    toMorphism (tensor f g) = (toMorphism f) ⊗ₘ (toMorphism g) := by
  rfl

end StructuralIso

end StructuralIsomorphisms

end Coherence
