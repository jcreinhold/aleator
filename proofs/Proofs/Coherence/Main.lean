import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.Axioms
import Proofs.Coherence.Basic.NormalForm
import Proofs.Coherence.Normalization.Complete
import Proofs.Coherence.Properties.Uniqueness
import Proofs.Coherence.Structural.Equality

namespace Coherence

open CategoryTheory MonoidalCategory
open Coherence.Basic
open Coherence.Normalization
open Coherence.Structural

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

section AssociativityCoherence

open MonoidalExpr

def same_normal_iso (s t : MonoidalExpr C) :
    (MonoidalExpr.fullNormalize s = MonoidalExpr.fullNormalize t) → 
    (interp s ≅ interp t) := by
  intro h
  have iso_s := (MonoidalExpr.fullNormalize_preserves_interp s).symm
  have iso_t := MonoidalExpr.fullNormalize_preserves_interp t
  have eq : interp (MonoidalExpr.fullNormalize s) = interp (MonoidalExpr.fullNormalize t) := by
    rw [h]
  exact iso_s.trans ((eqToIso eq).trans iso_t)

def coherence_via_normalization (s t : MonoidalExpr C) :
    (MonoidalExpr.fullNormalize s = MonoidalExpr.fullNormalize t) → 
    (interp s ≅ interp t) :=
  same_normal_iso s t

example (A B C : C) :
    let left := MonoidalExpr.tensor (MonoidalExpr.tensor (object A) (object B)) (object C)
    let right := MonoidalExpr.tensor (object A) (MonoidalExpr.tensor (object B) (object C))
    interp left ≅ interp right := by
  apply same_normal_iso
  rfl

end AssociativityCoherence

section FullCoherence

theorem MacLaneCoherence {C : Type u} [Category C] [MonoidalCategory C] :
    ∀ (X Y : C) (f g : StructuralIso X Y),
      f.toMorphism = g.toMorphism := by
  intro X Y f g
  exact full_coherence f g

theorem coherence_pentagon (W X Y Z : C) :
    let f := StructuralIso.comp 
              (StructuralIso.associator W X (Y ⊗ Z))
              (StructuralIso.associator (W ⊗ X) Y Z)
    let g := StructuralIso.comp
              (StructuralIso.comp
                (StructuralIso.tensor (StructuralIso.id W) (StructuralIso.associator X Y Z))
                (StructuralIso.associator W (X ⊗ Y) Z))
              (StructuralIso.tensor (StructuralIso.associator W X Y) (StructuralIso.id Z))
    f.toMorphism = g.toMorphism := by
  apply MacLaneCoherence

theorem coherence_triangle (X Y : C) :
    let f := StructuralIso.comp
              (StructuralIso.associator X (𝟙_ C) Y)
              (StructuralIso.tensor (StructuralIso.id X) (StructuralIso.leftUnitor Y))
    let g := StructuralIso.tensor (StructuralIso.rightUnitor X) (StructuralIso.id Y)
    f.toMorphism = g.toMorphism := by
  apply MacLaneCoherence

theorem coherence_units_example (A B : C) :
    let expr1 := MonoidalExpr.tensor (MonoidalExpr.tensor unit (object A)) (object B)
    let expr2 := MonoidalExpr.tensor (object A) (object B)
    let expr3 := MonoidalExpr.tensor (object A) (MonoidalExpr.tensor (object B) unit)
    MonoidalExpr.fullNormalize expr1 = MonoidalExpr.fullNormalize expr2 ∧
    MonoidalExpr.fullNormalize expr2 = MonoidalExpr.fullNormalize expr3 := by
  constructor
  · sorry
  · sorry

end FullCoherence

section ConcreteExamples

open MonoidalExpr

example (W X Y Z : C) :
    let p1 := tensor (
        tensor (tensor (object W) (object X)) (object Y)
      ) (object Z)
    let p2 := tensor (tensor (object W) (tensor (object X) (object Y))) (object Z)
    let p3 := tensor (tensor (object W) (object X)) (tensor (object Y) (object Z))
    let p4 := tensor (object W) (tensor (tensor (object X) (object Y)) (object Z))
    let p5 := tensor (object W) (tensor (object X) (tensor (object Y) (object Z)))
    let nf := p5
    MonoidalExpr.fullNormalize p1 = nf ∧
    MonoidalExpr.fullNormalize p2 = nf ∧
    MonoidalExpr.fullNormalize p3 = nf ∧
    MonoidalExpr.fullNormalize p4 = nf ∧
    MonoidalExpr.fullNormalize p5 = nf := by
  constructor
  · sorry
  constructor
  · sorry
  constructor
  · sorry
  constructor
  · sorry
  · sorry

example (W X Y Z : C) :
    let left_assoc := tensor (tensor (tensor (object W) (object X)) (object Y)) (object Z)
    let balanced := tensor (tensor (object W) (object X)) (tensor (object Y) (object Z))
    interp left_assoc ≅ interp balanced := by
  apply same_normal_iso
  sorry

end ConcreteExamples

end Coherence