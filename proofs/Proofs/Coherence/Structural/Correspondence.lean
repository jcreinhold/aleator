import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.Axioms
import Proofs.Coherence.Normalization.Complete

namespace Coherence.Structural

open CategoryTheory MonoidalCategory
open Coherence.Basic
open Coherence.Normalization

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

def expressionToStructural (s t : MonoidalExpr C) : StructuralIso (interp s) (interp t) := 
  sorry

def structuralToNormalization {X Y : C} : StructuralIso X Y → 
    (∃ s t : MonoidalExpr C, interp s = X ∧ interp t = Y ∧ 
     MonoidalExpr.fullNormalize s = MonoidalExpr.fullNormalize t) := by
  intro f
  sorry

theorem normalization_determines_morphism {X Y : C} (f g : StructuralIso X Y) :
    (∃ s t : MonoidalExpr C, 
     interp s = X ∧ interp t = Y ∧ 
     MonoidalExpr.fullNormalize s = MonoidalExpr.fullNormalize t) →
    f.toMorphism = g.toMorphism := by
  sorry

theorem structural_iso_bijection {X Y : C} :
    ∃ (bij : StructuralIso X Y ≃ 
            {p : MonoidalExpr C × MonoidalExpr C // 
             interp p.1 = X ∧ interp p.2 = Y ∧ 
             MonoidalExpr.fullNormalize p.1 = MonoidalExpr.fullNormalize p.2}),
    true := by
  sorry

end Coherence.Structural