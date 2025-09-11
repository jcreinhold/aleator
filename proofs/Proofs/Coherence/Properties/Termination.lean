import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.NormalForm
import Proofs.Coherence.Normalization.Complete

namespace Coherence.Properties

open CategoryTheory MonoidalCategory
open Coherence.Normalization

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

def terminationMeasure : MonoidalExpr C → ℕ × ℕ × ℕ
  | e => (unitCount e, leftParenCount e, size e)

instance : WellFoundedRelation (MonoidalExpr C) where
  rel e₁ e₂ := Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
    (terminationMeasure e₁) (terminationMeasure e₂)
  wf := WellFounded.prod_lex WellFounded.lt (WellFounded.prod_lex WellFounded.lt WellFounded.lt)

theorem unitElimination_decreases_measure (s t : MonoidalExpr C) :
    Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
      (terminationMeasure t) (terminationMeasure (tensor unit t)) := by
  simp [terminationMeasure, unitCount, leftParenCount, size]
  apply Prod.Lex.left
  omega

theorem rightUnitElimination_decreases_measure (s t : MonoidalExpr C) :
    Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
      (terminationMeasure s) (terminationMeasure (tensor s unit)) := by
  simp [terminationMeasure, unitCount, leftParenCount, size]
  apply Prod.Lex.left
  omega

theorem associator_decreases_leftParenCount (s t u : MonoidalExpr C) :
    leftParenCount (tensor s (tensor t u)) < leftParenCount (tensor (tensor s t) u) := by
  simp [leftParenCount]
  omega

theorem associator_preserves_unitCount (s t u : MonoidalExpr C) :
    unitCount (tensor s (tensor t u)) = unitCount (tensor (tensor s t) u) := by
  simp [unitCount]
  ring

theorem associator_preserves_size (s t u : MonoidalExpr C) :
    size (tensor s (tensor t u)) = size (tensor (tensor s t) u) := by
  simp [size]
  ring

theorem associator_decreases_measure (s t u : MonoidalExpr C) :
    Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
      (terminationMeasure (tensor s (tensor t u)))
      (terminationMeasure (tensor (tensor s t) u)) := by
  simp [terminationMeasure]
  apply Prod.Lex.right
  constructor
  · exact associator_preserves_unitCount s t u
  · apply Prod.Lex.left
    exact associator_decreases_leftParenCount s t u

inductive RewriteStep : MonoidalExpr C → MonoidalExpr C → Prop where
  | leftUnit (t : MonoidalExpr C) : RewriteStep (tensor unit t) t
  | rightUnit (s : MonoidalExpr C) : RewriteStep (tensor s unit) s
  | assoc (s t u : MonoidalExpr C) : 
      RewriteStep (tensor (tensor s t) u) (tensor s (tensor t u))
  | contextLeft (s s' t : MonoidalExpr C) :
      RewriteStep s s' → RewriteStep (tensor s t) (tensor s' t)
  | contextRight (s t t' : MonoidalExpr C) :
      RewriteStep t t' → RewriteStep (tensor s t) (tensor s t')

theorem rewriteStep_decreases_measure {e e' : MonoidalExpr C} :
    RewriteStep e e' →
    Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
      (terminationMeasure e') (terminationMeasure e) := by
  intro h
  induction h with
  | leftUnit t => exact unitElimination_decreases_measure unit t
  | rightUnit s => exact rightUnitElimination_decreases_measure s unit
  | assoc s t u => exact associator_decreases_measure s t u
  | contextLeft s s' t h_step ih =>
    simp [terminationMeasure, unitCount, leftParenCount, size]
    sorry
  | contextRight s t t' h_step ih =>
    simp [terminationMeasure, unitCount, leftParenCount, size]
    sorry

def RewriteSteps := TC RewriteStep

theorem rewriteSteps_wellFounded : WellFounded (fun e e' => RewriteSteps e' e) := by
  sorry

end MonoidalExpr

end Coherence.Properties