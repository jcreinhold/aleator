import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Properties.Termination

namespace Coherence.Properties

open CategoryTheory MonoidalCategory
open Coherence.Normalization

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

def localConfluence (e e₁ e₂ : MonoidalExpr C) : Prop :=
  RewriteStep e e₁ → RewriteStep e e₂ → 
  ∃ e', RewriteSteps e₁ e' ∧ RewriteSteps e₂ e'

theorem localConfluence_unit_assoc (s t : MonoidalExpr C) :
    localConfluence (tensor (tensor unit s) t) s (tensor unit (tensor s t)) := by
  intro h₁ h₂
  use tensor s t
  constructor
  · sorry
  · sorry

theorem localConfluence_holds (e e₁ e₂ : MonoidalExpr C) :
    RewriteStep e e₁ → RewriteStep e e₂ → 
    ∃ e', RewriteSteps e₁ e' ∧ RewriteSteps e₂ e' := by
  intro h₁ h₂
  sorry

theorem newmans_lemma (e e₁ e₂ : MonoidalExpr C) :
    RewriteSteps e e₁ → RewriteSteps e e₂ → 
    ∃ e', RewriteSteps e₁ e' ∧ RewriteSteps e₂ e' := by
  sorry

theorem global_confluence : 
    ∀ (e e₁ e₂ : MonoidalExpr C),
    RewriteSteps e e₁ → RewriteSteps e e₂ → 
    ∃ e', RewriteSteps e₁ e' ∧ RewriteSteps e₂ e' := by
  intro e e₁ e₂ h₁ h₂
  exact newmans_lemma e e₁ e₂ h₁ h₂

end MonoidalExpr

end Coherence.Properties