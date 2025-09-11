import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.NormalForm
import Proofs.Coherence.Normalization.Complete
import Proofs.Coherence.Properties.Confluence

namespace Coherence.Properties

open CategoryTheory MonoidalCategory
open Coherence.Normalization

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

theorem unique_normal_form (e n₁ n₂ : MonoidalExpr C) :
    RewriteSteps e n₁ → RewriteSteps e n₂ →
    isFullNormal n₁ = true → isFullNormal n₂ = true →
    n₁ = n₂ := by
  intro h₁ h₂ hn₁ hn₂
  have ⟨n', hn₁', hn₂'⟩ := global_confluence e n₁ n₂ h₁ h₂
  sorry

theorem fullNormalize_unique (e : MonoidalExpr C) :
    ∀ n, RewriteSteps e n → isFullNormal n = true → 
    n = fullNormalize e := by
  sorry

end MonoidalExpr

end Coherence.Properties