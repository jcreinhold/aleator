import Proofs.Coherence.Basic.Axioms
import Proofs.Coherence.Structural.Correspondence
import Proofs.Coherence.Properties.Uniqueness

namespace Coherence.Structural

open CategoryTheory MonoidalCategory
open Coherence.Basic
open Coherence.Properties

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

theorem structural_morphism_equality {X Y : C} (f g : StructuralIso X Y) :
    f.toMorphism = g.toMorphism := by
  have ⟨s_f, t_f, h_f⟩ := structuralToNormalization f
  have ⟨s_g, t_g, h_g⟩ := structuralToNormalization g
  sorry

theorem full_coherence {X Y : C} :
    ∀ (f g : StructuralIso X Y), f.toMorphism = g.toMorphism := by
  intro f g
  exact structural_morphism_equality f g

end Coherence.Structural