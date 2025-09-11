import Mathlib.CategoryTheory.Monoidal.Category
import Proofs.Coherence.Basic.Axioms

namespace Coherence.Structural

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace StructuralIso

theorem comp_assoc {W X Y Z : C} (f : StructuralIso W X) (g : StructuralIso X Y) (h : StructuralIso Y Z) :
    toMorphism (comp (comp f g) h) = toMorphism (comp f (comp g h)) := by
  simp [toMorphism, Category.assoc]

theorem tensor_id {X Y : C} :
    toMorphism (tensor (id X) (id Y)) = toMorphism (id (X ⊗ Y)) := by
  simp [toMorphism]

theorem tensor_comp {W₁ X₁ Y₁ W₂ X₂ Y₂ : C}
    (f₁ : StructuralIso W₁ X₁) (g₁ : StructuralIso X₁ Y₁)
    (f₂ : StructuralIso W₂ X₂) (g₂ : StructuralIso X₂ Y₂) :
    toMorphism (comp (tensor f₁ f₂) (tensor g₁ g₂)) = 
    toMorphism (tensor (comp f₁ g₁) (comp f₂ g₂)) := by
  simp [toMorphism]
  sorry

theorem pentagon_structural (W X Y Z : C) :
    toMorphism (comp (associator W X (Y ⊗ Z)) (associator (W ⊗ X) Y Z)) =
    toMorphism (comp (comp (tensor (id W) (associator X Y Z)) 
                           (associator W (X ⊗ Y) Z))
                     (tensor (associator W X Y) (id Z))) := by
  simp [toMorphism]
  exact pentagon W X Y Z

theorem triangle_structural (X Y : C) :
    toMorphism (comp (associator X (𝟙_ C) Y) 
                     (tensor (id X) (leftUnitor Y))) =
    toMorphism (tensor (rightUnitor X) (id Y)) := by
  simp [toMorphism]
  exact triangle X Y

end StructuralIso

end Coherence.Structural