import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.NormalForm

namespace Coherence.Normalization

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

def combineNormal : MonoidalExpr C → MonoidalExpr C → MonoidalExpr C
  | tensor s₁ s₂, t => tensor s₁ (combineNormal s₂ t)
  | s, t => tensor s t

def normalizeAssoc : MonoidalExpr C → MonoidalExpr C
  | object X => object X
  | unit => unit
  | tensor s t =>
    let s' := normalizeAssoc s
    let t' := normalizeAssoc t
    combineNormal s' t'

def isAtomic : MonoidalExpr C → Bool
  | object _ => true
  | unit => true
  | tensor _ _ => false

omit [Category.{v, u} C] [MonoidalCategory C] in
lemma combineNormal_atomic_left (s t : MonoidalExpr C) (hs : s.isAtomic = true) :
    combineNormal s t = tensor s t := by
  cases s with
  | object _ => simp [combineNormal]
  | unit => simp [combineNormal]
  | tensor _ _ => simp [isAtomic] at hs

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem combineNormal_preserves_right_normal (s t : MonoidalExpr C)
    (hs : s.isRightNormal = true) (ht : t.isRightNormal = true) :
    (combineNormal s t).isRightNormal = true := by
  induction s with
  | object _ => simp [combineNormal, isRightNormal]; exact ht
  | unit => simp [combineNormal, isRightNormal]; exact ht
  | tensor s₁ s₂ ih₁ ih₂ =>
    simp only [combineNormal]
    cases s₁ with
    | object a =>
      simp [isRightNormal]
      have hs₂ : s₂.isRightNormal = true := by
        simp [isRightNormal] at hs
        exact hs
      apply ih₂
      · exact hs₂
    | unit =>
      simp [isRightNormal]
      have hs₂ : s₂.isRightNormal = true := by
        simp [isRightNormal] at hs
        exact hs
      apply ih₂
      · exact hs₂
    | tensor s₁₁ s₁₂ =>
      simp [isRightNormal] at hs

omit [Category.{v, u} C] [MonoidalCategory C] in
lemma normalizeAssoc_right_normal_unchanged (t : MonoidalExpr C) (ht : t.isRightNormal = true) :
    normalizeAssoc t = t := by
  induction t with
  | object _ => simp [normalizeAssoc]
  | unit => simp [normalizeAssoc]
  | tensor s₁ s₂ ih₁ ih₂ =>
    simp [normalizeAssoc]
    have hs₁_atomic : s₁.isAtomic = true := by
      cases s₁ with
      | object _ => simp [isAtomic]
      | unit => simp [isAtomic]
      | tensor _ _ =>
        simp [isRightNormal] at ht
    have hs₂_normal : s₂.isRightNormal = true := by
      cases s₁ with
      | object _ => simp [isRightNormal] at ht; exact ht
      | unit => simp [isRightNormal] at ht; exact ht
      | tensor _ _ => simp [isAtomic] at hs₁_atomic
    have normalize_s₁ : normalizeAssoc s₁ = s₁ := by
      cases s₁ with
      | object _ => simp [normalizeAssoc]
      | unit => simp [normalizeAssoc]
      | tensor _ _ => simp [isAtomic] at hs₁_atomic
    have normalize_s₂ : normalizeAssoc s₂ = s₂ := ih₂ hs₂_normal
    rw [normalize_s₁, normalize_s₂]
    rw [combineNormal_atomic_left s₁ s₂ hs₁_atomic]

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem normalizeAssoc_is_right_normal (t : MonoidalExpr C) :
    (normalizeAssoc t).isRightNormal = true := by
  induction t with
  | object _ => simp [normalizeAssoc, isRightNormal]
  | unit => simp [normalizeAssoc, isRightNormal]
  | tensor s t ih_s ih_t =>
    simp [normalizeAssoc]
    apply combineNormal_preserves_right_normal
    · exact ih_s
    · exact ih_t

def combineNormal_preserves_interp : (s t : MonoidalExpr C) →
  interp (combineNormal s t) ≅ interp (tensor s t)
  | object a, t => Iso.refl _
  | unit, t => Iso.refl _
  | tensor s₁ s₂, t => by
      simp [combineNormal, interp]
      calc interp s₁ ⊗ interp (combineNormal s₂ t)
        _ ≅ interp s₁ ⊗ (interp s₂ ⊗ interp t) :=
          tensorIso (Iso.refl _) (combineNormal_preserves_interp s₂ t)
        _ ≅ (interp s₁ ⊗ interp s₂) ⊗ interp t := (α_ _ _ _).symm

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem normalizeAssoc_idempotent (t : MonoidalExpr C) :
    normalizeAssoc (normalizeAssoc t) = normalizeAssoc t := by
  have h : (normalizeAssoc t).isRightNormal = true := normalizeAssoc_is_right_normal t
  exact normalizeAssoc_right_normal_unchanged (normalizeAssoc t) h

def normalizeAssoc_preserves_interp : (t : MonoidalExpr C) → interp (normalizeAssoc t) ≅ interp t
  | object _ => Iso.refl _
  | unit => Iso.refl _
  | tensor s t =>
    (combineNormal_preserves_interp (normalizeAssoc s) (normalizeAssoc t)).trans <|
      (Iso.refl _).trans <|
      (tensorIso (normalizeAssoc_preserves_interp s) (normalizeAssoc_preserves_interp t)).trans <|
      Iso.refl _

end MonoidalExpr

end Coherence.Normalization