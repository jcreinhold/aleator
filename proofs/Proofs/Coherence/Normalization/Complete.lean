import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.NormalForm
import Proofs.Coherence.Normalization.Associativity
import Proofs.Coherence.Normalization.Units

namespace Coherence.Normalization

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

def fullNormalize : MonoidalExpr C → MonoidalExpr C
  | object X => object X
  | unit => unit
  | tensor s t =>
    match fullNormalize s, fullNormalize t with
    | unit, t' => t'
    | s', unit => s'
    | s', t' => combineNormal s' t'

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem fullNormalize_is_full_normal (t : MonoidalExpr C) :
    t ≠ unit → isFullNormal (fullNormalize t) = true := by
  intro h_not_unit
  induction t with
  | object X => simp [fullNormalize, isFullNormal]
  | unit => contradiction
  | tensor s t ih_s ih_t =>
    simp [fullNormalize]
    match h_s : fullNormalize s, h_t : fullNormalize t with
    | unit, unit => simp [isFullNormal]
    | unit, t' =>
      cases t with
      | unit => simp [fullNormalize] at h_t
      | _ =>
        apply ih_t
        intro h_eq
        simp [h_eq, fullNormalize] at h_t
    | s', unit =>
      cases s with
      | unit => simp [fullNormalize] at h_s
      | _ =>
        apply ih_s
        intro h_eq
        simp [h_eq, fullNormalize] at h_s
    | s', t' =>
      sorry

def fullNormalize_preserves_interp : (t : MonoidalExpr C) → 
    interp (fullNormalize t) ≅ interp t
  | object X => Iso.refl _
  | unit => Iso.refl _
  | tensor s t =>
    match h_s : fullNormalize s, h_t : fullNormalize t with
    | unit, t' =>
      calc interp t'
        _ ≅ interp (fullNormalize t) := (fullNormalize_preserves_interp t).symm
        _ ≅ 𝟙_ C ⊗ interp t := (λ_ _).symm
        _ ≅ interp (fullNormalize s) ⊗ interp t := by
          rw [h_s]; simp [interp]
        _ ≅ interp s ⊗ interp t := 
          tensorIso (fullNormalize_preserves_interp s) (Iso.refl _)
    | s', unit =>
      calc interp s'
        _ ≅ interp (fullNormalize s) := (fullNormalize_preserves_interp s).symm
        _ ≅ interp s ⊗ 𝟙_ C := (ρ_ _).symm
        _ ≅ interp s ⊗ interp (fullNormalize t) := by
          rw [h_t]; simp [interp]
        _ ≅ interp s ⊗ interp t :=
          tensorIso (Iso.refl _) (fullNormalize_preserves_interp t)
    | s', t' =>
      calc interp (combineNormal s' t')
        _ ≅ interp (tensor s' t') := combineNormal_preserves_interp s' t'
        _ = interp s' ⊗ interp t' := by simp [interp]
        _ ≅ interp (fullNormalize s) ⊗ interp (fullNormalize t) := by
          rw [h_s, h_t]
        _ ≅ interp s ⊗ interp t :=
          tensorIso (fullNormalize_preserves_interp s) (fullNormalize_preserves_interp t)

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem fullNormalize_idempotent (t : MonoidalExpr C) :
    fullNormalize (fullNormalize t) = fullNormalize t := by
  induction t with
  | object _ => simp [fullNormalize]
  | unit => simp [fullNormalize]
  | tensor s t ih_s ih_t =>
    simp [fullNormalize]
    match h_s : fullNormalize s, h_t : fullNormalize t with
    | unit, unit => simp [fullNormalize]
    | unit, t' =>
      simp [fullNormalize]
      match h_t' : fullNormalize t' with
      | unit => sorry
      | t'' => sorry
    | s', unit =>
      simp [fullNormalize]
      match h_s' : fullNormalize s' with
      | unit => sorry
      | s'' => sorry
    | s', t' =>
      sorry

def normalizationMeasure : MonoidalExpr C → ℕ × ℕ × ℕ
  | e => (unitCount e, leftParenCount e, size e)

theorem measure_decreases_on_rewrite (e e' : MonoidalExpr C) :
    unitElimination_step e = some e' ∨ 
    (∃ s t s' t', e = tensor (tensor s t) s' ∧ e' = tensor s (tensor t s')) →
    Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))
      (normalizationMeasure e') (normalizationMeasure e) := by
  sorry

end MonoidalExpr

end Coherence.Normalization