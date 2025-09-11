import Proofs.Coherence.Basic.Expressions
import Proofs.Coherence.Basic.NormalForm

namespace Coherence.Normalization

open CategoryTheory MonoidalCategory

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C]

namespace MonoidalExpr

def eliminateUnits : MonoidalExpr C → MonoidalExpr C
  | object X => object X
  | unit => unit
  | tensor unit t => eliminateUnits t
  | tensor s unit => eliminateUnits s  
  | tensor s t => tensor (eliminateUnits s) (eliminateUnits t)

def eliminateUnits_preserves_interp : (t : MonoidalExpr C) → 
    interp (eliminateUnits t) ≅ interp t
  | object X => Iso.refl _
  | unit => Iso.refl _
  | tensor unit t => 
    (eliminateUnits_preserves_interp t).trans (λ_ (interp t)).symm
  | tensor s unit =>
    (eliminateUnits_preserves_interp s).trans (ρ_ (interp s)).symm
  | tensor s t =>
    match s, t with
    | unit, unit => (λ_ (𝟙_ C)).symm
    | unit, _ => (eliminateUnits_preserves_interp t).trans (λ_ (interp t)).symm
    | _, unit => (eliminateUnits_preserves_interp s).trans (ρ_ (interp s)).symm
    | _, _ => tensorIso (eliminateUnits_preserves_interp s) (eliminateUnits_preserves_interp t)

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem eliminateUnits_removes_units (t : MonoidalExpr C) :
    t ≠ unit → hasUnits (eliminateUnits t) = false := by
  intro h_not_unit
  induction t with
  | object _ => simp [eliminateUnits, hasUnits]
  | unit => contradiction
  | tensor s t ih_s ih_t =>
    simp [eliminateUnits]
    cases s with
    | unit =>
      cases t with
      | unit => simp [eliminateUnits, hasUnits]
      | object _ => simp [eliminateUnits, hasUnits]
      | tensor _ _ =>
        apply ih_t
        simp
    | object _ =>
      cases t with
      | unit => simp [eliminateUnits, hasUnits]
      | _ =>
        simp [eliminateUnits, hasUnits]
        sorry
    | tensor _ _ =>
      cases t with
      | unit =>
        simp [eliminateUnits]
        apply ih_s
        simp
      | _ =>
        simp [eliminateUnits, hasUnits]
        sorry

omit [Category.{v, u} C] [MonoidalCategory C] in
theorem eliminateUnits_idempotent (t : MonoidalExpr C) :
    eliminateUnits (eliminateUnits t) = eliminateUnits t := by
  induction t with
  | object _ => simp [eliminateUnits]
  | unit => simp [eliminateUnits]
  | tensor s t ih_s ih_t =>
    simp [eliminateUnits]
    cases s with
    | unit =>
      cases t with
      | unit => simp [eliminateUnits]
      | _ => exact ih_t
    | _ =>
      cases t with
      | unit => exact ih_s
      | _ =>
        simp [eliminateUnits]
        constructor
        · exact ih_s
        · exact ih_t

def unitElimination_step : MonoidalExpr C → Option (MonoidalExpr C)
  | tensor unit t => some t
  | tensor s unit => some s
  | tensor s t =>
    match unitElimination_step s with
    | some s' => some (tensor s' t)
    | none =>
      match unitElimination_step t with
      | some t' => some (tensor s t')
      | none => none
  | _ => none

def unitElimination_preserves_interp_step (t : MonoidalExpr C) :
    ∀ t', unitElimination_step t = some t' → interp t' ≅ interp t
  | _, h =>
    match t with
    | tensor unit t' =>
      have : unitElimination_step (tensor unit t') = some t' := rfl
      (λ_ (interp t')).symm
    | tensor s unit =>
      have : unitElimination_step (tensor s unit) = some s := rfl
      (ρ_ (interp s)).symm
    | tensor s t' =>
      match h_s : unitElimination_step s with
      | some s' =>
        have h_eq : unitElimination_step (tensor s t') = some (tensor s' t') := by
          simp [unitElimination_step, h_s]
        tensorIso (unitElimination_preserves_interp_step s s' h_s) (Iso.refl _)
      | none =>
        match h_t : unitElimination_step t' with
        | some t'' =>
          have h_eq : unitElimination_step (tensor s t') = some (tensor s t'') := by
            simp [unitElimination_step, h_s, h_t]
          tensorIso (Iso.refl _) (unitElimination_preserves_interp_step t' t'' h_t)
        | none => by simp [unitElimination_step, h_s, h_t] at h
    | _ => by simp [unitElimination_step] at h

end MonoidalExpr

end Coherence.Normalization