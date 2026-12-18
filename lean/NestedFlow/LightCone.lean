import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Equation 4's light cone, a medium's

Equation 4 with `g̃` flat is the interval `ds² = -e^(-2U) c² dt² + e^(2U) |dx|²`. A medium at rest of index `n` has
the optical interval `-(c/n)² dt² + |dx|²`. At `n = e^(2U)`, the medium of equation 9 with `ε = μ = e^(2U)`, the two
differ by the overall factor `e^(2U)`, so they share one light cone, on which light moves at `c/n = c e^(-2U)`
(`theorem.maxwell`).
-/

namespace NestedFlow.LightCone

open scoped BigOperators

/-- Equation 4's interval with `g̃` flat: `ds² = -e^(-2U) c² dt² + e^(2U) |dx|²`. -/
noncomputable def heldInterval (U c dt : ℝ) (dx : Fin 3 → ℝ) : ℝ :=
  -Real.exp (-2 * U) * c ^ 2 * dt ^ 2 + Real.exp (2 * U) * ∑ i, dx i ^ 2

/-- The optical interval of a medium at rest of index `n`: `-(c/n)² dt² + |dx|²`. -/
noncomputable def mediumInterval (n c dt : ℝ) (dx : Fin 3 → ℝ) : ℝ :=
  -(c / n) ^ 2 * dt ^ 2 + ∑ i, dx i ^ 2

/-- `theorem.maxwell`: equation 4's interval is the medium's of index `e^(2U)` times the overall factor `e^(2U)`. -/
theorem heldInterval_eq_exp_mul_mediumInterval (U c dt : ℝ) (dx : Fin 3 → ℝ) :
    heldInterval U c dt dx = Real.exp (2 * U) * mediumInterval (Real.exp (2 * U)) c dt dx := by
  have hE : Real.exp (-2 * U) = (Real.exp (2 * U))⁻¹ := by
    rw [← Real.exp_neg]
    ring_nf
  have hpos : Real.exp (2 * U) ≠ 0 := (Real.exp_pos _).ne'
  unfold heldInterval mediumInterval
  rw [hE]
  field_simp

/-- `theorem.maxwell`: so equation 4's light cone is that of a medium with index `e^(2U)`. -/
theorem heldInterval_eq_zero_iff (U c dt : ℝ) (dx : Fin 3 → ℝ) :
    heldInterval U c dt dx = 0 ↔ mediumInterval (Real.exp (2 * U)) c dt dx = 0 := by
  rw [heldInterval_eq_exp_mul_mediumInterval, mul_eq_zero]
  simp [(Real.exp_pos _).ne']

/-- `theorem.maxwell`: on that cone light moves at `c/n`, `|dx|² = (c e^(-2U))² dt²`. -/
theorem heldInterval_eq_zero_iff_sum_sq_eq (U c dt : ℝ) (dx : Fin 3 → ℝ) :
    heldInterval U c dt dx = 0 ↔ ∑ i, dx i ^ 2 = (c * Real.exp (-2 * U)) ^ 2 * dt ^ 2 := by
  have hE : c / Real.exp (2 * U) = c * Real.exp (-2 * U) := by
    rw [div_eq_mul_inv, ← Real.exp_neg]
    ring_nf
  rw [heldInterval_eq_zero_iff, mediumInterval, hE]
  constructor <;> intro h <;> linarith

end NestedFlow.LightCone
