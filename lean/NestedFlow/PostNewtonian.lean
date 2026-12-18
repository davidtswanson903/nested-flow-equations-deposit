import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# The post-Newtonian coefficients at the bend family's two ends

In isotropic coordinates the bend family's member has `-g_tt = 1 + a₁ w + 2β w² + a₃ w³ + …` and rulers
`ψ = 1 + 2γ w + (3/2) δ w² + …` in `w = m/s`. At `ξ = 0` the member's field is in closed form, the clock
`-g_tt = e^(-2U)` and the rulers `ψ = e^(2U)` with `U = w`, and the Taylor coefficients of `U ↦ e^(c U)` at `0` are
`cⁿ/n!`: so `a₁ = -2`, `β = 1`, `a₃ = -4/3`, `γ = 1` and `δ = 4/3`. At `ξ = 1` the member is Schwarzschild's field in
isotropic coordinates, `-g_tt = ((1 - U/2)/(1 + U/2))²` and `ψ = (1 + U/2)⁴` with `U = w`, whose expansions give the
same `a₁ = -2` and `β = γ = 1`, with `δ = 1` and `a₃ = -3/2` (`proposition.post_newtonian`).
-/

namespace NestedFlow.PostNewtonian

/-- The `n`-th Taylor coefficient at zero of `U ↦ e^(c U)`, `(dⁿ/dUⁿ e^(c U))(0)/n!`. -/
noncomputable def expCoeff (c : ℝ) (n : ℕ) : ℝ := iteratedDeriv n (fun U => Real.exp (c * U)) 0 / n.factorial

/-- The Taylor coefficients of `U ↦ e^(c U)` at zero are `cⁿ/n!`. -/
theorem expCoeff_eq (c : ℝ) (n : ℕ) : expCoeff c n = c ^ n / n.factorial := by
  simp [expCoeff, iteratedDeriv_exp_const_mul]

/-- `proposition.post_newtonian`: at `ξ = 0` the clock `e^(-2U)` gives `a₁ = -2`, `β = 1` and `a₃ = -4/3`, and the
rulers `e^(2U)` give `γ = 1` and `δ = 4/3`. -/
theorem exp_member_coefficients :
    expCoeff (-2) 1 = -2 ∧ expCoeff (-2) 2 / 2 = 1 ∧ expCoeff (-2) 3 = -4 / 3 ∧ expCoeff 2 1 / 2 = 1 ∧
      expCoeff 2 2 / (3 / 2) = 4 / 3 := by
  simp only [expCoeff_eq, Nat.factorial]
  norm_num

/-- `proposition.post_newtonian`: at `ξ = 1`, Schwarzschild's field in isotropic coordinates has
`-g_tt = ((1 - U/2)/(1 + U/2))² = 1 - 2U + 2U² - (3/2)U³ + U⁴ (1 + 3U/8)/(1 + U/2)²` and
`ψ = (1 + U/2)⁴ = 1 + 2U + (3/2)U² + U³/2 + U⁴/16`: `a₁ = -2` and `β = γ = 1`, with `δ = 1` and `a₃ = -3/2`. -/
theorem schwarzschild_isotropic_coefficients (U : ℝ) (hU : 1 + U / 2 ≠ 0) :
    ((1 - U / 2) / (1 + U / 2)) ^ 2 =
        1 - 2 * U + 2 * 1 * U ^ 2 - 3 / 2 * U ^ 3 + U ^ 4 * ((1 + 3 * U / 8) / (1 + U / 2) ^ 2) ∧
      (1 + U / 2) ^ 4 = 1 + 2 * 1 * U + 3 / 2 * 1 * U ^ 2 + U ^ 3 / 2 + U ^ 4 / 16 := by
  have h2 : 2 + U ≠ 0 := fun h => hU (by linarith)
  constructor
  · rw [show 1 + U / 2 = (2 + U) / 2 by ring, show 1 - U / 2 = (2 - U) / 2 by ring]
    field_simp
    ring
  · ring

end NestedFlow.PostNewtonian
