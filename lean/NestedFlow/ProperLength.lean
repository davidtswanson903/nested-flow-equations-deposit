import Mathlib.Analysis.Asymptotics.Defs
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity

/-!
# The proper length's expansion

In equation 4's static metric at `t = -iτ`, with `g̃` flat to this order, a step of length `ε` in `τ` from `x` to `y`
has proper length `d`, `d² = c²ε²e^{-2U} + e^{2U}|y - x|²`. With `V = -c²U` and `λ` held fixed as `c → ∞`,

`(c/λ) d = c²ε/λ + |y - x|²/(2λε) + εV/λ + O(c⁻²)`,

so the weight `e^{-(c/λ) d}` over the step is the heat kernel at diffusivity `λ/2` times the Feynman–Kac factor
`e^{-εV/λ}`, up to the constant `e^{-c²ε/λ}` and a factor `1 + O(c⁻²)` (`lemma.weight_limit`).

The proof needs no Taylor theorem. With `h = c⁻²`, `c d = c² √A` for `A = ε²e^{2Vh} + h e^{-2Vh}|y - x|²`, so the
difference is `(c²/λ)(√A - B)` with `B = ε + hK`, `K = |y - x|²/(2ε) + εV`. Rationalized, `√A - B` is
`(A - B²)/(√A + B)`, and `A - B² = ε²(e^{2Vh} - 1 - 2Vh) + h|y - x|²(e^{-2Vh} - 1) - h²K²` is at most a constant
times `h²` once `|2Vh| ≤ 1`, by `|eˣ - 1 - x| ≤ x²` and `|eˣ - 1| ≤ 2|x|` there; the denominator is at least `ε/2` for
large `c`. So the difference is at most a constant times `c²h² = c⁻²`.
-/

namespace NestedFlow.ProperLength

open Asymptotics Filter

/-- The proper length of a step of length `ε` in `τ` from `x` to `y` at light speed `c`, with `U = -V/c²`:
`d = √(c²ε²e^{2V/c²} + e^{-2V/c²}|y - x|²)`. -/
noncomputable def stepLength (V ε : ℝ) (x y : EuclideanSpace ℝ (Fin 3)) (c : ℝ) : ℝ :=
  Real.sqrt (c ^ 2 * ε ^ 2 * Real.exp (2 * V / c ^ 2) + Real.exp (-(2 * V / c ^ 2)) * ‖y - x‖ ^ 2)

/-- The step's length times `c`, in `h = c⁻²`: `c d = c² √(ε²e^{2Vh} + h e^{-2Vh}|y - x|²)`. -/
theorem mul_stepLength (V ε : ℝ) (x y : EuclideanSpace ℝ (Fin 3)) {c h : ℝ} (hc : 0 < c) (hch : c ^ 2 * h = 1) :
    c * stepLength V ε x y c =
      c ^ 2 * Real.sqrt (ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * ‖y - x‖ ^ 2) := by
  have hh : (c ^ 2)⁻¹ = h := inv_eq_of_mul_eq_one_right hch
  have e : c ^ 2 * ε ^ 2 * Real.exp (2 * V / c ^ 2) + Real.exp (-(2 * V / c ^ 2)) * ‖y - x‖ ^ 2 =
      c ^ 2 * (ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * ‖y - x‖ ^ 2) := by
    rw [div_eq_mul_inv, hh]
    linear_combination (-(Real.exp (-(2 * V * h)) * ‖y - x‖ ^ 2)) * hch
  rw [stepLength, e, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  ring

/-- Rationalizing: for `A ≥ 0` and `B > 0`, `|√A - B| ≤ |A - B²|/B`. -/
theorem abs_sqrt_sub_le {A B : ℝ} (hA : 0 ≤ A) (hB : 0 < B) : |Real.sqrt A - B| ≤ |A - B ^ 2| / B := by
  have hpos : 0 < Real.sqrt A + B := by linarith [Real.sqrt_nonneg A]
  have e : Real.sqrt A - B = (A - B ^ 2) / (Real.sqrt A + B) := by
    rw [eq_div_iff hpos.ne']
    linear_combination Real.sq_sqrt hA
  rw [e, abs_div, abs_of_pos hpos]
  exact div_le_div_of_nonneg_left (abs_nonneg _) hB (by linarith [Real.sqrt_nonneg A])

/-- The rationalized numerator is of order `h²`: where `|2Vh| ≤ 1`, with `K = r²/(2ε) + εV`,
`|ε²e^{2Vh} + h e^{-2Vh} r² - (ε + hK)²| ≤ h² (4ε²V² + 4r²|V| + K²)`. -/
theorem abs_numerator_le {ε V h r : ℝ} (hε : ε ≠ 0) (hh : 0 ≤ h) (ha : |2 * V * h| ≤ 1) :
    |ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * r ^ 2 -
        (ε + h * (r ^ 2 / (2 * ε) + ε * V)) ^ 2| ≤
      h ^ 2 * (4 * ε ^ 2 * V ^ 2 + 4 * r ^ 2 * |V| + (r ^ 2 / (2 * ε) + ε * V) ^ 2) := by
  have hK : 2 * ε * (r ^ 2 / (2 * ε) + ε * V) = r ^ 2 + 2 * ε ^ 2 * V := by
    field_simp
  have e : ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * r ^ 2 -
      (ε + h * (r ^ 2 / (2 * ε) + ε * V)) ^ 2 =
      ε ^ 2 * (Real.exp (2 * V * h) - 1 - 2 * V * h) + h * r ^ 2 * (Real.exp (-(2 * V * h)) - 1) -
        h ^ 2 * (r ^ 2 / (2 * ε) + ε * V) ^ 2 := by
    linear_combination (-h) * hK
  have habs : |2 * V * h| = 2 * |V| * h := by
    rw [abs_mul, abs_mul, abs_two, abs_of_nonneg hh]
  have hP := abs_le.1 (Real.abs_exp_sub_one_sub_id_le ha)
  have hQ := Real.abs_exp_sub_one_le (x := -(2 * V * h)) (by rwa [abs_neg])
  rw [abs_neg, habs] at hQ
  have hQ' := abs_le.1 hQ
  have h2 : (2 * V * h) ^ 2 = 4 * V ^ 2 * h ^ 2 := by ring
  rw [h2] at hP
  have hε2 := sq_nonneg ε
  have hhr : 0 ≤ h * r ^ 2 := by positivity
  have p1 := mul_le_mul_of_nonneg_left hP.1 hε2
  have p2 := mul_le_mul_of_nonneg_left hP.2 hε2
  have q1 := mul_le_mul_of_nonneg_left hQ'.1 hhr
  have q2 := mul_le_mul_of_nonneg_left hQ'.2 hhr
  have k := sq_nonneg (h * (r ^ 2 / (2 * ε) + ε * V))
  rw [e, abs_le]
  constructor <;> nlinarith

/-- `lemma.weight_limit`: the expansion. For `ε > 0`, as `c → ∞` with `V` and `λ` fixed,
`(c/λ) d = c²ε/λ + |y - x|²/(2λε) + εV/λ + O(c⁻²)`. -/
theorem stepLength_expansion (lam V ε : ℝ) (hε : 0 < ε) (x y : EuclideanSpace ℝ (Fin 3)) :
    (fun c : ℝ => c / lam * stepLength V ε x y c -
        (c ^ 2 * ε / lam + ‖y - x‖ ^ 2 / (2 * lam * ε) + ε * V / lam))
      =O[atTop] fun c : ℝ => (c ^ 2)⁻¹ := by
  obtain ⟨M, hM⟩ : ∃ M, M = 4 * ε ^ 2 * V ^ 2 + 4 * ‖y - x‖ ^ 2 * |V| +
      (‖y - x‖ ^ 2 / (2 * ε) + ε * V) ^ 2 := ⟨_, rfl⟩
  refine IsBigO.of_bound (2 * M / ε / |lam|) ?_
  filter_upwards [eventually_ge_atTop (1 + 2 * |V| + 2 * |‖y - x‖ ^ 2 / (2 * ε) + ε * V| / ε)] with c hc
  have hK0 : 0 ≤ 2 * |‖y - x‖ ^ 2 / (2 * ε) + ε * V| / ε := by positivity
  have hV0 := abs_nonneg V
  have hc1 : 1 ≤ c := by linarith
  have hc0 : 0 < c := by linarith
  have hKc : 2 * |‖y - x‖ ^ 2 / (2 * ε) + ε * V| ≤ c * ε := by
    rw [← div_le_iff₀ hε]
    linarith
  have hch : c ^ 2 * (c ^ 2)⁻¹ = 1 := mul_inv_cancel₀ (by positivity)
  have hh0 : 0 < (c ^ 2)⁻¹ := by positivity
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos hh0]
  generalize (c ^ 2)⁻¹ = h at hch hh0 ⊢
  have hc_h : c * h ≤ 1 := by nlinarith
  have ha : |2 * V * h| ≤ 1 := by
    rw [abs_mul, abs_mul, abs_two, abs_of_pos hh0]
    nlinarith
  have hB : ε / 2 ≤ ε + h * (‖y - x‖ ^ 2 / (2 * ε) + ε * V) := by
    have := neg_abs_le (‖y - x‖ ^ 2 / (2 * ε) + ε * V)
    nlinarith
  have hA : 0 ≤ ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * ‖y - x‖ ^ 2 := by positivity
  have hG := abs_sqrt_sub_le (B := ε + h * (‖y - x‖ ^ 2 / (2 * ε) + ε * V)) hA (by linarith)
  have hN := abs_numerator_le (r := ‖y - x‖) hε.ne' hh0.le ha
  rw [← hM] at hN
  have hs := mul_stepLength V ε x y hc0 hch
  have hf : c / lam * stepLength V ε x y c - (c ^ 2 * ε / lam + ‖y - x‖ ^ 2 / (2 * lam * ε) + ε * V / lam) =
      c ^ 2 / lam * (Real.sqrt (ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * ‖y - x‖ ^ 2) -
        (ε + h * (‖y - x‖ ^ 2 / (2 * ε) + ε * V))) := by
    linear_combination (1 / lam) * hs + ((‖y - x‖ ^ 2 / (2 * ε) + ε * V) / lam) * hch
  rw [hf, abs_mul, abs_div, abs_of_pos (by positivity : (0 : ℝ) < c ^ 2)]
  calc c ^ 2 / |lam| * |Real.sqrt (ε ^ 2 * Real.exp (2 * V * h) + h * Real.exp (-(2 * V * h)) * ‖y - x‖ ^ 2) -
          (ε + h * (‖y - x‖ ^ 2 / (2 * ε) + ε * V))|
      ≤ c ^ 2 / |lam| * (h ^ 2 * M / (ε / 2)) := by
        gcongr
        refine hG.trans ?_
        calc _ ≤ h ^ 2 * M / (ε + h * (‖y - x‖ ^ 2 / (2 * ε) + ε * V)) :=
              div_le_div_of_nonneg_right hN (by linarith)
          _ ≤ h ^ 2 * M / (ε / 2) :=
              div_le_div_of_nonneg_left (le_trans (abs_nonneg _) hN) (by positivity) hB
    _ = 2 * M / ε / |lam| * h := by
        linear_combination (2 * M * h / ε / |lam|) * hch

end NestedFlow.ProperLength
