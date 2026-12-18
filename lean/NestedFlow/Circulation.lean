import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Circulation in quanta

Along a loop, `t ∈ [0, 1]`, a single-valued `ψ = √n e^{iθ}` with `n > 0` traces a closed path `z` in the plane with the
origin removed. The phase's gradient integrated around the loop is the imaginary part of `∫ z'/z`, and
`∫₀¹ z'/z = 2πi m` for a whole number `m`, the winding: `z e^{-∫ z'/z}` has zero derivative, so `e^{∫₀¹ z'/z} = 1`. So
the circulation `λ ∮ ∇θ` lies in `2πλℤ`, and a continuous lift `θ` of the phase along the loop gives the same,
`θ(1) - θ(0) ∈ 2πℤ` (`theorem.schrodinger`).
-/

namespace NestedFlow.Circulation

open Complex

/-- `theorem.schrodinger`: the winding. For a closed, continuously differentiable path `z` in the plane with the origin
removed, `∫₀¹ z'/z = 2πi m` for a whole number `m`. -/
theorem exists_integral_div_eq_int_mul {z z' : ℝ → ℂ} (hz : ∀ t, HasDerivAt z (z' t) t) (hz' : Continuous z')
    (h0 : ∀ t, z t ≠ 0) (hloop : z 1 = z 0) :
    ∃ m : ℤ, ∫ t in (0 : ℝ)..1, z' t / z t = m * (2 * Real.pi * I) := by
  have hzc : Continuous z := continuous_iff_continuousAt.mpr fun t => (hz t).continuousAt
  have hq : Continuous fun t => z' t / z t := hz'.div hzc h0
  set L : ℝ → ℂ := fun u => ∫ t in (0 : ℝ)..u, z' t / z t with hL
  have hLd : ∀ u, HasDerivAt L (z' u / z u) u := fun u => (hq.integral_hasStrictDerivAt 0 u).hasDerivAt
  set F : ℝ → ℂ := fun u => z u * Complex.exp (-L u) with hF
  have hFd : ∀ u, HasDerivAt F 0 u := by
    intro u
    have hn : HasDerivAt (fun v => -L v) (-(z' u / z u)) u := (hLd u).neg
    refine ((hz u).mul hn.cexp).congr_deriv ?_
    field_simp [h0 u]
    ring
  have hconst := is_const_of_deriv_eq_zero (fun u => (hFd u).differentiableAt) (fun u => (hFd u).deriv) 1 0
  simp only [hF, hL, intervalIntegral.integral_same, neg_zero, Complex.exp_zero, mul_one, hloop] at hconst
  have hexp : Complex.exp (-L 1) = 1 := by
    have := mul_left_cancel₀ (h0 0) (hconst.trans (mul_one _).symm)
    simpa [hL] using this
  obtain ⟨m, hm⟩ := Complex.exp_eq_one_iff.mp hexp
  refine ⟨-m, ?_⟩
  have : L 1 = -(m * (2 * Real.pi * I)) := by rw [← hm]; ring
  rw [show (∫ t in (0 : ℝ)..1, z' t / z t) = L 1 from rfl, this]
  push_cast
  ring

/-- `theorem.schrodinger`: circulation in quanta. The circulation of the phase's gradient around the loop, the
imaginary part of `∫ z'/z`, is `2π m`, so `λ ∮ ∇θ = 2πλ m` for a whole number `m`. -/
theorem exists_circulation_eq_int_mul {z z' : ℝ → ℂ} (hz : ∀ t, HasDerivAt z (z' t) t) (hz' : Continuous z')
    (h0 : ∀ t, z t ≠ 0) (hloop : z 1 = z 0) (lam : ℝ) :
    ∃ m : ℤ, lam * (∫ t in (0 : ℝ)..1, z' t / z t).im = 2 * Real.pi * lam * m := by
  obtain ⟨m, hm⟩ := exists_integral_div_eq_int_mul hz hz' h0 hloop
  refine ⟨m, ?_⟩
  rw [hm]
  simp
  ring

/-- `theorem.schrodinger`: a continuous lift `θ` of the phase along a closed loop of a single-valued `ψ = r e^{iθ}`,
`r > 0`, returns changed by a whole number of turns, `θ(1) - θ(0) = 2π m`. -/
theorem exists_phase_lift_sub_eq_int_mul {r θ : ℝ → ℝ} (hr : ∀ t, 0 < r t)
    (hloop : (r 1 : ℂ) * Complex.exp (θ 1 * I) = (r 0 : ℂ) * Complex.exp (θ 0 * I)) :
    ∃ m : ℤ, θ 1 - θ 0 = 2 * Real.pi * m := by
  have habs := congrArg (fun w : ℂ => ‖w‖) hloop
  simp only [norm_mul, Complex.norm_real, Complex.norm_exp_ofReal_mul_I, mul_one, Real.norm_of_nonneg (hr 1).le,
    Real.norm_of_nonneg (hr 0).le] at habs
  rw [habs] at hloop
  have hr0 : (r 0 : ℂ) ≠ 0 := by exact_mod_cast (hr 0).ne'
  have he := mul_left_cancel₀ hr0 hloop
  obtain ⟨m, hm⟩ := Complex.exp_eq_exp_iff_exists_int.mp he
  refine ⟨m, ?_⟩
  have him := congrArg Complex.im hm
  simp at him
  linarith

end NestedFlow.Circulation
