import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Fourier.AddCircleMulti
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-!
# Poisson's equation on a closed space

On the unit torus of any dimension, with its Haar measure of total mass one, the Laplacian acts on a field's Fourier
coefficients as the symbol `-4π²|k|²`. In that sense `∇²U = f`, for square-integrable fields, has a solution exactly
when `f̂(0)`, the mean of `f`, is zero, the solution built from the coefficients `f̂(k)/(-4π²|k|²)`, which are
square-summable since `|k| ≥ 1` off zero; and two solutions differ by a multiple of the constant mode. On the periodic
lattice `(ℤ/n)^D` of spacing `h`, with the discrete Laplacian `(ΔU)(x) = ∑ᵢ (U(x + eᵢ) + U(x - eᵢ) - 2 U(x))/h²`, the
Laplacian sums to zero over the lattice, so `ΔU = Λ - S` has a solution only where `Λ` is the mean of `S`. So the
depth's source enters with its mean removed, and the constant fixes `U`'s zero (`lemma.solvability`).
-/

namespace NestedFlow.ClosedSpace

open MeasureTheory Complex UnitAddTorus

/-- The Laplacian's symbol on the unit torus, `-4π²|k|²`. -/
noncomputable def lapSymbol {d : Type*} [Fintype d] (k : d → ℤ) : ℂ :=
  ((-(4 * Real.pi ^ 2 * ∑ j, ((k j : ℝ) ^ 2)) : ℝ) : ℂ)

/-- The symbol vanishes at `k = 0`. -/
theorem lapSymbol_zero {d : Type*} [Fintype d] : lapSymbol (0 : d → ℤ) = 0 := by
  simp [lapSymbol]

/-- Off `k = 0` the symbol is at least `1` in size, since `4π²|k|² ≥ 4π²`. -/
theorem one_le_norm_lapSymbol {d : Type*} [Fintype d] {k : d → ℤ} (hk : k ≠ 0) : 1 ≤ ‖lapSymbol k‖ := by
  obtain ⟨j, hj⟩ := Function.ne_iff.mp hk
  have h1 : (1 : ℝ) ≤ (k j : ℝ) ^ 2 := by
    have : (1 : ℤ) ≤ k j ^ 2 := by
      have : k j ≠ 0 := by simpa using hj
      nlinarith [Int.one_le_abs this, sq_abs (k j)]
    exact_mod_cast this
  have h2 : (k j : ℝ) ^ 2 ≤ ∑ i, ((k i : ℝ) ^ 2) :=
    Finset.single_le_sum (f := fun i => ((k i : ℝ) ^ 2)) (fun i _ => sq_nonneg _) (Finset.mem_univ j)
  have hpi : (1 : ℝ) ≤ 4 * Real.pi ^ 2 := by nlinarith [Real.pi_gt_three]
  rw [lapSymbol, Complex.norm_real, Real.norm_eq_abs, abs_neg,
    abs_of_nonneg (by positivity)]
  nlinarith

section Fourier

local notation "L²(" α ")" => Lp ℂ 2 (volume : Measure α)

/-- The unit circle's measure, its Haar measure of total mass one, as Mathlib's Fourier analysis on the torus takes
it. -/
noncomputable local instance : MeasureSpace UnitAddCircle := ⟨AddCircle.haarAddCircle⟩

variable {d : Type*} [Fintype d]

/-- `∇²U = f` in the Fourier sense: `-4π²|k|² Û(k) = f̂(k)` for every `k`. -/
def SolvesLap (U f : L²(UnitAddTorus d)) : Prop := ∀ k, lapSymbol k * mFourierCoeff U k = mFourierCoeff f k

/-- `∇²U = f` on the torus has a square-integrable solution only if `f̂(0)`, the mean of `f`, is zero. -/
theorem mFourierCoeff_zero_of_solvesLap {U f : L²(UnitAddTorus d)} (h : SolvesLap U f) : mFourierCoeff f 0 = 0 := by
  rw [← h 0, lapSymbol_zero, zero_mul]

/-- If `f̂(0) = 0`, `∇²U = f` has a square-integrable solution, built from the coefficients `f̂(k)/(-4π²|k|²)` through
Mathlib's Hilbert basis of exponentials. -/
theorem exists_solvesLap_of_mFourierCoeff_zero {f : L²(UnitAddTorus d)} (h0 : mFourierCoeff f 0 = 0) :
    ∃ U, SolvesLap U f := by
  set g : (d → ℤ) → ℂ := fun k => if k = 0 then 0 else mFourierCoeff f k / lapSymbol k with hg
  have hmem : Memℓp g 2 := by
    refine (mFourierBasis.repr f).2.mono' fun k => ?_
    rw [mFourierBasis_repr]
    by_cases hk : k = 0
    · simp [hg, hk]
    · simp only [hg, hk, ↓reduceIte, norm_div]
      exact div_le_self (norm_nonneg _) (one_le_norm_lapSymbol hk)
  refine ⟨mFourierBasis.repr.symm ⟨g, hmem⟩, fun k => ?_⟩
  rw [← mFourierBasis_repr, LinearIsometryEquiv.apply_symm_apply]
  change lapSymbol k * g k = mFourierCoeff f k
  by_cases hk : k = 0
  · subst hk
    simp [hg, h0, lapSymbol_zero]
  · have hs : lapSymbol k ≠ 0 := fun h => by
      have := one_le_norm_lapSymbol hk
      rw [h, norm_zero] at this
      linarith
    simp only [hg, hk, ↓reduceIte]
    field_simp

/-- `lemma.solvability`: the solution of `∇²U = f` on the torus is unique up to a constant, two solutions differing
by a multiple of the constant mode. -/
theorem sub_eq_smul_of_solvesLap [DecidableEq d] {U1 U2 f : L²(UnitAddTorus d)} (h1 : SolvesLap U1 f)
    (h2 : SolvesLap U2 f) : U1 - U2 = (mFourierCoeff U1 0 - mFourierCoeff U2 0) • mFourierBasis 0 := by
  apply mFourierBasis.repr.injective
  ext k
  rw [map_sub, map_smul, mFourierBasis.repr_self]
  simp only [lp.coeFn_sub, Pi.sub_apply, lp.coeFn_smul, Pi.smul_apply, lp.single_apply, smul_eq_mul,
    mFourierBasis_repr]
  by_cases hk : k = 0
  · subst hk
    simp
  · have hs : lapSymbol k ≠ 0 := fun h => by
      have := one_le_norm_lapSymbol hk
      rw [h, norm_zero] at this
      linarith
    have e : lapSymbol k * (mFourierCoeff U1 k - mFourierCoeff U2 k) = 0 := by
      rw [mul_sub, h1 k, h2 k, sub_self]
    rw [Pi.single_eq_of_ne hk, mul_zero]
    exact (mul_eq_zero.mp e).resolve_left hs

/-- `lemma.solvability`: `∇²U = f` on the torus is solvable in the Fourier sense if and only if the mean of `f`
vanishes. -/
theorem exists_solvesLap_iff {f : L²(UnitAddTorus d)} : (∃ U, SolvesLap U f) ↔ mFourierCoeff f 0 = 0 :=
  ⟨fun ⟨_, h⟩ => mFourierCoeff_zero_of_solvesLap h, exists_solvesLap_of_mFourierCoeff_zero⟩

end Fourier

section Lattice

open scoped BigOperators

variable {D n : ℕ} [NeZero n]

/-- The unit step along axis `i` of the periodic lattice `(ℤ/n)^D`. -/
def latticeStep (i : Fin D) : Fin D → ZMod n := Pi.single i 1

/-- The discrete Laplacian on the periodic lattice of spacing `h`:
`(ΔU)(x) = ∑_i (U(x + eᵢ) + U(x - eᵢ) - 2 U(x))/h²`. -/
noncomputable def latticeLap (h : ℝ) (U : (Fin D → ZMod n) → ℝ) (x : Fin D → ZMod n) : ℝ :=
  ∑ i, (U (x + latticeStep i) + U (x - latticeStep i) - 2 * U x) / h ^ 2

/-- A sum over the lattice is unchanged by a translation, `∑ₓ U(x + a) = ∑ₓ U(x)`. -/
theorem sum_comp_add_right (U : (Fin D → ZMod n) → ℝ) (a : Fin D → ZMod n) :
    ∑ x, U (x + a) = ∑ x, U x :=
  Fintype.sum_equiv (Equiv.addRight a) _ _ fun _ => rfl

/-- The discrete Laplacian of every `U` sums to zero over the lattice, the finite form of `∫ ∇²U = 0` on the
torus. -/
theorem sum_latticeLap_eq_zero (h : ℝ) (U : (Fin D → ZMod n) → ℝ) : ∑ x, latticeLap h U x = 0 := by
  unfold latticeLap
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib, sum_comp_add_right]
  simp_rw [sub_eq_add_neg _ (latticeStep i)]
  rw [sum_comp_add_right, ← Finset.mul_sum]
  ring

/-- `lemma.solvability`: on the periodic lattice `ΔU = Λ - S` has a solution only if `Λ` is the mean of `S`. -/
theorem eq_mean_of_latticeLap_eq (h Λ : ℝ) (S U : (Fin D → ZMod n) → ℝ)
    (hU : ∀ x, latticeLap h U x = Λ - S x) : Λ = (∑ x, S x) / Fintype.card (Fin D → ZMod n) := by
  have hcard : (Fintype.card (Fin D → ZMod n) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have h0 := sum_latticeLap_eq_zero h U
  simp only [hU, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h0
  field_simp
  linarith

end Lattice

end NestedFlow.ClosedSpace
