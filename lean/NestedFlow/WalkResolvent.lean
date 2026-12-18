import Mathlib.Analysis.Matrix.Normed
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Topology.Algebra.Module.FiniteDimension

/-!
# The walk resolvent on the periodic lattice

The lattice part of the weight's kernel (`lemma.kernel`). On the periodic lattice `(ℤ/n)^D` of the solvability lemma
(`lemma.solvability`, whose two definitions, the unit step and the Laplacian, this module copies from `ClosedSpace`),
label the `2D` unit steps by an axis and a sign, and let `A` be the matrix whose entry at `(x, y)` counts the labelled
steps carrying `x` to `y`. Then `(Aᴺ)(x, y)` is the number of `N`-step walks from `x` to `y`, a step and its reverse
counted apart even where they land on one site. The Laplacian of spacing `a` is the matrix `Δ_a = (A - 2D)/a²`, so at
`m² = (1 - 2Dz)/(z a²)` the identity `z a²(-Δ_a + m²) = 1 - zA` holds. Every row of `A` sums to `2D`, so `‖A‖ = 2D`
in the ℓ∞ operator norm, and where `2D|z| < 1` the Neumann series `∑ zᴺ Aᴺ` converges to `(1 - zA)⁻¹`. So the walks
weighted by `z` per step sum to the resolvent `(z a²(-Δ_a + m²))⁻¹`, a two-sided inverse, as matrices and walk by walk,
the partial sums within `(2D|z|)ᴷ/(1 - 2D|z|)` of it. The bare coefficient `μ₀ = ln(2D + m²a²)/a` gives
`z = e^{-μ₀a}` with `z(2D + m²a²) = 1`, the condition on `m²` above. The continuum limit, the clustering and the
continuation to real time are the lemma's other parts, not proved here.
-/

namespace NestedFlow.WalkResolvent

section Lattice

open scoped BigOperators

variable {D n : ℕ} [NeZero n]

/-- The unit step along axis `i` of the periodic lattice `(ℤ/n)^D`. -/
def latticeStep (i : Fin D) : Fin D → ZMod n := Pi.single i 1

/-- The discrete Laplacian on the periodic lattice of spacing `h`:
`(ΔU)(x) = ∑_i (U(x + eᵢ) + U(x - eᵢ) - 2 U(x))/h²`. -/
noncomputable def latticeLap (h : ℝ) (U : (Fin D → ZMod n) → ℝ) (x : Fin D → ZMod n) : ℝ :=
  ∑ i, (U (x + latticeStep i) + U (x - latticeStep i) - 2 * U x) / h ^ 2

end Lattice

section Walks

open Matrix

variable {D n : ℕ} [NeZero n]

/-- A labelled unit step: `(i, true)` is `+eᵢ` and `(i, false)` is `-eᵢ`, so the `2D` labels name the `2D` unit steps,
a step and its reverse apart even where they land on one site, as at `n = 2`. -/
def unitStep (s : Fin D × Bool) : Fin D → ZMod n := if s.2 then latticeStep s.1 else -latticeStep s.1

/-- `lemma.kernel`, the weight's kernel: the adjacency matrix `A` of the `2D` unit shifts, its entry at `(x, y)` the
number of labelled unit steps carrying `x` to `y`. -/
noncomputable def adjacency (D n : ℕ) [NeZero n] : Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ :=
  Matrix.of fun x y => ∑ s : Fin D × Bool, if x + unitStep s = y then 1 else 0

/-- `lemma.kernel`, the weight's kernel: the `N`-step walks from `x` to `y`, the sequences of `N` labelled unit steps
whose sum carries `x` to `y`. -/
def walks (N : ℕ) (x y : Fin D → ZMod n) : Finset (Fin N → Fin D × Bool) :=
  Finset.univ.filter fun s => x + ∑ k, unitStep (s k) = y

/-- `lemma.kernel`, the weight's kernel: the lattice Laplacian of spacing `a` as a matrix, `Δ_a = (A - 2D)/a²`. -/
noncomputable def lapMatrix (D n : ℕ) [NeZero n] (a : ℝ) : Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ :=
  (a ^ 2)⁻¹ • (adjacency D n - (2 * D : ℝ) • 1)

/-- Multiplying by `A` on the left sums a matrix's rows over the labelled steps: `(A B)(x, y) = ∑ₛ B(x + s, y)`. -/
theorem adjacency_mul_apply (B : Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) (x y : Fin D → ZMod n) :
    (adjacency D n * B) x y = ∑ s : Fin D × Bool, B (x + unitStep s) y := by
  simp only [mul_apply, adjacency, of_apply, Finset.sum_mul, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_comm]
  simp

omit [NeZero n] in
/-- The walks of `N + 1` steps from `x` are, by their first step `s`, the walks of `N` steps from `x + s`. -/
theorem card_walks_succ (N : ℕ) (x y : Fin D → ZMod n) :
    (walks (N + 1) x y).card = ∑ s : Fin D × Bool, (walks N (x + unitStep s) y).card := by
  simp only [walks, Finset.card_filter]
  rw [← (Fin.consEquiv fun _ => Fin D × Bool).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
  simp [Fin.consEquiv, Fin.sum_univ_succ, add_assoc]

/-- `lemma.kernel`, the weight's kernel: `(Aᴺ)(x, y)` is the number of `N`-step walks from `x` to `y`. -/
theorem adjacency_pow_apply (N : ℕ) (x y : Fin D → ZMod n) :
    (adjacency D n ^ N) x y = (walks N x y).card := by
  induction N generalizing x with
  | zero =>
    by_cases h : x = y
    · subst h
      simp [walks]
    · simp [walks, one_apply, h]
  | succ N ih =>
    rw [pow_succ', adjacency_mul_apply, card_walks_succ]
    push_cast
    exact Finset.sum_congr rfl fun s _ => ih _

/-- `A` acts on a field as the sum over the unit steps, `(A U)(x) = ∑ᵢ (U(x + eᵢ) + U(x - eᵢ))`. -/
theorem adjacency_mulVec (U : (Fin D → ZMod n) → ℝ) (x : Fin D → ZMod n) :
    (adjacency D n *ᵥ U) x = ∑ i, (U (x + latticeStep i) + U (x - latticeStep i)) := by
  simp only [mulVec, dotProduct, adjacency, of_apply, Finset.sum_mul, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_comm]
  simp [Fintype.sum_prod_type, unitStep, sub_eq_add_neg]

/-- `lemma.kernel`, the weight's kernel: the matrix `Δ_a` acts as the lattice Laplacian of `lemma.solvability`,
`Δ_a U = latticeLap a U`. -/
theorem lapMatrix_mulVec (a : ℝ) (U : (Fin D → ZMod n) → ℝ) : lapMatrix D n a *ᵥ U = latticeLap a U := by
  funext x
  rw [lapMatrix, smul_mulVec, sub_mulVec, smul_mulVec, one_mulVec, Pi.smul_apply, Pi.sub_apply,
    adjacency_mulVec, latticeLap, Pi.smul_apply, smul_eq_mul, smul_eq_mul, ← Finset.sum_div,
    Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- `lemma.kernel`, the weight's kernel: at `m² = (1 - 2Dz)/(z a²)`, for `z ≠ 0` and `a ≠ 0`,
`z a²(-Δ_a + m²) = 1 - zA`. -/
theorem smul_neg_lapMatrix_add_eq {a z m : ℝ} (ha : a ≠ 0) (hz : z ≠ 0)
    (hm : m ^ 2 = (1 - 2 * D * z) / (z * a ^ 2)) :
    (z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1) = 1 - z • adjacency D n := by
  ext x y
  simp only [lapMatrix, Matrix.smul_apply, Matrix.add_apply, Matrix.neg_apply, Matrix.sub_apply, one_apply,
    smul_eq_mul, hm]
  split_ifs <;> field_simp <;> ring

/-- Every row of `A` sums to `2D`, one for each labelled step. -/
theorem sum_adjacency_apply (x : Fin D → ZMod n) : ∑ y, adjacency D n x y = 2 * D := by
  simp only [adjacency, of_apply]
  rw [Finset.sum_comm]
  simp [Fintype.card_prod, mul_comm]

/-- The entries of `A` are counts, so not negative. -/
theorem adjacency_nonneg (x y : Fin D → ZMod n) : 0 ≤ adjacency D n x y :=
  Finset.sum_nonneg fun _ _ => by split_ifs <;> norm_num

section Norm

open scoped Matrix.Norms.Operator NNReal

/-- `lemma.kernel`, the weight's kernel: `‖A‖ = 2D` in the ℓ∞ operator norm, every row summing to `2D`. -/
theorem linfty_opNorm_adjacency : ‖adjacency D n‖ = 2 * D := by
  have hrow : ∀ x, ∑ y, ‖adjacency D n x y‖₊ = 2 * (D : ℝ≥0) := fun x => by
    apply NNReal.eq
    push_cast
    rw [← sum_adjacency_apply x]
    exact Finset.sum_congr rfl fun y _ => Real.norm_of_nonneg (adjacency_nonneg x y)
  rw [linfty_opNorm_def]
  simp only [hrow]
  rw [Finset.sup_const Finset.univ_nonempty]
  push_cast
  rfl

/-- `lemma.kernel`, the weight's kernel: for `2D|z| < 1` the partial sums `∑_{N<K} zᴺ Aᴺ` lie within
`(2D|z|)ᴷ/(1 - 2D|z|)` of `(1 - zA)⁻¹` in the ℓ∞ operator norm. -/
theorem norm_sum_range_sub_inv_le {z : ℝ} (hz : 2 * D * |z| < 1) (K : ℕ) :
    ‖∑ N ∈ Finset.range K, z ^ N • adjacency D n ^ N - (1 - z • adjacency D n)⁻¹‖
      ≤ (2 * D * |z|) ^ K / (1 - 2 * D * |z|) := by
  have : CompleteSpace (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := FiniteDimensional.complete ℝ _
  set x := z • adjacency D n with hx
  have hnx : ‖x‖ = 2 * D * |z| := by rw [hx, norm_smul, linfty_opNorm_adjacency, Real.norm_eq_abs]; ring
  have hlt : ‖x‖ < 1 := hnx ▸ hz
  have hinv : (1 - x)⁻¹ = ∑' i : ℕ, x ^ i := by
    rw [nonsing_inv_eq_ringInverse]
    exact (geom_series_eq_inverse x hlt).symm
  have hmul : (1 - x) * (1 - x)⁻¹ = 1 := by rw [hinv]; exact mul_neg_geom_series x hlt
  have hsum : ∑ N ∈ Finset.range K, z ^ N • adjacency D n ^ N = ∑ N ∈ Finset.range K, x ^ N :=
    Finset.sum_congr rfl fun N _ => (smul_pow z (adjacency D n) N).symm
  have hdiff : ∑ N ∈ Finset.range K, x ^ N - (1 - x)⁻¹ = -(x ^ K * (1 - x)⁻¹) := by
    have h1 : ∑ N ∈ Finset.range K, x ^ N = (1 - x ^ K) * (1 - x)⁻¹ := by
      rw [← geom_sum_mul_neg x K, mul_assoc, hmul, mul_one]
    rw [h1, sub_mul, one_mul]
    abel
  rw [hsum, hdiff, norm_neg]
  have hpos : 0 < 1 - 2 * D * |z| := by linarith
  calc ‖x ^ K * (1 - x)⁻¹‖ ≤ ‖x ^ K‖ * ‖(1 - x)⁻¹‖ := norm_mul_le _ _
    _ ≤ ‖x‖ ^ K * (1 - ‖x‖)⁻¹ := by
        gcongr
        · exact norm_pow_le _ _
        · rw [hinv]
          have := tsum_geometric_le_of_norm_lt_one x hlt
          rwa [norm_one, sub_self, zero_add] at this
    _ = (2 * D * |z|) ^ K / (1 - 2 * D * |z|) := by rw [hnx, div_eq_mul_inv]

end Norm

/-- `lemma.kernel`, the weight's kernel: where `2D|z| < 1`, the Neumann series `∑ zᴺ Aᴺ` converges to `(1 - zA)⁻¹`,
in the matrices' own topology, entry by entry. -/
theorem hasSum_pow_smul_adjacency {z : ℝ} (hz : 2 * D * |z| < 1) :
    HasSum (fun N : ℕ => z ^ N • adjacency D n ^ N) (1 - z • adjacency D n)⁻¹ := by
  let _ : NormedRing (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := Matrix.linftyOpNormedAlgebra
  have : CompleteSpace (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := FiniteDimensional.complete ℝ _
  have hlt : ‖z • adjacency D n‖ < 1 := by
    rw [norm_smul, linfty_opNorm_adjacency, Real.norm_eq_abs]
    linarith
  have h := hasSum_geom_series_inverse (z • adjacency D n) hlt
  rw [← nonsing_inv_eq_ringInverse] at h
  simp_rw [← smul_pow]
  exact h

/-- `lemma.kernel`, the weight's kernel: where `2D|z| < 1`, with `z ≠ 0`, `a ≠ 0` and `m² = (1 - 2Dz)/(z a²)`, the
operator `z a²(-Δ_a + m²)` has a two-sided inverse, `M M⁻¹ = M⁻¹ M = 1`. -/
theorem smul_neg_lapMatrix_add_mul_inv {a z m : ℝ} (ha : a ≠ 0) (hz : z ≠ 0) (hz1 : 2 * D * |z| < 1)
    (hm : m ^ 2 = (1 - 2 * D * z) / (z * a ^ 2)) :
    (z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1) * ((z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1))⁻¹ = 1 ∧
      ((z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1))⁻¹ * ((z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1)) = 1 := by
  let _ : NormedRing (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := Matrix.linftyOpNormedRing
  let _ : NormedAlgebra ℝ (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := Matrix.linftyOpNormedAlgebra
  have : CompleteSpace (Matrix (Fin D → ZMod n) (Fin D → ZMod n) ℝ) := FiniteDimensional.complete ℝ _
  have hlt : ‖z • adjacency D n‖ < 1 := by
    rw [norm_smul, linfty_opNorm_adjacency, Real.norm_eq_abs]
    linarith
  rw [smul_neg_lapMatrix_add_eq ha hz hm]
  have hdet := (isUnit_iff_isUnit_det _).mp (isUnit_one_sub_of_norm_lt_one hlt)
  exact ⟨mul_nonsing_inv _ hdet, nonsing_inv_mul _ hdet⟩

/-- `lemma.kernel`, the weight's kernel, its lattice part as matrices: where `2D|z| < 1`, with `z ≠ 0`, `a ≠ 0` and
`m² = (1 - 2Dz)/(z a²)`, the walks weighted by `z` per step sum to the resolvent, `∑ zᴺ Aᴺ = (z a²(-Δ_a + m²))⁻¹`. -/
theorem hasSum_pow_smul_adjacency_resolvent {a z m : ℝ} (ha : a ≠ 0) (hz : z ≠ 0) (hz1 : 2 * D * |z| < 1)
    (hm : m ^ 2 = (1 - 2 * D * z) / (z * a ^ 2)) :
    HasSum (fun N : ℕ => z ^ N • adjacency D n ^ N) ((z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1))⁻¹ := by
  rw [smul_neg_lapMatrix_add_eq ha hz hm]
  exact hasSum_pow_smul_adjacency hz1

/-- `lemma.kernel`, the weight's kernel, its lattice part walk by walk: where `2D|z| < 1`, with `z ≠ 0`, `a ≠ 0` and
`m² = (1 - 2Dz)/(z a²)`, the `N`-step walks from `x` to `y`, weighted by `z` per step, sum over `N` to the entry
of `(z a²(-Δ_a + m²))⁻¹` at `(x, y)`. -/
theorem hasSum_card_walks {a z m : ℝ} (ha : a ≠ 0) (hz : z ≠ 0) (hz1 : 2 * D * |z| < 1)
    (hm : m ^ 2 = (1 - 2 * D * z) / (z * a ^ 2)) (x y : Fin D → ZMod n) :
    HasSum (fun N : ℕ => z ^ N * (walks N x y).card) (((z * a ^ 2) • (-lapMatrix D n a + m ^ 2 • 1))⁻¹ x y) := by
  have h := Pi.hasSum.mp (Pi.hasSum.mp (hasSum_pow_smul_adjacency_resolvent ha hz hz1 hm) x) y
  simpa only [Matrix.smul_apply, smul_eq_mul, adjacency_pow_apply] using h

end Walks

section Coefficient

/-- `lemma.kernel`, the weight's kernel: the bare coefficient that holds `m` fixed at spacing `a`,
`μ₀ = ln(2D + m²a²)/a`. -/
noncomputable def bareCoefficient (D : ℕ) (m a : ℝ) : ℝ := Real.log (2 * D + m ^ 2 * a ^ 2) / a

/-- `lemma.kernel`, the weight's kernel: `z = e^{-μ₀a}` at the bare coefficient gives `z(2D + m²a²) = 1`. -/
theorem exp_neg_bareCoefficient_mul {D : ℕ} {m a : ℝ} (ha : a ≠ 0) (h : 0 < 2 * D + m ^ 2 * a ^ 2) :
    Real.exp (-(bareCoefficient D m a * a)) * (2 * D + m ^ 2 * a ^ 2) = 1 := by
  rw [bareCoefficient, div_mul_cancel₀ _ ha, Real.exp_neg, Real.exp_log h, inv_mul_cancel₀ h.ne']

/-- `lemma.kernel`, the weight's kernel: so `z = e^{-μ₀a}` at the bare coefficient meets the resolvent's condition,
`m² = (1 - 2Dz)/(z a²)`. -/
theorem sq_eq_of_bareCoefficient {D : ℕ} {m a : ℝ} (ha : a ≠ 0) (h : 0 < 2 * D + m ^ 2 * a ^ 2) :
    m ^ 2 = (1 - 2 * D * Real.exp (-(bareCoefficient D m a * a))) /
      (Real.exp (-(bareCoefficient D m a * a)) * a ^ 2) := by
  have hz := exp_neg_bareCoefficient_mul ha h
  have hz0 : Real.exp (-(bareCoefficient D m a * a)) ≠ 0 := (Real.exp_pos _).ne'
  field_simp
  linear_combination hz

end Coefficient

end NestedFlow.WalkResolvent
