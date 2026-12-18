import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.LinearAlgebra.Matrix.StdBasis
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Projection
import Mathlib.LinearAlgebra.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Module
import Mathlib.Tactic.Ring

/-!
# The strain's parts

Mode by mode, for a wavevector `k` and an amplitude `b`, the strain `s = (k bᵀ + b kᵀ)/2` has
`∑ⱼ kⱼ (sᵢⱼ - δᵢⱼ tr s) = (|k|² bᵢ - kᵢ (k·b))/2`: its longitudinal part cancels, and what remains is the transverse
part of `b`. Along a unit direction `n` with `P k = 0`, where `P = 1 - n nᵀ` is the transverse projector, the strain's
transverse-traceless part vanishes, the projector acting on matrices as `Λ A = (P A P + P Aᵀ P)/2 - (tr(P A)/2) P`. So
of the rulers' rate of strain `K = s - ½ γ̇` the flow carries no tensor part, and the rulers' rate alone carries it,
`Λ K = -½ Λ γ̇` (`definition.strain_parts`).

The projector `Λ` is transverse, `(Λ A) n = 0` and `nᵀ (Λ A) = 0`, traceless, `tr(Λ A) = 0`, and idempotent, and as
a map on matrices its trace is the trace of its components `Λ_ij,kl = (P_ik P_jl + P_il P_jk)/2 - P_ij P_kl/2`,
which is `2`; so its range, the tensor part along `n`, has dimension `2`: two polarizations along every direction.
-/

namespace NestedFlow.StrainParts

open Matrix

variable (n : Fin 3 → ℝ)

/-- The transverse projector along `n`: `P = 1 - n nᵀ`. -/
noncomputable def transverseProj : Matrix (Fin 3) (Fin 3) ℝ := 1 - vecMulVec n n

/-- The transverse-traceless projector's components: `Λ_ij,kl = (P_ik P_jl + P_il P_jk)/2 - P_ij P_kl/2`. -/
noncomputable def ttIndex (i j k l : Fin 3) : ℝ :=
  (transverseProj n i k * transverseProj n j l + transverseProj n i l * transverseProj n j k) / 2 -
    transverseProj n i j * transverseProj n k l / 2

/-- The transverse-traceless projector acting on matrices: `Λ A = (P A P + P Aᵀ P)/2 - (tr(P A)/2) P`. -/
noncomputable def ttMap : Matrix (Fin 3) (Fin 3) ℝ →ₗ[ℝ] Matrix (Fin 3) (Fin 3) ℝ where
  toFun A := (1 / 2 : ℝ) • (transverseProj n * A * transverseProj n + transverseProj n * Aᵀ * transverseProj n) -
    (trace (transverseProj n * A) / 2) • transverseProj n
  map_add' A B := by
    simp only [Matrix.mul_add, Matrix.add_mul, Matrix.transpose_add, trace_add, add_div, add_smul, smul_add]
    abel
  map_smul' c A := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.transpose_smul, trace_smul, smul_eq_mul, RingHom.id_apply]
    module

/-- The transverse projector is symmetric, `Pᵀ = P`. -/
theorem transverseProj_transpose : (transverseProj n)ᵀ = transverseProj n := by
  simp [transverseProj, transpose_vecMulVec]

/-- The transverse projector's components are symmetric, `P_ab = P_ba`. -/
theorem transverseProj_symm (a b : Fin 3) : transverseProj n a b = transverseProj n b a := by
  have h := congrFun (congrFun (transverseProj_transpose n) b) a
  simpa [Matrix.transpose_apply] using h

variable {n}

/-- Along a unit direction the transverse projector is a projector, `P P = P`. -/
theorem transverseProj_mul_self (hn : n ⬝ᵥ n = 1) : transverseProj n * transverseProj n = transverseProj n := by
  simp [transverseProj, sub_mul, mul_sub, vecMulVec_mul_vecMulVec, hn]

/-- Along a unit direction the transverse projector annihilates the direction, `P n = 0`. -/
theorem transverseProj_mulVec_self (hn : n ⬝ᵥ n = 1) : transverseProj n *ᵥ n = 0 := by
  have h : vecMulVec n n *ᵥ n = n := by
    ext i
    simp only [mulVec, dotProduct, vecMulVec_apply]
    rw [show ∑ k, n i * n k * n k = n i * ∑ k, n k * n k by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring]
    rw [show ∑ k, n k * n k = n ⬝ᵥ n from rfl, hn, mul_one]
  rw [transverseProj, sub_mulVec, one_mulVec, h, sub_self]

/-- Along a unit direction the transverse projector has trace `2`. -/
theorem trace_transverseProj (hn : n ⬝ᵥ n = 1) : trace (transverseProj n) = 2 := by
  rw [transverseProj, trace_sub, trace_one, trace_vecMulVec, hn]
  norm_num

/-- Along a unit direction, `tr(P A P) = tr(P A)`. -/
theorem trace_transverseProj_mul_mul_transverseProj (hn : n ⬝ᵥ n = 1) (A : Matrix (Fin 3) (Fin 3) ℝ) :
    trace (transverseProj n * A * transverseProj n) = trace (transverseProj n * A) := by
  rw [trace_mul_comm, ← Matrix.mul_assoc, transverseProj_mul_self hn]

/-- Along a unit direction, `tr(P Aᵀ P) = tr(P A)`. -/
theorem trace_transverseProj_mul_transpose_mul_transverseProj (hn : n ⬝ᵥ n = 1) (A : Matrix (Fin 3) (Fin 3) ℝ) :
    trace (transverseProj n * Aᵀ * transverseProj n) = trace (transverseProj n * A) := by
  rw [← trace_transpose, transpose_mul, transpose_mul, transpose_transpose, transverseProj_transpose,
    ← Matrix.mul_assoc, trace_transverseProj_mul_mul_transverseProj hn]

variable (n)

/-- The map is the projector of the components `Λ_ij,kl`: `(Λ A)_ij = ∑_kl Λ_ij,kl A_kl`. -/
theorem ttMap_apply (A : Matrix (Fin 3) (Fin 3) ℝ) (i j : Fin 3) :
    ttMap n A i j = ∑ k, ∑ l, ttIndex n i j k l * A k l := by
  have hs := transverseProj_symm n
  simp only [ttMap, LinearMap.coe_mk, AddHom.coe_mk, Matrix.sub_apply, Matrix.smul_apply, Matrix.add_apply,
    Matrix.mul_apply, Matrix.transpose_apply, Matrix.trace, Matrix.diag_apply, smul_eq_mul, ttIndex,
    Fin.sum_univ_three]
  simp only [hs 0 j, hs 1 j, hs 2 j, hs 1 0, hs 2 0, hs 2 1]
  ring

variable {n}

/-- Along every unit direction the transverse-traceless projector is idempotent, `Λ (Λ A) = Λ A`. -/
theorem ttMap_ttMap (hn : n ⬝ᵥ n = 1) (A : Matrix (Fin 3) (Fin 3) ℝ) : ttMap n (ttMap n A) = ttMap n A := by
  set P := transverseProj n with hP
  have hPP : P * P = P := transverseProj_mul_self hn
  have hPP' : ∀ X : Matrix (Fin 3) (Fin 3) ℝ, X * P * P = X * P := fun X => by rw [Matrix.mul_assoc, hPP]
  have hPt : Pᵀ = P := transverseProj_transpose n
  set B := ttMap n A with hB
  have hB' : B = (1 / 2 : ℝ) • (P * A * P + P * Aᵀ * P) - (trace (P * A) / 2) • P := rfl
  have hPBP : P * B * P = B := by
    rw [hB']
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul,
      ← Matrix.mul_assoc, hPP, hPP']
  have hBt : Bᵀ = B := by
    rw [hB']
    simp only [transpose_sub, transpose_smul, transpose_add, transpose_mul, transpose_transpose, hPt,
      Matrix.mul_assoc]
    module
  have h1 : trace (P * A * P) = trace (P * A) := trace_transverseProj_mul_mul_transverseProj hn A
  have h2 : trace (P * Aᵀ * P) = trace (P * A) := trace_transverseProj_mul_transpose_mul_transverseProj hn A
  have h3 : trace P = 2 := trace_transverseProj hn
  have hTr : trace (P * B) = 0 := by
    rw [hB']
    simp only [Matrix.mul_sub, Matrix.mul_add, Matrix.mul_smul, trace_sub, trace_add, trace_smul, smul_eq_mul,
      ← Matrix.mul_assoc, hPP]
    rw [h1, h2, h3]
    ring
  show (1 / 2 : ℝ) • (P * B * P + P * Bᵀ * P) - (trace (P * B) / 2) • P = B
  rw [hBt, hPBP, hTr]
  module

/-- Along every unit direction the transverse-traceless projector is transverse, `(Λ A) n = 0` and `nᵀ (Λ A) = 0`
(`proposition.polarizations`). -/
theorem ttMap_mulVec_eq_zero_and_vecMul_eq_zero (hn : n ⬝ᵥ n = 1) (A : Matrix (Fin 3) (Fin 3) ℝ) :
    ttMap n A *ᵥ n = 0 ∧ n ᵥ* ttMap n A = 0 := by
  have hPn := transverseProj_mulVec_self hn
  have hright : ttMap n A *ᵥ n = 0 := by
    simp only [ttMap, LinearMap.coe_mk, AddHom.coe_mk, sub_mulVec, add_mulVec, smul_mulVec, ← mulVec_mulVec,
      hPn, mulVec_zero, smul_zero, add_zero, sub_zero]
  refine ⟨hright, ?_⟩
  have hsym : (ttMap n A)ᵀ = ttMap n A := by
    simp only [ttMap, LinearMap.coe_mk, AddHom.coe_mk, transpose_sub, transpose_smul, transpose_add,
      transpose_mul, transpose_transpose, transverseProj_transpose, Matrix.mul_assoc]
    module
  rw [← mulVec_transpose, hsym, hright]

/-- Along every unit direction the transverse-traceless projector is traceless, `tr(Λ A) = 0`
(`proposition.polarizations`). -/
theorem trace_ttMap_apply_eq_zero (hn : n ⬝ᵥ n = 1) (A : Matrix (Fin 3) (Fin 3) ℝ) : trace (ttMap n A) = 0 := by
  simp only [ttMap, LinearMap.coe_mk, AddHom.coe_mk, trace_sub, trace_add, trace_smul, smul_eq_mul]
  rw [trace_transverseProj_mul_mul_transverseProj hn, trace_transverseProj_mul_transpose_mul_transverseProj hn,
    trace_transverseProj hn]
  ring

/-- Along a unit direction the components' trace is `2`, `∑_ij Λ_ij,ij = 2`. -/
theorem sum_ttIndex_diag (hn : n ⬝ᵥ n = 1) : ∑ i, ∑ j, ttIndex n i j i j = 2 := by
  have hs := transverseProj_symm n
  have h : ∀ i j, ttIndex n i j i j = transverseProj n i i * transverseProj n j j / 2 := by
    intro i j
    simp only [ttIndex]
    rw [hs j i]
    ring
  simp only [h]
  rw [show ∑ i, ∑ j, transverseProj n i i * transverseProj n j j / 2 =
      (∑ i, transverseProj n i i) * (∑ j, transverseProj n j j) / 2 by
    rw [Finset.sum_mul_sum, Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by rw [Finset.sum_div]]
  have htr : ∑ i, transverseProj n i i = 2 := trace_transverseProj hn
  rw [htr]
  norm_num

/-- Along a unit direction the projector's trace as a map on matrices is its components' trace, `2`. -/
theorem trace_ttMap (hn : n ⬝ᵥ n = 1) : LinearMap.trace ℝ _ (ttMap n) = 2 := by
  rw [LinearMap.trace_eq_matrix_trace ℝ (Matrix.stdBasis ℝ (Fin 3) (Fin 3)), ← sum_ttIndex_diag hn,
    Matrix.trace, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [Matrix.diag_apply, LinearMap.toMatrix_apply, Matrix.stdBasis_eq_single]
  simp [Matrix.stdBasis, ttMap_apply, Matrix.single_apply, ite_and, Finset.sum_ite_eq]

/-- Idempotent with trace `2`, the transverse-traceless projector has rank `2`: the tensor part has two
polarizations along every unit direction (`proposition.polarizations`). -/
theorem finrank_range_ttMap (hn : n ⬝ᵥ n = 1) : Module.finrank ℝ (LinearMap.range (ttMap n)) = 2 := by
  have hidem : IsIdempotentElem (ttMap n) :=
    LinearMap.ext fun A => by rw [Module.End.mul_apply, ttMap_ttMap hn]
  have h := (LinearMap.IsIdempotentElem.isProj_range _ hidem).trace
  rw [trace_ttMap hn] at h
  exact_mod_cast h.symm

section Strain

/-- A flow's strain in Fourier form: for a mode of wavevector `k` and real amplitude `b` (each of a complex
amplitude's two parts), the strain `S_ij = (∂_i b_j + ∂_j b_i)/2` is `i s` with `s = (k bᵀ + b kᵀ)/2`. -/
noncomputable def strainAmp (k b : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  (1 / 2 : ℝ) • (vecMulVec k b + vecMulVec b k)

/-- `definition.strain_parts`: the strain's divergence less the gradient of its trace, mode by mode: with `∂ → i k`,
`∑_j k_j (s_ij - δ_ij tr s) = (|k|² b_i - k_i (k·b))/2`, in which only the part of `b` across `k` remains. -/
theorem strainAmp_divergence (k b : Fin 3 → ℝ) (i : Fin 3) :
    ∑ j, k j * (strainAmp k b i j - (1 : Matrix (Fin 3) (Fin 3) ℝ) i j * trace (strainAmp k b)) =
      ((k ⬝ᵥ k) * b i - k i * (k ⬝ᵥ b)) / 2 := by
  fin_cases i <;>
    simp [strainAmp, vecMulVec_apply, Matrix.one_apply, Matrix.trace, Fin.sum_univ_three, dotProduct] <;> ring

/-- `definition.strain_parts`: the strain's transverse-traceless part vanishes, `Λ s = 0`, for a mode along `n`
(`P k = 0`). -/
theorem ttMap_strainAmp_eq_zero {k : Fin 3 → ℝ} (hk : transverseProj n *ᵥ k = 0) (b : Fin 3 → ℝ) :
    ttMap n (strainAmp k b) = 0 := by
  set P := transverseProj n with hP
  have hPt : Pᵀ = P := transverseProj_transpose n
  have hkP : k ᵥ* P = 0 := by rw [← mulVec_transpose, hPt, hk]
  have hS : strainAmp k b = (1 / 2 : ℝ) • (vecMulVec k b + vecMulVec b k) := rfl
  have hPS : P * strainAmp k b = (1 / 2 : ℝ) • vecMulVec (P *ᵥ b) k := by
    rw [hS, Matrix.mul_smul, Matrix.mul_add, mul_vecMulVec, mul_vecMulVec, hk, zero_vecMulVec, zero_add]
  have hSt : (strainAmp k b)ᵀ = strainAmp k b := by
    rw [hS, transpose_smul, transpose_add, transpose_vecMulVec, transpose_vecMulVec, add_comm]
  have hPSP : P * strainAmp k b * P = 0 := by
    rw [hPS, Matrix.smul_mul, vecMulVec_mul, hkP, vecMulVec_zero, smul_zero]
  have htr : trace (P * strainAmp k b) = 0 := by
    rw [hPS, trace_smul, trace_vecMulVec, dotProduct_comm, dotProduct_mulVec, hkP, zero_dotProduct, smul_zero]
  show (1 / 2 : ℝ) • (P * strainAmp k b * P + P * (strainAmp k b)ᵀ * P) - (trace (P * strainAmp k b) / 2) • P = 0
  rw [hSt, hPSP, htr]
  simp

/-- `definition.strain_parts`: so of the rulers' rate of strain `K = s - ½ γ̇` the flow carries no tensor part, and the
rulers' rate alone carries it: `Λ K = -½ Λ γ̇`. -/
theorem ttMap_strainAmp_sub_smul {k : Fin 3 → ℝ} (hk : transverseProj n *ᵥ k = 0)
    (b : Fin 3 → ℝ) (G : Matrix (Fin 3) (Fin 3) ℝ) :
    ttMap n (strainAmp k b - (1 / 2 : ℝ) • G) = -(1 / 2 : ℝ) • ttMap n G := by
  rw [map_sub, map_smul, ttMap_strainAmp_eq_zero hk b, zero_sub, neg_smul]

end Strain

end NestedFlow.StrainParts
