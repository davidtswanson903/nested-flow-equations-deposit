import Mathlib.Basic.Real.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.LinearIndependent.Defs
import Mathlib.LinearAlgebra.LinearIndependent.Lemmas
import Mathlib.LinearAlgebra.Matrix.Symmetric
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith

/-!
# The residual monomials are independent

On flat spacetime, take a change of time slicing `t → t + χ(x)` with `χ` and `∇χ` zero at a point and `Hess χ = h`
there, any symmetric `3 × 3` matrix. A member of the class, with coefficients `(α, β, c₁, …, c₄)`, then misses
Einstein's equations at that point by

`½[(α - 1)(tr h)² + (β + 1) h:h]` and `(c₁ - 1)(tr h) h + (c₂ + 2) h² + c₃ (tr h)² δ + c₄ (h:h) δ`.

The scalar monomials `(tr h)²` and `h:h`, and the matrix monomials `(tr h) h`, `h²`, `(tr h)² δ` and `(h:h) δ`, are
linearly independent as functions on symmetric matrices, so the residuals vanish for every `h` only when each
monomial's coefficient does: `α = 1`, `β = -1`, `c₁ = 1`, `c₂ = -2`, `c₃ = c₄ = 0` (`lemma.independence`).

Each independence is shown by evaluating a vanishing combination at diagonal test matrices. For the scalars,
`diag(1, 0, 0)` gives `(1, 1)` and the identity `(9, 3)`, a system of determinant `-6`. For the matrix monomials, the
`(0, 0)` and `(1, 1)` entries at `diag(1, 0, 0)` and the `(0, 0)` and `(2, 2)` entries at `diag(1, 1, 0)` give the rows
`(1, 1, 1, 1)`, `(0, 0, 1, 1)`, `(2, 1, 4, 2)` and `(0, 0, 4, 2)`, a system of determinant `-2`.
-/

namespace NestedFlow.Selection

open Matrix

/-- The symmetric `3 × 3` real matrices, the Hessians `h` of a change of slicing at a point. -/
abbrev Sym3 := {h : Matrix (Fin 3) (Fin 3) ℝ // h.IsSymm}

/-- The double contraction `h:h = ∑ᵢⱼ hᵢⱼ hᵢⱼ`. -/
def frobenius (h : Matrix (Fin 3) (Fin 3) ℝ) : ℝ := ∑ i, ∑ j, h i j * h i j

/-- The diagonal test matrix `diag(a, b, c)`, symmetric. -/
def diagSym (a b c : ℝ) : Sym3 := ⟨diagonal ![a, b, c], isSymm_diagonal _⟩

/-- The trace of a diagonal test matrix, `a + b + c`. -/
theorem trace_diagSym (a b c : ℝ) : trace (diagSym a b c).1 = a + b + c := by
  simp [diagSym, Fin.sum_univ_three]

/-- The double contraction of a diagonal test matrix, `a² + b² + c²`. -/
theorem frobenius_diagSym (a b c : ℝ) : frobenius (diagSym a b c).1 = a ^ 2 + b ^ 2 + c ^ 2 := by
  simp [diagSym, frobenius, Fin.sum_univ_three, diagonal_apply]
  ring

/-- `lemma.independence`: the scalar monomials `(tr h)²` and `h:h` are linearly independent on symmetric matrices. -/
theorem scalar_monomials_linearIndependent :
    LinearIndependent ℝ ![fun h : Sym3 => trace h.1 ^ 2, fun h : Sym3 => frobenius h.1] := by
  refine LinearIndependent.pair_iff.2 fun s t hst => ?_
  have e1 := congrFun hst (diagSym 1 0 0)
  have e2 := congrFun hst (diagSym 1 1 1)
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, trace_diagSym, frobenius_diagSym] at e1 e2
  norm_num at e1 e2
  constructor <;> linarith

/-- `lemma.independence`: the matrix monomials `(tr h) h`, `h²`, `(tr h)² δ` and `(h:h) δ` are linearly independent on
symmetric matrices. -/
theorem matrix_monomials_linearIndependent :
    LinearIndependent ℝ ![fun h : Sym3 => trace h.1 • h.1, fun h : Sym3 => h.1 * h.1,
      fun h : Sym3 => (trace h.1 ^ 2) • (1 : Matrix (Fin 3) (Fin 3) ℝ),
      fun h : Sym3 => frobenius h.1 • (1 : Matrix (Fin 3) (Fin 3) ℝ)] := by
  refine Fintype.linearIndependent_iff.2 fun g hg => ?_
  have e1 := congrFun hg (diagSym 1 0 0)
  have e2 := congrFun hg (diagSym 1 1 0)
  have a00 := congrFun (congrFun e1 0) 0
  have a11 := congrFun (congrFun e1 1) 1
  have b00 := congrFun (congrFun e2 0) 0
  have b22 := congrFun (congrFun e2 2) 2
  simp [Finset.sum_apply, Fin.sum_univ_four, Fin.sum_univ_three, diagSym, frobenius] at a00 a11 b00 b22
  norm_num at a00 a11 b00 b22
  intro i
  fin_cases i <;> simp <;> linarith

/-- `lemma.independence`: so the two residuals vanish for every symmetric `h` exactly at Einstein's coefficients,
`α = 1`, `β = -1`, `c₁ = 1`, `c₂ = -2`, `c₃ = c₄ = 0`. -/
theorem residuals_eq_zero_iff (α β c₁ c₂ c₃ c₄ : ℝ) :
    (∀ h : Sym3, (1 / 2 : ℝ) * ((α - 1) * trace h.1 ^ 2 + (β + 1) * frobenius h.1) = 0 ∧
        (c₁ - 1) • (trace h.1 • h.1) + (c₂ + 2) • (h.1 * h.1) +
          (c₃ * trace h.1 ^ 2) • (1 : Matrix (Fin 3) (Fin 3) ℝ) +
          (c₄ * frobenius h.1) • (1 : Matrix (Fin 3) (Fin 3) ℝ) = 0) ↔
      α = 1 ∧ β = -1 ∧ c₁ = 1 ∧ c₂ = -2 ∧ c₃ = 0 ∧ c₄ = 0 := by
  constructor
  · intro H
    have hs := LinearIndependent.pair_iff.1 scalar_monomials_linearIndependent (α - 1) (β + 1) <| funext fun h => by
      have := (H h).1
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
      linarith
    have hm := Fintype.linearIndependent_iff.1 matrix_monomials_linearIndependent ![c₁ - 1, c₂ + 2, c₃, c₄] <|
      funext fun h => by simpa [Fin.sum_univ_four, smul_smul] using (H h).2
    have m0 := hm 0
    have m1 := hm 1
    have m2 := hm 2
    have m3 := hm 3
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.cons_val_three] at m0 m1 m2 m3
    exact ⟨by linarith [hs.1], by linarith [hs.2], by linarith, by linarith, m2, m3⟩
  · rintro ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ h
    constructor <;> simp

end NestedFlow.Selection
