import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
# The continuation to real time

At `t = -iτ`, a solution of Schrödinger's equation, `iλ ∂_t Φ = H Φ`, gives `φ(τ) = Φ(-iτ)`, which obeys the forward
heat equation `λ ∂_τ φ = -H Φ`, and the conjugate's continuation obeys the backward one. With `ψ = e^{(R+iS)/λ}`,
Schrödinger's equation holds exactly when continuity and Hamilton–Jacobi with `+(V + Q)` do. So at `t = -iτ` the heat
pair, continuity with Hamilton–Jacobi with `-(V + Q)`, becomes continuity with Hamilton–Jacobi with `+(V + Q)`:
Madelung's equations (`theorem.schrodinger`).
-/

namespace NestedFlow.Continuation

section

variable {E : Type*} [AddCommGroup E] [Module ℝ E]
variable {𝔸 : Type*} [NontriviallyNormedField 𝔸] [NormedAlgebra ℝ 𝔸]

/-- The partial derivative of `f` along `v` at `x`: the derivative of `t ↦ f (x + t v)` at `t = 0`. -/
noncomputable def pd (v : E) (f : E → 𝔸) (x : E) : 𝔸 := deriv (fun t : ℝ => f (x + t • v)) 0

/-- `f` has the partial derivative `a` along `v` at every point. -/
def HasPd (v : E) (f a : E → 𝔸) : Prop := ∀ x, HasDerivAt (fun t : ℝ => f (x + t • v)) (a x) 0

namespace HasPd

variable {v : E} {f g a b : E → 𝔸}

/-- A given partial derivative is the partial derivative. -/
theorem pd_eq (h : HasPd v f a) : pd v f = a := funext fun x => (h x).deriv

/-- The partial derivative of a sum is the sum of the partial derivatives. -/
theorem add (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x + g x) (fun x => a x + b x) :=
  fun x => (hf x).add (hg x)

/-- The product rule. -/
theorem mul (hf : HasPd v f a) (hg : HasPd v g b) :
    HasPd v (fun x => f x * g x) (fun x => a x * g x + f x * b x) := fun x => by
  convert (hf x).mul (hg x) using 1
  simp

/-- The partial derivative of a constant multiple is that multiple of the partial derivative. -/
theorem const_mul (c : 𝔸) (hf : HasPd v f a) : HasPd v (fun x => c * f x) (fun x => c * a x) :=
  fun x => (hf x).const_mul c

/-- Equal fields with equal derivatives: a partial derivative carries over. -/
theorem congr (h : HasPd v f a) (hfg : ∀ x, f x = g x) (hab : ∀ x, a x = b x) : HasPd v g b := by
  have hf : f = g := funext hfg
  have ha : a = b := funext hab
  exact hf ▸ ha ▸ h

end HasPd

end

section Real

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {v : E} {f a : E → ℝ}

/-- The chain rule through the real exponential. -/
theorem HasPd.exp (hf : HasPd v f a) : HasPd v (fun x => Real.exp (f x)) (fun x => Real.exp (f x) * a x) :=
  fun x => by
    convert (hf x).exp using 1
    simp

/-- A real field taken as complex keeps its partial derivative. -/
theorem HasPd.ofReal (hf : HasPd v f a) : HasPd v (fun x => (f x : ℂ)) (fun x => (a x : ℂ)) :=
  fun x => (hf x).ofReal_comp

/-- The chain rule through the complex exponential. -/
theorem HasPd.cexp {F A : E → ℂ} (hf : HasPd v F A) :
    HasPd v (fun x => Complex.exp (F x)) (fun x => Complex.exp (F x) * A x) := fun x => by
  convert (hf x).cexp using 1
  simp

end Real

open scoped BigOperators
open Complex

/-- Spacetime: a time and a point of space. -/
abbrev Spacetime := ℝ × (Fin 3 → ℝ)

/-- The time direction. -/
def tdir : Spacetime := (1, 0)

/-- The direction of space axis `i`. -/
def sdir (i : Fin 3) : Spacetime := (0, Pi.single i 1)

/-- The Laplacian in space, `∑ᵢ ∂ᵢ∂ᵢ f`. -/
noncomputable def slap {𝔸 : Type*} [NontriviallyNormedField 𝔸] [NormedAlgebra ℝ 𝔸] (f : Spacetime → 𝔸)
    (p : Spacetime) : 𝔸 :=
  ∑ i, pd (sdir i) (pd (sdir i) f) p

section Ends

variable (lam : ℝ) (R S V : Spacetime → ℝ)

/-- The backward end, `η = e^{(R+S)/λ}`. -/
noncomputable def endB (p : Spacetime) : ℝ := Real.exp ((R p + S p) / lam)

/-- The forward end, `η* = e^{(R-S)/λ}`. -/
noncomputable def endF (p : Spacetime) : ℝ := Real.exp ((R p - S p) / lam)

/-- The density, the product of the ends, `n = η η*`. -/
noncomputable def density (p : Spacetime) : ℝ := endB lam R S p * endF lam R S p

/-- The backward heat equation's residual, `-λ ∂_t η - ((λ²/2) ∇²η - V η)`. -/
noncomputable def heatB (p : Spacetime) : ℝ :=
  -lam * pd tdir (endB lam R S) p - (lam ^ 2 / 2 * slap (endB lam R S) p - V p * endB lam R S p)

/-- The forward heat equation's residual, `λ ∂_t η* - ((λ²/2) ∇²η* - V η*)`. -/
noncomputable def heatF (p : Spacetime) : ℝ :=
  lam * pd tdir (endF lam R S) p - (lam ^ 2 / 2 * slap (endF lam R S) p - V p * endF lam R S p)

/-- Continuity's residual, `∂_t n + ∇·(n ∇S)`. -/
noncomputable def continuity (p : Spacetime) : ℝ :=
  pd tdir (density lam R S) p + ∑ i, pd (sdir i) (fun q => density lam R S q * pd (sdir i) S q) p

/-- Bohm's potential of the density, `Q = -(λ²/2) ∇²√n/√n`. -/
noncomputable def bohm (p : Spacetime) : ℝ :=
  -(lam ^ 2 / 2) * slap (fun q => Real.sqrt (density lam R S q)) p / Real.sqrt (density lam R S p)

/-- Hamilton–Jacobi's residual with the potential `σ (V + Q)`: `∂_t S + |∇S|²/2 + σ (V + Q)`. -/
noncomputable def hamiltonJacobi (σ : ℝ) (p : Spacetime) : ℝ :=
  pd tdir S p + (∑ i, pd (sdir i) S p ^ 2) / 2 + σ * (V p + bohm lam R S p)

/-- The wavefunction, `ψ = e^{(R + iS)/λ}`. -/
noncomputable def psi (p : Spacetime) : ℂ := Complex.exp (((R p : ℂ) + I * S p) / lam)

/-- Schrödinger's residual, `iλ ∂_t ψ + (λ²/2) ∇²ψ - V ψ`. -/
noncomputable def schrodinger (p : Spacetime) : ℂ :=
  I * lam * pd tdir (psi lam R S) p + lam ^ 2 / 2 * slap (psi lam R S) p - V p * psi lam R S p

/-- The backward end is the exponential `e^{(R + σ S)/λ}` at `σ = 1`. -/
theorem endB_eq : endB lam R S = fun p => Real.exp ((R p + 1 * S p) / lam) := by
  funext p; simp [endB]

/-- The forward end is the exponential `e^{(R + σ S)/λ}` at `σ = -1`. -/
theorem endF_eq : endF lam R S = fun p => Real.exp ((R p + -1 * S p) / lam) := by
  funext p; simp [endF, sub_eq_add_neg]

/-- The density is the product of those two exponentials. -/
theorem density_eq : density lam R S =
    fun p => Real.exp ((R p + 1 * S p) / lam) * Real.exp ((R p + -1 * S p) / lam) := by
  funext p; rw [density, endB_eq, endF_eq]

/-- The density's square root is `e^{R/λ}`, the exponential at `σ = 0`. -/
theorem sqrt_density :
    (fun q => Real.sqrt (density lam R S q)) = fun q => Real.exp ((R q + 0 * S q) / lam) := by
  funext q
  rw [density, endB, endF, ← Real.exp_add, zero_mul, add_zero,
    show (R q + S q) / lam + (R q - S q) / lam = R q / lam + R q / lam by ring, Real.exp_add,
    Real.sqrt_mul_self (Real.exp_pos _).le]

end Ends

section Fields

variable {lam : ℝ} {R S V Rt St : Spacetime → ℝ} {Rx Sx Rxx Sxx : Fin 3 → Spacetime → ℝ}

/-- The partial derivative of `(f + σ g)/λ`. -/
theorem hasPd_ratio {v : Spacetime} {f g a b : Spacetime → ℝ} (σ : ℝ) (hf : HasPd v f a) (hg : HasPd v g b) :
    HasPd v (fun p => (f p + σ * g p) / lam) (fun p => (a p + σ * b p) / lam) :=
  ((hf.add (hg.const_mul σ)).const_mul (1 / lam)).congr (fun p => by ring) fun p => by ring

/-- The partial derivative of an exponential `e^{(R + σ S)/λ}`, an end at `σ = ±1`. -/
theorem hasPd_end {v : Spacetime} {a b : Spacetime → ℝ} (σ : ℝ) (hR : HasPd v R a) (hS : HasPd v S b) :
    HasPd v (fun p => Real.exp ((R p + σ * S p) / lam))
      (fun p => Real.exp ((R p + σ * S p) / lam) * ((a p + σ * b p) / lam)) :=
  (hasPd_ratio σ hR hS).exp

/-- The second partial derivative of an exponential `e^{(R + σ S)/λ}` along a space axis. -/
theorem pd_pd_end {σ : ℝ} (hRx : ∀ i, HasPd (sdir i) R (Rx i)) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hRxx : ∀ i, HasPd (sdir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (sdir i) (Sx i) (Sxx i)) (i : Fin 3) :
    pd (sdir i) (pd (sdir i) fun p => Real.exp ((R p + σ * S p) / lam)) = fun p =>
      Real.exp ((R p + σ * S p) / lam) * ((Rx i p + σ * Sx i p) / lam) * ((Rx i p + σ * Sx i p) / lam) +
        Real.exp ((R p + σ * S p) / lam) * ((Rxx i p + σ * Sxx i p) / lam) := by
  rw [(hasPd_end σ (hRx i) (hSx i)).pd_eq]
  exact ((hasPd_end σ (hRx i) (hSx i)).mul (hasPd_ratio σ (hRxx i) (hSxx i))).pd_eq

/-- The heat equations' residuals, continuity's and Bohm's potential, each in terms of the fields' partial derivatives. -/
theorem heat_continuity_bohm_eq (hl : lam ≠ 0) (hRt : HasPd tdir R Rt) (hSt : HasPd tdir S St)
    (hRx : ∀ i, HasPd (sdir i) R (Rx i)) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hRxx : ∀ i, HasPd (sdir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (sdir i) (Sx i) (Sxx i)) (p : Spacetime) :
    heatB lam R S V p = endB lam R S p * (-(Rt p + St p) -
        (∑ i, ((Rx i p + Sx i p) ^ 2 / 2 + lam / 2 * (Rxx i p + Sxx i p)) - V p)) ∧
      heatF lam R S V p = endF lam R S p * ((Rt p - St p) -
        (∑ i, ((Rx i p - Sx i p) ^ 2 / 2 + lam / 2 * (Rxx i p - Sxx i p)) - V p)) ∧
      continuity lam R S p = density lam R S p * (2 / lam) *
        (Rt p + ∑ i, (Rx i p * Sx i p + lam / 2 * Sxx i p)) ∧
      bohm lam R S p = -(1 / 2) * ∑ i, (Rx i p ^ 2 + lam * Rxx i p) := by
  have h2 := fun σ => pd_pd_end (lam := lam) (σ := σ) hRx hSx hRxx hSxx
  have hE : ∀ σ, Real.exp ((R p + σ * S p) / lam) ≠ 0 := fun σ => (Real.exp_pos _).ne'
  have hSx' : ∀ i, pd (sdir i) S = Sx i := fun i => (hSx i).pd_eq
  have hdx : ∀ i, pd (sdir i) (fun q => density lam R S q * Sx i q) = fun q =>
      (Real.exp ((R q + 1 * S q) / lam) * ((Rx i q + 1 * Sx i q) / lam) * Real.exp ((R q + -1 * S q) / lam) +
        Real.exp ((R q + 1 * S q) / lam) * (Real.exp ((R q + -1 * S q) / lam) * ((Rx i q + -1 * Sx i q) / lam))) * Sx i q +
        Real.exp ((R q + 1 * S q) / lam) * Real.exp ((R q + -1 * S q) / lam) * Sxx i q := fun i => by
    rw [density_eq]
    exact (((hasPd_end 1 (hRx i) (hSx i)).mul (hasPd_end (-1) (hRx i) (hSx i))).mul (hSxx i)).pd_eq
  have hdt : pd tdir (density lam R S) = fun q =>
      Real.exp ((R q + 1 * S q) / lam) * ((Rt q + 1 * St q) / lam) * Real.exp ((R q + -1 * S q) / lam) + Real.exp ((R q + 1 * S q) / lam) * (Real.exp ((R q + -1 * S q) / lam) * ((Rt q + -1 * St q) / lam)) := by
    rw [density_eq]
    exact ((hasPd_end 1 hRt hSt).mul (hasPd_end (-1) hRt hSt)).pd_eq
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [heatB, slap, endB_eq, (hasPd_end 1 hRt hSt).pd_eq, h2, Fin.sum_univ_three]
    have := hE 1
    field_simp
  · simp only [heatF, slap, endF_eq, (hasPd_end (-1) hRt hSt).pd_eq, h2, Fin.sum_univ_three]
    have := hE (-1)
    field_simp
    ring
  · simp only [continuity, hSx', hdx, hdt, Fin.sum_univ_three]
    rw [density_eq]
    field_simp
    ring
  · simp only [bohm]
    rw [show Real.sqrt (density lam R S p) = Real.exp ((R p + 0 * S p) / lam) from
      congrFun (sqrt_density lam R S) p]
    simp only [sqrt_density, slap, h2, Fin.sum_univ_three]
    have := hE 0
    field_simp
    ring

/-- The partial derivative of the wavefunction, `ψ (a + i b)/λ`. -/
theorem hasPd_psi {v : Spacetime} {a b : Spacetime → ℝ} (hR : HasPd v R a) (hS : HasPd v S b) :
    HasPd v (psi lam R S) (fun p => psi lam R S p * (((a p : ℂ) + I * b p) / lam)) := by
  have he : HasPd v (fun p => ((R p : ℂ) + I * S p) / lam) (fun p => ((a p : ℂ) + I * b p) / lam) :=
    ((hR.ofReal.add (hS.ofReal.const_mul I)).const_mul (1 / (lam : ℂ))).congr (fun p => by ring)
      fun p => by ring
  exact he.cexp

/-- `theorem.schrodinger`: Schrödinger's residual is `ψ` times Hamilton–Jacobi's residual with `+(V + Q)`, negated, plus `iλ/(2n)` times continuity's. -/
theorem schrodinger_eq (hl : lam ≠ 0) (hRt : HasPd tdir R Rt) (hSt : HasPd tdir S St)
    (hRx : ∀ i, HasPd (sdir i) R (Rx i)) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hRxx : ∀ i, HasPd (sdir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (sdir i) (Sx i) (Sxx i)) (p : Spacetime) :
    schrodinger lam R S V p = psi lam R S p * (-(hamiltonJacobi lam R S V 1 p : ℂ) +
      I * ((lam / (2 * density lam R S p) * continuity lam R S p : ℝ) : ℂ)) := by
  obtain ⟨-, -, hC, hQ⟩ := heat_continuity_bohm_eq (V := V) hl hRt hSt hRx hSx hRxx hSxx p
  have hd : density lam R S p ≠ 0 := mul_ne_zero (Real.exp_pos _).ne' (Real.exp_pos _).ne'
  have hc : lam / (2 * density lam R S p) * continuity lam R S p =
      Rt p + ∑ i, (Rx i p * Sx i p + lam / 2 * Sxx i p) := by
    rw [hC]
    field_simp
  have hSx' : ∀ i, pd (sdir i) S = Sx i := fun i => (hSx i).pd_eq
  have h2 : ∀ i, pd (sdir i) (pd (sdir i) (psi lam R S)) = fun p =>
      psi lam R S p * (((Rx i p : ℂ) + I * Sx i p) / lam) * (((Rx i p : ℂ) + I * Sx i p) / lam) +
        psi lam R S p * (((Rxx i p : ℂ) + I * Sxx i p) / lam) := fun i => by
    rw [(hasPd_psi (hRx i) (hSx i)).pd_eq]
    have he : HasPd (sdir i) (fun p => ((Rx i p : ℂ) + I * Sx i p) / lam)
        (fun p => ((Rxx i p : ℂ) + I * Sxx i p) / lam) :=
      (((hRxx i).ofReal.add ((hSxx i).ofReal.const_mul I)).const_mul (1 / (lam : ℂ))).congr
        (fun p => by ring) fun p => by ring
    exact ((hasPd_psi (hRx i) (hSx i)).mul he).pd_eq
  rw [hc, hamiltonJacobi, hQ, hSt.pd_eq]
  simp only [schrodinger, slap, (hasPd_psi hRt hSt).pd_eq, h2, hSx', Fin.sum_univ_three]
  have hl' : (lam : ℂ) ≠ 0 := by exact_mod_cast hl
  push_cast
  field_simp
  ring_nf
  simp only [I_sq]
  ring

/-- `theorem.schrodinger`: Schrödinger's equation holds if and only if continuity and Hamilton–Jacobi with `+(V + Q)` do. -/
theorem schrodinger_eq_zero_iff (hl : lam ≠ 0) (hRt : HasPd tdir R Rt) (hSt : HasPd tdir S St)
    (hRx : ∀ i, HasPd (sdir i) R (Rx i)) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hRxx : ∀ i, HasPd (sdir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (sdir i) (Sx i) (Sxx i)) (p : Spacetime) :
    schrodinger lam R S V p = 0 ↔ (continuity lam R S p = 0 ∧ hamiltonJacobi lam R S V 1 p = 0) := by
  have hψ : psi lam R S p ≠ 0 := Complex.exp_ne_zero _
  rw [schrodinger_eq hl hRt hSt hRx hSx hRxx hSxx p, mul_eq_zero, or_iff_right hψ]
  have hd : density lam R S p ≠ 0 := mul_ne_zero (Real.exp_pos _).ne' (Real.exp_pos _).ne'
  have hk : lam / (2 * density lam R S p) ≠ 0 := div_ne_zero hl (mul_ne_zero two_ne_zero hd)
  rw [Complex.ext_iff]
  simp only [Complex.add_re, Complex.neg_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
    Complex.ofReal_im, Complex.zero_re, Complex.add_im, Complex.neg_im, Complex.mul_im, Complex.zero_im]
  constructor
  · rintro ⟨h1, h2⟩
    have h2' : lam / (2 * density lam R S p) * continuity lam R S p = 0 := by linarith
    exact ⟨(mul_eq_zero.mp h2').resolve_left hk, by linarith⟩
  · rintro ⟨h1, h2⟩
    rw [h1, h2]
    constructor <;> ring

end Fields

section Continuation

/-- `theorem.schrodinger`: at `t = -iτ` a solution of Schrödinger's equation, `iλ ∂_t Φ = HΦ`, obeys the forward heat equation, `λ ∂_τ φ = -HΦ`, for `φ(τ) = Φ(-iτ)`. -/
theorem forward_heat_of_schrodinger {lam : ℝ} {Φ : ℂ → ℂ} {Φ' h : ℂ} {τ : ℝ} (hΦ : HasDerivAt Φ Φ' (-I * τ))
    (hS : I * lam * Φ' = h) :
    HasDerivAt (fun s : ℝ => Φ (-I * s)) (-I * Φ') τ ∧ lam * (-I * Φ') = -h := by
  refine ⟨?_, by rw [← hS]; ring⟩
  have h1 : HasDerivAt (fun z : ℂ => Φ (-I * z)) (Φ' * (-I * 1)) (τ : ℂ) :=
    hΦ.comp (τ : ℂ) ((hasDerivAt_id (τ : ℂ)).const_mul (-I))
  have h2 := h1.comp_ofReal (z := τ)
  simpa [mul_comm] using h2

/-- `theorem.schrodinger`: and the conjugate's continuation, `-iλ ∂_t Ψ = HΨ`, obeys the backward heat equation, `-λ ∂_τ φ = -HΨ`, for `φ(τ) = Ψ(-iτ)`. -/
theorem backward_heat_of_conj_schrodinger {lam : ℝ} {Ψ : ℂ → ℂ} {Ψ' h : ℂ} {τ : ℝ} (hΨ : HasDerivAt Ψ Ψ' (-I * τ))
    (hS : -I * lam * Ψ' = h) :
    HasDerivAt (fun s : ℝ => Ψ (-I * s)) (-I * Ψ') τ ∧ -lam * (-I * Ψ') = -h := by
  refine ⟨?_, by rw [← hS]; ring⟩
  have h1 : HasDerivAt (fun z : ℂ => Ψ (-I * z)) (Ψ' * (-I * 1)) (τ : ℂ) :=
    hΨ.comp (τ : ℂ) ((hasDerivAt_id (τ : ℂ)).const_mul (-I))
  have h2 := h1.comp_ofReal (z := τ)
  simpa [mul_comm] using h2

end Continuation

end NestedFlow.Continuation
