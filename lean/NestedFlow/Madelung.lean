import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
# Madelung's polar form

With `n > 0`, `ψ = √n e^{iθ}` is `e^{(R+iS)/λ}` with `R = (λ/2) ln n` and `S = λθ`, and its density is `n`.
Hamilton–Jacobi with a potential `Φ` gives Euler, `∂_t v + v·∇v = -∇Φ` for `v = ∇S`, where the mixed derivatives
commute. Conversely, where Euler holds everywhere, Hamilton–Jacobi's residual has no gradient and is a function of
time alone; and re-choosing the phase by a function of time, `S → S - F(t)`, leaves the density and the velocity as
they are and lowers that residual by `F'`, so where continuity holds and the residual is `F'`, the re-chosen `ψ`
obeys Schrödinger's equation (`theorem.schrodinger`).
-/

namespace NestedFlow.Madelung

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

/-- A constant has partial derivative zero. -/
theorem const (c : 𝔸) : HasPd v (fun _ => c) (fun _ => (0 : 𝔸)) := fun _ => hasDerivAt_const _ _

/-- The partial derivative of a sum is the sum of the partial derivatives. -/
theorem add (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x + g x) (fun x => a x + b x) :=
  fun x => (hf x).add (hg x)

/-- The partial derivative of a difference is the difference of the partial derivatives. -/
theorem sub (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x - g x) (fun x => a x - b x) :=
  fun x => (hf x).sub (hg x)

/-- The product rule. -/
theorem mul (hf : HasPd v f a) (hg : HasPd v g b) :
    HasPd v (fun x => f x * g x) (fun x => a x * g x + f x * b x) := fun x => by
  convert (hf x).mul (hg x) using 1
  simp

/-- The partial derivative of a constant multiple is that multiple of the partial derivative. -/
theorem const_mul (c : 𝔸) (hf : HasPd v f a) : HasPd v (fun x => c * f x) (fun x => c * a x) :=
  fun x => (hf x).const_mul c

/-- The partial derivative of a finite sum is the sum of the partial derivatives. -/
theorem sum {ι : Type*} (s : Finset ι) {F A : ι → E → 𝔸} (h : ∀ i ∈ s, HasPd v (F i) (A i)) :
    HasPd v (fun x => ∑ i ∈ s, F i x) (fun x => ∑ i ∈ s, A i x) := fun x => by
  have := HasDerivAt.sum (u := s) (A := fun i t => F i (x + t • v)) fun i hi => h i hi x
  convert this using 1
  funext t
  simp [Finset.sum_apply]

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

/-- `theorem.schrodinger`: with `n > 0`, `ψ = √n e^{iθ}` is `e^{(R + iS)/λ}` with `R = (λ/2) ln n` and `S = λθ`, and its density, the product of the ends, is `n`. -/
theorem psi_polar {lam : ℝ} (hl : lam ≠ 0) {n θ : Spacetime → ℝ} (hn : ∀ p, 0 < n p) (p : Spacetime) :
    psi lam (fun q => lam / 2 * Real.log (n q)) (fun q => lam * θ q) p =
        (Real.sqrt (n p) : ℂ) * Complex.exp (I * θ p) ∧
      density lam (fun q => lam / 2 * Real.log (n q)) (fun q => lam * θ q) p = n p := by
  have hl' : (lam : ℂ) ≠ 0 := by exact_mod_cast hl
  have h2 : Real.exp (Real.log (n p) / 2) = Real.sqrt (n p) := by
    rw [← Real.log_sqrt (hn p).le, Real.exp_log (Real.sqrt_pos.mpr (hn p))]
  constructor
  · simp only [psi]
    have h1 : (((lam / 2 * Real.log (n p) : ℝ) : ℂ) + I * ((lam * θ p : ℝ) : ℂ)) / lam =
        ((Real.log (n p) / 2 : ℝ) : ℂ) + I * θ p := by
      push_cast
      field_simp
    rw [h1, Complex.exp_add, ← Complex.ofReal_exp, h2]
  · simp only [density, endB, endF]
    rw [← Real.exp_add, show (lam / 2 * Real.log (n p) + lam * θ p) / lam +
      (lam / 2 * Real.log (n p) - lam * θ p) / lam = Real.log (n p) by field_simp; ring,
      Real.exp_log (hn p)]

section Constancy

/-- A field whose partial derivative along `v` vanishes everywhere is constant along `v`. -/
theorem const_along {f : Spacetime → ℝ} {v : Spacetime} (h : HasPd v f fun _ => 0) (x : Spacetime) (s : ℝ) :
    f (x + s • v) = f x := by
  have hg : ∀ σ : ℝ, HasDerivAt (fun σ => f (x + σ • v)) 0 σ := fun σ => by
    have hψ : HasDerivAt (fun τ : ℝ => τ - σ) 1 σ := (hasDerivAt_id' σ).sub_const σ
    have hφ : HasDerivAt (fun τ => f ((x + σ • v) + τ • v)) 0 (σ - σ) := by
      simpa using h (x + σ • v)
    have hc := HasDerivAt.comp (h₂ := fun τ => f ((x + σ • v) + τ • v)) (h := fun τ : ℝ => τ - σ) σ hφ hψ
    convert hc using 1
    · funext τ
      simp only [Function.comp]
      congr 1
      rw [sub_smul]
      abel
    · simp
  have := is_const_of_deriv_eq_zero (fun σ => (hg σ).differentiableAt) (fun σ => (hg σ).deriv) s 0
  simpa using this

/-- A field whose partial derivatives along the three space axes vanish everywhere depends on time alone. -/
theorem const_in_space {f : Spacetime → ℝ} (h : ∀ i, HasPd (sdir i) f fun _ => 0) (t : ℝ) (x y : Fin 3 → ℝ) :
    f (t, x) = f (t, y) := by
  have e : ((t, y) : Spacetime) =
      (t, x) + (y 0 - x 0) • sdir 0 + (y 1 - x 1) • sdir 1 + (y 2 - x 2) • sdir 2 := by
    refine Prod.ext ?_ ?_
    · simp [sdir]
    · funext j
      fin_cases j <;> simp [sdir]
  rw [e, const_along (h 2), const_along (h 1), const_along (h 0)]

end Constancy

section Euler

variable {S St Φ : Spacetime → ℝ} {Sx Sxt Φx : Fin 3 → Spacetime → ℝ} {Sh : Fin 3 → Fin 3 → Spacetime → ℝ}

/-- Euler's residual for the velocity `v = ∇S` with the potential's gradient `Φx`: `∂_t vᵢ + ∑ⱼ vⱼ ∂ⱼ vᵢ + ∂ᵢΦ`. -/
noncomputable def eulerRes (S : Spacetime → ℝ) (Φx : Fin 3 → Spacetime → ℝ) (i : Fin 3) (p : Spacetime) : ℝ :=
  pd tdir (pd (sdir i) S) p + ∑ j, pd (sdir j) S p * pd (sdir j) (pd (sdir i) S) p + Φx i p

/-- Hamilton–Jacobi's residual `∂_t S + |∇S|²/2 + Φ` has the gradient `∂ᵢ∂_t S + ∑ⱼ ∂ⱼS ∂ᵢ∂ⱼS + ∂ᵢΦ`. -/
theorem hasPd_hamiltonJacobi_residual (hSti : ∀ i, HasPd (sdir i) St (Sxt i)) (hSh : ∀ i j, HasPd (sdir i) (Sx j) (Sh i j))
    (hΦ : ∀ i, HasPd (sdir i) Φ (Φx i)) (i : Fin 3) :
    HasPd (sdir i) (fun p => St p + (∑ j, Sx j p ^ 2) / 2 + Φ p)
      (fun p => Sxt i p + ∑ j, Sx j p * Sh i j p + Φx i p) := by
  have hs := HasPd.sum Finset.univ (fun j _ => (hSh i j).mul (hSh i j))
  refine (((hSti i).add (hs.const_mul (1 / 2))).add (hΦ i)).congr (fun p => ?_) (fun p => ?_)
  · simp only [sq]
    ring
  · simp only [Finset.mul_sum]
    have e : ∀ j, 1 / 2 * (Sh i j p * Sx j p + Sx j p * Sh i j p) = Sx j p * Sh i j p := fun j => by ring
    simp only [e]

/-- `theorem.schrodinger`: where Hamilton–Jacobi holds everywhere, `∂_t S + |∇S|²/2 + Φ = 0`, its gradient is Euler's equation for `v = ∇S`, `∂_t v + (v·∇) v = -∇Φ`, the mixed derivatives commuting. -/
theorem eulerRes_eq_zero_of_hamiltonJacobi (hSt : HasPd tdir S St) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hSti : ∀ i, HasPd (sdir i) St (Sxt i)) (hmix : ∀ i, HasPd tdir (Sx i) (Sxt i))
    (hSh : ∀ i j, HasPd (sdir i) (Sx j) (Sh i j)) (hsym : ∀ i j p, Sh i j p = Sh j i p)
    (hΦ : ∀ i, HasPd (sdir i) Φ (Φx i)) (hH : ∀ p, pd tdir S p + (∑ j, pd (sdir j) S p ^ 2) / 2 + Φ p = 0)
    (i : Fin 3) (p : Spacetime) : eulerRes S Φx i p = 0 := by
  have hSxe : ∀ j, pd (sdir j) S = Sx j := fun j => (hSx j).pd_eq
  have hShe : ∀ j k, pd (sdir j) (Sx k) = Sh j k := fun j k => (hSh j k).pd_eq
  have hmixe : ∀ k, pd tdir (Sx k) = Sxt k := fun k => (hmix k).pd_eq
  have hH' : ∀ p, St p + (∑ j, Sx j p ^ 2) / 2 + Φ p = 0 := fun p => by
    have := hH p
    simp only [hSt.pd_eq, hSxe] at this
    exact this
  have h0 : HasPd (sdir i) (fun p => St p + (∑ j, Sx j p ^ 2) / 2 + Φ p) fun _ => 0 :=
    (HasPd.const (0 : ℝ)).congr (fun p => (hH' p).symm) fun _ => rfl
  have e := congrFun ((hasPd_hamiltonJacobi_residual hSti hSh hΦ i).pd_eq.symm.trans h0.pd_eq) p
  simp only [eulerRes, hSxe, hShe, hmixe]
  have es : ∑ j, Sx j p * Sh j i p = ∑ j, Sx j p * Sh i j p :=
    Finset.sum_congr rfl fun j _ => by rw [hsym j i p]
  rw [es]
  exact e

/-- `theorem.schrodinger`: conversely, where Euler holds everywhere, Hamilton–Jacobi's residual `∂_t S + |∇S|²/2 + Φ` has no gradient, so it depends on time alone. -/
theorem hamiltonJacobi_const_of_eulerRes (hSt : HasPd tdir S St) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hSti : ∀ i, HasPd (sdir i) St (Sxt i)) (hmix : ∀ i, HasPd tdir (Sx i) (Sxt i))
    (hSh : ∀ i j, HasPd (sdir i) (Sx j) (Sh i j)) (hsym : ∀ i j p, Sh i j p = Sh j i p)
    (hΦ : ∀ i, HasPd (sdir i) Φ (Φx i)) (hE : ∀ i p, eulerRes S Φx i p = 0) (t : ℝ) (x y : Fin 3 → ℝ) :
    pd tdir S (t, x) + (∑ j, pd (sdir j) S (t, x) ^ 2) / 2 + Φ (t, x) =
      pd tdir S (t, y) + (∑ j, pd (sdir j) S (t, y) ^ 2) / 2 + Φ (t, y) := by
  have hSxe : ∀ j, pd (sdir j) S = Sx j := fun j => (hSx j).pd_eq
  have hShe : ∀ j k, pd (sdir j) (Sx k) = Sh j k := fun j k => (hSh j k).pd_eq
  have hmixe : ∀ k, pd tdir (Sx k) = Sxt k := fun k => (hmix k).pd_eq
  simp only [hSt.pd_eq, hSxe]
  refine const_in_space (fun i => (hasPd_hamiltonJacobi_residual hSti hSh hΦ i).congr (fun _ => rfl) fun p => ?_) t x y
  have := hE i p
  simp only [eulerRes, hSxe, hShe, hmixe] at this
  have es : ∑ j, Sx j p * Sh j i p = ∑ j, Sx j p * Sh i j p :=
    Finset.sum_congr rfl fun j _ => by rw [hsym j i p]
  rw [es] at this
  exact this

end Euler

section Equivalence

variable {lam : ℝ} {R S V Rt St : Spacetime → ℝ} {Rx Sx Rxx Sxt Φx : Fin 3 → Spacetime → ℝ}
  {Sh : Fin 3 → Fin 3 → Spacetime → ℝ}

/-- `theorem.schrodinger`: re-choosing the phase by a function of time, `S → S - F(t)`, leaves the density and the velocity as they are and lowers Hamilton–Jacobi's residual by `F'`: where continuity holds and the residual is `f(t) = F'(t)`, the re-chosen `ψ` obeys Schrödinger's equation everywhere. -/
theorem schrodinger_of_rephase (hl : lam ≠ 0) (hRt : HasPd tdir R Rt) (hSt : HasPd tdir S St)
    (hRx : ∀ i, HasPd (sdir i) R (Rx i)) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hRxx : ∀ i, HasPd (sdir i) (Rx i) (Rxx i)) (hSh : ∀ i j, HasPd (sdir i) (Sx j) (Sh i j))
    {F f : ℝ → ℝ} (hF : ∀ t, HasDerivAt F (f t) t) (hC : ∀ p, continuity lam R S p = 0)
    (hH : ∀ p, hamiltonJacobi lam R S V 1 p = f p.1) :
    (∀ p, schrodinger lam R (fun q => S q - F q.1) V p = 0) ∧
      density lam R (fun q => S q - F q.1) = density lam R S ∧
      ∀ i, pd (sdir i) (fun q => S q - F q.1) = pd (sdir i) S := by
  have hFt : HasPd tdir (fun q : Spacetime => F q.1) fun q => f q.1 := fun x => by
    have h1 : HasDerivAt (fun t : ℝ => x.1 + t) 1 0 := by
      simpa using (hasDerivAt_id' (0 : ℝ)).const_add x.1
    have h2 := (hF (x.1 + 0)).comp (0 : ℝ) h1
    have e : (fun t : ℝ => F ((x + t • tdir).1)) = F ∘ fun t => x.1 + t := by
      funext t
      simp [tdir]
    rw [e]
    simpa using h2
  have hFx : ∀ i, HasPd (sdir i) (fun q : Spacetime => F q.1) fun _ => 0 := fun i x => by
    have e : (fun t : ℝ => F ((x + t • sdir i).1)) = fun _ => F x.1 := by
      funext t
      simp [sdir]
    rw [e]
    exact hasDerivAt_const _ _
  have hSt' : HasPd tdir (fun q => S q - F q.1) fun q => St q - f q.1 := hSt.sub hFt
  have hSx' : ∀ i, HasPd (sdir i) (fun q => S q - F q.1) (Sx i) := fun i =>
    ((hSx i).sub (hFx i)).congr (fun _ => rfl) fun _ => sub_zero _
  have hdens : density lam R (fun q => S q - F q.1) = density lam R S := funext fun q => by
    simp only [density, endB, endF, ← Real.exp_add]
    congr 1
    ring
  have hpd : ∀ i, pd (sdir i) (fun q => S q - F q.1) = pd (sdir i) S := fun i => by
    rw [(hSx' i).pd_eq, (hSx i).pd_eq]
  have hbohm : bohm lam R (fun q => S q - F q.1) = bohm lam R S := funext fun q => by
    simp only [bohm, hdens]
  refine ⟨fun p => ?_, hdens, hpd⟩
  have hcont : continuity lam R (fun q => S q - F q.1) p = continuity lam R S p := by
    simp only [continuity, hdens, hpd]
  have hHJ : hamiltonJacobi lam R (fun q => S q - F q.1) V 1 p = hamiltonJacobi lam R S V 1 p - f p.1 := by
    simp only [hamiltonJacobi, hpd, hbohm, hSt'.pd_eq, hSt.pd_eq]
    ring
  rw [schrodinger_eq_zero_iff hl hRt hSt' hRx hSx' hRxx (fun i => hSh i i) p, hcont, hHJ, hH p, sub_self]
  exact ⟨hC p, rfl⟩

end Equivalence

end NestedFlow.Madelung
