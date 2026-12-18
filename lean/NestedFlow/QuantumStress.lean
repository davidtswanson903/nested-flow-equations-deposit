import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring

/-!
# The closed stress

For a density `n > 0` on space whose partial derivatives are given to third order, the second ones symmetric, the
closed stress `τ_c = (λ²/4)(∇n ∇n/n - I ∇²n)` has divergence `n ∇Q`, with Bohm's `Q = -(λ²/2) ∇²√n/√n`; so the force
it exerts per unit density is the gradient `-∇Q`. Its Hessian form `-(λ²/4) n ∇∇ln n` has the same divergence where
the third partial derivatives are symmetric too. The osmotic velocity `(λ/2) ∇ln n` is curl-free
(`theorem.schrodinger`).
-/

namespace NestedFlow.QuantumStress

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

/-- The quotient rule, where the denominator never vanishes. -/
theorem div (hf : HasPd v f a) (hg : HasPd v g b) (hg0 : ∀ x, g x ≠ 0) :
    HasPd v (fun x => f x / g x) (fun x => (a x * g x - f x * b x) / g x ^ 2) := fun x => by
  convert (hf x).div (hg x) (by simpa using hg0 x) using 1
  simp

/-- The partial derivative of a finite sum is the sum of the partial derivatives. -/
theorem sum {ι : Type*} (s : Finset ι) {F A : ι → E → 𝔸} (h : ∀ i ∈ s, HasPd v (F i) (A i)) :
    HasPd v (fun x => ∑ i ∈ s, F i x) (fun x => ∑ i ∈ s, A i x) := fun x => by
  have := HasDerivAt.sum (u := s) (A := fun i t => F i (x + t • v)) fun i hi => h i hi x
  convert this using 1
  funext t
  simp [Finset.sum_apply]

end HasPd

end

section Real

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {v : E} {f a : E → ℝ}

/-- The chain rule through the square root, where the field never vanishes. -/
theorem HasPd.sqrt (hf : HasPd v f a) (h0 : ∀ x, f x ≠ 0) :
    HasPd v (fun x => Real.sqrt (f x)) (fun x => a x / (2 * Real.sqrt (f x))) := fun x => by
  convert (hf x).sqrt (by simpa using h0 x) using 1
  simp

/-- The chain rule through the logarithm, where the field never vanishes. -/
theorem HasPd.log (hf : HasPd v f a) (h0 : ∀ x, f x ≠ 0) :
    HasPd v (fun x => Real.log (f x)) (fun x => a x / f x) := fun x => by
  convert (hf x).log (by simpa using h0 x) using 1
  simp

end Real

open scoped BigOperators
open Matrix

/-- The unit vector along axis `i` of space. -/
def ax (i : Fin 3) : Fin 3 → ℝ := Pi.single i 1

/-- Kronecker's delta. -/
def kd (i j : Fin 3) : ℝ := if i = j then 1 else 0

/-- The Laplacian, `∑ₖ ∂ₖ∂ₖ f`. -/
noncomputable def lap (f : (Fin 3 → ℝ) → ℝ) (x : Fin 3 → ℝ) : ℝ := ∑ k, pd (ax k) (pd (ax k) f) x

/-- The closed stress, `τ_c = (λ²/4)(∇n ∇n/n - I ∇²n)`. -/
noncomputable def closedStress (lam : ℝ) (n : (Fin 3 → ℝ) → ℝ) (i j : Fin 3) (x : Fin 3 → ℝ) : ℝ :=
  lam ^ 2 / 4 * (pd (ax i) n x * pd (ax j) n x / n x - kd i j * lap n x)

/-- Bohm's potential, `Q = -(λ²/2) ∇²√n/√n`. -/
noncomputable def bohmQ (lam : ℝ) (n : (Fin 3 → ℝ) → ℝ) (x : Fin 3 → ℝ) : ℝ :=
  -(lam ^ 2 / 2) * lap (fun y => Real.sqrt (n y)) x / Real.sqrt (n x)

/-- The closed stress's Hessian form, `-(λ²/4) n ∂ᵢ∂ⱼ ln n`. -/
noncomputable def hessianStress (lam : ℝ) (n : (Fin 3 → ℝ) → ℝ) (i j : Fin 3) (x : Fin 3 → ℝ) : ℝ :=
  -(lam ^ 2 / 4) * n x * pd (ax j) (pd (ax i) fun y => Real.log (n y)) x

/-- The osmotic velocity, `(λ/2) ∇ln n`. -/
noncomputable def osmotic (lam : ℝ) (n : (Fin 3 → ℝ) → ℝ) (k : Fin 3) (x : Fin 3 → ℝ) : ℝ :=
  lam / 2 * pd (ax k) (fun y => Real.log (n y)) x

section Fields

variable {lam : ℝ} {n : (Fin 3 → ℝ) → ℝ} {g : Fin 3 → (Fin 3 → ℝ) → ℝ}
  {H : Fin 3 → Fin 3 → (Fin 3 → ℝ) → ℝ} {T : Fin 3 → Fin 3 → Fin 3 → (Fin 3 → ℝ) → ℝ}

/-- The closed stress in terms of the density's first and second partial derivatives. -/
theorem closedStress_eq (hn : ∀ i, HasPd (ax i) n (g i)) (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (i j : Fin 3) :
    closedStress lam n i j = fun y => lam ^ 2 / 4 * (g i y * g j y / n y - kd i j * ∑ k, H k k y) := by
  have h1 : ∀ k, pd (ax k) n = g k := fun k => (hn k).pd_eq
  have h2 : ∀ i j, pd (ax j) (g i) = H i j := fun i j => (hg i j).pd_eq
  funext y
  simp only [closedStress, lap, h1, h2]

/-- The partial derivative of the closed stress's components, in terms of the density's partial derivatives to third order. -/
theorem hasPd_closedStress (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (hH : ∀ i j k, HasPd (ax k) (H i j) (T i j k)) (i j : Fin 3) :
    HasPd (ax j) (fun y => lam ^ 2 / 4 * (g i y * g j y / n y - kd i j * ∑ k, H k k y))
      (fun y => lam ^ 2 / 4 * (((H i j y * g j y + g i y * H j j y) * n y - g i y * g j y * g j y) / n y ^ 2 -
        kd i j * ∑ k, T k k j y)) :=
  ((((hg i j).mul (hg j j)).div (hn j) fun y => (hpos y).ne').sub
    ((HasPd.sum Finset.univ fun k _ => hH k k j).const_mul (kd i j))).const_mul (lam ^ 2 / 4)

/-- Bohm's potential in terms of the density's first and second partial derivatives, where `n > 0`. -/
theorem bohmQ_eq (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i)) (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) :
    bohmQ lam n = fun y =>
      -(lam ^ 2 / 4) * ((∑ k, H k k y) / n y - (∑ k, g k y * g k y) / (2 * (n y * n y))) := by
  have hsq : ∀ k, HasPd (ax k) (fun y => Real.sqrt (n y)) (fun y => g k y / (2 * Real.sqrt (n y))) :=
    fun k => (hn k).sqrt fun y => (hpos y).ne'
  have hsq2 : ∀ k, HasPd (ax k) (fun y => g k y / (2 * Real.sqrt (n y)))
      (fun y => (H k k y * (2 * Real.sqrt (n y)) - g k y * (2 * (g k y / (2 * Real.sqrt (n y))))) /
        (2 * Real.sqrt (n y)) ^ 2) :=
    fun k => (hg k k).div ((hsq k).const_mul 2) fun y => by
      have := Real.sqrt_pos.mpr (hpos y)
      positivity
  have h1 : ∀ k, pd (ax k) (fun y => Real.sqrt (n y)) = fun y => g k y / (2 * Real.sqrt (n y)) :=
    fun k => (hsq k).pd_eq
  have h2 : ∀ k, pd (ax k) (fun y => g k y / (2 * Real.sqrt (n y))) =
      fun y => (H k k y * (2 * Real.sqrt (n y)) - g k y * (2 * (g k y / (2 * Real.sqrt (n y))))) /
        (2 * Real.sqrt (n y)) ^ 2 := fun k => (hsq2 k).pd_eq
  funext y
  simp only [bohmQ, lap, h1, h2, Fin.sum_univ_three]
  have hs0 : 0 < Real.sqrt (n y) := Real.sqrt_pos.mpr (hpos y)
  have hn' : n y = Real.sqrt (n y) ^ 2 := (Real.sq_sqrt (hpos y).le).symm
  generalize Real.sqrt (n y) = s at hs0 hn' ⊢
  rw [hn']
  field_simp
  ring

/-- The partial derivative of Bohm's potential, in terms of the density's partial derivatives to third order. -/
theorem hasPd_bohmQ (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (hH : ∀ i j k, HasPd (ax k) (H i j) (T i j k)) (i : Fin 3) :
    HasPd (ax i) (fun y => -(lam ^ 2 / 4) * ((∑ k, H k k y) / n y - (∑ k, g k y * g k y) / (2 * (n y * n y))))
      (fun y => -(lam ^ 2 / 4) * (((∑ k, T k k i y) * n y - (∑ k, H k k y) * g i y) / n y ^ 2 -
        ((∑ k, (H k i y * g k y + g k y * H k i y)) * (2 * (n y * n y)) -
          (∑ k, g k y * g k y) * (2 * (g i y * n y + n y * g i y))) / (2 * (n y * n y)) ^ 2)) :=
  (((HasPd.sum Finset.univ fun k _ => hH k k i).div (hn i) fun y => (hpos y).ne').sub
    ((HasPd.sum Finset.univ fun k _ => (hg k i).mul (hg k i)).div (((hn i).mul (hn i)).const_mul 2)
      fun y => by have := hpos y; positivity)).const_mul (-(lam ^ 2 / 4))

/-- `theorem.schrodinger`: the closed stress's divergence is `n ∇Q`, with Bohm's `Q = -(λ²/2) ∇²√n/√n`, wherever `n > 0`, for a density whose second partial derivatives are symmetric. -/
theorem closedStress_divergence (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (hH : ∀ i j k, HasPd (ax k) (H i j) (T i j k))
    (hsym : ∀ i j x, H i j x = H j i x) (i : Fin 3) (x : Fin 3 → ℝ) :
    ∑ j, pd (ax j) (closedStress lam n i j) x = n x * pd (ax i) (bohmQ lam n) x := by
  have hS : ∀ j, pd (ax j) (closedStress lam n i j) =
      fun y => lam ^ 2 / 4 * (((H i j y * g j y + g i y * H j j y) * n y - g i y * g j y * g j y) / n y ^ 2 -
        kd i j * ∑ k, T k k j y) := fun j => by
    rw [closedStress_eq hn hg]
    exact (hasPd_closedStress (lam := lam) hpos hn hg hH i j).pd_eq
  have hQ : pd (ax i) (bohmQ lam n) =
      fun y => -(lam ^ 2 / 4) * (((∑ k, T k k i y) * n y - (∑ k, H k k y) * g i y) / n y ^ 2 -
        ((∑ k, (H k i y * g k y + g k y * H k i y)) * (2 * (n y * n y)) -
          (∑ k, g k y * g k y) * (2 * (g i y * n y + n y * g i y))) / (2 * (n y * n y)) ^ 2) := by
    rw [bohmQ_eq hpos hn hg]
    exact (hasPd_bohmQ (lam := lam) hpos hn hg hH i).pd_eq
  rw [hQ]
  simp only [hS, Fin.sum_univ_three, kd]
  have hx := (hpos x).ne'
  fin_cases i <;> simp <;> simp only [hsym 1 0 x, hsym 2 0 x, hsym 2 1 x] <;> field_simp <;> ring

/-- `theorem.schrodinger`: so the closed force per unit density is the gradient `-∇Q`, `-(∇·τ_c)/n = -∇Q`. -/
theorem closedStress_force_eq_neg_grad (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (hH : ∀ i j k, HasPd (ax k) (H i j) (T i j k))
    (hsym : ∀ i j x, H i j x = H j i x) (i : Fin 3) (x : Fin 3 → ℝ) :
    -(∑ j, pd (ax j) (closedStress lam n i j) x) / n x = -pd (ax i) (bohmQ lam n) x := by
  rw [closedStress_divergence hpos hn hg hH hsym i x]
  field_simp [(hpos x).ne']

/-- The Hessian form in terms of the density's first and second partial derivatives, where `n > 0`. -/
theorem hessianStress_eq (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (i j : Fin 3) :
    hessianStress lam n i j = fun y => -(lam ^ 2 / 4) * (H i j y - g i y * g j y / n y) := by
  have h1 : ∀ i, pd (ax i) (fun y => Real.log (n y)) = fun y => g i y / n y :=
    fun i => ((hn i).log fun y => (hpos y).ne').pd_eq
  have h2 : pd (ax j) (fun y => g i y / n y) = fun y => (H i j y * n y - g i y * g j y) / n y ^ 2 :=
    ((hg i j).div (hn j) fun y => (hpos y).ne').pd_eq
  funext y
  simp only [hessianStress, h1, h2]
  have := (hpos y).ne'
  field_simp

/-- `theorem.schrodinger`: the closed stress's Hessian form `-(λ²/4) n ∇∇ln n` has the same divergence `n ∇Q`, for a
density whose second and third partial derivatives are symmetric. -/
theorem hessianStress_divergence (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (hH : ∀ i j k, HasPd (ax k) (H i j) (T i j k))
    (hsym : ∀ i j x, H i j x = H j i x) (hT : ∀ i j k x, T i j k x = T i k j x) (i : Fin 3)
    (x : Fin 3 → ℝ) :
    ∑ j, pd (ax j) (hessianStress lam n i j) x = n x * pd (ax i) (bohmQ lam n) x := by
  have hT12 : ∀ a b c, T a b c x = T b a c x := fun a b c => by
    have hab : H a b = H b a := funext (hsym a b)
    have h1 := hH b a c x
    rw [← hab] at h1
    exact (hH a b c x).unique h1
  have key : ∀ j, T i j j x = T j j i x := fun j => by rw [hT12 i j j, hT j i j]
  have hD : ∀ j, HasPd (ax j) (fun y => -(lam ^ 2 / 4) * (H i j y - g i y * g j y / n y))
      (fun y => -(lam ^ 2 / 4) * (T i j j y - ((H i j y * g j y + g i y * H j j y) * n y -
        g i y * g j y * g j y) / n y ^ 2)) :=
    fun j => ((hH i j j).sub (((hg i j).mul (hg j j)).div (hn j) fun y => (hpos y).ne')).const_mul _
  have hS : ∀ j, pd (ax j) (hessianStress lam n i j) =
      fun y => -(lam ^ 2 / 4) * (T i j j y - ((H i j y * g j y + g i y * H j j y) * n y -
        g i y * g j y * g j y) / n y ^ 2) := fun j => by
    rw [hessianStress_eq hpos hn hg]
    exact (hD j).pd_eq
  rw [← closedStress_divergence hpos hn hg hH hsym i x]
  have hS' : ∀ j, pd (ax j) (closedStress lam n i j) =
      fun y => lam ^ 2 / 4 * (((H i j y * g j y + g i y * H j j y) * n y - g i y * g j y * g j y) / n y ^ 2 -
        kd i j * ∑ k, T k k j y) := fun j => by
    rw [closedStress_eq hn hg]
    exact (hasPd_closedStress (lam := lam) hpos hn hg hH i j).pd_eq
  simp only [hS, hS']
  rw [show ∑ j, -(lam ^ 2 / 4) * (T i j j x - ((H i j x * g j x + g i x * H j j x) * n x -
        g i x * g j x * g j x) / n x ^ 2) =
      ∑ j, -(lam ^ 2 / 4) * (T j j i x - ((H i j x * g j x + g i x * H j j x) * n x -
        g i x * g j x * g j x) / n x ^ 2) from Finset.sum_congr rfl fun j _ => by rw [key j]]
  simp only [Fin.sum_univ_three, kd]
  have hx := (hpos x).ne'
  fin_cases i <;> simp <;> field_simp <;> ring

/-- `theorem.schrodinger`: the osmotic velocity `(λ/2) ∇ln n` is curl-free, `∂ⱼ uₖ = ∂ₖ uⱼ`, for a density whose second partial derivatives are symmetric. -/
theorem pd_osmotic_comm (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (ax i) n (g i))
    (hg : ∀ i j, HasPd (ax j) (g i) (H i j)) (hsym : ∀ i j x, H i j x = H j i x) (j k : Fin 3)
    (x : Fin 3 → ℝ) :
    pd (ax j) (osmotic lam n k) x = pd (ax k) (osmotic lam n j) x := by
  have h1 : ∀ i, osmotic lam n i = fun y => lam / 2 * (g i y / n y) := fun i => by
    funext y
    simp only [osmotic, ((hn i).log fun y => (hpos y).ne').pd_eq]
  have h2 : ∀ a b, pd (ax a) (fun y => lam / 2 * (g b y / n y)) =
      fun y => lam / 2 * ((H b a y * n y - g b y * g a y) / n y ^ 2) := fun a b =>
    (((hg b a).div (hn a) fun y => (hpos y).ne').const_mul _).pd_eq
  simp only [h1, h2]
  rw [hsym k j x]
  ring

end Fields

end NestedFlow.QuantumStress
