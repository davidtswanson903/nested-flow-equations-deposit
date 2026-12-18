import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
# Two drifts

On spacetime in imaginary time, `ℝ × ℝ³`, take a density `n > 0` and a phase `S` whose partial derivatives are given,
the mixed ones equal. With the osmotic velocity `u = (λ/2) ∇ln n`, the current `v = ∇S` and the two drifts
`b± = v ± u`, each moved by `D± f = ∂_τ f + b±·∇f ± (λ/2) ∇²f`:

* the osmotic velocity's own terms are a gradient, `u·∇u + (λ/2) ∇²u = -∇Q` with Bohm's `Q = -(λ²/2) ∇²√n/√n`, and
  since `∇·τ_c = n ∇Q` this is the closed stress `τ_c`;
* half the sum of the drifts' accelerations less `∇V` is the gradient of Hamilton–Jacobi's residual with `-(V + Q)`,
  `∂_τ S + |∇S|²/2 - (V + Q)`. So the time-symmetric law `½(D₊b₊ + D₋b₋) = ∇V` holds exactly where that residual is
  constant in space, a function of time alone that a change of `S` by a function of time removes; with continuity,
  the two drifts then give the heat pair (`theorem.static_pair`).

The proofs take the partial derivatives through the rules of the calculus, each a rule of Mathlib's `HasDerivAt`
along a line: the osmotic velocity and Bohm's potential in the density's partial derivatives, then the first identity
by algebra, the mixed partial derivatives of the density equal; each drift's acceleration in the current's and the
osmotic velocity's partial derivatives, whose half sum over the two signs keeps `∂_τ v + v·∇v` and the osmotic terms
alone; and the second identity from the first, the mixed partial derivatives of the phase equal.
-/

namespace NestedFlow.TwoDrifts

/-- Spacetime in imaginary time: a time `τ` and a point of space. -/
abbrev Spacetime := ℝ × (Fin 3 → ℝ)

/-- The time direction. -/
def tdir : Spacetime := (1, 0)

/-- The direction of space axis `i`. -/
def sdir (i : Fin 3) : Spacetime := (0, Pi.single i 1)

/-- The partial derivative of `f` along `v` at `x`: the derivative of `t ↦ f (x + t v)` at `t = 0`. -/
noncomputable def pd (v : Spacetime) (f : Spacetime → ℝ) (x : Spacetime) : ℝ :=
  deriv (fun t : ℝ => f (x + t • v)) 0

/-- `f` has the partial derivative `a` along `v` at every point. -/
def HasPd (v : Spacetime) (f a : Spacetime → ℝ) : Prop :=
  ∀ x, HasDerivAt (fun t : ℝ => f (x + t • v)) (a x) 0

/-- The Laplacian in space, `∑ᵢ ∂ᵢ∂ᵢ f`. -/
noncomputable def slap (f : Spacetime → ℝ) (x : Spacetime) : ℝ :=
  ∑ i, pd (sdir i) (pd (sdir i) f) x

namespace HasPd

variable {v : Spacetime} {f g a b : Spacetime → ℝ}

/-- A partial derivative that is given is the partial derivative. -/
theorem pd_eq (h : HasPd v f a) : pd v f = a :=
  funext fun x => (h x).deriv

/-- A field with a partial derivative has its own `pd` as one. -/
theorem hasPd_pd (h : HasPd v f a) : HasPd v f (pd v f) := by
  rwa [h.pd_eq]

/-- A partial derivative may be written in any equal form. -/
theorem congr_deriv (h : HasPd v f a) (e : ∀ x, a x = b x) : HasPd v f b :=
  fun x => e x ▸ h x

/-- The partial derivative of a sum. -/
theorem add (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x + g x) (fun x => a x + b x) :=
  fun x => (hf x).add (hg x)

/-- The partial derivative of a difference. -/
theorem sub (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x - g x) (fun x => a x - b x) :=
  fun x => (hf x).sub (hg x)

/-- The partial derivative of a constant multiple. -/
theorem const_mul (c : ℝ) (hf : HasPd v f a) : HasPd v (fun x => c * f x) (fun x => c * a x) :=
  fun x => (hf x).const_mul c

/-- The product rule. -/
theorem mul (hf : HasPd v f a) (hg : HasPd v g b) :
    HasPd v (fun x => f x * g x) (fun x => a x * g x + f x * b x) := fun x => by
  convert (hf x).mul (hg x) using 1
  simp

/-- The quotient rule, where the denominator never vanishes. -/
theorem div (hf : HasPd v f a) (hg : HasPd v g b) (hg0 : ∀ x, g x ≠ 0) :
    HasPd v (fun x => f x / g x) (fun x => (a x * g x - f x * b x) / g x ^ 2) := fun x => by
  convert (hf x).div (hg x) (by simpa using hg0 x) using 1
  simp

/-- The partial derivative of a quotient by a constant. -/
theorem div_const (hf : HasPd v f a) (c : ℝ) : HasPd v (fun x => f x / c) (fun x => a x / c) :=
  fun x => (hf x).div_const c

/-- The partial derivative of a square. -/
theorem sq (hf : HasPd v f a) : HasPd v (fun x => f x ^ 2) (fun x => 2 * f x * a x) := fun x => by
  convert (hf x).fun_pow 2 using 1
  simp

/-- The chain rule through the square root, where the field never vanishes. -/
theorem sqrt (hf : HasPd v f a) (h0 : ∀ x, f x ≠ 0) :
    HasPd v (fun x => Real.sqrt (f x)) (fun x => a x / (2 * Real.sqrt (f x))) := fun x => by
  convert (hf x).sqrt (by simpa using h0 x) using 1
  simp

/-- The partial derivative of a finite sum. -/
theorem sum {ι : Type*} (s : Finset ι) {F A : ι → Spacetime → ℝ} (h : ∀ i ∈ s, HasPd v (F i) (A i)) :
    HasPd v (fun x => ∑ i ∈ s, F i x) (fun x => ∑ i ∈ s, A i x) :=
  fun x => HasDerivAt.fun_sum (A := fun i t => F i (x + t • v)) fun i hi => h i hi x

end HasPd

section Fields

variable (lam : ℝ) (n S V : Spacetime → ℝ)

/-- The osmotic velocity `u = (λ/2) ∇ln n`, its component `k`: `(λ/2) ∂ₖn / n`. -/
noncomputable def osmotic (k : Fin 3) (x : Spacetime) : ℝ :=
  lam / 2 * pd (sdir k) n x / n x

/-- The current `v = ∇S`, its component `k`. -/
noncomputable def current (k : Fin 3) (x : Spacetime) : ℝ :=
  pd (sdir k) S x

/-- The drift `b = v + σ u`: the forward drift at `σ = 1`, the backward at `σ = -1`. -/
noncomputable def drift (σ : ℝ) (k : Fin 3) (x : Spacetime) : ℝ :=
  current S k x + σ * osmotic lam n k x

/-- The drift's acceleration `D b`, with `D f = ∂_τ f + b·∇f + σ (λ/2) ∇²f`, its component `k`. -/
noncomputable def acceleration (σ : ℝ) (k : Fin 3) (x : Spacetime) : ℝ :=
  pd tdir (drift lam n S σ k) x + ∑ j, drift lam n S σ j x * pd (sdir j) (drift lam n S σ k) x +
    σ * (lam / 2) * slap (drift lam n S σ k) x

/-- Bohm's potential of the density, `Q = -(λ²/2) ∇²√n/√n`. -/
noncomputable def bohm (x : Spacetime) : ℝ :=
  -(lam ^ 2 / 2) * slap (fun y => Real.sqrt (n y)) x / Real.sqrt (n x)

/-- Hamilton–Jacobi's residual with the potential `-(V + Q)`: `∂_τ S + |∇S|²/2 - (V + Q)`. -/
noncomputable def hamiltonJacobi (x : Spacetime) : ℝ :=
  pd tdir S x + (∑ i, pd (sdir i) S x ^ 2) / 2 - (V x + bohm lam n x)

end Fields

section Identities

variable {lam : ℝ} {n S V nt St : Spacetime → ℝ} {nx nxt Sx Stx Sxt Vx : Fin 3 → Spacetime → ℝ}
  {nxx Sxx : Fin 3 → Fin 3 → Spacetime → ℝ} {nxxx Sxxx : Fin 3 → Fin 3 → Fin 3 → Spacetime → ℝ}

/-- The osmotic velocity in the density's first partial derivatives, `uₖ = (λ/2) ∂ₖn / n`. -/
theorem osmotic_eq (h1 : ∀ i, HasPd (sdir i) n (nx i)) (k : Fin 3) :
    osmotic lam n k = fun y => lam / 2 * nx k y / n y := by
  funext y
  simp only [osmotic, (h1 k).pd_eq]

/-- The osmotic velocity's partial derivative in space, `∂ⱼuₖ = (λ/2)(∂ₖ∂ⱼn/n - ∂ₖn ∂ⱼn/n²)`. -/
theorem hasPd_osmotic (hn : ∀ x, 0 < n x) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) (k j : Fin 3) :
    HasPd (sdir j) (osmotic lam n k) (fun y => lam / 2 * (nxx k j y / n y - nx k y * nx j y / n y ^ 2)) := by
  rw [osmotic_eq h1]
  refine (((h2 k j).const_mul (lam / 2)).div (h1 j) fun y => (hn y).ne').congr_deriv fun y => ?_
  have := (hn y).ne'
  field_simp

/-- The osmotic velocity's partial derivative in time, `∂_τuₖ = (λ/2)(∂_τ∂ₖn/n - ∂ₖn ∂_τn/n²)`. -/
theorem hasPd_osmotic_time (hn : ∀ x, 0 < n x) (hnt : HasPd tdir n nt) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h1t : ∀ i, HasPd tdir (nx i) (nxt i)) (k : Fin 3) :
    HasPd tdir (osmotic lam n k) (fun y => lam / 2 * (nxt k y / n y - nx k y * nt y / n y ^ 2)) := by
  rw [osmotic_eq h1]
  refine (((h1t k).const_mul (lam / 2)).div hnt fun y => (hn y).ne').congr_deriv fun y => ?_
  have := (hn y).ne'
  field_simp

/-- The osmotic velocity's second partial derivative along one axis, `∂ᵢ∂ᵢuₖ`, in the density's partial derivatives
to third order. -/
theorem hasPd_pd_osmotic (hn : ∀ x, 0 < n x) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) (h3 : ∀ i j k, HasPd (sdir k) (nxx i j) (nxxx i j k))
    (k i : Fin 3) :
    HasPd (sdir i) (pd (sdir i) (osmotic lam n k)) (fun y => lam / 2 * (nxxx k i i y / n y -
      (2 * nxx k i y * nx i y + nx k y * nxx i i y) / n y ^ 2 + 2 * nx k y * nx i y ^ 2 / n y ^ 3)) := by
  have hn0 : ∀ y, n y ≠ 0 := fun y => (hn y).ne'
  rw [(hasPd_osmotic hn h1 h2 k i).pd_eq]
  refine ((((h3 k i i).div (h1 i) hn0).sub (((h2 k i).mul (h2 i i)).div (h1 i).sq
    fun y => pow_ne_zero 2 (hn0 y))).const_mul (lam / 2)).congr_deriv fun y => ?_
  have := hn0 y
  field_simp
  ring

/-- Bohm's potential in the density's first and second partial derivatives,
`Q = -(λ²/4)(∇²n/n - |∇n|²/(2n²))`. -/
theorem bohm_eq (hn : ∀ x, 0 < n x) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) :
    bohm lam n = fun y => -(lam ^ 2 / 4) * ((∑ i, nxx i i y) / n y - (∑ i, nx i y ^ 2) / (2 * n y ^ 2)) := by
  have hr : ∀ i, HasPd (sdir i) (fun y => Real.sqrt (n y)) (fun y => nx i y / (2 * Real.sqrt (n y))) :=
    fun i => (h1 i).sqrt fun y => (hn y).ne'
  have e1 := fun i => (hr i).pd_eq
  have e2 := fun i => ((h2 i i).div ((hr i).const_mul 2)
    fun y => mul_ne_zero two_ne_zero (Real.sqrt_pos.2 (hn y)).ne').pd_eq
  funext y
  simp only [bohm, slap, e1]
  simp only [e2, Fin.sum_univ_three]
  have hs : 0 < Real.sqrt (n y) := Real.sqrt_pos.2 (hn y)
  have hny : n y = Real.sqrt (n y) ^ 2 := (Real.sq_sqrt (hn y).le).symm
  generalize Real.sqrt (n y) = s at hs hny ⊢
  rw [hny]
  field_simp
  ring

/-- The partial derivative of Bohm's potential, in the density's partial derivatives to third order. -/
theorem hasPd_bohm (hn : ∀ x, 0 < n x) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) (h3 : ∀ i j k, HasPd (sdir k) (nxx i j) (nxxx i j k))
    (k : Fin 3) :
    HasPd (sdir k) (bohm lam n) (fun y => -(lam ^ 2 / 4) * ((∑ i, nxxx i i k y) / n y -
      (∑ i, nxx i i y) * nx k y / n y ^ 2 - (∑ i, nx i y * nxx i k y) / n y ^ 2 +
      (∑ i, nx i y ^ 2) * nx k y / n y ^ 3)) := by
  have hn0 : ∀ y, n y ≠ 0 := fun y => (hn y).ne'
  rw [bohm_eq hn h1 h2]
  refine ((((HasPd.sum Finset.univ fun i _ => h3 i i k).div (h1 k) hn0).sub
    ((HasPd.sum Finset.univ fun i _ => (h2 i k).sq).div ((h1 k).sq.const_mul 2)
      fun y => mul_ne_zero two_ne_zero (pow_ne_zero 2 (hn0 y)))).const_mul
        (-(lam ^ 2 / 4))).congr_deriv fun y => ?_
  simp only [Fin.sum_univ_three]
  have := hn0 y
  field_simp
  ring

/-- `theorem.static_pair`: the osmotic velocity's terms are the gradient of `-Q`, `u·∇u + (λ/2) ∇²u = -∇Q`, for a
positive density whose partial derivatives in space are given to third order, the mixed ones equal. -/
theorem osmotic_terms_eq_neg_grad_bohm (hn : ∀ x, 0 < n x) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) (h3 : ∀ i j k, HasPd (sdir k) (nxx i j) (nxxx i j k))
    (s2 : ∀ i j, nxx i j = nxx j i) (s3 : ∀ i j k, nxxx i j k = nxxx j i k ∧ nxxx i j k = nxxx i k j)
    (k : Fin 3) (x : Spacetime) :
    ∑ j, osmotic lam n j x * pd (sdir j) (osmotic lam n k) x + lam / 2 * slap (osmotic lam n k) x =
      -pd (sdir k) (bohm lam n) x := by
  have e2 := fun i => (hasPd_pd_osmotic (lam := lam) hn h1 h2 h3 k i).pd_eq
  have e1 := fun j => (hasPd_osmotic (lam := lam) hn h1 h2 k j).pd_eq
  have t2 : ∀ j, nxx k j = nxx j k := fun j => s2 k j
  have t3 : ∀ i, nxxx k i i = nxxx i i k := fun i => (s3 k i i).1.trans (s3 i k i).2
  simp only [slap, e2]
  simp only [e1]
  simp only [osmotic_eq h1, (hasPd_bohm (lam := lam) hn h1 h2 h3 k).pd_eq]
  simp only [t2, t3]
  simp only [Fin.sum_univ_three]
  have := (hn x).ne'
  field_simp
  ring

/-- Each drift's field, the current plus `σ` times the osmotic velocity, in the phase's first partial derivatives. -/
theorem drift_eq (hSx : ∀ i, HasPd (sdir i) S (Sx i)) (σ : ℝ) (k : Fin 3) :
    drift lam n S σ k = fun y => Sx k y + σ * osmotic lam n k y := by
  funext y
  simp only [drift, current, (hSx k).pd_eq]

/-- A drift's acceleration in the current's and the osmotic velocity's partial derivatives:
`D b = ∂_τ(v + σu) + (v + σu)·∇(v + σu) + σ (λ/2) ∇²(v + σu)`. -/
theorem acceleration_eq (hn : ∀ x, 0 < n x) (hnt : HasPd tdir n nt) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h1t : ∀ i, HasPd tdir (nx i) (nxt i)) (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j))
    (h3 : ∀ i j k, HasPd (sdir k) (nxx i j) (nxxx i j k)) (hSx : ∀ i, HasPd (sdir i) S (Sx i))
    (hSxt : ∀ i, HasPd tdir (Sx i) (Sxt i)) (hSxx : ∀ i j, HasPd (sdir j) (Sx i) (Sxx i j))
    (hSxxx : ∀ i j k, HasPd (sdir k) (Sxx i j) (Sxxx i j k)) (σ : ℝ) (k : Fin 3) (x : Spacetime) :
    acceleration lam n S σ k x = Sxt k x + σ * pd tdir (osmotic lam n k) x +
      ∑ j, (Sx j x + σ * osmotic lam n j x) * (Sxx k j x + σ * pd (sdir j) (osmotic lam n k) x) +
      σ * (lam / 2) * ∑ i, (Sxxx k i i x + σ * pd (sdir i) (pd (sdir i) (osmotic lam n k)) x) := by
  have et : pd tdir (fun y => Sx k y + σ * osmotic lam n k y) =
      fun y => Sxt k y + σ * pd tdir (osmotic lam n k) y :=
    ((hSxt k).add ((hasPd_osmotic_time hn hnt h1 h1t k).hasPd_pd.const_mul σ)).pd_eq
  have es : ∀ j, pd (sdir j) (fun y => Sx k y + σ * osmotic lam n k y) =
      fun y => Sxx k j y + σ * pd (sdir j) (osmotic lam n k) y := fun j =>
    ((hSxx k j).add ((hasPd_osmotic hn h1 h2 k j).hasPd_pd.const_mul σ)).pd_eq
  have ess : ∀ i, pd (sdir i) (fun y => Sxx k i y + σ * pd (sdir i) (osmotic lam n k) y) =
      fun y => Sxxx k i i y + σ * pd (sdir i) (pd (sdir i) (osmotic lam n k)) y := fun i =>
    ((hSxxx k i i).add ((hasPd_pd_osmotic hn h1 h2 h3 k i).hasPd_pd.const_mul σ)).pd_eq
  simp only [acceleration, slap, drift_eq hSx]
  simp only [et, es]
  simp only [ess]

/-- The partial derivative of Hamilton–Jacobi's residual in space, `∂ₖ(∂_τS + |∇S|²/2 - (V + Q))`. -/
theorem hasPd_hamiltonJacobi (hn : ∀ x, 0 < n x) (h1 : ∀ i, HasPd (sdir i) n (nx i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) (h3 : ∀ i j k, HasPd (sdir k) (nxx i j) (nxxx i j k))
    (hSt : HasPd tdir S St) (hSx : ∀ i, HasPd (sdir i) S (Sx i)) (hStx : ∀ i, HasPd (sdir i) St (Stx i))
    (hSxx : ∀ i j, HasPd (sdir j) (Sx i) (Sxx i j)) (hV : ∀ i, HasPd (sdir i) V (Vx i)) (k : Fin 3) :
    HasPd (sdir k) (hamiltonJacobi lam n S V)
      (fun y => Stx k y + (∑ i, 2 * Sx i y * Sxx i k y) / 2 - (Vx k y + pd (sdir k) (bohm lam n) y)) := by
  have eS := fun i => (hSx i).pd_eq
  have e : hamiltonJacobi lam n S V = fun y => St y + (∑ i, Sx i y ^ 2) / 2 - (V y + bohm lam n y) := by
    funext y
    simp only [hamiltonJacobi, hSt.pd_eq, eS]
  rw [e]
  exact ((hStx k).add ((HasPd.sum Finset.univ fun i _ => (hSxx i k).sq).div_const 2)).sub
    ((hV k).add (hasPd_bohm hn h1 h2 h3 k).hasPd_pd)

/-- `theorem.static_pair`: half the sum of the two drifts' accelerations less `∇V` is the gradient of Hamilton–Jacobi's
residual with `-(V + Q)`, so the time-symmetric law `½(D₊b₊ + D₋b₋) = ∇V` holds exactly where that residual is
constant in space. -/
theorem half_sum_sub_grad_eq_grad_hamiltonJacobi (hn : ∀ x, 0 < n x) (hnt : HasPd tdir n nt)
    (h1 : ∀ i, HasPd (sdir i) n (nx i)) (h1t : ∀ i, HasPd tdir (nx i) (nxt i))
    (h2 : ∀ i j, HasPd (sdir j) (nx i) (nxx i j)) (h3 : ∀ i j k, HasPd (sdir k) (nxx i j) (nxxx i j k))
    (s2 : ∀ i j, nxx i j = nxx j i) (s3 : ∀ i j k, nxxx i j k = nxxx j i k ∧ nxxx i j k = nxxx i k j)
    (hSt : HasPd tdir S St) (hSx : ∀ i, HasPd (sdir i) S (Sx i)) (hStx : ∀ i, HasPd (sdir i) St (Stx i))
    (hSxt : ∀ i, HasPd tdir (Sx i) (Sxt i)) (hSxx : ∀ i j, HasPd (sdir j) (Sx i) (Sxx i j))
    (hSxxx : ∀ i j k, HasPd (sdir k) (Sxx i j) (Sxxx i j k)) (sS2 : ∀ i j, Sxx i j = Sxx j i)
    (sSt : ∀ i, Sxt i = Stx i) (hV : ∀ i, HasPd (sdir i) V (Vx i)) (k : Fin 3) (x : Spacetime) :
    (acceleration lam n S 1 k x + acceleration lam n S (-1) k x) / 2 - pd (sdir k) V x =
      pd (sdir k) (hamiltonJacobi lam n S V) x := by
  have E := osmotic_terms_eq_neg_grad_bohm (lam := lam) hn h1 h2 h3 s2 s3 k x
  have t2 : ∀ j, Sxx k j = Sxx j k := fun j => sS2 k j
  rw [acceleration_eq hn hnt h1 h1t h2 h3 hSx hSxt hSxx hSxxx, acceleration_eq hn hnt h1 h1t h2 h3 hSx hSxt hSxx hSxxx,
    (hV k).pd_eq, (hasPd_hamiltonJacobi hn h1 h2 h3 hSt hSx hStx hSxx hV k).pd_eq, sSt k]
  simp only [slap] at E
  simp only [t2]
  simp only [Fin.sum_univ_three] at E ⊢
  linear_combination E

end Identities

end NestedFlow.TwoDrifts
