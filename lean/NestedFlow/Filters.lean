import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Abel

/-!
# Germano's identity

A linear filter `F` leaves the stress `τ_F(u, w) = F(uw) - F(u) F(w)`. For any two linear filters, `F` and a test filter
`G`, the stress at the nested filter `G ∘ F` is the `G`-filtered stress at `F` plus the resolved stress of the
`F`-filtered fields: `τ_{G∘F} = G τ_F + L`, with `L = G(F(u) F(w)) - G(F(u)) G(F(w))`, for fields in any ring that is a
real vector space, such as a finite grid's functions under pointwise products. So equation 2 enters only to define the
unresolved stress `τ` by filtering (`definition.filtering`).
-/

namespace NestedFlow.Filters

variable {A : Type*} [Ring A] [Module ℝ A]

/-- The stress a filter `F` leaves on two fields: `τ_F(u, v) = F(u v) - F(u) F(v)`. -/
def stress (F : A → A) (u v : A) : A := F (u * v) - F u * F v

/-- `definition.filtering`: Germano's identity. For any two linear filters, `F` and a test filter `G`, the stress at the
nested filter `G ∘ F` is the `G`-filtered stress at `F` plus the resolved stress,
`τ_{G∘F}(u, v) = G(τ_F(u, v)) + L(u, v)` with `L(u, v) = G(F u F v) - G(F u) G(F v)`. -/
theorem stress_comp (F G : A →ₗ[ℝ] A) (u v : A) :
    stress (G ∘ F) u v = G (stress F u v) + (G (F u * F v) - G (F u) * G (F v)) := by
  simp only [stress, Function.comp_apply, map_sub]
  abel

end NestedFlow.Filters
