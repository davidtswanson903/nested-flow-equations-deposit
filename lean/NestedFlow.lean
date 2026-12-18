import NestedFlow.ClosedSpace
import NestedFlow.Filters
import NestedFlow.StrainParts
import NestedFlow.Selection
import NestedFlow.PostNewtonian
import NestedFlow.ProperLength
import NestedFlow.WalkResolvent
import NestedFlow.TwoDrifts
import NestedFlow.HeatPair
import NestedFlow.Continuation
import NestedFlow.QuantumStress
import NestedFlow.Madelung
import NestedFlow.Schrodinger
import NestedFlow.Circulation
import NestedFlow.LightCone

/-!
# The nested-flow equations' derived equations, in Lean 4

One module per result, each importing nothing but Mathlib. §2: Poisson's equation on a closed space (`ClosedSpace`),
Germano's identity (`Filters`) and the strain's parts (`StrainParts`). §3: the residual monomials' independence
(`Selection`) and the post-Newtonian coefficients at the bend family's two ends (`PostNewtonian`). §4: the proper
length's expansion (`ProperLength`), the walk resolvent on the periodic lattice (`WalkResolvent`), the two drifts
(`TwoDrifts`), the heat pair (`HeatPair`), the continuation to real time (`Continuation`), the closed stress
(`QuantumStress`), Madelung's polar form (`Madelung`), Schrödinger's equation (`Schrodinger`) and circulation in
quanta (`Circulation`). §5: equation 4's light cone, a medium's (`LightCone`).
-/
