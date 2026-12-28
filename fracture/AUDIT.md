# Coupled model verification

Run `python -m fracture.test_audit` from the repository root in the simulation environment
for the refined 100-step check. Run `python -m unittest fracture.test_audit`
for independent heating and cooling checks on the regression mesh.
The audit uses separate NumPy triangle and edge sums, without the UFL
residual, jump matrix or SciPy global stiffness. It assumes matching P1
triangles, intact interfaces and a monotonic load from zero.

## Signs and weak forms

Use the 3D elastic strain e = sym(grad u) − α ΔT I with total axial strain
zero, so e_zz = −α ΔT. Let e+ denote the positive spectral part and
σ+ = λ max(tr e,0) I + 2μ e+. The split is applied to elastic strain.
The intact stress σ0 is λ tr(e) I + 2μ e. In the oxide,
σ = σ0 − (1−g)σ+, where g = κ + (1−κ)(1−d)².

For all admissible virtual displacements v, the mechanical residual is

    Σ ∫Ω σ : ε(v) + Σ ∫Γ t · [v] = 0.

The interface normal points away from the via axis, and [v] = v_outer − v_inner.
The inner and outer residuals receive opposite signs. The intact system
moves both thermal stress and lost tensile stress to the positive RHS.
Compression retains full normal stiffness. Shear may drive damage in contact.
The interface law uses one RMS effective separation per edge and equal
strength and toughness for both modes. This is a modeling assumption.

For scalar test q on the oxide and A = 2(1−κ)H,

    ∫Ω Gc ℓ grad(d)·grad(q) + (Gc/ℓ + A)d q − A q = 0.

The positive gradient term follows from integration by parts with zero
normal flux. H is a volume energy density, so Gc/ℓ and A are both in Pa.
The independent check uses exact P1 mass matrices and NumPy eigenvalues.

## Results for the supplied example

Final ΔT = +100 K, 100 accepted increments. Mechanical residual norm sum
including supports divided by the sum of bulk force norms was 1.27e−10.
AT2 residual relative to the source norm was 1.31e−14. The final history
and direct tensile energy agreed to 2.19e−14 relative error. Mean nodal
normal tractions were −119.52 MPa and −100.76 MPa in radial order.
The maximum copper von Mises stress was 143.31 MPa. Compare it with yield
data for the actual Cu process before relying on elasticity.
The maximum oxide edge was 49.27 nm, or 0.517 ℓ. The nominal 35 nm
is a mesh target. Repeat refinement for localized cracks.

A separate single-step check on the regression mesh used identical K for
both interfaces and the default strength and energy.

| K (N/m³) | Peak d | Mean inner normal traction (MPa) |
|---:|---:|---:|
| 1e18 | 0.00182647 | −117.11 |
| 1e19 | 0.00185119 | −119.53 |
| 1e20 | 0.00185375 | −119.78 |

These tests verify the intact branch. They do not calibrate strength or
fracture energy. The nodewise irreversibility projection is not an active-set
solution. When it binds, check complementarity rather than requiring a zero
unconstrained AT2 residual. Localized softening, complete detachment and
via-end effects remain outside this verification.

See PHASE_FIELD.md and COHESIVE.md for assumptions and parameter sources.
