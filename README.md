# Thermal fracture in a through-silicon via

This 2D plane-strain model uses FEniCSx to study two ways a heated through-silicon via (TSV) can fail. The silicon dioxide liner can crack, and either of its interfaces can separate. The solver couples thermoelastic displacement, AT2 phase-field damage in the oxide and mixed-mode cohesive damage at both interfaces.

**Example at +100 K.** Peak oxide damage reached 0.00185, with no localized crack or interface damage. The cohesive properties are illustrative. This result does not establish a failure temperature.

![Oxide damage across the liner and near the copper interface](fracture/figures/coupled_damage.png)

## Run

Use Python with DOLFINx 0.10, PETSc, Gmsh, mpi4py, NumPy, SciPy and Matplotlib. Run in serial from the repository root.

```bash
python -m fracture.main --coupled
python -m unittest discover -s fracture -t .
```

Each run saves [step results](fracture/figures/coupled.csv), [oxide damage](fracture/figures/coupled_damage.png) and [interface tractions and damage](fracture/figures/coupled_interfaces.png). The original [bonded elastic example](main.py) runs separately with `python main.py`.

## Governing equations

Thermal expansion drives mechanical equilibrium. Only the tensile stress in the oxide degrades.

$$
\nabla\cdot\boldsymbol{\sigma}=0,\quad
\boldsymbol{\varepsilon}_e=\mathrm{sym}(\nabla\mathbf u)-\alpha\Delta T\mathbf I,\quad
\boldsymbol{\sigma}=g(d)\boldsymbol{\sigma}^++\boldsymbol{\sigma}^-.
$$

Oxide damage $d$ is driven by the peak tensile energy density $H$.

$$
-G_c\ell\nabla^2d+\frac{G_c}{\ell}d=2(1-\kappa)(1-d)H,\quad
H=\max_{\tau\le t}\psi_e^+(\tau),\quad g(d)=(1-\kappa)(1-d)^2+\kappa.
$$

Interface damage $D$ reduces opening and shear stiffness. Compression retains full stiffness.

$$
t_n=K[(1-D)\max(\delta_n,0)+\min(\delta_n,0)],\qquad t_s=(1-D)K\delta_s.
$$

Here $\delta_n$ and $\delta_s$ are the normal and tangential displacement jumps. Both damage variables range from 0 (intact) to 1 (fully damaged).

## Physical parameters

The square silicon domain is 40 × 40 µm. The copper radius is 5 µm and the oxide thickness is 0.5 µm. A uniform temperature rises from 298.15 K (stress-free) to 398.15 K. The outer edges are traction-free, with corner constraints to remove rigid motion.

| Material | Young’s modulus (GPa) | Poisson’s ratio | Thermal expansion (10⁻⁶/K) |
|---|---:|---:|---:|
| Copper | 110 | 0.34 | 16.5 |
| Silicon dioxide | 70 | 0.17 | 0.5 |
| Silicon | 130 | 0.28 | 2.6 |

| Fracture parameter | Value | Basis |
|---|---:|---|
| Oxide fracture energy | 8.225 J/m² | [Thin-film estimate](fracture/PHASE_FIELD.md) |
| AT2 length scale | 95.31 nm | Strength-based estimate |
| Interface stiffness | 10¹⁹ N/m³ | Illustrative, both interfaces |
| Interface strength | 200 MPa | Illustrative, both interfaces |
| Interface fracture energy | 2 J/m² | Illustrative, both interfaces |

## Numerical parameters

| Coupled run | Setting |
|---|---|
| Mesh | Linear triangles, target size 0.035–1 µm |
| Displacement and oxide damage | Continuous P1 on each respective mesh |
| History and interface damage | DG0 per oxide cell or interface edge |
| Interface integration | Two Gauss points per edge |
| Residual stiffness fraction | 10⁻⁸ |
| Temperature increments | 100 × 1 K |
| Staggered iteration | Tolerance 10⁻⁶, maximum 50 iterations per step |

## Next steps

1. Calibrate each interface separately and compare predicted damage with experiments.
2. Check copper yield and the effect of residual stress during cooling.
3. Enforce irreversibility with a bound-constrained solve and verify mesh convergence for localized cracks.

[Configuration](fracture/config.py) · [Coupled solver](fracture/COUPLED.md) · [Interface law](fracture/COHESIVE.md) · [Independent verification](fracture/AUDIT.md)
