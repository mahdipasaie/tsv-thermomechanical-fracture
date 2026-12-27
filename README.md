# Through-silicon via (TSV) thermal stress

A single static FEniCSx solve computes displacement and von Mises stress for uniform heating from 298.15 to 398.15 K (ΔT = 100 K).

## Assumptions

- 2D plane strain, small deformations, isotropic linear elasticity and perfectly bonded interfaces.
- Traction-free edges. To remove rigid motion, fix both displacement components at the lower left and only the vertical component at the lower right.

## Governing equations

With $\mathbf u=(u_x,u_y,0)$ independent of $z$, equilibrium and elastic strain are

$$
\nabla\cdot\boldsymbol\sigma=0,\qquad
\boldsymbol\varepsilon_e=\tfrac12(\nabla\mathbf u+\nabla\mathbf u^T)-\alpha\Delta T\,\mathbf I.
$$

$$
\boldsymbol\sigma=2\mu\boldsymbol\varepsilon_e+\lambda\,\mathrm{tr}(\boldsymbol\varepsilon_e)\mathbf I,
\qquad \mu=\frac{E}{2(1+\nu)},\quad
\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)}.
$$

Von Mises stress includes the axial stress even though axial strain is zero.

$$
\sigma_{\mathrm{VM}}=\sqrt{\tfrac32\,\mathbf s:\mathbf s},\qquad
\mathbf s=\boldsymbol\sigma-\tfrac13\mathrm{tr}(\boldsymbol\sigma)\mathbf I.
$$

## Physical parameters

A 40 × 40 µm silicon domain surrounds a copper core of radius 5 µm and an oxide layer 0.5 µm thick.

| Material | Young’s modulus E (GPa) | Poisson’s ratio ν | Expansion α (10⁻⁶ K⁻¹) | Conductivity k (W/m·K) |
|---|---:|---:|---:|---:|
| Copper | 110 | 0.34 | 16.5 | 400 |
| Oxide | 70 | 0.17 | 0.5 | 1.4 |
| Silicon | 130 | 0.28 | 2.6 | 148 |

Conductivity is stored but unused because temperature is prescribed.

## Numerical parameters

- Gmsh triangles with target size 0.1 µm within 0.5 µm of interfaces, increasing to 1 µm at 5 µm distance.
- Linear displacement (P1), cellwise constant von Mises stress (DG0), serial PETSc direct LU solver.

## Requirements

- Python
- FEniCSx (DOLFINx with PETSc support)
- Gmsh Python module
- NumPy
- Matplotlib
- mpi4py

## Usage

From the repository root, run

```bash
python main.py
```

The program plots the mesh, displacement magnitude (nm) and von Mises stress (MPa).

## Figures

Each run saves both plots in `figures/`, replacing the previous images.

### Mesh and interface refinement

![Triangular mesh of the full domain and a close-up of the copper and oxide interfaces](figures/mesh.png)

### Thermal response at ΔT = 100 K

![Displacement magnitude in nm across the domain and von Mises stress in MPa near the via](figures/results.png)
