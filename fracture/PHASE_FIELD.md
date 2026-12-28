# Oxide damage at the final thermal load

Run `python -m fracture.main` from the repository root in the simulation environment.
The example solves intact bonded mechanics at ΔT = 100 K, transfers tensile
energy to the oxide, updates H and solves one linear AT2 problem.
The stress in figures/bonded.png is the intact stress. The computed stiffness
factor has not been fed back into mechanics. Interfaces remain bonded.

## Provisional parameters

[Hatty et al.](https://www.researchgate.net/publication/3330424_Fracture_Toughness_Fracture_Strength_and_Stress_Corrosion_Cracking_of_Silicon_Dioxide_Thin_Films)
report PECVD oxide toughness 0.77 ± 0.15 MPa√m and strength 0.81 ± 0.06 GPa.
Using the central values and the model's E = 70 GPa and ν = 0.17 gives
E′ = E/(1−ν²) and Gc = KIC²/E′ ≈ 8.22519 J/m² under plane strain.
The [AT2 homogeneous strength estimate](https://www.lmm.jussieu.fr/~corrado/articles/cm-a18-TanneLiBouMarMau.pdf)
ℓ = 27 E′ Gc/(256 σc²) gives 0.09531 µm, ignoring residual stiffness.
These are illustrative estimates. Film processing, specimen geometry and the
multiaxial stress state limit their transfer to this TSV. Calibrate before
predicting failure loads.

## Weak form and checks

For each oxide test function v, integrate the following over the oxide
with zero normal damage gradient at both interfaces.

    Gc ℓ ∇d · ∇v + (Gc/ℓ + A) d v = A v
    A = 2 (1 − κ) H

The factor (1 − κ) matches the normalized degradation law in mechanics.py.
Uniform H yields d = A/(Gc/ℓ + A). Run
`python -m unittest fracture.test_phase_field` for the constant-field check.
The plotted percentage is 100 d. AT2 allows diffuse damage under arbitrarily
small positive driving energy, so a nonzero value alone does not establish a crack.
