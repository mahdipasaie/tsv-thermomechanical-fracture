# Cohesive interface example

From the repository root, activate the simulation environment and run
`python -m fracture.main --cohesive`. This serial example uses DOLFINx for
the three bulk blocks and SciPy sparse matrices for the assembled solve.
It writes figures/interfaces.png. Running without the flag retains the
separate bonded AT2 example. Neither example feeds oxide damage back into
equilibrium yet.

COHESIVE_EXAMPLE in config.py specifies synthetic inputs for both boundaries.
K = 1e19 N/m³, strength = 200 MPa, and energy = 2 J/m² give initiation
at 0.02 nm and complete separation at 20 nm. Replace each set independently
with calibrated values before interpreting failure loads.

## Model

Normals point radially outward. The jump is outer minus inner displacement,
resolved along the normal and counterclockwise tangent. For each edge the
effective separation is the root mean square of the two Gauss point values
sqrt(max(normal,0)² + shear²). One DG0 variable stores its historical maximum m.

For onset a = strength/K and final separation b = 2 energy/strength, damage
is zero through a, b(m−a)/(m(b−a)) between a and b, and one thereafter.
Tractions are K times the jump scaled by 1−D, except that normal compression
retains full K. This is frictionless penalty contact after failure, with
small finite interpenetration. Both modes use equal stiffness, strength
and fracture energy. See the [traction–separation formulation](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-c-cohesivebehavior.htm).

The solver iterates secant stiffness to relative force residual below 1e-8
and commits only successful steps. Call solve_cohesive(model, delta_T)
successively on the same model with temperature changes measured from the
stress-free reference. The CLI uses a single load. Large softening steps
can fail to converge and complete detachment can introduce rigid modes.
Run `python -m unittest discover -s fracture -t .` to check the examples.
