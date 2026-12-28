# Coupled TSV ramp

Run `python -m fracture.main --coupled` from
the repository root. The bonded and --cohesive comparison modes remain available.
Edit PHASE_FIELD_CONFIG and COHESIVE_EXAMPLE in config.py to adjust the ramp,
mesh and parameters. See PHASE_FIELD.md and COHESIVE.md for the assumptions.
Interface properties are synthetic. No failure load has been calibrated.

CoupledSolver.step takes the temperature change from the stress-free reference
in kelvin. Each iteration solves mechanics with the last cohesive secant
stiffness and returns lost oxide tensile stress to the right-hand side.
This fixed-point split allows reuse of the sparse factorization as long as
all interface stiffnesses remain unchanged. The solver then recomputes oxide
energy, solves AT2 and evaluates the mixed-mode traction law. Candidate
histories use the last accepted load step. A nodal maximum with the committed
damage prevents healing. This projection is not a full constrained AT2 solve.

The relative displacement change, maximum changes in d and D, and relative
free-DOF force residual must all be below 1e-6. Rejection after 50 iterations
leaves committed fields unchanged. Strong softening may need smaller steps
or a different nonlinear method. There is no automatic step subdivision.

figures/coupled.csv contains one row per accepted increment, including peaks,
iterations and errors. figures/coupled_damage.png and coupled_interfaces.png
show the final accepted state after a successful ramp. Outputs are replaced
on rerun. Full fields are in memory during the solve.
