"""AT2 phase field on the oxide only, with zero normal flux on both interfaces."""

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from .mechanics import degradation


def weak_form(V, history, inputs):
    """Use the derivative of g(d) = (1-kappa)(1-d)^2 + kappa."""
    gc, ell, k = inputs.oxide_Gc, inputs.length_scale, inputs.residual_stiffness
    if not (np.isfinite([gc, ell, k]).all() and gc > 0 and ell > 0 and 0 < k < 1):
        raise ValueError("Require Gc, ell > 0 and 0 < residual stiffness < 1")
    d, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    drive = 2 * (1 - k) * history
    a = (
        gc * ell * ufl.inner(ufl.grad(d), ufl.grad(v)) + (gc / ell + drive) * d * v
    ) * ufl.dx
    return a, drive * v * ufl.dx


def solve_phase_field(model):
    """Store the one-way solution in model['d'] and return nodal g(d)."""
    H, inputs, damage = model["H"], model["inputs"], model["d"]
    if not np.isfinite(H.x.array).all() or np.any(H.x.array < 0):
        raise ValueError("Expected finite nonnegative history")
    V = damage.function_space
    a, L = weak_form(V, H, inputs)
    problem = LinearProblem(
        a,
        L,
        petsc_options_prefix="oxide_at2_",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "ksp_error_if_not_converged": True,
        },
    )
    values = problem.solve().x.array.copy()
    if (
        not np.isfinite(values).all()
        or values.min() < -1e-10
        or values.max() > 1 + 1e-10
    ):
        raise RuntimeError("AT2 solution outside [0,1]. Check mesh resolution.")
    damage.x.array[:] = np.clip(values, 0, 1)
    damage.x.scatter_forward()
    stiffness = fem.Function(V, name="Tensile_stiffness_factor")
    stiffness.x.array[:] = degradation(damage.x.array, inputs.residual_stiffness)
    return stiffness
