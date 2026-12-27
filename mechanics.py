"""Small-strain plane strain with bonded interfaces and free outer edges."""
import numpy as np
import ufl
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem


def rigid_body_constraints(V, L):
    # Pin the lower left corner and remove rotation at the lower right.
    # These three scalar conditions only choose the displacement reference.
    nodes = V.tabulate_dof_coordinates()
    bcs = []
    for x, components in [(-L/2, (0, 1)), (L/2, (1,))]:
        distance = np.linalg.norm(nodes[:, :2] - [x, -L/2], axis=1)
        index = np.flatnonzero(distance < L * 1e-8)
        if len(index) != 1:
            raise ValueError("Expected one node at each reference corner")
        for component in components:
            dofs = (2 * index + component).astype(np.int32)
            bcs.append(fem.dirichletbc(default_scalar_type(0), dofs, V.sub(component)))
    return bcs


def solve_mechanics(domain, materials, config):
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    E, nu = materials.E, materials.nu
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))

    def strain(w):
        # Total axial strain is zero, but thermal strain acts in all axes.
        return ufl.sym(ufl.as_matrix(((w[0].dx(0), w[0].dx(1), 0),
                                      (w[1].dx(0), w[1].dx(1), 0),
                                      (0, 0, 0))))

    def stress(e):
        return 2 * mu * e + lam * ufl.tr(e) * ufl.Identity(3)

    delta_T = fem.Constant(domain, default_scalar_type(config.delta_T))
    thermal = materials.alpha * delta_T * ufl.Identity(3)
    problem = LinearProblem(
        ufl.inner(stress(strain(u)), strain(v)) * ufl.dx,
        ufl.inner(stress(thermal), strain(v)) * ufl.dx,
        bcs=rigid_body_constraints(V, config.L),
        petsc_options_prefix="tsv_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "ksp_error_if_not_converged": True},
    )
    displacement = problem.solve()
    displacement.name = "Displacement"
    sigma = stress(strain(displacement) - thermal)
    dev = ufl.dev(sigma)
    Q = fem.functionspace(domain, ("DG", 0))
    vm = fem.Function(Q, name="Von_Mises")
    vm.interpolate(fem.Expression(ufl.sqrt(1.5 * ufl.inner(dev, dev)),
                                  Q.element.interpolation_points))
    return displacement, vm
