"""Single-load intact reference solution on a continuous parent mesh."""

from dataclasses import dataclass
import numpy as np
from dolfinx import fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
from .boundary_conditions import rigid_body_constraints
from .fields import field
from .mechanics import elastic_strain, equilibrium, stress, tensile_energy, von_mises


@dataclass
class BondedResult:
    displacement: fem.Function
    von_mises: fem.Function
    psi_plus: fem.Function


def cell_field(domain, name, expression):
    result = field(domain, name)
    points = result.function_space.element.interpolation_points
    result.interpolate(fem.Expression(expression, points))
    return result


def solve_bonded(model):
    """One solve at the final load. Leave damage and history untouched."""
    if np.any(model["d"].x.array) or any(
        np.any(b["D"].x.array) for b in model["boundaries"].values()
    ):
        raise ValueError("The bonded reference requires zero bulk and interface damage")
    domain = model["domain"]
    materials = model["materials"]
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    load = fem.Constant(domain, default_scalar_type(model["delta_T"][-1]))
    a, L = equilibrium(V, materials, load)
    problem = LinearProblem(
        a,
        L,
        bcs=rigid_body_constraints(V, model["config"].L),
        petsc_options_prefix="fracture_bonded_",
        petsc_options={
            "ksp_type": "preonly",
            "pc_type": "lu",
            "ksp_error_if_not_converged": True,
        },
    )
    u = problem.solve()
    u.name = "Displacement"
    e = elastic_strain(u, load, materials.alpha)
    vm = cell_field(domain, "Von_Mises", von_mises(stress(e, materials)))
    psi = cell_field(domain, "Tensile_energy", tensile_energy(e, materials))

    # Restrict parent P1 displacement to matching P1 nodes of each material.
    for tag, part_u in model["u"].items():
        cells = model["regions"][tag][1]
        local = part_u.function_space.dofmap.list
        parent = cells.sub_topology_to_topology(
            np.arange(len(local), dtype=np.int32), inverse=False
        )
        part_u.x.array.reshape(-1, 2)[local] = u.x.array.reshape(-1, 2)[
            V.dofmap.list[parent]
        ]
    return BondedResult(u, vm, psi)
