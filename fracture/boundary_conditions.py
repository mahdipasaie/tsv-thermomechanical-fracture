import numpy as np
from dolfinx import fem, default_scalar_type


def rigid_body_constraints(V, L):
    # Pin the lower left corner and remove rotation at the lower right.
    # These three scalar conditions only choose the displacement reference.
    nodes = V.tabulate_dof_coordinates()
    bcs = []
    for x, components in [(-L / 2, (0, 1)), (L / 2, (1,))]:
        distance = np.linalg.norm(nodes[:, :2] - [x, -L / 2], axis=1)
        index = np.flatnonzero(distance < L * 1e-8)
        if len(index) != 1:
            raise ValueError("Expected one node at each reference corner")
        for component in components:
            dofs = (2 * index + component).astype(np.int32)
            bcs.append(fem.dirichletbc(default_scalar_type(0), dofs, V.sub(component)))
    return bcs
