"""Serial intact bulk mechanics with two cohesive interfaces, per unit depth."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from dolfinx import fem, default_scalar_type
from .cohesive import response
from .mechanics import equilibrium
from .materials import COPPER, OXIDE, SILICON


def bulk_system(model, delta_T):
    cfg = model["config"]
    blocks, loads, offsets = [], [], {}
    size = 0
    for tag, material in [(cfg.CU, COPPER), (cfg.OXIDE, OXIDE), (cfg.SI, SILICON)]:
        V = model["u"][tag].function_space
        a, L = equilibrium(
            V, material, fem.Constant(V.mesh, default_scalar_type(delta_T))
        )
        blocks.append(fem.assemble_matrix(fem.form(a)).to_scipy().tocsr(copy=True))
        loads.append(fem.assemble_vector(fem.form(L)).array.copy())
        offsets[tag] = size
        size += len(loads[-1])
    fixed = offsets[cfg.SI] + np.concatenate(
        [bc.dof_indices()[0] for bc in model["bcs"]]
    )
    free = np.setdiff1d(np.arange(size), fixed)
    return sparse.block_diag(blocks, format="csr"), np.concatenate(loads), offsets, free


def jump_operator(model, data, offsets, size):
    """Map global DOFs to outer-minus-inner jumps at two Gauss points per edge."""
    curve = data["line"][0]
    curve.topology.create_connectivity(1, 0)
    edges = curve.topology.connectivity(1, 0).array.reshape(-1, 2)
    # Order rows by history DOF, independent of the line cell numbering.
    edges = edges[np.argsort(data["D"].function_space.dofmap.list[:, 0])]
    cfg = model["config"]
    order = (cfg.CU, cfg.OXIDE, cfg.SI)
    inner, outer = sorted(data["tags"], key=order.index)

    def nodes(tag):
        return data["blocks"][edges, data["tags"].index(tag)]

    xy = model["u"][inner].function_space.tabulate_dof_coordinates()[nodes(inner), :2]
    lengths = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1)
    center = xy.mean(axis=1)
    normal = center / np.linalg.norm(center, axis=1)[:, None]
    rotation = np.stack(
        [normal, np.column_stack((-normal[:, 1], normal[:, 0]))], axis=1
    )
    shape = (1 + np.array([[1, -1], [-1, 1]]) / np.sqrt(3)) / 2
    # Local order: edge, quadrature point, component, endpoint, Cartesian axis.
    coeff = np.einsum("qj,eik->eqijk", shape, rotation)
    rows = np.arange(len(edges) * 4).reshape(-1, 2, 2, 1, 1)
    B = sparse.csr_matrix((len(edges) * 4, size))
    for tag, sign in [(inner, -1), (outer, 1)]:
        cols = offsets[tag] + 2 * nodes(tag)[:, :, None] + np.arange(2)
        i, j = np.broadcast_arrays(rows, cols[:, None, None, :, :])
        B += sparse.coo_matrix(
            (sign * coeff.ravel(), (i.ravel(), j.ravel())), shape=B.shape
        )
    return B, np.repeat(lengths / 2, 4), np.arctan2(center[:, 1], center[:, 0])


def solve_cohesive(model, delta_T, max_iter=60, tol=1e-8):
    """One accepted load step. Recompute trial damage from the last committed state."""
    if np.any(model["d"].x.array):
        raise ValueError("This step assumes intact bulk materials")
    bulk, load, offsets, free = bulk_system(model, delta_T)
    operators = {
        name: jump_operator(model, data, offsets, len(load))
        for name, data in model["boundaries"].items()
    }

    def evaluate(u):
        states = {}
        for name, (B, w, angle) in operators.items():
            jump = (B @ u).reshape(-1, 2, 2)
            old = model["boundaries"][name]["separation_max"].x.array
            states[name] = response(jump, old, getattr(model["inputs"], name))
        return states

    u = np.concatenate([model["u"][tag].x.array for tag in offsets])
    states = evaluate(u)
    for iteration in range(1, max_iter + 1):
        A = bulk
        for name, (B, w, _) in operators.items():
            A = A + B.T @ sparse.diags(w * states[name].stiffness.ravel()) @ B
        u = np.zeros_like(load)
        u[free] = spsolve(A[free][:, free].tocsc(), load[free])
        states = evaluate(u)
        residual = bulk @ u - load
        for name, (B, w, _) in operators.items():
            residual += B.T @ (w * states[name].traction.ravel())
        error = np.linalg.norm(residual[free]) / max(np.linalg.norm(load[free]), 1e-15)
        if not np.isfinite(error):
            raise RuntimeError("Singular or nonfinite cohesive solution")
        if error < tol:
            break
    else:
        raise RuntimeError(
            "Cohesive iteration did not converge. Reduce the load increment."
        )
    for tag, start in offsets.items():
        x = model["u"][tag].x.array
        x[:] = u[start : start + len(x)]
    for name, state in states.items():
        data = model["boundaries"][name]
        data["D"].x.array[:] = state.damage
        data["separation_max"].x.array[:] = state.maximum
    return states, {name: op[2] for name, op in operators.items()}, error
