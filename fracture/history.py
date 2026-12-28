"""Oxide tensile energy history [J/m³], stored as one DG0 value per triangle."""

import numpy as np


def trial_history(model, psi_plus):
    """Evaluate max(H_n, psi_plus) without committing intermediate iterations."""
    history = model["H"]
    oxide, cell_map, _, _ = model["regions"][model["config"].OXIDE]
    space = psi_plus.function_space
    if space.mesh is not model["domain"] or history.function_space.mesh is not oxide:
        raise ValueError("Expected parent-mesh energy and oxide history")
    local = history.function_space.dofmap.list[:, 0]
    cells = np.arange(len(local), dtype=np.int32)
    parent = cell_map.sub_topology_to_topology(cells, inverse=False)
    if space.dofmap.list.shape[1] != 1 or space.dofmap.index_map_bs != 1:
        raise ValueError("Expected a scalar cellwise energy field")
    energy = psi_plus.x.array[space.dofmap.list[parent, 0]]
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ValueError("Invalid oxide tensile energy density")
    candidate = history.x.array.copy()
    candidate[local] = np.maximum(candidate[local], energy)
    return candidate


def update_history(model, psi_plus):
    """Commit only the accepted mechanical state after convergence."""
    history = model["H"]
    history.x.array[:] = trial_history(model, psi_plus)
    history.x.scatter_forward()
    return history
