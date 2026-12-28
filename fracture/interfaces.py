import numpy as np
from dolfinx import mesh

from .fields import field


def interface_facets(domain, tags):
    """Group internal edges by the materials of their two adjacent triangles."""
    topology = domain.topology
    topology.create_connectivity(1, 2)
    adjacent = topology.connectivity(1, 2)
    ids = np.zeros(topology.index_map(2).size_local, dtype=np.int32)
    ids[tags.indices] = tags.values
    if np.any(ids == 0):
        raise ValueError("Missing material tag")
    groups = {}
    for i in range(topology.index_map(1).size_local):
        pair = tuple(sorted(set(ids[adjacent.links(i)])))
        if len(pair) == 2:
            groups.setdefault(pair, []).append(i)
    return {key: np.asarray(edges, dtype=np.int32) for key, edges in groups.items()}


def build_interfaces(domain, tags, config, u, node_maps):
    groups = interface_facets(domain, tags)
    interfaces = {
        tuple(sorted((config.CU, config.OXIDE))): ("cu_oxide", config.R_cu),
        tuple(sorted((config.OXIDE, config.SI))): ("oxide_si", config.R_oxide),
    }
    if groups.keys() != interfaces.keys():
        raise ValueError("Expected only Cu/oxide and oxide/Si boundaries")

    boundaries = {}
    for pair, (name, radius) in interfaces.items():
        line = mesh.create_submesh(domain, 1, groups[pair])
        curve = line[0]
        xyz = curve.geometry.x
        np.testing.assert_allclose(
            np.linalg.norm(xyz[:, :2], axis=1), radius, rtol=1e-5, atol=1e-12
        )
        # Rows correspond to line vertices, columns to material tags.
        vertices = np.arange(curve.topology.index_map(0).size_local, dtype=np.int32)
        parent = line[2].sub_topology_to_topology(vertices, inverse=False)
        blocks = np.array([[node_maps[tag][v] for tag in pair] for v in parent])
        curve.topology.create_connectivity(0, 1)
        geometry_ids = mesh.entities_to_geometry(curve, 0, vertices, False).ravel()
        for j, tag in enumerate(pair):
            coords = u[tag].function_space.tabulate_dof_coordinates()
            np.testing.assert_allclose(
                coords[blocks[:, j]], xyz[geometry_ids], rtol=0, atol=1e-15
            )
        if len(blocks) != len(groups[pair]):
            raise ValueError(f"Open or incomplete interface: {name}")
        boundaries[name] = dict(
            line=line,
            tags=pair,
            blocks=blocks,
            D=field(curve, "D"),
            separation_max=field(curve, "separation_max"),
        )
    return boundaries
