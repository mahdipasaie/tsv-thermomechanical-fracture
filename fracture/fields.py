import numpy as np
from dolfinx import fem, mesh


def field(domain, name, element=("DG", 0)):
    return fem.Function(fem.functionspace(domain, element), name=name)


def displacement_spaces(domain, tags, config):
    # Separate P1 spaces permit opposite sides to move independently.
    regions, u, node_maps = {}, {}, {}
    for tag in (config.CU, config.OXIDE, config.SI):
        regions[tag] = mesh.create_submesh(domain, 2, tags.find(tag))
        u[tag] = field(regions[tag][0], f"u_{tag}", ("Lagrange", 1, (2,)))
        part, _, vertex_map, _ = regions[tag]
        vertices = np.arange(part.topology.index_map(0).size_local, dtype=np.int32)
        parent = vertex_map.sub_topology_to_topology(vertices, inverse=False)
        # P1 triangle vertex order matches the local displacement block order.
        part.topology.create_connectivity(2, 0)
        cells = part.topology.connectivity(2, 0)
        dofs = u[tag].function_space.dofmap
        node_maps[tag] = {}
        for i in range(part.topology.index_map(2).size_local):
            node_maps[tag].update(zip(parent[cells.links(i)], dofs.cell_dofs(i)))
        if len(node_maps[tag]) != len(vertices):
            raise ValueError("Incomplete displacement map")
    return regions, u, node_maps
