import gmsh
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from matplotlib.colors import ListedColormap
from mpi4py import MPI
from dolfinx.io import gmsh as gmshio

from config import SimulationConfig


# ============================================================
# 1. GEOMETRY CREATION
# ============================================================

def create_geometry(config: SimulationConfig):

    occ = gmsh.model.occ

    silicon = occ.addRectangle(
        -config.L / 2,
        -config.L / 2,
        0,
        config.L,
        config.L
    )

    oxide = occ.addDisk(
        0, 0, 0,
        config.R_oxide,
        config.R_oxide
    )

    copper = occ.addDisk(
        0, 0, 0,
        config.R_cu,
        config.R_cu
    )

    # Partition overlapping geometries
    _, mapping = occ.fragment(
        [(2, silicon)],
        [(2, oxide), (2, copper)]
    )

    occ.synchronize()

    # Identify regions using Boolean operation mapping
    silicon_regions = set(mapping[0])
    oxide_regions = set(mapping[1])
    copper_regions = set(mapping[2])

    regions = {
        config.CU: copper_regions,
        config.OXIDE: oxide_regions - copper_regions,
        config.SI: silicon_regions - oxide_regions
    }

    for material_id, entities in regions.items():
        if len(entities) != 1:
            raise ValueError(
                f"Invalid geometry for material {material_id}"
            )

    return regions


# ============================================================
# 2. MATERIAL TAGGING
# ============================================================

def assign_physical_groups(regions, config):

    material_names = {
        config.CU: "Copper",
        config.OXIDE: "Oxide",
        config.SI: "Silicon"
    }

    for material_id, entities in regions.items():

        tags = [tag for dim, tag in entities]

        gmsh.model.addPhysicalGroup(
            2, tags, material_id
        )

        gmsh.model.setPhysicalName(
            2,
            material_id,
            material_names[material_id]
        )


# ============================================================
# 3. IDENTIFY INTERFACES
# ============================================================

def identify_interfaces():

    curves = gmsh.model.getEntities(1)

    interfaces = []

    for dim, tag in curves:

        adjacent_surfaces, _ = (
            gmsh.model.getAdjacencies(dim, tag)
        )

        if len(adjacent_surfaces) == 2:
            interfaces.append(tag)

    if len(interfaces) != 2:
        raise ValueError(
            "Expected two internal interfaces."
        )

    return interfaces


# ============================================================
# 4. MESH REFINEMENT
# ============================================================

def refine_mesh(config, interfaces):

    gmsh.option.setNumber(
        "Mesh.MeshSizeMin", config.h_min
    )

    gmsh.option.setNumber(
        "Mesh.MeshSizeMax", config.h_max
    )

    field = gmsh.model.mesh.field

    distance = field.add("Distance")

    field.setNumbers(
        distance, "CurvesList", interfaces
    )

    field.setNumber(distance, "Sampling", 1000)

    threshold = field.add("Threshold")

    field.setNumber(threshold, "InField", distance)
    field.setNumber(threshold, "SizeMin", config.h_min)
    field.setNumber(threshold, "SizeMax", config.h_max)
    field.setNumber(threshold, "DistMin", config.dist_min)
    field.setNumber(threshold, "DistMax", config.dist_max)

    field.setAsBackgroundMesh(threshold)

    gmsh.option.setNumber(
        "Mesh.MeshSizeExtendFromBoundary", 0
    )

    gmsh.option.setNumber(
        "Mesh.MeshSizeFromPoints", 0
    )

    gmsh.option.setNumber(
        "Mesh.MeshSizeFromCurvature", 0
    )

    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)


# ============================================================
# 5. CREATE FENICSX MESH
# ============================================================

def create_mesh(config: SimulationConfig):

    comm = MPI.COMM_WORLD

    if comm.size != 1:
        raise RuntimeError(
            "This implementation currently supports serial execution."
        )

    gmsh.initialize()

    try:

        gmsh.model.add("TSV")

        regions = create_geometry(config)

        assign_physical_groups(regions, config)

        interfaces = identify_interfaces()

        refine_mesh(config, interfaces)

        # Generate triangular mesh
        gmsh.model.mesh.generate(2)

        # Transfer mesh to FEniCSx
        mesh_data = gmshio.model_to_mesh(
            gmsh.model,
            comm,
            rank=0,
            gdim=2
        )

        domain = mesh_data.mesh
        cell_tags = mesh_data.cell_tags
        facet_tags = mesh_data.facet_tags

        if cell_tags is None:
            raise RuntimeError(
                "Material tags were not transferred."
            )

        return domain, cell_tags, facet_tags

    finally:

        gmsh.finalize()


# ============================================================
# 6. MESH STATISTICS
# ============================================================

def print_mesh_info(domain, cell_tags, config):

    num_nodes = domain.geometry.x.shape[0]

    num_cells = domain.topology.index_map(2).size_local

    cu_cells = cell_tags.find(config.CU)
    oxide_cells = cell_tags.find(config.OXIDE)
    si_cells = cell_tags.find(config.SI)

    total = (
        len(cu_cells)
        + len(oxide_cells)
        + len(si_cells)
    )

    print("\n" + "=" * 45)
    print("          FEniCSx MESH STATISTICS")
    print("=" * 45)

    print(f"Nodes:             {num_nodes:,}")
    print(f"Total elements:    {num_cells:,}")
    print(f"Copper elements:   {len(cu_cells):,}")
    print(f"Oxide elements:    {len(oxide_cells):,}")
    print(f"Silicon elements:  {len(si_cells):,}")

    print("=" * 45)

    if total != num_cells:
        raise ValueError(
            "Some elements have missing material tags."
        )


# ============================================================
# 7. MESH VISUALIZATION
# ============================================================

def plot_mesh(domain, cell_tags):

    # Convert coordinates to micrometers
    points = domain.geometry.x[:, :2] * 1e6

    cells = domain.geometry.dofmap

    triangulation = mtri.Triangulation(
        points[:, 0],
        points[:, 1],
        cells
    )

    materials = np.zeros(len(cells), dtype=int)

    materials[cell_tags.indices] = cell_tags.values

    cmap = ListedColormap([
        "#C87533",
        "#79D6A4",
        "#77AADD"
    ])

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 7)
    )

    for ax in axes:

        ax.tripcolor(
            triangulation,
            facecolors=materials,
            cmap=cmap,
            vmin=0.5,
            vmax=3.5
        )

        ax.triplot(
            triangulation,
            color="black",
            linewidth=0.2,
            alpha=0.6
        )

        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")

    axes[0].set_title("Computational Domain")

    axes[1].set_title("Refined TSV Interfaces")
    axes[1].set_xlim(-7, 7)
    axes[1].set_ylim(-7, 7)

    plt.tight_layout()
    return fig


# ============================================================
# 8. STANDALONE MESH TEST
# ============================================================

if __name__ == "__main__":

    config = SimulationConfig()

    domain, cell_tags, facet_tags = create_mesh(config)

    print_mesh_info(domain, cell_tags, config)

    plot_mesh(domain, cell_tags)
    plt.show()
