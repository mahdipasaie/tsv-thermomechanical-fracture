import numpy as np
from mechanics import solve_mechanics
from postprocess import plot_results
from config import SimulationConfig

from mesh import (
    create_mesh,
    print_mesh_info,
    plot_mesh
)

from materials import (
    assign_materials,
    print_material_info
)


def main():

    # Simulation parameters
    config = SimulationConfig()

    # Mesh generation
    domain, cell_tags, facet_tags = create_mesh(config)

    print_mesh_info(domain, cell_tags, config)

    # Material assignment
    materials = assign_materials(
        domain,
        cell_tags,
        config
    )

    print_material_info(materials)

    displacement, vm = solve_mechanics(domain, materials, config)
    magnitude = np.linalg.norm(displacement.x.array.reshape(-1, 2), axis=1)
    print(f"Plane strain, temperature change {config.delta_T:g} K")
    print(f"Peak displacement (lower left fixed): {magnitude.max()*1e9:.3f} nm")
    print(f"Peak von Mises stress: {vm.x.array.real.max()/1e6:.3f} MPa")

    # Visualization
    plot_results(displacement, vm, config)
    plot_mesh(domain, cell_tags)


if __name__ == "__main__":
    main()