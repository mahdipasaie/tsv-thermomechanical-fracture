"""Assemble the initial state without solving the governing equations."""

import numpy as np
from .config import SimulationConfig, FractureInputs
from .materials import assign_materials
from .mesh import create_mesh
from .fields import displacement_spaces, field
from .boundary_conditions import rigid_body_constraints
from .interfaces import build_interfaces


def prepare(config=SimulationConfig(), inputs=FractureInputs(), steps=None):
    steps = config.steps if steps is None else steps
    if steps < 1 or not 0 < config.R_cu < config.R_oxide < config.L / 2:
        raise ValueError("Check load steps and geometry")
    domain, tags, _ = create_mesh(config)
    materials = assign_materials(domain, tags, config)
    regions, u, node_maps = displacement_spaces(domain, tags, config)
    bcs = rigid_body_constraints(u[config.SI].function_space, config.L)
    oxide = regions[config.OXIDE][0]
    d = field(oxide, "d", ("Lagrange", 1))
    H = field(oxide, "H")
    boundaries = build_interfaces(domain, tags, config, u, node_maps)
    return dict(
        domain=domain,
        tags=tags,
        materials=materials,
        config=config,
        inputs=inputs,
        regions=regions,
        u=u,
        bcs=bcs,
        d=d,
        H=H,
        boundaries=boundaries,
        delta_T=np.linspace(0, config.delta_T, steps + 1),
    )


if __name__ == "__main__":
    prepare()
