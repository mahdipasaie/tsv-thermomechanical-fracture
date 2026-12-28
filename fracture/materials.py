from dataclasses import dataclass

import numpy as np
from dolfinx import fem

from .config import SimulationConfig


@dataclass(frozen=True)
class Material:

    E: float  # Young's modulus [Pa]
    nu: float  # Poisson's ratio [-]
    alpha: float  # Thermal expansion [1/K]
    k: float  # Thermal conductivity [W/m.K]


COPPER = Material(E=110e9, nu=0.34, alpha=16.5e-6, k=400.0)

OXIDE = Material(E=70e9, nu=0.17, alpha=0.5e-6, k=1.4)

SILICON = Material(E=130e9, nu=0.28, alpha=2.6e-6, k=148.0)


@dataclass
class MaterialFields:

    E: fem.Function
    nu: fem.Function
    alpha: fem.Function
    k: fem.Function


def assign_materials(domain, cell_tags, config):

    # Discontinuous Galerkin space
    V0 = fem.functionspace(domain, ("DG", 0))

    # Create material property fields
    E = fem.Function(V0, name="Youngs_Modulus")
    nu = fem.Function(V0, name="Poisson_Ratio")
    alpha = fem.Function(V0, name="Thermal_Expansion")
    k = fem.Function(V0, name="Thermal_Conductivity")

    # Material ID mapping
    material_map = {config.CU: COPPER, config.OXIDE: OXIDE, config.SI: SILICON}

    # Assign properties to each material region
    for material_id, material in material_map.items():

        cells = cell_tags.find(material_id)

        E.x.array[cells] = material.E
        nu.x.array[cells] = material.nu
        alpha.x.array[cells] = material.alpha
        k.x.array[cells] = material.k

    # Synchronize values
    for field in (E, nu, alpha, k):
        field.x.scatter_forward()

    # Verify material assignment
    if np.any(E.x.array.real <= 0):
        raise ValueError("Some elements have invalid material properties.")

    return MaterialFields(E=E, nu=nu, alpha=alpha, k=k)
