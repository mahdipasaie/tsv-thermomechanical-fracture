from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    steps: int = 100

    # Geometry [m]
    L: float = 40e-6
    R_cu: float = 5e-6
    t_oxide: float = 0.5e-6

    # Mesh parameters [m]
    h_min: float = 0.1e-6
    h_max: float = 1.0e-6

    dist_min: float = 0.5e-6
    dist_max: float = 5.0e-6

    # Temperature [K]
    T_initial: float = 298.15
    T_final: float = 398.15

    # Material IDs
    CU: int = 1
    OXIDE: int = 2
    SI: int = 3

    @property
    def R_oxide(self) -> float:
        return self.R_cu + self.t_oxide

    @property
    def delta_T(self) -> float:
        return self.T_final - self.T_initial


@dataclass(frozen=True)
class InterfaceInputs:
    stiffness: float | None = None  # N/m^3
    strength: float | None = None  # Pa
    fracture_energy: float | None = None  # J/m^2


@dataclass(frozen=True)
class FractureInputs:
    # Provisional PECVD oxide estimates. See PHASE_FIELD.md.
    oxide_Gc: float = 8.22519  # J/m^2
    length_scale: float = 0.09531e-6  # m
    residual_stiffness: float = 1e-8
    cu_oxide: InterfaceInputs = InterfaceInputs()
    oxide_si: InterfaceInputs = InterfaceInputs()


# Refine only the fracture example, retaining the original regression mesh.
PHASE_FIELD_CONFIG = SimulationConfig(h_min=0.035e-6)

# Synthetic demonstration only. Replace each triplet with measured interface data.
COHESIVE_EXAMPLE = FractureInputs(
    cu_oxide=InterfaceInputs(stiffness=1e19, strength=200e6, fracture_energy=2.0),
    oxide_si=InterfaceInputs(stiffness=1e19, strength=200e6, fracture_energy=2.0),
)
