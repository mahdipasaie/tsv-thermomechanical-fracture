from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:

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