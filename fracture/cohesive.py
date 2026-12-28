"""Bilinear mixed-mode law with equal opening and shear properties."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Response:
    maximum: np.ndarray
    damage: np.ndarray
    stiffness: np.ndarray
    traction: np.ndarray


def thresholds(p):
    values = (p.stiffness, p.strength, p.fracture_energy)
    if any(x is None or not np.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Specify positive finite K, strength and fracture energy")
    onset = p.strength / p.stiffness
    failure = 2 * p.fracture_energy / p.strength
    if onset >= failure:
        raise ValueError("Final separation must exceed initiation separation")
    return onset, failure


def response(jump, previous, p):
    """Local [edge, Gauss point, normal/shear] jumps in m. No history mutation."""
    onset, failure = thresholds(p)
    normal, shear = jump[..., 0], jump[..., 1]
    # DG0 history uses the RMS energy-equivalent separation of an edge.
    effective = np.sqrt(np.mean(np.maximum(normal, 0) ** 2 + shear**2, axis=1))
    maximum = np.maximum(previous, effective)
    damage = np.clip(
        failure / (failure - onset) * (1 - onset / np.maximum(maximum, onset)), 0, 1
    )
    damage = np.where(maximum >= failure, 1.0, damage)
    stiffness = np.full(jump.shape, float(p.stiffness))
    stiffness *= 1 - damage[:, None, None]
    stiffness[..., 0] = np.where(normal < 0, p.stiffness, stiffness[..., 0])
    return Response(maximum, damage, stiffness, stiffness * jump)
