"""Independent checks of the serial P1 weak forms using NumPy element sums."""

import unittest
from unittest.mock import patch
import numpy as np
from dolfinx import fem
from .config import COHESIVE_EXAMPLE, PHASE_FIELD_CONFIG
from .coupled_solver import CoupledSolver
from .materials import COPPER, OXIDE, SILICON
from .prepare import prepare


def elements(u):
    V = u.function_space
    nodes = V.dofmap.list
    x = V.tabulate_dof_coordinates()[nodes, :2]
    J = x[:, 1:] - x[:, :1]
    area = abs(np.linalg.det(J)) / 2
    grad = np.linalg.inv(J) @ np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    return nodes, x, area, grad


def independent_bulk(solver, tag, material, T):
    """Direct engineering stress integration. Includes axial thermal strain."""
    m = solver.model
    u = m["u"][tag]
    nodes, x, area, grad = elements(u)
    gu = grad @ u.x.array.reshape(-1, 2)[nodes]
    e = np.zeros((len(nodes), 3, 3))
    e[:, :2, :2] = (gu + gu.transpose(0, 2, 1)) / 2
    e -= np.eye(3) * material.alpha * T
    E, nu = material.E, material.nu
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    tr = np.trace(e, axis1=1, axis2=2)
    stress = 2 * mu * e + lam * tr[:, None, None] * np.eye(3)
    if tag == m["config"].OXIDE:
        eig, Q = np.linalg.eigh(e)
        pos = eig.clip(0)
        ep = (Q * pos[:, None, :]) @ Q.transpose(0, 2, 1)
        tp = tr.clip(0)
        energy = lam / 2 * tp**2 + mu * (pos**2).sum(axis=1)
        # Exact cell mean of (1-d)^2 using the consistent triangle mass matrix.
        d = m["d"]
        local = d.x.array[d.function_space.dofmap.list]
        z = 1 - local
        avg = (z.sum(axis=1) ** 2 + (z * z).sum(axis=1)) / 12
        loss = (1 - m["inputs"].residual_stiffness) * (1 - avg)
        stress -= loss[:, None, None] * (
            2 * mu * ep + lam * tp[:, None, None] * np.eye(3)
        )
    local_force = area[:, None, None] * (grad.transpose(0, 2, 1) @ stress[:, :2, :2])
    force = np.zeros_like(u.x.array.reshape(-1, 2))
    np.add.at(force, nodes, local_force)
    return force, stress, energy if tag == m["config"].OXIDE else None


def phase_residual(m):
    p = m["inputs"]
    d, H = m["d"], m["H"]
    nodes, _, area, grad = elements(d)
    h = H.x.array[H.function_space.dofmap.list[:, 0]]
    drive = 2 * (1 - p.residual_stiffness) * h
    stiff = p.oxide_Gc * p.length_scale * (grad.transpose(0, 2, 1) @ grad)
    mass = (np.ones((3, 3)) + np.eye(3)) / 12
    A = stiff + (p.oxide_Gc / p.length_scale + drive)[:, None, None] * mass
    lhs = np.zeros_like(d.x.array)
    rhs = lhs.copy()
    np.add.at(lhs, nodes, area[:, None] * np.einsum("eij,ej->ei", A, d.x.array[nodes]))
    np.add.at(rhs, nodes, area[:, None] * drive[:, None] / 3)
    return np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs)


def audit(solver, T):
    m = solver.model
    c = m["config"]
    forces = {}
    checks = {}
    for tag, mat in [(c.CU, COPPER), (c.OXIDE, OXIDE), (c.SI, SILICON)]:
        forces[tag], sigma, energy = independent_bulk(solver, tag, mat, T)
        if tag == c.CU:
            dev = (
                sigma - np.trace(sigma, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
            )
            checks["Cu_VM_MPa"] = np.sqrt(1.5 * (dev**2).sum(axis=(1, 2))).max() / 1e6
        if tag == c.OXIDE:
            H = m["H"]
            history = H.x.array[H.function_space.dofmap.list[:, 0]]
            checks["H_relative"] = np.linalg.norm(history - energy) / np.linalg.norm(
                energy
            )
            _, x, _, _ = elements(m["d"])
            checks["h_max_nm"] = (
                np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2).max() * 1e9
            )
    scale = sum(np.linalg.norm(f) for f in forces.values())
    # For intact interfaces with equal stiffness the exact edge integral
    # is K times the consistent line mass matrix in Cartesian coordinates.
    for name, inner, outer in [
        ("cu_oxide", c.CU, c.OXIDE),
        ("oxide_si", c.OXIDE, c.SI),
    ]:
        b = m["boundaries"][name]
        assert not np.any(b["D"].x.array)
        pair = b["blocks"][:, [b["tags"].index(inner), b["tags"].index(outer)]]
        xy = m["u"][inner].function_space.tabulate_dof_coordinates()[pair[:, 0], :2]
        order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))
        edge = np.column_stack([order, np.roll(order, -1)])
        l = np.linalg.norm(xy[edge[:, 1]] - xy[edge[:, 0]], axis=1)
        jump = (
            m["u"][outer].x.array.reshape(-1, 2)[pair[:, 1]]
            - m["u"][inner].x.array.reshape(-1, 2)[pair[:, 0]]
        )
        K = getattr(m["inputs"], name).stiffness
        checks[name + "_normal_MPa"] = (
            K * np.mean((jump * xy).sum(axis=1) / np.linalg.norm(xy, axis=1)) / 1e6
        )
        f = K * l[:, None, None] / 6 * (np.array([[2, 1], [1, 2]]) @ jump[edge])
        np.add.at(forces[inner], pair[edge, 0], -f)
        np.add.at(forces[outer], pair[edge, 1], f)
    checks["mechanics_relative"] = (
        sum(np.linalg.norm(f) for f in forces.values()) / scale
    )
    checks["AT2_relative"] = phase_residual(m)
    return checks


class AuditTests(unittest.TestCase):
    @patch("fracture.mesh.save_mesh")
    def test_direct_assembly(self, _):
        for T in [100, -100]:
            solver = CoupledSolver(prepare(inputs=COHESIVE_EXAMPLE))
            solver.step(T, tol=1e-9)
            r = audit(solver, T)
            for key in ("mechanics_relative", "AT2_relative", "H_relative"):
                self.assertLess(r[key], 1e-8)
            for n in ("cu_oxide", "oxide_si"):
                self.assertLess(T * r[n + "_normal_MPa"], 0)


if __name__ == "__main__":
    with patch("fracture.mesh.save_mesh"):
        s = CoupledSolver(prepare(config=PHASE_FIELD_CONFIG, inputs=COHESIVE_EXAMPLE))
        for t in s.model["delta_T"][1:]:
            row = s.step(t)
        print(row)
        print(audit(s, t))
