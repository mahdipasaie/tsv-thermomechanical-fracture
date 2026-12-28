"""Run from the repository root with python -m unittest fracture.test_mechanics."""

import unittest

import numpy as np
import ufl
from mechanics import solve_mechanics as original_solve

from .mechanics import degradation, stress, tensile_energy
from .materials import OXIDE
from .prepare import prepare
from .solver import solve_bonded


class MechanicsTests(unittest.TestCase):
    def test_bonded_reference(self):
        model = prepare()
        result = solve_bonded(model)
        u, vm = original_solve(model["domain"], model["materials"], model["config"])
        for name, actual, expected, tol in [
            ("displacement (m)", result.displacement, u, 1e-16),
            ("stress (Pa)", result.von_mises, vm, 1e-3),
        ]:
            a, b = actual.x.array, expected.x.array
            print(name, "max absolute difference", np.max(np.abs(a - b)))
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=tol, equal_nan=False)
        for data in model["boundaries"].values():
            left, right = [
                model["u"][tag].x.array.reshape(-1, 2)[data["blocks"][:, j]]
                for j, tag in enumerate(data["tags"])
            ]
            np.testing.assert_array_equal(left, right)
        self.assertTrue(np.all(result.psi_plus.x.array >= 0))
        model["delta_T"][-1] = 0
        unloaded = solve_bonded(model)
        for f in (unloaded.displacement, unloaded.von_mises, unloaded.psi_plus):
            np.testing.assert_array_equal(f.x.array, 0)
        model["d"].x.array[:] = 0.1
        with self.assertRaises(ValueError):
            solve_bonded(model)

    def test_spectral_split(self):
        k = 1e-8
        self.assertEqual(degradation(0, k), 1)
        self.assertEqual(degradation(1, k), k)
        for a in [np.eye(3), -np.eye(3), np.array([[1, 2, 0], [2, -1, 0], [0, 0, -1]])]:
            e = a * 1e-3
            eig, q = np.linalg.eigh(e)
            ep = (q * np.maximum(eig, 0)) @ q.T
            mu = OXIDE.E / (2 * (1 + OXIDE.nu))
            lam = 2 * mu * OXIDE.nu / (1 - 2 * OXIDE.nu)
            pos = 2 * mu * ep + lam * max(0, e.trace()) * np.eye(3)
            intact = 2 * mu * e + lam * e.trace() * np.eye(3)
            actual = stress(ufl.as_matrix(e.tolist()), OXIDE, d=0.5, kappa=k)
            values = [[float(actual[i, j]) for j in range(3)] for i in range(3)]
            np.testing.assert_allclose(
                values, intact + (degradation(0.5, k) - 1) * pos, atol=1e-6
            )
            self.assertAlmostEqual(
                float(tensile_energy(ufl.as_matrix(e.tolist()), OXIDE)),
                0.5 * np.sum(pos * e),
            )
