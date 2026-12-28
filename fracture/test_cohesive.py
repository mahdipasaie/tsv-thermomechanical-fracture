import unittest
from unittest.mock import patch
from dataclasses import replace
import numpy as np

from .cohesive import response, thresholds
from .cohesive_solver import solve_cohesive
from .config import COHESIVE_EXAMPLE, InterfaceInputs
from .prepare import prepare


class CohesiveTests(unittest.TestCase):
    def test_energy_and_strength(self):
        p = COHESIVE_EXAMPLE.cu_oxide
        start, end = thresholds(p)
        distance = np.array([0, start, (start + end) / 2, end])
        for axis in [[1.0, 0.0], [0.0, -1.0], [0.6, 0.8]]:
            jump = distance[:, None, None] * np.array(axis)
            state = response(jump, np.zeros(len(distance)), p)
            t = state.traction[:, 0] @ axis
            np.testing.assert_allclose(t, [0, p.strength, p.strength / 2, 0], atol=1e-6)
            self.assertAlmostEqual(
                np.sum(np.diff(distance) * (t[:-1] + t[1:]) / 2), p.fracture_energy
            )
        with self.assertRaises(ValueError):
            thresholds(InterfaceInputs(1, 2, 1))

    def test_contact_and_unloading(self):
        p = COHESIVE_EXAMPLE.cu_oxide
        start, end = thresholds(p)
        old = np.array([0, end / 2, end])
        jump = np.array([[[-start, 0]], [[start / 2, 0]], [[-start, start]]])
        state = response(jump, old, p)
        np.testing.assert_array_equal(state.maximum, old)
        self.assertEqual(state.damage[0], 0)
        self.assertTrue(0 < state.damage[1] < 1)
        self.assertEqual(state.damage[2], 1)
        np.testing.assert_allclose(state.traction[[0, 2], 0], [[-p.strength, 0]] * 2)
        self.assertAlmostEqual(
            state.traction[1, 0, 0] / p.strength, (1 - state.damage[1]) / 2
        )

    @patch("fracture.mesh.save_mesh")
    def test_assembly(self, _):
        m = prepare(inputs=COHESIVE_EXAMPLE)
        hot, _, err = solve_cohesive(m, 100)
        self.assertLess(err, 1e-8)
        for state in hot.values():
            self.assertTrue(np.all(state.traction[..., 0] < 0))
            np.testing.assert_array_equal(state.damage, 0)
        cold, _, _ = solve_cohesive(m, -100)
        for name, state in cold.items():
            np.testing.assert_allclose(state.traction, -hot[name].traction, atol=1e-3)
        # Artificial weak interface forces softening. A rejected iterate must
        # not write either displacement or history into the accepted state.
        m["inputs"] = replace(COHESIVE_EXAMPLE, cu_oxide=InterfaceInputs(1e19, 90e6, 2))
        old = m["u"][1].x.array.copy()
        with self.assertRaises(RuntimeError):
            solve_cohesive(m, -120, max_iter=1)
        np.testing.assert_array_equal(m["u"][1].x.array, old)
        np.testing.assert_array_equal(m["boundaries"]["cu_oxide"]["D"].x.array, 0)

    @patch("fracture.mesh.save_mesh")
    def test_softening_and_reclosure(self, _):
        # Deliberately compliant interface for a stable displacement-driven test.
        inputs = replace(COHESIVE_EXAMPLE, cu_oxide=InterfaceInputs(1e15, 4e6, 1))
        m = prepare(inputs=inputs)
        cold, _, _ = solve_cohesive(m, -100)
        damage = cold["cu_oxide"].damage
        self.assertTrue(np.all((damage > 0) & (damage < 1)))
        hot, _, _ = solve_cohesive(m, 100)
        np.testing.assert_allclose(hot["cu_oxide"].damage, damage, atol=1e-7)
        self.assertTrue(np.all(hot["cu_oxide"].traction[..., 0] < 0))
