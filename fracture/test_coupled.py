"""Regression tests for feedback, irreversible state and rejected load steps."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from .config import COHESIVE_EXAMPLE, InterfaceInputs
from .coupled_solver import CoupledSolver
from .cohesive_solver import solve_cohesive
from .prepare import prepare


class CoupledTests(unittest.TestCase):
    @patch("fracture.mesh.save_mesh")
    def test_feedback_and_rollback(self, _):
        m = prepare(inputs=COHESIVE_EXAMPLE)
        solver = CoupledSolver(m)
        solver.step(20)
        fields = [*m["u"].values(), m["H"], m["d"]]
        for data in m["boundaries"].values():
            fields.extend([data["D"], data["separation_max"]])
        old = [f.x.array.copy() for f in fields]
        with self.assertRaises(RuntimeError):
            solver.step(150, max_iter=1)
        for f, ref in zip(fields, old):
            np.testing.assert_array_equal(f.x.array, ref)
        result = solver.step(100)
        self.assertLess(result["force_residual"], 1e-6)
        self.assertGreater(result["peak_d"], 0)
        ref = prepare(inputs=COHESIVE_EXAMPLE)
        solve_cohesive(ref, 100)
        tag = m["config"].OXIDE
        diff = m["u"][tag].x.array - ref["u"][tag].x.array
        self.assertGreater(np.linalg.norm(diff), 1e-13)
        history = m["H"].x.array.copy()
        damage = m["d"].x.array.copy()
        unloaded = solver.step(0)
        self.assertLess(unloaded["peak_u_nm"], 1e-8)
        np.testing.assert_array_equal(m["H"].x.array, history)
        np.testing.assert_allclose(m["d"].x.array, damage, atol=1e-12)

    @patch("fracture.mesh.save_mesh")
    def test_interface_softening(self, _):
        inputs = replace(COHESIVE_EXAMPLE, cu_oxide=InterfaceInputs(1e15, 4e6, 1))
        solver = CoupledSolver(prepare(inputs=inputs))
        cold = solver.step(-100)
        self.assertTrue(0 < cold["D_cu_oxide"] < 1)
        hot = solver.step(100)
        self.assertGreaterEqual(hot["D_cu_oxide"], cold["D_cu_oxide"])
        self.assertGreater(hot["peak_d"], 0)
