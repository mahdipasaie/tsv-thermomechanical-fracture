"""Check parent-to-oxide mapping, rollback and actual mechanical unloading."""

import unittest
import numpy as np

from .fields import field
from .history import trial_history, update_history
from .prepare import prepare
from .solver import solve_bonded


class HistoryTests(unittest.TestCase):
    def test_local_maximum(self):
        model = prepare()
        history = model["H"]
        psi = field(model["domain"], "psi")

        # Compare independently using DG0 coordinates on both meshes.
        def profile(f):
            x = f.function_space.tabulate_dof_coordinates()[:, 0]
            return 100 + 1e6 * x

        psi.x.array[:] = profile(psi)
        expected = profile(history)
        np.testing.assert_allclose(trial_history(model, psi), expected)
        np.testing.assert_array_equal(history.x.array, 0)
        update_history(model, psi)
        psi.x.array[:] = 200 - profile(psi)
        update_history(model, psi)
        peak = np.maximum(expected, 200 - expected)
        np.testing.assert_allclose(history.x.array, peak)
        psi.x.array[:] = np.nan
        with self.assertRaises(ValueError):
            update_history(model, psi)
        np.testing.assert_allclose(history.x.array, peak)

    def test_unloading(self):
        model = prepare()
        result = solve_bonded(model)
        peak = update_history(model, result.psi_plus).x.array.copy()
        self.assertGreater(peak.max(), 0)
        model["delta_T"][-1] = 0
        unloaded = solve_bonded(model)
        np.testing.assert_array_equal(unloaded.psi_plus.x.array, 0)
        update_history(model, unloaded.psi_plus)
        np.testing.assert_array_equal(model["H"].x.array, peak)
