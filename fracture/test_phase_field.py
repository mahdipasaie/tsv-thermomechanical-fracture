"""AT2 constant-history benchmark with natural boundary conditions."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from .phase_field import solve_phase_field
from .prepare import prepare


class PhaseFieldTests(unittest.TestCase):
    @patch("fracture.mesh.save_mesh")
    def test_uniform_history(self, _):
        model = prepare()
        p = model["inputs"]
        for energy in [0.0, 85000.0, p.oxide_Gc / p.length_scale]:
            model["H"].x.array[:] = energy
            g = solve_phase_field(model)
            source = 2 * (1 - p.residual_stiffness) * energy
            exact = source / (p.oxide_Gc / p.length_scale + source)
            np.testing.assert_allclose(
                model["d"].x.array, exact, rtol=1e-10, atol=1e-14
            )
            np.testing.assert_allclose(
                g.x.array,
                (1 - p.residual_stiffness) * (1 - exact) ** 2 + p.residual_stiffness,
                rtol=1e-10,
            )
        model["inputs"] = replace(p, length_scale=0)
        with self.assertRaises(ValueError):
            solve_phase_field(model)
