"""Staggered thermoelasticity, AT2 and mixed-mode cohesive damage (serial)."""

import numpy as np
import ufl
from dolfinx import fem, default_scalar_type
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve
from .cohesive_solver import bulk_system, jump_operator
from .cohesive import response
from .materials import OXIDE
from .mechanics import elastic_strain, strain, stress, tensile_energy
from .phase_field import weak_form


class CoupledSolver:
    def __init__(self, model):
        self.model = model
        self.bulk, self.unit, self.offsets, self.free = bulk_system(model, 1.0)
        self.ops = {
            name: jump_operator(model, data, self.offsets, len(self.unit))
            for name, data in model["boundaries"].items()
        }
        tag = model["config"].OXIDE
        self.start = self.offsets[tag]
        # Trial fields are separate from all committed state.
        self.u = fem.Function(model["u"][tag].function_space)
        self.d = fem.Function(model["d"].function_space)
        self.H = fem.Function(model["H"].function_space)
        V = self.u.function_space
        self.load = fem.Constant(V.mesh, default_scalar_type(0))
        e = elastic_strain(self.u, self.load, OXIDE.alpha)
        p = model["inputs"]
        # Reuse the intact stiffness. Return lost tensile stress to the RHS.
        loss = stress(e, OXIDE) - stress(e, OXIDE, d=self.d, kappa=p.residual_stiffness)
        self.correction = fem.form(
            ufl.inner(loss, strain(ufl.TestFunction(V))) * ufl.dx
        )
        self.energy = fem.Expression(
            tensile_energy(e, OXIDE), self.H.function_space.element.interpolation_points
        )
        a, b = weak_form(self.d.function_space, self.H, p)
        self.a, self.b = fem.form(a), fem.form(b)
        self.cached = None
        self.factor = None

    def interfaces(self, u):
        return {
            name: response(
                (B @ u).reshape(-1, 2, 2),
                self.model["boundaries"][name]["separation_max"].x.array,
                getattr(self.model["inputs"], name),
            )
            for name, (B, _, _) in self.ops.items()
        }

    def mechanical_step(self, rhs, states):
        # Reuse the factorization only while every quadrature stiffness agrees.
        if self.cached is None or any(
            not np.array_equal(state.stiffness, self.cached[name])
            for name, state in states.items()
        ):
            A = self.bulk
            for name, (B, w, _) in self.ops.items():
                A = A + B.T @ sparse.diags(w * states[name].stiffness.ravel()) @ B
            self.factor = splu(A[self.free][:, self.free].tocsc())
            self.cached = {name: s.stiffness for name, s in states.items()}
        u = np.zeros_like(rhs)
        u[self.free] = self.factor.solve(rhs[self.free])
        return u

    def oxide_step(self):
        self.H.interpolate(self.energy)
        np.maximum(self.H.x.array, self.model["H"].x.array, out=self.H.x.array)
        A = fem.assemble_matrix(self.a).to_scipy().tocsc(copy=True)
        d = spsolve(A, fem.assemble_vector(self.b).array)
        if not np.isfinite(d).all() or d.min() < -1e-10 or d.max() > 1 + 1e-10:
            raise RuntimeError("Invalid phase field")
        self.d.x.array[:] = np.maximum(self.model["d"].x.array, np.clip(d, 0, 1))

    def step(self, delta_T, max_iter=50, tol=1e-6):
        """Advance to a temperature offset in K, committing only on convergence."""
        m = self.model
        u = np.concatenate([m["u"][tag].x.array for tag in self.offsets])
        self.d.x.array[:] = m["d"].x.array
        self.load.value = default_scalar_type(delta_T)
        oxide = slice(self.start, self.start + self.u.x.array.size)
        self.u.x.array[:] = u[oxide]
        states = self.interfaces(u)
        thermal = self.unit * delta_T
        rhs = thermal.copy()
        rhs[oxide] += fem.assemble_vector(self.correction).array
        for iteration in range(1, max_iter + 1):
            prev_u, prev_d, prev_states = u, self.d.x.array.copy(), states
            u = self.mechanical_step(rhs, states)
            self.u.x.array[:] = u[oxide]
            self.oxide_step()
            states = self.interfaces(u)
            rhs = thermal.copy()
            rhs[oxide] += fem.assemble_vector(self.correction).array
            residual = self.bulk @ u - rhs
            for name, (B, w, _) in self.ops.items():
                residual += B.T @ (w * states[name].traction.ravel())
            errors = dict(
                relative_u=np.linalg.norm(u - prev_u) / (np.linalg.norm(u) + 1e-18),
                change_d=np.max(abs(self.d.x.array - prev_d)),
                change_D=max(
                    np.max(abs(s.damage - prev_states[n].damage))
                    for n, s in states.items()
                ),
                force_residual=np.linalg.norm(residual[self.free])
                / max(np.linalg.norm(thermal[self.free]), 1e-12),
            )
            if all(value < tol for value in errors.values()):
                break
        else:
            raise RuntimeError(
                f"No convergence at delta_T={delta_T:g} K after {max_iter} iterations"
            )
        for tag, start in self.offsets.items():
            x = m["u"][tag].x.array
            x[:] = u[start : start + len(x)]
        m["H"].x.array[:] = self.H.x.array
        m["d"].x.array[:] = self.d.x.array
        for name, s in states.items():
            data = m["boundaries"][name]
            data["D"].x.array[:] = s.damage
            data["separation_max"].x.array[:] = s.maximum
        return dict(
            delta_T_K=delta_T,
            iterations=iteration,
            peak_u_nm=np.linalg.norm(u.reshape(-1, 2), axis=1).max() * 1e9,
            peak_H_J_m3=self.H.x.array.max(),
            peak_d=self.d.x.array.max(),
            **{f"D_{n}": s.damage.max() for n, s in states.items()},
            **errors,
        )
