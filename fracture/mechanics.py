"""Plane strain constitutive equations. All tensors include the axial component."""

import ufl


def strain(u):
    return ufl.sym(
        ufl.as_matrix(
            ((u[0].dx(0), u[0].dx(1), 0), (u[1].dx(0), u[1].dx(1), 0), (0, 0, 0))
        )
    )


def elastic_strain(u, delta_T, alpha):
    return strain(u) - alpha * delta_T * ufl.Identity(3)


def lame(materials):
    E, nu = materials.E, materials.nu
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def degradation(d, kappa):
    """Normalized residual stiffness, with g(0)=1 and g(1)=kappa."""
    return (1 - kappa) * (1 - d) ** 2 + kappa


def positive_strain(e):
    """Spectral positive part for a symmetric plane-strain tensor with no xz/yz shear."""
    mean = (e[0, 0] + e[1, 1]) / 2
    diff = (e[0, 0] - e[1, 1]) / 2
    radius = ufl.sqrt(diff**2 + e[0, 1] ** 2)
    high = ufl.max_value(mean + radius, 0)
    low = ufl.max_value(mean - radius, 0)
    # At coincident principal strains the deviatoric part vanishes.
    scale = (high - low) / (2 * ufl.conditional(ufl.gt(radius, 0), radius, 1))
    mid = (high + low) / 2
    shear = scale * e[0, 1]
    return ufl.as_matrix(
        (
            (mid + scale * diff, shear, 0),
            (shear, mid - scale * diff, 0),
            (0, 0, ufl.max_value(e[2, 2], 0)),
        )
    )


def tensile_energy(e, materials):
    """Undamaged tensile energy per volume [J/m³] for the future history update."""
    lam, mu = lame(materials)
    ep = positive_strain(e)
    return lam / 2 * ufl.max_value(ufl.tr(e), 0) ** 2 + mu * ufl.inner(ep, ep)


def stress(e, materials, *, d=None, kappa=None):
    """Use d only on the oxide. Omitting d gives linear intact elasticity."""
    lam, mu = lame(materials)
    sigma = 2 * mu * e + lam * ufl.tr(e) * ufl.Identity(3)
    if d is None:
        return sigma
    if kappa is None or not 0 < kappa < 1:
        raise ValueError("Specify residual stiffness between zero and one")
    tensile = 2 * mu * positive_strain(e) + lam * ufl.max_value(
        ufl.tr(e), 0
    ) * ufl.Identity(3)
    return sigma + (degradation(d, kappa) - 1) * tensile


def equilibrium(V, materials, delta_T):
    """Bonded, traction-free weak form with a prescribed uniform temperature change."""
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    e = elastic_strain(u, delta_T, materials.alpha)
    return ufl.system(ufl.inner(stress(e, materials), strain(v)) * ufl.dx)


def von_mises(sigma):
    dev = ufl.dev(sigma)
    return ufl.sqrt(1.5 * ufl.inner(dev, dev))
