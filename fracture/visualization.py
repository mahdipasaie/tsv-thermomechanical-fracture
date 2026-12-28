"""Render the generated mesh without opening a GUI window."""

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Patch
from matplotlib.tri import Triangulation

MESH_IMAGE = Path(__file__).resolve().parent / "figures" / "mesh.png"


def save_mesh(domain, tags, config, path=MESH_IMAGE):
    points = domain.geometry.x[:, :2] * 1e6
    cells = domain.geometry.dofmap
    tri = Triangulation(*points.T, triangles=cells)
    palette = ["#e59a62", "#6adac4", "#aec9e6"]
    labels = ["Copper", "Silicon dioxide", "Silicon"]
    regions = np.full(len(cells), -1)
    for i, tag in enumerate((config.CU, config.OXIDE, config.SI)):
        regions[tags.find(tag)] = i
    if np.any(regions < 0):
        raise ValueError("Unclassified triangle")
    fig = Figure(figsize=(12, 6.6))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.9, wspace=0.22)
    radius = config.R_oxide * 1e6
    for ax, title, limit, width in zip(
        axes,
        ("Full TSV cross-section", "Copper and oxide interfaces"),
        (config.L * 5e5, min(1.27 * radius, config.L * 5e5)),
        (0.14, 0.23),
    ):
        ax.tripcolor(
            tri, facecolors=regions, cmap=ListedColormap(palette), vmin=-0.5, vmax=2.5
        )
        ax.triplot(tri, color="#142b40", linewidth=width, alpha=0.55)
        ax.set(
            aspect="equal",
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            xlabel="x (µm)",
            ylabel="y (µm)",
        )
        ax.set_title(title, loc="left", weight="bold", pad=12, color="#142b40")
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for c, l in zip(palette, labels)],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    return path


def save_results(displacement, vm, config):
    V = displacement.function_space
    xy = V.tabulate_dof_coordinates()[:, :2] * 1e6
    mesh = Triangulation(*xy.T, triangles=V.dofmap.list)
    magnitude = np.linalg.norm(displacement.x.array.reshape(-1, 2), axis=1) * 1e9
    # Keep a separate stress value for each triangle across material jumps.
    stress = vm.x.array.real[vm.function_space.dofmap.list[:, 0]] / 1e6

    fig = Figure(figsize=(12, 5.8), layout="constrained")
    axes = fig.subplots(1, 2)
    fig.suptitle(f"TSV  |  Plane strain  •  ΔT = {config.delta_T:g} K", fontsize=16)
    u = axes[0].tripcolor(mesh, magnitude, shading="gouraud", cmap="viridis", vmin=0)
    s = axes[1].tripcolor(mesh, facecolors=stress, cmap="inferno", vmin=0)
    axes[0].set_title("Displacement magnitude · lower left fixed")
    axes[1].set_title("Von Mises stress · interface detail")
    for ax, field, unit, half_width in zip(
        axes, (u, s), ("nm", "MPa"), (config.L * 5e5, config.R_oxide * 1.5e6)
    ):
        limits = (-half_width, half_width)
        ax.set(
            aspect="equal", xlim=limits, ylim=limits, xlabel="x (µm)", ylabel="y (µm)"
        )
        for radius in (config.R_cu, config.R_oxide):
            ax.add_patch(
                Circle(
                    (0, 0),
                    radius * 1e6,
                    fill=False,
                    edgecolor="white",
                    linewidth=0.7,
                    alpha=0.8,
                )
            )
        fig.colorbar(field, ax=ax, shrink=0.8, label=unit)
    fig.savefig(MESH_IMAGE.with_name("bonded.png"), dpi=200)


def save_damage(model, coupled=False):
    """Show absolute magnitude and spatial variation on the oxide mesh."""
    d = model["d"]
    V = d.function_space
    xy = V.tabulate_dof_coordinates()[:, :2] * 1e6
    tri = Triangulation(*xy.T, triangles=V.dofmap.list)
    values = d.x.array * 100
    cfg = model["config"]
    radius = cfg.R_oxide * 1e6
    width = cfg.t_oxide * 1e6
    fig = Figure(figsize=(12, 5.8), layout="constrained")
    axes = fig.subplots(1, 2)
    fig.suptitle(
        f"Oxide damage  •  {'Coupled AT2' if coupled else 'One-way AT2'}  •  ΔT = {model['delta_T'][-1]:g} K",
        fontsize=15,
    )
    for i, ax in enumerate(axes):
        im = ax.tripcolor(
            tri,
            values,
            shading="gouraud",
            cmap="viridis",
            vmin=values.min() if i else 0,
        )
        ax.set(aspect="equal", xlabel="x (µm)", ylabel="y (µm)")
        fig.colorbar(im, ax=ax, shrink=0.75, label="Damage d (%)")
    axes[0].set_title("Full oxide liner")
    axes[1].set_title("Interface detail · expanded color scale")
    axes[1].set(xlim=(radius - 1.6 * width, radius + 0.4 * width), ylim=(-width, width))
    fig.savefig(
        MESH_IMAGE.with_name("coupled_damage.png" if coupled else "damage.png"), dpi=200
    )


def save_interfaces(states, angles, delta_T, coupled=False):
    """Edge averages for traction and one damage value per interface edge."""
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    fig.suptitle(
        f"Cohesive interfaces  •  ΔT = {delta_T:g} K  •  Illustrative properties"
    )
    for col, name in enumerate(("cu_oxide", "oxide_si")):
        state = states[name]
        theta = np.degrees(angles[name]) % 360
        order = np.argsort(theta)
        traction = state.traction[order].mean(axis=1) / 1e6
        top, bottom = axes[:, col]
        top.set_title(("Copper / oxide", "Oxide / silicon")[col])
        for j, label, color in [(0, "Normal", "#156486"), (1, "Shear", "#c56537")]:
            top.plot(theta[order], traction[:, j], label=label, color=color, lw=1.4)
        top.legend(loc="center right")
        top.set_ylabel("Traction (MPa)")
        bottom.plot(theta[order], state.damage[order], color="#156486", lw=2)
        bottom.set(
            ylim=(-0.04, 1.04), xlabel="Polar angle (°)", ylabel="Interface damage D"
        )
        for ax in (top, bottom):
            ax.set(xlim=(0, 360), xticks=np.arange(0, 361, 60))
            ax.grid(alpha=0.2)
    path = MESH_IMAGE.with_name(
        "coupled_interfaces.png" if coupled else "interfaces.png"
    )
    fig.savefig(path, dpi=180)
    return path
