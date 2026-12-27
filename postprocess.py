"""Plot the serial P1 displacement and DG0 stress on the original mesh."""
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np


def plot_results(displacement, vm, config):
    V = displacement.function_space
    xy = V.tabulate_dof_coordinates()[:, :2] * 1e6
    mesh = tri.Triangulation(*xy.T, triangles=V.dofmap.list)
    magnitude = np.linalg.norm(displacement.x.array.reshape(-1, 2), axis=1) * 1e9
    # Keep a separate stress value for each triangle across material jumps.
    stress = vm.x.array.real[vm.function_space.dofmap.list[:, 0]] / 1e6

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    fig.suptitle(f"TSV  |  Plane strain  •  ΔT = {config.delta_T:g} K", fontsize=16)
    u = axes[0].tripcolor(mesh, magnitude, shading="gouraud", cmap="viridis", vmin=0)
    s = axes[1].tripcolor(mesh, facecolors=stress, cmap="inferno", vmin=0)
    axes[0].set_title("Displacement magnitude · lower left fixed")
    axes[1].set_title("Von Mises stress · interface detail")
    for ax, field, unit, half_width in zip(
        axes, (u, s), ("nm", "MPa"), (config.L * 5e5, config.R_oxide * 1.5e6)
    ):
        limits = (-half_width, half_width)
        ax.set(aspect="equal", xlim=limits, ylim=limits, xlabel="x (µm)", ylabel="y (µm)")
        for radius in (config.R_cu, config.R_oxide):
            ax.add_patch(plt.Circle((0, 0), radius * 1e6, fill=False,
                                    edgecolor="white", linewidth=0.7, alpha=0.8))
        fig.colorbar(field, ax=ax, shrink=0.8, label=unit)
    return fig
