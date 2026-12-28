"""Run with python main.py or python -m fracture.main."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "fracture"

import argparse
import csv
from .coupled_solver import CoupledSolver
import numpy as np
from .config import PHASE_FIELD_CONFIG, COHESIVE_EXAMPLE
from .cohesive_solver import solve_cohesive
from .visualization import save_interfaces
from .phase_field import solve_phase_field
from .history import update_history
from .solver import solve_bonded
from .prepare import prepare
from .mesh import print_mesh_info
from .visualization import MESH_IMAGE, save_results, save_damage


def run_coupled():
    model = prepare(config=PHASE_FIELD_CONFIG, inputs=COHESIVE_EXAMPLE)
    solver = CoupledSolver(model)
    path = MESH_IMAGE.with_name("coupled.csv")
    print("Coupled ramp with illustrative interface properties")
    with path.open("w", newline="") as stream:
        for step, load in enumerate(model["delta_T"][1:], 1):
            row = solver.step(load)
            if step == 1:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if step % 10 == 0 or step == 1:
                print(
                    f"Step {step}, {load:g} K, iterations {row['iterations']}, peak d {row['peak_d']:.7g}",
                    flush=True,
                )
    save_damage(model, coupled=True)
    u = np.concatenate([model["u"][tag].x.array for tag in solver.offsets])
    angles = {n: op[2] for n, op in solver.ops.items()}
    save_interfaces(solver.interfaces(u), angles, load, coupled=True)
    print(path)


def main():
    parser = argparse.ArgumentParser(description="TSV fracture simulations")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--coupled",
        action="store_true",
        help="Incremental coupled AT2 and cohesive simulation",
    )
    modes.add_argument(
        "--cohesive",
        action="store_true",
        help="Use independent materials with cohesive tractions and intact bulk",
    )
    args = parser.parse_args()
    if args.coupled:
        return run_coupled()
    if args.cohesive:
        model = prepare(config=PHASE_FIELD_CONFIG, inputs=COHESIVE_EXAMPLE)
        load = model["delta_T"][-1]
        print(f"Illustrative cohesive inputs, intact bulk, single step to {load:g} K")
        states, angles, error = solve_cohesive(model, load)
        print(f"Relative force residual {error:.3e}")
        for name, state in states.items():
            normal = state.traction[..., 0] / 1e6
            shear = abs(state.traction[..., 1]).max() / 1e6
            print(
                f"{name}: normal {normal.min():.3f} to {normal.max():.3f} MPa, peak |shear| {shear:.3f} MPa, peak D {state.damage.max():.6g}"
            )
        print(save_interfaces(states, angles, load))
        return
    model = prepare(config=PHASE_FIELD_CONFIG)
    print_mesh_info(model["domain"], model["tags"], model["config"])
    print("Mesh image", MESH_IMAGE)
    ramp = model["delta_T"]
    print(
        f"Temperature change {ramp[0]:g} to {ramp[-1]:g} K in {len(ramp)-1} increments"
    )
    print(
        "Displacement nodes by tag",
        {k: v.x.array.size // 2 for k, v in model["u"].items()},
    )
    print(
        "Oxide damage nodes",
        model["d"].x.array.size,
        "history cells",
        model["H"].x.array.size,
    )
    for name, data in model["boundaries"].items():
        print(
            name,
            len(data["blocks"]),
            "paired nodes,",
            data["D"].x.array.size,
            "damage cells",
        )
    result = solve_bonded(model)
    history = update_history(model, result.psi_plus)
    print(f"Peak oxide history {history.x.array.max():.4f} J/m³")
    peak = np.linalg.norm(result.displacement.x.array.reshape(-1, 2), axis=1).max()
    print(f"Bonded reference at final load, peak displacement {peak*1e9:.4f} nm")
    print(f"Peak von Mises stress {result.von_mises.x.array.max()/1e6:.4f} MPa")
    print(f"Peak tensile energy density {result.psi_plus.x.array.max():.4f} J/m³")
    stiffness = solve_phase_field(model)
    damage = model["d"].x.array
    print(f"One-way oxide damage {damage.min():.8g} to {damage.max():.8g}")
    print(f"Minimum tensile stiffness factor {stiffness.x.array.min():.8g}")
    save_damage(model)
    save_results(result.displacement, result.von_mises, model["config"])


if __name__ == "__main__":
    main()
