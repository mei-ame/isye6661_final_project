import matplotlib.pyplot as plt
import numpy as np
from state_schema import LPProblem, SimplexState


def render_feasible_region(problem: LPProblem, state: SimplexState) -> plt.Figure:
    """
    TODO:
    1. Plot all constraint boundary lines from `problem.A`, `problem.b`, `problem.ineq_senses`.
    2. Plot variable bound lines (`problem.lower_bounds`, `problem.upper_bounds`).
    3. Shade the feasible polygon (for 2D; optionally add a 3D projection for n=3).
    4. Plot the trajectory from `state.point_history` with directional arrows.
    5. Highlight the current extreme point `state.current_x` and label its coordinates.
    6. Return the Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    if problem.num_vars != 2:
        ax.text(
            0.5, 0.5,
            f"2D Feasible Region Graph requires 2 decision variables.\n(Current problem has {problem.num_vars} variables.)",
            ha="center", va="center", fontsize=11, wrap=True,
        )
        ax.set_axis_off()
        return fig

    # --- PLACEHOLDER PLOT (Replace with full constraint + feasible shading) ---
    l1, l2 = problem.lower_bounds[0], problem.lower_bounds[1]
    u1, u2 = problem.upper_bounds[0], problem.upper_bounds[1]

    # Determine reasonable viewing window
    x_min = l1 - 1 if np.isfinite(l1) else -1
    y_min = l2 - 1 if np.isfinite(l2) else -1
    x_max = (u1 + 2) if np.isfinite(u1) else max(10.0, state.current_x[0] + 3)
    y_max = (u2 + 2) if np.isfinite(u2) else max(10.0, state.current_x[1] + 3)

    # Draw variable box bounds as dashed lines
    if np.isfinite(l1):
        ax.axvline(l1, color="gray", linestyle="--", alpha=0.6, label=f"x1 >= {l1}")
    if np.isfinite(u1):
        ax.axvline(u1, color="gray", linestyle="--", alpha=0.6, label=f"x1 <= {u1}")
    if np.isfinite(l2):
        ax.axhline(l2, color="steelblue", linestyle=":", alpha=0.6, label=f"x2 >= {l2}")
    if np.isfinite(u2):
        ax.axhline(u2, color="steelblue", linestyle=":", alpha=0.6, label=f"x2 <= {u2}")

    # Plot path history of extreme points
    if len(state.point_history) > 1:
        pts = np.array(state.point_history)
        ax.plot(pts[:, 0], pts[:, 1], color="darkorange", linewidth=2, marker="o", label="Simplex Path")

    # Highlight current extreme point
    cx, cy = state.current_x[0], state.current_x[1]
    ax.scatter([cx], [cy], color="crimson", s=110, zorder=5, label=f"Current: ({cx:.2f}, {cy:.2f})")
    ax.annotate(
        f"Iter {state.iteration}\n({cx:.2f}, {cy:.2f})",
        xy=(cx, cy),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="crimson",
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(problem.var_names[0])
    ax.set_ylabel(problem.var_names[1])
    ax.set_title("Feasible Region & Current Extreme Point (Placeholder)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig