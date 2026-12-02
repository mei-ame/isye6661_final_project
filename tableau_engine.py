import numpy as np
import pandas as pd
from state_schema import LPProblem, PivotAction, SimplexState


def initialize_simplex(problem: LPProblem) -> SimplexState:
    """
    TODO:
    1. Convert `problem` to standard form with slack/surplus/artificial variables.
    2. Compute initial basic feasible solution (Phase I if needed) with B, L, U sets.
    3. Build the initial bounded-variable simplex tableau as a pandas DataFrame.
    4. Return a populated SimplexState.
    """
    # --- PLACEHOLDER IMPLEMENTATION (Replace with real initialization) ---
    n, m = problem.num_vars, problem.num_constraints
    slack_names = [f"s{i+1}" for i in range(m)]
    all_vars = problem.var_names + slack_names

    # Mock initial tableau: rows = slacks + obj row, cols = all_vars + RHS
    data = np.hstack([problem.A, np.eye(m), problem.b.reshape(-1, 1)])
    obj_row = np.hstack([-problem.c, np.zeros(m), [0.0]])
    table = np.vstack([data, obj_row])

    df = pd.DataFrame(
        table,
        index=slack_names + ["z"],
        columns=all_vars + ["RHS"],
    )

    init_x = np.where(np.isfinite(problem.lower_bounds), problem.lower_bounds, 0.0)
    init_z = float(np.dot(problem.c, init_x))

    return SimplexState(
        iteration=0,
        tableau_df=df,
        current_x=init_x,
        objective_value=init_z,
        basic_vars=slack_names,
        nonbasic_lower=list(problem.var_names),
        nonbasic_upper=[],
        status="IN_PROGRESS",
        feedback_message="Initialized mock tableau. Select an entering variable and leaving action.",
        point_history=[init_x.copy()],
    )


def execute_pivot_step(
    problem: LPProblem,
    current_state: SimplexState,
    action: PivotAction,
) -> SimplexState:
    """
    TODO:
    1. Validate `action.entering_var` (check reduced cost sign for L vs U and max vs min).
    2. Compute ratio test across:
       - basic vars hitting their lower bounds
       - basic vars hitting their upper bounds
       - entering var hitting its own opposite bound (bound flip: u_k - l_k)
    3. Validate `action.leaving_var` and `action.leaving_bound`.
       If invalid, return a copy of `current_state` with `is_valid_step=False`
       and a helpful `feedback_message` explaining why.
    4. Perform the pivot (or bound flip), update B, L, U, `current_x`, `objective_value`,
       and append the new `current_x` to `point_history`.
    5. Check optimality / unboundedness and update `status`.
    """
    # --- PLACEHOLDER IMPLEMENTATION (Replace with real bounded-simplex pivot) ---
    new_x = current_state.current_x.copy()
    new_B = list(current_state.basic_vars)
    new_L = list(current_state.nonbasic_lower)
    new_U = list(current_state.nonbasic_upper)

    if action.leaving_var == "BOUND_FLIP":
        if action.entering_var in new_L:
            new_L.remove(action.entering_var)
            new_U.append(action.entering_var)
            idx = problem.var_names.index(action.entering_var) if action.entering_var in problem.var_names else -1
            if idx >= 0 and np.isfinite(problem.upper_bounds[idx]):
                new_x[idx] = problem.upper_bounds[idx]
        elif action.entering_var in new_U:
            new_U.remove(action.entering_var)
            new_L.append(action.entering_var)
            idx = problem.var_names.index(action.entering_var) if action.entering_var in problem.var_names else -1
            if idx >= 0 and np.isfinite(problem.lower_bounds[idx]):
                new_x[idx] = problem.lower_bounds[idx]
        msg = f"[Mock] Bound flip executed on {action.entering_var}."
    else:
        # Mock basis swap
        if action.entering_var in new_L:
            new_L.remove(action.entering_var)
        elif action.entering_var in new_U:
            new_U.remove(action.entering_var)

        if action.leaving_var in new_B:
            new_B.remove(action.leaving_var)
            if action.leaving_bound == "UPPER":
                new_U.append(action.leaving_var)
            else:
                new_L.append(action.leaving_var)
        new_B.append(action.entering_var)

        # Nudge mock x slightly so you can verify the graph marker moves
        if len(new_x) >= 1:
            new_x[0] += 0.5
        msg = (
            f"[Mock] Pivoted {action.entering_var} in, "
            f"{action.leaving_var} out to {action.leaving_bound} bound."
        )

    new_z = float(np.dot(problem.c, new_x))
    new_history = current_state.point_history + [new_x.copy()]

    return SimplexState(
        iteration=current_state.iteration + 1,
        tableau_df=current_state.tableau_df.copy(),
        current_x=new_x,
        objective_value=new_z,
        basic_vars=new_B,
        nonbasic_lower=new_L,
        nonbasic_upper=new_U,
        status="IN_PROGRESS",
        feedback_message=msg,
        is_valid_step=True,
        point_history=new_history,
    )


def get_hint(problem: LPProblem, current_state: SimplexState) -> str:
    """
    TODO:
    Inspect reduced costs and ratio test to return a pedagogical hint without
    doing the step automatically (e.g., 'Check reduced cost of x2 in set L').
    """
    return "Hint PLACEHOLDER: Check the reduced costs of non-basic variables in L (want > 0 for max) and U (want < 0 for max)."