"""Check the input LP before rendering or initializing the tableau.

n is the input variable count; m is the input constraint-row count.
N includes added slack/surplus variables; the solver handles conversion itself.
"""
import numpy as np
from scipy.optimize import linprog


def has_feasible_region(problem):
    """Return feasibility, or raise if the solver cannot determine it.

    A zero objective tests existence only, so an unbounded feasible region
    is accepted. Equalities, both inequality senses, and bounds are included.
    """
    if np.any(problem.lower_bounds > problem.upper_bounds):
        return False
    inequalities, rhs, equalities, eq_rhs = [], [], [], []
    for row, sense, value in zip(problem.A, problem.ineq_senses, problem.b):
        if sense == "=":
            equalities.append(row)
            eq_rhs.append(value)
        elif sense in ("<=", ">="):
            sign = 1 if sense == "<=" else -1
            inequalities.append(sign * row)
            rhs.append(sign * value)
        else:
            raise ValueError(f"Unknown constraint sign: {sense}")
    result = linprog(
        np.zeros(problem.num_vars),
        A_ub=np.asarray(inequalities) if inequalities else None,
        b_ub=np.asarray(rhs) if inequalities else None,
        A_eq=np.asarray(equalities) if equalities else None,
        b_eq=np.asarray(eq_rhs) if equalities else None,
        bounds=[(None if np.isneginf(lo) else lo,
                 None if np.isposinf(hi) else hi)
                for lo, hi in zip(problem.lower_bounds, problem.upper_bounds)],
        method="highs",
    )
    if result.success:
        return True
    if result.status == 2:
        return False
    raise RuntimeError("Feasibility could not be determined. Check the input values and numerical scale.")


def dependent_constraint_rows(problem):
    """Describe dependent equality-form rows using original 1-based numbering.

    Each inequality has its own slack/surplus column. Row scaling makes the
    rank test insensitive to multiplying an input equation by a constant.
    Keep an independent subset in input order and explain each later row.
    """
    inequality_rows = [i for i, sign in enumerate(problem.ineq_senses) if sign != "="]
    matrix = np.zeros((problem.num_constraints, problem.num_vars + len(inequality_rows)))
    matrix[:, :problem.num_vars] = problem.A
    for j, i in enumerate(inequality_rows):
        matrix[i, problem.num_vars+j] = 1 if problem.ineq_senses[i] == "<=" else -1
    scales = np.max(np.abs(matrix), axis=1)
    scales = np.where(scales > 0, scales, 1.)
    normalized = matrix / scales[:, None]
    kept, descriptions = [], []
    for i, row in enumerate(normalized):
        if not kept:
            dependent = not np.any(row)
            coefficients = np.empty(0)
        else:
            coefficients = np.linalg.lstsq(normalized[kept].T, row, rcond=1e-10)[0]
            dependent = np.linalg.norm(normalized[kept].T @ coefficients-row) <= 1e-10 * max(1., np.linalg.norm(row))
        if dependent:
            terms = [f"({coefficient * scales[i] / scales[j]:.6g}) × constraint {j+1}"
                     for j, coefficient in zip(kept, coefficients) if abs(coefficient) > 1e-10]
            descriptions.append(f"Constraint {i+1} = " + (" + ".join(terms) if terms else "a zero row") + ".")
        else:
            kept.append(i)
    return descriptions
