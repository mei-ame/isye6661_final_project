from dataclasses import dataclass, field
from typing import List, Literal
import numpy as np
import pandas as pd


@dataclass
class LPProblem:
    """Input LP before adding slack/surplus variables.

    n = num_vars; m = num_constraints (excluding variable bounds).
    Equality form has N = n + number of inequality rows variables and m rows.
    With rank r, a basis has r basic and N-r nonbasic variables; r=m when
    the equality-form rows are independent. Artificial variables are not in N.
    """
    sense: Literal["max", "min"]
    num_vars: int                   # n: input variables before slacks/surplus
    num_constraints: int            # m: input constraint rows
    c: np.ndarray                    # Objective coefficients, shape (n,)
    A: np.ndarray                    # Constraint matrix, shape (m, n)
    ineq_senses: List[str]           # Each in {"<=", "=", ">="}, length m
    b: np.ndarray                    # RHS vector, shape (m,)
    lower_bounds: np.ndarray         # l_j values (float, can be -np.inf), shape (n,)
    upper_bounds: np.ndarray         # u_j values (float, can be +np.inf), shape (n,)
    var_names: List[str]             # e.g., ["x1", "x2"]


@dataclass
class PivotAction:
    """User's chosen move for a single bounded-variable simplex iteration."""
    entering_var: str
    leaving_var: str                 # Name of a basic var OR "BOUND_FLIP"
    leaving_bound: Literal["LOWER", "UPPER"]  # Which bound the leaving/flipping var hits


@dataclass
class SimplexState:
    """Complete snapshot of the algorithm at a given iteration."""
    iteration: int
    tableau_df: pd.DataFrame         # Display-ready tableau for the UI
    current_x: np.ndarray            # Current decision variable values (length n) for graphing
    objective_value: float
    basic_vars: List[str]            # Set B
    nonbasic_lower: List[str]        # Set L (non-basic variables at lower bound)
    nonbasic_upper: List[str]        # Set U (non-basic variables at upper bound)
    status: Literal["IN_PROGRESS", "OPTIMAL", "UNBOUNDED", "INFEASIBLE"] = "IN_PROGRESS"
    feedback_message: str = ""       # Educational feedback / validation error message
    is_valid_step: bool = True       # False if the user picked an illegal pivot
    point_history: List[np.ndarray] = field(default_factory=list)
    basis_history: list = field(default_factory=list)  # Basis plus L/U signatures, for cycle detection.
