"""Bounded-variable primal simplex, following Tovey §6.1.

n counts original variables; m counts input rows; N includes slack/surplus
variables. B denotes the basis matrix; basic/nonbasic lists identify columns.
Tableau columns are B^-1 A; the objective row is negative reduced costs.
The Value column holds current basic values and the current objective, as in
Tovey's bounded-variable tableau (not B^-1 b when nonbasic bounds are nonzero).
"""
from dataclasses import replace
import numpy as np
import pandas as pd
from state_schema import SimplexState
from algorithm_math import (
    TOL, equality_form, initialize, chosen_basic_solution, make_state, reduced_costs,
    improving_variables, step_details, advance, basis_signature, degenerate_variables,
)
from feasibility import has_feasible_region, dependent_constraint_rows


def numerical_state(problem, state):
    """Recover all N values from B and the nonbasic bound assignments."""
    model = equality_form(problem)
    lookup = {name:j for j,name in enumerate(model.names)}
    basis = [lookup[name] for name in state.basic_vars]
    x = np.zeros(len(model.c))
    for name in state.nonbasic_lower:
        j = lookup[name]; x[j] = model.lower[j]
    for name in state.nonbasic_upper:
        j = lookup[name]; x[j] = model.upper[j]
    return make_state(model, basis, x, state.iteration)


def _ray_message(model, data, details):
    direction = np.zeros(len(model.c))
    direction[data['basis']] = -details['h']
    direction[details['k']] = details['direction']
    vector = ', '.join(f'{v:g}' for v in direction[:model.n])
    point = ', '.join(f'{v:g}' for v in data['x'][:model.n])
    return (f'Unbounded objective: {model.names[details["k"]]} can move without reaching a finite bound. '
            f'For θ ≥ 0, the original variables follow x = ({point}) + θ({vector}).')


def _export(model, data, history, message, basis_history=None):
    basis = data['basis']
    transformed = np.linalg.solve(model.A[:,basis],model.A)
    costs = reduced_costs(model,data)
    objective = float(model.c @ data['x'])
    table = np.vstack((np.r_[-costs,objective],np.column_stack((transformed,data['x'][basis]))))
    table[np.abs(table)<1e-12] = 0.
    df = pd.DataFrame(table,index=['x0']+[model.names[j] for j in basis],columns=model.names+['Value'])
    candidates = improving_variables(model,data)
    status = 'IN_PROGRESS'
    if not candidates:
        status = 'OPTIMAL'
        message += ' No nonbasic variable can improve the objective; the current solution is optimal.'
    else:
        for k,_ in candidates:
            details = step_details(model,data,k)
            if np.isinf(details['theta']):
                status = 'UNBOUNDED'
                message += ' '+_ray_message(model,data,details)
                break
    return SimplexState(
        iteration=data['iteration'],tableau_df=df,current_x=data['x'][:model.n].copy(),
        objective_value=objective,basic_vars=[model.names[j] for j in basis],
        nonbasic_lower=[model.names[j] for j in data['lower']],
        nonbasic_upper=[model.names[j] for j in data['upper']],status=status,
        basis_history=list(basis_history) if basis_history is not None else [basis_signature(data)],
        feedback_message=message,point_history=[np.array(p,copy=True) for p in history],
    )


def initialize_simplex(problem, nonbasic_bounds=None):
    if not has_feasible_region(problem):
        return SimplexState(0,pd.DataFrame(),np.zeros(problem.num_vars),float('nan'),[],[],[],
                            status='INFEASIBLE',feedback_message='No feasible region. The given constraints must have a feasible region.')
    dependencies = dependent_constraint_rows(problem)
    if dependencies:
        raise ValueError('Dependent constraint rows. '+' '.join(dependencies)
                         +' Remove or revise the listed dependent constraints and build again.')
    model = equality_form(problem)
    data = initialize(model) if nonbasic_bounds is None else chosen_basic_solution(model, nonbasic_bounds)
    return _export(model,data,[data['x'][:model.n]],
                   'Initialized a feasible basis with nonbasic variables at their lower or upper bounds.')


def execute_pivot_step(problem,current_state,action):
    def invalid(message):
        # Retain the point, tableau, basis, and iteration on a rejected action.
        return replace(current_state,is_valid_step=False,feedback_message=message)
    if current_state.status != 'IN_PROGRESS':
        return invalid(f'No step is available: the current status is {current_state.status}.')
    model = equality_form(problem)
    data = numerical_state(problem,current_state)
    if action.entering_var not in model.names:
        return invalid('Choose a nonbasic entering variable from L or U.')
    k = model.names.index(action.entering_var)
    candidates = dict(improving_variables(model,data))
    if k not in candidates:
        return invalid(f'{action.entering_var} cannot enter: it must be nonbasic, able to move, and have an improving reduced cost for its bound and objective sense.')
    details = step_details(model,data,k)
    if not np.isfinite(details['theta']):
        return _export(model,data,current_state.point_history,_ray_message(model,data,details))
    valid = []
    for item in details['ratios']:
        if not np.isfinite(item['theta']) or abs(item['theta']-details['theta']) > TOL:
            continue
        name = 'BOUND_FLIP' if item['flip'] else model.names[item['j']]
        valid.append((name,item['bound'],item))
    selected = next((item for name,bound,item in valid if name==action.leaving_var and bound==action.leaving_bound),None)
    if selected is None:
        options = '; '.join(f'{name} to {bound.lower()}' for name,bound,_ in valid)
        return invalid(f'The minimum ratio is θ = {details["theta"]:g}. Choose {options}. The selected action would not stop at the first bound reached.')
    details['winner'] = selected  # Accept any tied minimum selected by the user.
    new_data = advance(model,data,details)
    if selected['flip']:
        message = (f'Bound flip: {action.entering_var} moved to its {action.leaving_bound.lower()} bound '
                   f'with θ = {details["theta"]:g}. B is unchanged; basic-variable values were updated.')
    else:
        message = (f'{action.entering_var} entered; {action.leaving_var} left at its '
                   f'{action.leaving_bound.lower()} bound. θ = {details["theta"]:g}.')
    if details['theta'] <= TOL:
        message += ' This is a valid zero-length pivot: the basis changes but the point and objective stay unchanged.'
    previous = list(getattr(current_state, 'basis_history', [])) or [basis_signature(data)]
    signature = basis_signature(new_data)
    if signature in previous:
        return invalid('Cycle prevented: this step repeats a previous basis and L/U assignments. Choose another tied action, use Show solution for an unseen step, or Undo Step if no unseen step remains.')
    history = current_state.point_history+[new_data['x'][:model.n].copy()]
    return _export(model,new_data,history,message,previous+[signature])


def get_hint(problem,current_state,mode="Without tableau",topic="Entering variable"):
    """Give the calculation to perform, never a selected variable or ratio."""
    if topic == "Entering variable":
        source = ("Read each nonbasic column in the first row (x₀) and reverse its sign to obtain the reduced cost. "
                  if mode == "With tableau" else
                  r"For each nonbasic variable, calculate $\pi_j=c_j-c_B^TB^{-1}A_{:,j}$. ")
        signs = ("For maximization, seek a positive reduced cost in L or a negative one in U."
                 if problem.sense == "max" else
                 "For minimization, seek a negative reduced cost in L or a positive one in U.")
        return source+signs+" A variable fixed at equal lower and upper bounds cannot move."
    if topic == "Leaving variable / bounds":
        source = ("Read the entering column below the x₀ row to obtain $h_B$. "
                  if mode == "With tableau" else r"Solve $Bh_B=A_{:,k}$ for the entering variable. ")
        return source + (r"If $k\in U$, reverse the sign of $h_B$. For $h_i>0$, calculate $(x_{B_i}-l_{B_i})/h_i$; "
                         r"for $h_i<0$, calculate $(u_{B_i}-x_{B_i})/(-h_i)$. "
                         r"Compare these with $u_k-l_k$. Which is the smallest? Ignore $h_i=0$ and infinite limits.")
    return ("Check whether any nonbasic variable can improve the objective when moved away from its current bound. "
            "If none can, what conclusion follows? If one can, check all basic-variable bounds and its opposite bound: "
            "does any finite step limit stop that movement?")
