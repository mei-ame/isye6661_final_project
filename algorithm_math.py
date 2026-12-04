"""Numerical bounded-primal walkthrough: Tovey §6.1 and the user's six steps.

n=input variables, m=constraint rows, N=variables including slack/surplus.
B in the UI is the basis matrix; basis/nonbasic below store column indices.
Zero-length pivots are allowed. Repeated basis/bound states are blocked by the engine.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

TOL = 1e-8

@dataclass
class Model:
    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    names: list
    sense: str
    n: int


def equality_form(problem):
    n, m = problem.num_vars, problem.num_constraints
    rows = [i for i, sign in enumerate(problem.ineq_senses) if sign != '=']
    A = np.column_stack((problem.A, np.zeros((m, len(rows)))))
    names = list(problem.var_names)
    for k, i in enumerate(rows):
        A[i, n+k] = 1 if problem.ineq_senses[i] == '<=' else -1
        names.append(f'x{n+k+1}')
    return Model(A, problem.b.copy(), np.r_[problem.c, np.zeros(len(rows))],
                 np.r_[problem.lower_bounds, np.zeros(len(rows))],
                 np.r_[problem.upper_bounds, np.full(len(rows), np.inf)], names, problem.sense, n)


class InfeasibleBasicSolution(ValueError):
    """A finite basic solution whose values violate bounds."""
    def __init__(self, message, x):
        super().__init__(message)
        self.x = np.array(x, copy=True)


def make_state(model, basis, x, iteration=0):
    basis = list(basis)
    nonbasic = [j for j in range(len(model.c)) if j not in basis]
    x = np.array(x, dtype=float, copy=True)
    lower, upper = [], []
    for j in nonbasic:
        dl, du = abs(x[j]-model.lower[j]), abs(x[j]-model.upper[j])
        if dl <= TOL and dl <= du:
            lower.append(j); x[j] = model.lower[j]
        elif du <= TOL:
            upper.append(j); x[j] = model.upper[j]
        else:
            raise ValueError('A nonbasic variable must be at a finite bound.')
    B = model.A[:, basis]
    x[basis] = np.linalg.solve(B, model.b-model.A[:, nonbasic]@x[nonbasic])
    if not np.all(np.isfinite(x)):
        raise ValueError('The basis solve did not give finite values.')
    violations = []
    for j in basis:
        if x[j] < model.lower[j] - TOL:
            violations.append(f'{model.names[j]} = {x[j]:g} is below its lower bound of {model.lower[j]:g}')
        elif x[j] > model.upper[j] + TOL:
            violations.append(f'{model.names[j]} = {x[j]:g} is above its upper bound of {model.upper[j]:g}')
    if violations:
        values = ', '.join(f'{name} = {value:g}' for name, value in zip(model.names, x))
        raise InfeasibleBasicSolution(f'This basic solution is infeasible. The equations give {values}. '
                         + '. '.join(violations) + '.', x)
    return dict(basis=basis, nonbasic=nonbasic, lower=lower, upper=upper, x=x, iteration=iteration)


def chosen_basic_solution(model, nonbasic_bounds):
    """Fix the chosen nonbasic variables at finite bounds and solve for the rest."""
    m, N = model.A.shape
    if len(nonbasic_bounds) != N - m:
        raise ValueError(f'Choose exactly {N-m} nonbasic variables. You selected {len(nonbasic_bounds)}.')
    x = np.zeros(N)
    for name, side in nonbasic_bounds.items():
        if name not in model.names or side not in ('LOWER', 'UPPER'):
            raise ValueError('Choose a model variable and a lower or upper bound.')
        j = model.names.index(name)
        x[j] = model.lower[j] if side == 'LOWER' else model.upper[j]
        if not np.isfinite(x[j]):
            raise ValueError(f'{name} has no finite {side.lower()} bound.')
    basis = [j for j, name in enumerate(model.names) if name not in nonbasic_bounds]
    if np.linalg.matrix_rank(model.A[:, basis]) < m:
        raise ValueError('The selected basic columns are linearly dependent. Choose a different set of nonbasic variables.')
    return make_state(model, basis, x)


def initialize(model):
    m, N = model.A.shape
    # linprog minimizes: the worst value for a maximizer is min cᵀx.
    opposite = model.c if model.sense == 'max' else -model.c
    if N - model.n == m:
        # When the worst corner of the variable box is feasible, the slack
        # basis already attains the opposite optimum (including objective ties).
        corner = np.where(opposite[:model.n] < 0, model.upper[:model.n], model.lower[:model.n])
        if np.all(np.isfinite(corner)):
            try:
                return make_state(model, range(model.n, N), np.r_[corner, np.zeros(m)])
            except ValueError:
                pass
    free = np.isneginf(model.lower) & np.isposinf(model.upper)
    if free.any() and np.linalg.matrix_rank(model.A[:, free]) < free.sum():
        raise ValueError('The feasible region contains a line. Its unrestricted variables cannot all be basic, so there is no starting vertex.')
    bounds = list(zip(model.lower, model.upper))
    result = linprog(opposite, A_eq=model.A, b_eq=model.b, bounds=bounds, method='highs-ds')
    if result.status == 3:
        result = linprog(np.zeros(N), A_eq=model.A, b_eq=model.b, bounds=bounds, method='highs-ds')
    if not result.success:
        raise ValueError('Could not construct a feasible starting basis.')
    x = result.x
    # With free variables the solver may return a point inside an optimal face.
    # Keep its active bounds and move on that face until a basis can contain
    # all variables that are strictly between bounds.
    while True:
        required = np.flatnonzero((x > model.lower + TOL) & (x < model.upper - TOL)).tolist()
        if not required:
            break
        directions = null_space(model.A[:, required])
        if directions.shape[1] == 0:
            break
        direction = directions[:, 0]
        hits = [(float((bound - x[j]) / d), j, bound)
                for j, d in zip(required, direction) if d != 0
                for bound in (model.lower[j], model.upper[j]) if np.isfinite(bound)]
        if not hits:
            raise ValueError('Could not construct a numerically reliable starting basis.')
        step, hit, bound = min(hits, key=lambda item: abs(item[0]))
        x[required] += step * direction
        x[hit] = bound
    # Prefer slack/surplus columns when several bases represent the same vertex.
    others = sorted((j for j in range(N) if j not in required), key=lambda j: j < model.n)
    for extra in combinations(others, m-len(required)):
        basis = required+list(extra)
        if np.linalg.matrix_rank(model.A[:,basis]) == m:
            try:
                return make_state(model,basis,x)
            except (ValueError,np.linalg.LinAlgError):
                continue
    raise ValueError('Could not construct a numerically reliable starting basis.')


def reduced_costs(model, state):
    B = model.A[:,state['basis']]
    multipliers = np.linalg.solve(B.T, model.c[state['basis']])
    return model.c-model.A.T@multipliers


def improving_variables(model, state):
    costs = reduced_costs(model,state)
    sign = 1 if model.sense == 'max' else -1
    candidates=[]
    for j in state['nonbasic']:
        direction = 1 if j in state['lower'] else -1
        gain = sign * direction * costs[j]
        if model.upper[j]-model.lower[j] > TOL and gain > TOL:
            candidates.append((j,gain))
    return sorted(candidates,key=lambda pair:pair[0])


def step_details(model,state,k):
    direction = 1 if k in state['lower'] else -1
    h = direction*np.linalg.solve(model.A[:,state['basis']],model.A[:,k])
    ratios=[]
    for i,j in enumerate(state['basis']):
        if h[i] > TOL:
            numerator=state['x'][j]-model.lower[j]; denominator=h[i]; bound='LOWER'
        elif h[i] < -TOL:
            numerator=model.upper[j]-state['x'][j]; denominator=-h[i]; bound='UPPER'
        else:
            continue
        theta=max(0.,numerator/denominator)
        ratios.append(dict(j=j,row=i,numerator=numerator,denominator=denominator,theta=theta,bound=bound,flip=False))
    width=model.upper[k]-model.lower[k]
    ratios.append(dict(j=k,row=None,numerator=width,denominator=1.,theta=width,bound='UPPER' if direction==1 else 'LOWER',flip=True))
    theta=min(item['theta'] for item in ratios)
    winners=[item for item in ratios if np.isfinite(theta) and abs(item['theta']-theta)<=TOL]
    # Smallest variable index breaks ties, including the entering bound-flip limit.
    winner=sorted(winners,key=lambda item:item['j'])[0] if winners else None
    return dict(k=k,direction=direction,h=h,ratios=ratios,theta=theta,winner=winner)


def advance(model,state,details):
    if not np.isfinite(details['theta']):
        raise ValueError('Unbounded objective: there is no finite next basic solution.')
    x=state['x'].copy(); basis=state['basis'].copy()
    k,theta,winner=details['k'],details['theta'],details['winner']
    x[basis]-=theta*details['h']; x[k]+=details['direction']*theta
    if not winner['flip']:
        basis[winner['row']]=k
    return make_state(model,basis,x,state['iteration']+1)


def basis_signature(data):
    """Column ordering does not change a basis; bound assignments do matter."""
    return (tuple(sorted(data['basis'])), tuple(sorted(data['lower'])), tuple(sorted(data['upper'])))


def degenerate_variables(model, data):
    return [j for j in data['basis'] if
            abs(data['x'][j]-model.lower[j]) <= TOL or abs(data['x'][j]-model.upper[j]) <= TOL]


def unseen_step(model, data, visited=(), preferred=None):
    """Smallest-index valid move to an unseen basis/bound state.

    Manual choices can reach a dead end under the no-repeat restriction. Return
    None there so the UI asks for undo, rather than promising bounded Bland.
    """
    candidates=[j for j,gain in improving_variables(model,data)]
    if preferred in candidates:
        candidates.remove(preferred);candidates.insert(0,preferred)
    visited=set(visited)
    for k in candidates:
        details=step_details(model,data,k)
        if not np.isfinite(details['theta']): return details
        tied=sorted([item for item in details['ratios'] if abs(item['theta']-details['theta'])<=TOL],key=lambda item:item['j'])
        for item in tied:
            choice=dict(details,winner=item)
            if basis_signature(advance(model,data,choice)) not in visited:
                return choice
    return None
