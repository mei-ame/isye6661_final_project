"""Numerical bounded-primal walkthrough: Tovey §6.1 and the user's six steps.

n=input variables, m=constraint rows, N=variables including slack/surplus.
B in the UI is the basis matrix; basis/nonbasic below store column indices.
Zero-length pivots are allowed. Repeated basis/bound states are blocked by the engine.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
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


def make_state(model, basis, x, iteration=0):
    basis = list(basis)
    nonbasic = [j for j in range(len(model.c)) if j not in basis]
    x = np.array(x, dtype=float, copy=True)
    lower, upper = [], []
    for j in nonbasic:
        if np.isfinite(model.lower[j]) and abs(x[j]-model.lower[j]) <= TOL:
            lower.append(j); x[j] = model.lower[j]
        elif np.isfinite(model.upper[j]) and abs(x[j]-model.upper[j]) <= TOL:
            upper.append(j); x[j] = model.upper[j]
        else:
            raise ValueError('A nonbasic variable must be at a finite bound.')
    B = model.A[:, basis]
    x[basis] = np.linalg.solve(B, model.b-model.A[:, nonbasic]@x[nonbasic])
    if not np.all(x >= model.lower-TOL) or not np.all(x <= model.upper+TOL):
        raise ValueError('The selected basis does not give a feasible basic solution.')
    return dict(basis=basis, nonbasic=nonbasic, lower=lower, upper=upper, x=x, iteration=iteration)


def initialize(model):
    # Prefer the familiar slack basis and original variables at lower bounds.
    m, N = model.A.shape
    if N-model.n == m and np.all(np.isfinite(model.lower[:model.n])):
        try:
            return make_state(model, range(model.n, N), model.lower.copy())
        except (ValueError, np.linalg.LinAlgError):
            pass
    # Obtain a feasible vertex, then recover a basis: every variable strictly
    # between its bounds must be basic. Bound variables complete the basis.
    result = linprog(np.zeros(N), A_eq=model.A, b_eq=model.b,
                     bounds=[(None if np.isneginf(l) else l, None if np.isposinf(u) else u)
                             for l,u in zip(model.lower,model.upper)], method='highs-ds')
    if not result.success:
        raise ValueError('Could not construct a feasible starting basis.')
    x = result.x
    required = [j for j in range(N) if not (abs(x[j]-model.lower[j]) <= TOL or abs(x[j]-model.upper[j]) <= TOL)]
    others = [j for j in range(N) if j not in required]
    if len(required) <= m:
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
