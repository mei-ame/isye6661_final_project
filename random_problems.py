"""Small, feasible bounded LPs for hand practice (n<=4, m<=6, N<=10)."""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog


def _candidate(graph_only=True, seed=None, shape_seed=None, corners=None):
    rng = np.random.default_rng(seed)
    n = 2 if graph_only else int(rng.integers(2, 5))
    lower = rng.integers(-5, 6, n)
    upper = lower + rng.integers(2, 6, n)
    lower_inf = rng.random(n) < 0.20
    upper_inf = rng.random(n) < 0.20
    missing = lower_inf | upper_inf
    if missing.any():
        # Give free variables a lower constraint. Each remaining unbounded
        # direction is stopped by one shared inequality. All terms in that
        # inequality have a finite lower limit, so none can escape to infinity.
        rows, rhs = [], []
        for j in np.flatnonzero(lower_inf & upper_inf):
            row = np.zeros(n, dtype=int); row[j] = -1
            rows.append(row); rhs.append(-lower[j])
        row = np.zeros(n, dtype=int)
        row[upper_inf] = 1
        row[lower_inf & ~upper_inf] = -1
        anchor = np.where(row < 0, upper, lower)
        rows.append(row)
        rhs.append(int(row @ anchor + rng.integers(2, 6)))
        A, b = np.array(rows), np.array(rhs)
        m = len(rows)
    else:
        # Finite bounds already provide a bounded starting box.
        A, b = np.empty((0, n)), np.empty(0)
        m = 0
    bounds = [(None if lower_inf[j] else float(lower[j]),
               None if upper_inf[j] else float(upper[j])) for j in range(n)]
    # Find a strictly interior point using all inequalities and finite bounds.
    H, rhs = list(A), list(b)
    for j in range(n):
        unit = np.eye(n)[j]
        if not lower_inf[j]: H.append(-unit); rhs.append(-lower[j])
        if not upper_inf[j]: H.append(unit); rhs.append(upper[j])
    H, rhs = np.asarray(H), np.asarray(rhs)
    interior = linprog(np.r_[np.zeros(n), -1.],
                       A_ub=np.column_stack((H, np.linalg.norm(H, axis=1))),
                       b_ub=rhs, bounds=[(None, None)]*n+[(0, None)], method='highs')
    if not interior.success or interior.x[-1] <= 1e-8:
        raise RuntimeError('Could not construct an interior practice point.')
    center = interior.x[:n]
    if shape_seed is not None:
        rng = np.random.default_rng(shape_seed)
    if corners == 3:
        # Move the protected point near a corner so a deep cut can leave a triangle.
        vertex = linprog(rng.normal(size=n), A_ub=A if len(b) else None,
                         b_ub=b if len(b) else None, bounds=bounds, method='highs')
        center = .05*center + .95*vertex.x
    directions = []
    for _ in range(min(1 if corners == 3 else int(rng.integers(1, 5)), 6-m)):
        # Mixed signs cut different corners. Prefer orientations separated
        # from previous cuts rather than a succession of parallel halfspaces.
        candidates = rng.integers(-3, 4, (64, n))
        candidates = candidates[np.count_nonzero(candidates, axis=1) >= 2]
        normalized = candidates / np.linalg.norm(candidates, axis=1)[:, None]
        choice = int(np.argmin(np.max(normalized @ np.array(directions).T, axis=1))) if directions else 0
        row = candidates[choice]
        directions.append(normalized[choice])
        result = linprog(-row, A_ub=A if len(b) else None,
                         b_ub=b if len(b) else None, bounds=bounds, method='highs')
        if not result.success:
            raise RuntimeError('Could not construct a bounded practice problem.')
        start, maximum = float(row @ center), float(-result.fun)
        fraction = rng.uniform(.05, .2) if corners == 3 else rng.uniform(.35, .85)
        target = start + fraction * (maximum-start)
        cutoff = round(target * 2) / 2
        if not start + 1e-8 < cutoff < maximum - 1e-8:
            cutoff = target
        A = np.vstack((A, row))
        b = np.r_[b, cutoff]
        m += 1
    # Remove redundant rows one at a time, accounting for variable bounds.
    # Sequential removal retains one representative of equivalent constraints.
    i = 0
    while i < len(b):
        other_A, other_b = np.delete(A, i, axis=0), np.delete(b, i)
        result = linprog(-A[i], A_ub=other_A if len(other_b) else None,
                         b_ub=other_b if len(other_b) else None,
                         bounds=bounds, method='highs', options={'presolve': False})
        if result.success and -result.fun <= b[i] + 1e-8:
            A, b = other_A, other_b
        else:
            i += 1
    m = len(b)
    sense = str(rng.choice(['max','min']))
    c = rng.integers(-5,6,n)
    j = int(rng.integers(n))
    c[j] = int(rng.integers(1,6)) * (1 if sense=='max' else -1)
    return {
        'sense': sense, 'num_vars': n, 'num_constraints': m,
        'c': c.astype(float).tolist(), 'A': A.astype(float).tolist(),
        'ineq': ['<=']*m, 'b': b.astype(float).tolist(),
        'lb': lower.astype(float).tolist(), 'ub': upper.astype(float).tolist(),
        'lb_inf': lower_inf.tolist(), 'ub_inf': upper_inf.tolist(),
        'source': f'Random practice: n = {n}, m = {m}, N = {n+m}, N − m = {n}. The feasible region is bounded.',
    }


def extreme_point_count(problem):
    """Count distinct 2D corners, including finite variable bounds."""
    A, b = list(problem['A']), list(problem['b'])
    for j in range(2):
        unit = np.eye(2)[j]
        if not problem['lb_inf'][j]: A.append(-unit); b.append(-problem['lb'][j])
        if not problem['ub_inf'][j]: A.append(unit); b.append(problem['ub'][j])
    A, b = np.asarray(A), np.asarray(b)
    vertices = []
    for i, j in combinations(range(len(b)), 2):
        if abs(np.linalg.det(A[[i, j]])) < 1e-9: continue
        point = np.linalg.solve(A[[i, j]], b[[i, j]])
        if np.all(A @ point <= b+1e-7) and not any(np.linalg.norm(point-v) < 1e-6 for v in vertices):
            vertices.append(point)
    return len(vertices)


def generate_problem(graph_only=True, seed=None):
    rng = np.random.default_rng(seed)
    layout_seed = int(rng.integers(2**32))
    target = int(rng.choice([3, 4, 5, 6, 7], p=[.05, .15, .40, .30, .10]))
    best, distance = None, float('inf')
    for _ in range(60):
        problem = _candidate(graph_only, layout_seed, int(rng.integers(2**32)), target)
        if problem['num_vars'] != 2:
            return problem
        count = extreme_point_count(problem)
        if abs(count-target) < distance:
            best, distance = problem, abs(count-target)
        if count == target:
            return problem
        # A 7-sided polygon needs seven inequalities including variable bounds.
        # With no finite bounds the six-row cap makes this impossible.
        if target == 7 and all(problem['lb_inf']) and all(problem['ub_inf']):
            target = 6
    return best
