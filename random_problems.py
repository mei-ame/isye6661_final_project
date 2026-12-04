"""Small, feasible bounded LPs for hand practice (n<=4, m<=3, N<=7)."""
import numpy as np


def generate_problem(graph_only=True, seed=None, unrestricted=False):
    rng = np.random.default_rng(seed)
    n = 2 if graph_only else int(rng.integers(2, 5))
    m = int(rng.integers(2 if unrestricted else 1, 4))
    lower = rng.integers(0, 2, n)
    upper = lower + rng.integers(2, 6, n)
    A = rng.integers(1, 4, (m, n))
    # The lower-bound point is strictly feasible. Each row also cuts off part
    # of the variable box, so constraints are meaningful in the exercise.
    capacity = A @ (upper-lower)
    b = A @ lower + np.maximum(1, (capacity*rng.uniform(.3,.7,m)).astype(int))
    sense = str(rng.choice(['max','min']))
    c = rng.integers(-5,6,n)
    j = int(rng.integers(n))
    c[j] = int(rng.integers(1,6)) * (1 if sense=='max' else -1)
    signs = ['<=']*m
    infinite = [False]*n
    if unrestricted:
        # The other variables stay bounded. Opposite row senses bound x_j
        # indirectly, and x_j = -1 is feasible with the others at lower.
        infinite[j] = True
        signs[-1] = '>='
        b[-1] = A[-1] @ lower - A[-1, j] * (lower[j] + 1)
    description = f'x{j+1} is unrestricted.' if unrestricted else 'All variable bounds are finite.'
    return {
        'sense': sense, 'num_vars': n, 'num_constraints': m,
        'c': c.astype(float).tolist(), 'A': A.astype(float).tolist(),
        'ineq': signs, 'b': b.astype(float).tolist(),
        'lb': lower.astype(float).tolist(), 'ub': upper.astype(float).tolist(),
        'lb_inf': infinite.copy(), 'ub_inf': infinite,
        'source': f'Random practice: n = {n}, m = {m}, N = {n+m}, N − m = {n}. {description} The feasible region is bounded.',
    }
