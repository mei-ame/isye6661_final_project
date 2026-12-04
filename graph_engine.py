"""Plot the full feasible set when its equality-form freedom is two."""
from itertools import combinations
import matplotlib

# Streamlit renders plots in a worker thread, not a macOS GUI event loop.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from display_format import display_name

TOL = 1e-9


def coordinate_system(problem):
    """Return x = offset + transform @ y, using fixed original-variable axes.

    Eliminating equality pivots is equivalent to selecting a fixed dictionary.
    n counts input variables; m counts input constraint rows. Each inequality
    becomes an equality with one added slack/surplus variable; m stays unchanged.
    N = n + number of inequality rows. If equality-form rank is r, there
    are r basic and N-r nonbasic variables (N-m when all rows are independent).
    Do not switch axes when the simplex basis changes.
    """
    n = problem.num_vars
    rows = [i for i, sense in enumerate(problem.ineq_senses) if sense == '=']
    aug = np.column_stack((problem.A[rows], problem.b[rows])).astype(float)
    if len(rows):
        scales = np.max(np.abs(aug[:, :n]), axis=1)
        aug /= np.where(scales > 0, scales, 1)[:, None]
    pivots = []
    for j in range(n):
        r = len(pivots)
        if r == len(rows):
            break
        k = r + np.argmax(np.abs(aug[r:, j]))
        if abs(aug[k, j]) <= TOL:
            continue
        aug[[r, k]] = aug[[k, r]]
        aug[r] /= aug[r, j]
        for i in range(len(rows)):
            if i != r:
                aug[i] -= aug[i, j] * aug[r]
        pivots.append(j)
    for row in aug:
        if np.max(np.abs(row[:n])) <= TOL and abs(row[n]) > TOL:
            raise ValueError('The equality constraints are inconsistent: no feasible region.')
    free = [j for j in range(n) if j not in pivots]
    offset = np.zeros(n)
    transform = np.zeros((n, len(free)))
    transform[free, np.arange(len(free))] = 1
    for i, j in enumerate(pivots):
        offset[j] = aug[i, n]
        transform[j] = -aug[i, free]
    return offset, transform, free


def reduced_constraints(problem, offset, transform):
    """All inequalities and variable bounds as H y <= h."""
    H, h, labels = [], [], []
    def add(a, b, label):
        H.append(a @ transform)
        h.append(b - a @ offset)
        labels.append(label)
    for i, sense in enumerate(problem.ineq_senses):
        if sense != '=':
            sign = 1 if sense == '<=' else -1
            add(sign * problem.A[i], sign * problem.b[i], f'Constraint {i+1}')
    for j, name in enumerate(problem.var_names):
        e = np.eye(problem.num_vars)[j]
        if np.isfinite(problem.lower_bounds[j]):
            add(-e, -problem.lower_bounds[j], f'{display_name(name)} ≥ {problem.lower_bounds[j]:g}')
        if np.isfinite(problem.upper_bounds[j]):
            add(e, problem.upper_bounds[j], f'{display_name(name)} ≤ {problem.upper_bounds[j]:g}')
    return np.asarray(H).reshape(-1, transform.shape[1]), np.asarray(h), labels


def _clip(poly, a, b):
    out = []
    for start, end in zip(poly, np.roll(poly, -1, axis=0)):
        ds, de = a @ start - b, a @ end - b
        if ds <= TOL:
            out.append(start)
        if (ds <= TOL) != (de <= TOL) and abs(ds-de) > TOL:
            out.append(start + ds / (ds-de) * (end-start))
    return np.asarray(out).reshape(-1, 2)


def render_feasible_region(problem, state, *, show_infeasible=False):
    fig, ax = plt.subplots(figsize=(7, 6))
    def message(text):
        ax.text(.5, .5, text, ha='center', va='center', transform=ax.transAxes, wrap=True)
        ax.set_axis_off()
        return fig
    try:
        offset, transform, free = coordinate_system(problem)
    except ValueError as exc:
        return message(str(exc))
    if len(free) != 2:
        return message(f'Full 2D plotting requires N − m = 2.\nThis model has N − m = {len(free)}.\nn: input variables; N: variables after slacks/surplus variables.\nm: constraint rows. Dependent rows are rejected.')
    H, h, labels = reduced_constraints(problem, offset, transform)
    vertices = []
    for i, j in combinations(range(len(h)), 2):
        matrix = H[[i, j]]
        if abs(np.linalg.det(matrix)) > TOL:
            point = np.linalg.solve(matrix, h[[i, j]])
            if np.all(H @ point <= h + TOL):
                vertices.append(point)
    anchors = list(vertices)
    if show_infeasible and np.all(np.isfinite(state.current_x)):
        anchors.append(np.asarray(state.current_x)[free])
    for k, j in enumerate(free):
        for bound in (problem.lower_bounds[j], problem.upper_bounds[j]):
            if np.isfinite(bound):
                point = np.zeros(2)
                point[k] = bound
                anchors.append(point)
    anchors.append(np.zeros(2))
    anchors = np.asarray(anchors)
    low, high = anchors.min(axis=0), anchors.max(axis=0)
    margin = np.maximum((high-low)*.15, 1.)
    low, high = low-margin, high+margin
    poly = np.array([[low[0],low[1]], [high[0],low[1]], [high[0],high[1]], [low[0],high[1]]])
    for a, b in zip(H, h):
        poly = _clip(poly, a, b)
        if not len(poly):
            break
    if len(poly):
        ax.fill(poly[:,0], poly[:,1], color='mediumseagreen', alpha=.25, label='Feasible set (within view)')
        ax.plot(poly[:,0], poly[:,1], '.', color='seagreen')
    else:
        ax.text(.02, .98, 'No feasible points in this viewing window.', transform=ax.transAxes, va='top')
    for a, b, label in zip(H, h, labels):
        if abs(a[1]) > TOL:
            xs = np.array([low[0], high[0]])
            ax.plot(xs, (b-a[0]*xs)/a[1], '--', alpha=.6, label=label)
        elif abs(a[0]) > TOL:
            ax.axvline(b/a[0], linestyle='--', alpha=.6, label=label)
    def feasible(x):
        y = x[free]
        return np.allclose(x, offset + transform @ y, atol=1e-7, rtol=1e-7) and np.all(H@y <= h+1e-7)
    history = [np.asarray(x) for x in state.point_history]
    for start, end in zip(history, history[1:]):
        if feasible(start) and feasible(end):
            ax.annotate('', xy=end[free], xytext=start[free], arrowprops=dict(arrowstyle='->', color='darkorange', lw=2))
    valid = [x[free] for x in history if feasible(x)]
    if valid:
        points = np.asarray(valid)
        ax.scatter(points[:,0], points[:,1], color='darkorange', label='Simplex history')
    if feasible(state.current_x):
        point = state.current_x[free]
        ax.scatter(*point, color='crimson', s=90, zorder=5, label='Current point')
        ax.annotate(f'Iter {state.iteration}', point, xytext=(8,8), textcoords='offset points')
    elif show_infeasible:
        point = np.asarray(state.current_x)[free]
        ax.scatter(*point, color='crimson', marker='X', s=110, zorder=6, label='Chosen initial point (infeasible)')
        ax.annotate('Infeasible initial point', point, xytext=(8,8), textcoords='offset points')
    else:
        ax.text(.02, .02, 'Current engine state is infeasible; marker omitted.', transform=ax.transAxes, fontsize=9)
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel=display_name(problem.var_names[free[0]]), ylabel=display_name(problem.var_names[free[1]]), title='Feasible Region — Two Nonbasic Variables (N − m = 2)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    return fig


def render_projected_path(problem, state, first=0, second=1):
    """Show current/history coordinates only; never imply a full feasible region."""
    fig, ax = plt.subplots(figsize=(6, 5))
    points = np.asarray(state.point_history)
    if not len(points):
        points = np.asarray([state.current_x])
    xy = points[:, [first, second]]
    for start,end in zip(xy,xy[1:]):
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='darkorange',lw=2))
    ax.scatter(xy[:,0],xy[:,1],color='darkorange',label='Completed steps')
    current = state.current_x[[first,second]]
    ax.scatter(*current,color='crimson',s=100,zorder=5,label='Current point')
    ax.annotate(f'Iter {state.iteration}\n({current[0]:.3g}, {current[1]:.3g})',current,xytext=(8,8),textcoords='offset points')
    low,high = xy.min(axis=0),xy.max(axis=0)
    for k,j in enumerate([first,second]):
        if np.isfinite(problem.lower_bounds[j]): low[k]=min(low[k],problem.lower_bounds[j])
        if np.isfinite(problem.upper_bounds[j]): high[k]=max(high[k],problem.upper_bounds[j])
    margin=np.maximum(.15*(high-low),1.)
    ax.set(xlim=(low[0]-margin[0],high[0]+margin[0]),ylim=(low[1]-margin[1],high[1]+margin[1]),
           xlabel=display_name(problem.var_names[first]),ylabel=display_name(problem.var_names[second]),title='Current point and path — projection')
    ax.grid(alpha=.3);ax.legend(fontsize=8);fig.tight_layout()
    return fig
