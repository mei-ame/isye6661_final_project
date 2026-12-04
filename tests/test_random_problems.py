import unittest
import numpy as np
from scipy.optimize import linprog
from random_problems import generate_problem
from state_schema import LPProblem
from algorithm_math import equality_form
from feasibility import dependent_constraint_rows
from tableau_engine import initialize_simplex


class RandomProblemTests(unittest.TestCase):
    def test_generated_regions_are_bounded_and_have_practice_steps(self):
        types = set()
        multiple_free = False
        for graph_only in (True, False):
            for seed in range(180):
                p = generate_problem(graph_only, seed)
                n, m = p['num_vars'], p['num_constraints']
                self.assertTrue(2 <= n <= 4 and 1 <= m <= 6 and n+m <= 10)
                if graph_only: self.assertEqual(n, 2)
                lo, hi = np.array(p['lb']), np.array(p['ub'])
                self.assertTrue(np.all((lo >= -5) & (lo <= 5)))
                self.assertTrue(np.all((hi-lo >= 2) & (hi-lo <= 5)))
                li, ui = np.array(p['lb_inf']), np.array(p['ub_inf'])
                types.update(zip(li.tolist(), ui.tolist()))
                multiple_free |= (li & ui).sum() > 1
                lo[li], hi[ui] = -np.inf, np.inf
                prob = LPProblem(p['sense'], n, m, np.array(p['c']), np.array(p['A']), p['ineq'], np.array(p['b']), lo, hi, [f'x{i+1}' for i in range(n)])
                self.assertTrue(any(np.count_nonzero(row) >= 2 for row in prob.A))
                # Every retained constraint matters: deleting it either opens
                # an unbounded direction or permits violation of that row.
                for i in range(m):
                    other_A, other_b = np.delete(prob.A, i, axis=0), np.delete(prob.b, i)
                    before = linprog(-prob.A[i], A_ub=other_A if len(other_b) else None,
                                     b_ub=other_b if len(other_b) else None,
                                     bounds=list(zip(lo, hi)), method='highs', options={'presolve': False})
                    self.assertTrue(before.status == 3 or
                                    (before.success and -before.fun > prob.b[i]+1e-7))
                self.assertFalse(dependent_constraint_rows(prob))
                self.assertEqual(initialize_simplex(prob).status, 'IN_PROGRESS')
                model = equality_form(prob)
                for j in range(n):
                    for sign in (-1, 1):
                        c = np.zeros(len(model.c)); c[j] = sign
                        result = linprog(c, A_eq=model.A, b_eq=model.b, bounds=list(zip(model.lower, model.upper)), method='highs')
                        self.assertTrue(result.success, result.message)
        self.assertEqual(len(types), 4)
        self.assertTrue(multiple_free)

    def test_independent_bound_sampling_and_reproducibility(self):
        flags = np.array([list(zip(p['lb_inf'], p['ub_inf'])) for p in
                          (generate_problem(seed=i) for i in range(3000))]).reshape(-1, 2)
        np.testing.assert_allclose(flags.mean(axis=0), [.2, .2], atol=.02)
        self.assertAlmostEqual(np.all(flags, axis=1).mean(), .04, delta=.015)
        self.assertEqual(generate_problem(seed=12), generate_problem(seed=12))

    def test_two_dimensional_shape_mix(self):
        from collections import Counter
        from random_problems import extreme_point_count
        counts = Counter(extreme_point_count(generate_problem(seed=i)) for i in range(300))
        self.assertEqual(set(counts), {3, 4, 5, 6, 7})
        self.assertGreater(counts[5], counts[4])
        self.assertGreater(counts[6], counts[7])
        self.assertGreater(counts[5]+counts[6], 180)
        self.assertLess(counts[3], counts[4])
