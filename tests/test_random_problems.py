import unittest
import numpy as np
from random_problems import generate_problem
from state_schema import LPProblem
from feasibility import has_feasible_region, dependent_constraint_rows
from tableau_engine import initialize_simplex

class RandomProblemTests(unittest.TestCase):
    def test_sizes_feasibility_and_nontrivial_start(self):
        sizes=set()
        for graph_only in (True,False):
            for seed in range(50):
                p=generate_problem(graph_only,seed)
                n,m=p['num_vars'],p['num_constraints']
                self.assertTrue(2<=n<=4 and 1<=m<=3 and n+m<=7)
                if graph_only: self.assertEqual(n,2)
                else: sizes.add(n)
                prob=LPProblem(p['sense'],n,m,np.array(p['c']),np.array(p['A']),p['ineq'],np.array(p['b']),np.array(p['lb']),np.array(p['ub']),[f'x{i+1}' for i in range(n)])
                self.assertTrue(has_feasible_region(prob))
                self.assertFalse(dependent_constraint_rows(prob))
                self.assertEqual(initialize_simplex(prob).status,'IN_PROGRESS')
                self.assertTrue(np.all(prob.A@prob.lower_bounds<prob.b))
                self.assertTrue(np.all(prob.A@prob.upper_bounds>prob.b))
                self.assertLessEqual(np.abs(prob.c).max(),5)
        self.assertEqual(sizes,{2,3,4})
