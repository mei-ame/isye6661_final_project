import unittest
import numpy as np
from state_schema import LPProblem, PivotAction
import tableau_engine as e
from algorithm_math import equality_form, unseen_step, basis_signature, degenerate_variables

def lp(A,b,c,upper):
 return LPProblem('max',len(c),len(b),np.array(c,float),np.array(A,float),['<=']*len(b),np.array(b,float),np.zeros(len(c)),np.array(upper,float),[f'x{i+1}' for i in range(len(c))])

class DegeneracyTests(unittest.TestCase):
 def test_zero_length_then_progress(self):
  p=lp([[1,-1],[0,1]],[0,2],[1,2],[3,3]);s=e.initialize_simplex(p)
  self.assertTrue(degenerate_variables(equality_form(p),e.numerical_state(p,s)))
  t=e.execute_pivot_step(p,s,PivotAction('x1','x3','LOWER'))
  self.assertTrue(t.is_valid_step);self.assertNotEqual(t.basic_vars,s.basic_vars)
  np.testing.assert_equal(t.current_x,s.current_x);self.assertEqual(t.objective_value,s.objective_value)
  self.assertEqual(len(t.basis_history),2)
  t=e.execute_pivot_step(p,t,PivotAction('x2','x4','LOWER'))
  self.assertEqual(t.status,'OPTIMAL');self.assertAlmostEqual(t.objective_value,6.)
 def test_manual_cycle_blocked_and_alternative_available(self):
  # Classic cycling LP; the six selected degenerate pivots return to the start.
  p=lp([[.5,-5.5,-2.5,9],[.5,-1.5,-.5,1],[1,0,0,0]],[0,0,1],[10,-57,-9,-24],[np.inf]*4)
  s=e.initialize_simplex(p)
  for entering,leaving in [('x1','x5'),('x2','x6'),('x3','x1'),('x4','x2'),('x5','x3')]:
   s=e.execute_pivot_step(p,s,PivotAction(entering,leaving,'LOWER'));self.assertTrue(s.is_valid_step)
  blocked=e.execute_pivot_step(p,s,PivotAction('x6','x4','LOWER'))
  self.assertFalse(blocked.is_valid_step);self.assertIn('Cycle prevented',blocked.feedback_message)
  model=equality_form(p);d=unseen_step(model,e.numerical_state(p,s),s.basis_history)
  self.assertIsNotNone(d)
  w=d['winner'];t=e.execute_pivot_step(p,s,PivotAction(model.names[d['k']],'BOUND_FLIP' if w['flip'] else model.names[w['j']],w['bound']))
  self.assertTrue(t.is_valid_step)
  # Fresh automatic run terminates without repeated signatures.
  s=e.initialize_simplex(p)
  for _ in range(30):
   if s.status!='IN_PROGRESS':break
   d=unseen_step(model,e.numerical_state(p,s),s.basis_history);self.assertIsNotNone(d)
   w=d['winner'];s=e.execute_pivot_step(p,s,PivotAction(model.names[d['k']],'BOUND_FLIP' if w['flip'] else model.names[w['j']],w['bound']))
   self.assertTrue(s.is_valid_step)
  self.assertEqual(s.status,'OPTIMAL');self.assertAlmostEqual(s.objective_value,1.)
  self.assertEqual(len(s.basis_history),len(set(s.basis_history)))
 def test_signature_includes_bounds_and_ignores_basis_order(self):
  a={'basis':[0,1],'lower':[2],'upper':[3]}
  self.assertEqual(basis_signature(a),basis_signature(dict(a,basis=[1,0])))
  self.assertNotEqual(basis_signature(a),basis_signature(dict(a,lower=[3],upper=[2])))
