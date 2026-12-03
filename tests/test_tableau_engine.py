"""Run with python -m unittest discover -s tests."""
import unittest
import numpy as np
from scipy.optimize import linprog
from state_schema import LPProblem, PivotAction
import tableau_engine as engine
from algorithm_math import equality_form, improving_variables, step_details, TOL


def problem(A,b,c,lo,hi,signs=None,sense='max'):
    return LPProblem(sense,len(c),len(b),np.array(c,float),np.array(A,float),
                     signs or ['<=']*len(b),np.array(b,float),np.array(lo,float),np.array(hi,float),
                     [f'x{i+1}' for i in range(len(c))])


class TableauEngineTests(unittest.TestCase):
    def assert_solution(self,p,state):
        model=equality_form(p); data=engine.numerical_state(p,state)
        np.testing.assert_allclose(model.A@data['x'],model.b,atol=1e-7)
        self.assertTrue(np.all(data['x']>=model.lower-1e-7))
        self.assertTrue(np.all(data['x']<=model.upper+1e-7))
        np.testing.assert_allclose(state.current_x,data['x'][:p.num_vars])
        self.assertAlmostEqual(state.objective_value,float(model.c@data['x']))
        self.assertEqual(state.tableau_df.index[0], 'x0')
        self.assertAlmostEqual(state.tableau_df.loc['x0','Value'], state.objective_value)
        B=model.A[:,data['basis']]
        np.testing.assert_allclose(state.tableau_df.iloc[1:,:-1],np.linalg.solve(B,model.A),atol=1e-7)
        np.testing.assert_allclose(state.tableau_df.iloc[1:,-1],data['x'][data['basis']],atol=1e-7)
        return model,data

    def solve(self,p):
        state=engine.initialize_simplex(p)
        for _ in range(100):
            model,data=self.assert_solution(p,state)
            if state.status!='IN_PROGRESS': break
            k=improving_variables(model,data)[0][0]
            d=step_details(model,data,k); w=d['winner']
            old=state.objective_value
            state=engine.execute_pivot_step(p,state,PivotAction(model.names[k],'BOUND_FLIP' if w['flip'] else model.names[w['j']],w['bound']))
            self.assertTrue(state.is_valid_step)
            self.assertGreaterEqual((1 if p.sense=='max' else -1)*(state.objective_value-old),-1e-7)
        else: self.fail('Unexpected cycling in test fixture')
        reference=linprog((-1 if p.sense=='max' else 1)*model.c,A_eq=model.A,b_eq=model.b,bounds=list(zip(model.lower,model.upper)),method='highs')
        if reference.status==3: self.assertEqual(state.status,'UNBOUNDED')
        else:
            self.assertTrue(reference.success)
            self.assertEqual(state.status,'OPTIMAL')
            self.assertAlmostEqual(state.objective_value,model.c@reference.x,places=6)
        return state

    def test_bound_flip_updates_basic_values(self):
        p=problem([[1,1],[1,2]],[6,10],[3,2],[0,0],[2,4])
        s=engine.initialize_simplex(p)
        t=engine.execute_pivot_step(p,s,PivotAction('x1','BOUND_FLIP','UPPER'))
        self.assertEqual(t.basic_vars,s.basic_vars)
        np.testing.assert_allclose(t.current_x,[2,0])
        np.testing.assert_allclose(t.tableau_df.iloc[1:,-1],[4,8])
        np.testing.assert_allclose(s.current_x,[0,0])
        self.assertEqual(len(t.point_history),2)
        self.assert_solution(p,t)

    def test_invalid_steps_preserve_state(self):
        p=problem([[1,1],[1,2]],[6,10],[3,2],[0,0],[2,4])
        s=engine.initialize_simplex(p)
        for action in [PivotAction('x3','BOUND_FLIP','UPPER'),PivotAction('x1','x3','LOWER'),PivotAction('x1','BOUND_FLIP','LOWER')]:
            t=engine.execute_pivot_step(p,s,action)
            self.assertFalse(t.is_valid_step)
            np.testing.assert_equal(t.current_x,s.current_x)
            self.assertEqual(t.iteration,s.iteration)
            self.assertTrue(t.tableau_df.equals(s.tableau_df))

    def test_upper_bound_departure(self):
        p=problem([[1,1]],[5],[1,2],[0,0],[2,5])
        s=engine.initialize_simplex(p)
        s=engine.execute_pivot_step(p,s,PivotAction('x1','BOUND_FLIP','UPPER'))
        s=engine.execute_pivot_step(p,s,PivotAction('x2','x3','LOWER'))
        self.assertIn('x1',s.nonbasic_upper)
        s=engine.execute_pivot_step(p,s,PivotAction('x1','BOUND_FLIP','LOWER'))
        self.assertTrue(s.is_valid_step)
        np.testing.assert_allclose(s.current_x,[0,5])
        self.assertEqual(s.status,'OPTIMAL')

    def test_basic_upper_bound_and_tied_actions(self):
        p=problem([[1,-1]],[0],[1,1],[0,0],[1,2],['='])
        s=engine.initialize_simplex(p)
        model,data=self.assert_solution(p,s)
        k=improving_variables(model,data)[0][0]; d=step_details(model,data,k)
        w=d['winner']
        self.assertFalse(w['flip']); self.assertEqual(w['bound'],'UPPER')
        s=engine.execute_pivot_step(p,s,PivotAction(model.names[k],model.names[w['j']],'UPPER'))
        self.assert_solution(p,s)
        p=problem([[1,1]],[2],[1,0],[0,0],[2,5])
        s=engine.initialize_simplex(p)
        for leaving in ['x3','BOUND_FLIP']:
            t=engine.execute_pivot_step(p,s,PivotAction('x1',leaving,'LOWER' if leaving=='x3' else 'UPPER'))
            self.assertTrue(t.is_valid_step); self.assert_solution(p,t)

    def test_infeasible_dependent_and_terminal_states(self):
        p=problem([[1,1]],[1],[1,1],[1,1],[5,5])
        self.assertEqual(engine.initialize_simplex(p).status,'INFEASIBLE')
        p=problem([[1,1],[2,2]],[2,4],[1,1],[0,0],[5,5],['=','='])
        with self.assertRaisesRegex(ValueError,'Dependent'): engine.initialize_simplex(p)
        p=problem([[1,-1]],[0],[1,1],[0,0],[np.inf,np.inf],['='])
        s=self.solve(p)
        self.assertIn('θ',s.feedback_message)
        self.assertFalse(engine.execute_pivot_step(p,s,PivotAction('x1','BOUND_FLIP','UPPER')).is_valid_step)

    def test_examples_and_random_models(self):
        self.solve(problem([[1,1],[2,1]],[5,8],[5,4],[1,0],[3,np.inf]))
        self.solve(problem([[1,1,1]],[4],[1,2,3],[0,0,0],[5,5,5],['=']))
        self.solve(problem([[1,1]],[2],[1,2],[0,0],[5,5],['>='],'min'))
        self.solve(problem([[1,-1,1,-2],[-1,1,-1,1],[-2,1,1,0]],[5,9,0],[50,100,150,-50],[-1,1,0,2],[2,4,10,5],sense='min'))
        rng=np.random.default_rng(6)
        for i in range(30):
            A=rng.uniform(-3,3,(3,3));lo=rng.uniform(-2,0,3);hi=rng.uniform(1,5,3);x=rng.uniform(lo,hi)
            self.solve(problem(A,A@x+rng.uniform(.1,3,3),rng.normal(size=3),lo,hi,sense='max' if i%2 else 'min'))

if __name__=='__main__': unittest.main()
