"""Practice interface regression checks: run unittest discover -s tests."""
import os
# The app must select a server-safe backend itself.
import unittest
import base64
import re
from io import BytesIO
from PIL import Image
from pathlib import Path
from streamlit.testing.v1 import AppTest
from algorithm_math import equality_form, improving_variables, step_details
from tableau_engine import numerical_state, get_hint

APP = Path(__file__).resolve().parents[1] / 'app.py'

class PracticeTests(unittest.TestCase):
    def setUp(self):
        self.app=AppTest.from_file(str(APP)).run(timeout=30)
        self.button('Build Problem & Start').click().run(timeout=30)
        self.clean()
        self.assert_graph(self.app)

    def assert_graph(self, app):
        images=[item.value for item in app.markdown if 'data:image/png;base64,' in item.value]
        self.assertEqual(len(images),1)
        payload=re.search(r'data:image/png;base64,([^" ]+)',images[0]).group(1)
        image=Image.open(BytesIO(base64.b64decode(payload)))
        image.load()
        self.assertGreater(image.width,400)
        self.assertGreater(image.height,300)
        self.assertGreater(len(image.convert('RGB').getcolors(image.width*image.height)),100)

    def clean(self):
        self.assertFalse(self.app.exception,[e.message for e in self.app.exception])

    def button(self,label):
        return next(b for b in self.app.button if b.label==label)

    def select(self,label,value):
        next(w for w in self.app.selectbox if w.label==label).set_value(value)
        self.app.run(timeout=30);self.clean()

    def test_reveal_modes_and_hint_do_not_advance(self):
        app=self.app
        self.assertEqual(len(app.latex), 1)
        self.assertIsNone(next(w for w in app.selectbox if w.label=='What should happen next?').value)
        original=app.session_state['history'][-1].current_x.copy()
        app.button(key='get_hint').click().run();self.clean()
        hint=app.info[-1].value
        self.assertIn('calculate',hint)
        self.assertNotIn('θ =',hint)
        next(t for t in app.toggle if t.label=='Show solution').set_value(True).run();self.clean()
        self.assertTrue(app.latex)
        app.radio(key='calculation_method').set_value('With tableau').run();self.clean()
        self.assertTrue(any('x0' in d.value.index for d in app.dataframe))
        self.assertEqual(len(app.session_state['history']),1)
        self.assertTrue((original==app.session_state['history'][-1].current_x).all())
        next(t for t in app.toggle if t.label=='Show solution').set_value(False).run();self.clean()
        self.assertEqual(len(app.latex), 1)
        self.assertFalse(any('x0' in d.value.index for d in app.dataframe))
        model=app.session_state['problem'];state=app.session_state['history'][-1]
        for mode in ['With tableau','Without tableau']:
            for topic in ['Entering variable','Leaving variable / bounds','Optimality / unboundedness']:
                text=get_hint(model,state,mode,topic)
                for name in model.var_names: self.assertNotIn(name,text)

    def test_show_solution_populates_valid_action_and_terminal_conclusion(self):
        app=self.app
        next(t for t in app.toggle if t.label=='Show solution').set_value(True).run();self.clean()
        self.assertEqual(next(w for w in app.selectbox if w.label=='What should happen next?').value,'Take a step')
        self.assertIsNotNone(next(w for w in app.selectbox if w.label=='Entering variable (from L ∪ U)').value)
        self.assertIsNotNone(next(w for w in app.selectbox if w.label=='Leaving variable / bound flip').value)
        self.assertEqual(len(app.session_state['history']),1)
        app.button(key='check_decision').click().run();self.clean()
        self.assert_graph(app)
        self.assertEqual(len(app.session_state['history']),2)
        self.assertFalse(next(t for t in app.toggle if t.label=='Show solution').value)
        # A zero objective makes every feasible starting solution optimal.
        app.number_input(key='c_0_0').set_value(0.)
        app.number_input(key='c_1_0').set_value(0.)
        self.button('Build Problem & Start').click().run();self.clean()
        next(t for t in app.toggle if t.label=='Show solution').set_value(True).run();self.clean()
        self.assertEqual(next(w for w in app.selectbox if w.label=='What should happen next?').value,'The current solution is optimal')
        app.button(key='check_decision').click().run();self.clean()
        self.assertTrue(any(e.value.startswith('Correct.') for e in app.success))
        self.assertEqual(len(app.session_state['history']),1)

    def test_apply_undo_and_rehide(self):
        app=self.app
        problem=app.session_state['problem'];state=app.session_state['history'][-1]
        model=equality_form(problem);data=numerical_state(problem,state)
        k=improving_variables(model,data)[0][0];details=step_details(model,data,k);winner=details['winner']
        self.select('What should happen next?','Take a step')
        self.select('Entering variable (from L ∪ U)',model.names[k])
        self.select('Leaving variable / bound flip','BOUND_FLIP' if winner['flip'] else model.names[winner['j']])
        if not winner['flip']: self.select('Leaving variable reaches',winner['bound'])
        next(t for t in app.toggle if t.label=='Show solution').set_value(True).run();self.clean()
        app.button(key='check_decision').click().run();self.clean()
        self.assert_graph(app)
        self.assertEqual(len(app.session_state['history']),2)
        self.assertFalse(next(t for t in app.toggle if t.label=='Show solution').value)
        self.assertEqual(len(app.latex), 1)
        self.button('Undo Step').click().run();self.clean()
        self.assertEqual(len(app.session_state['history']),1)
        self.assertEqual(len(app.latex), 1)

    def test_incorrect_conclusion_and_projection(self):
        app=self.app
        expected=app.session_state['history'][-1].status
        wrong='The objective is unbounded' if expected!='UNBOUNDED' else 'The current solution is optimal'
        self.select('What should happen next?',wrong)
        app.button(key='check_decision').click().run();self.clean()
        self.assertTrue(any('not correct' in e.value for e in app.warning))
        self.assertEqual(len(app.latex), 1)
        self.assertEqual(len(app.session_state['history']),1)
        preset=next(w for w in app.selectbox if w.label=='Load Preset Example')
        preset.set_value('Tovey Example 6.1 (bounded-variable tableau)')
        self.button('Apply Preset').click().run();self.clean()
        self.button('Build Problem & Start').click().run();self.clean()
        self.assert_graph(app)
        self.assertTrue(any('projection' in c.value for c in app.caption))
        self.assertTrue(any(w.label=='Horizontal axis' for w in app.selectbox))
        self.assertEqual(len(app.latex), 1)

if __name__=='__main__': unittest.main()
