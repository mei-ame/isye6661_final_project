import base64
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st

from state_schema import LPProblem, PivotAction
import tableau_engine
import graph_engine
from algorithm_page import render_solution
from algorithm_math import equality_form, improving_variables, step_details, unseen_step, degenerate_variables, basis_signature
from feasibility import has_feasible_region, dependent_constraint_rows
from random_problems import generate_problem

st.set_page_config(page_title="Bounded Variable Simplex Lab", layout="wide")


# ---------------------------------------------------------------------------
# Preset Teaching Problems (Great for class demos & testing bound flips)
# ---------------------------------------------------------------------------
PRESETS = {
    "Custom Problem": None,
    "Degeneracy — zero-length pivot (2D)": {
        "source": "Practice example: maximize x₁ + 2x₂ with x₁ − x₂ ≤ 0 and x₂ ≤ 2, and 0 ≤ x₁,x₂ ≤ 3. The starting slack basis is degenerate; entering x₁ gives a valid zero-length pivot. This is a constructed practice example, not a quoted Tovey example.",
        "sense": "max", "num_vars": 2, "num_constraints": 2,
        "c": [1.0, 2.0], "A": [[1.0, -1.0], [0.0, 1.0]],
        "ineq": ["<=", "<="], "b": [0.0, 2.0],
        "lb": [0.0, 0.0], "ub": [3.0, 3.0], "ub_inf": [False, False],
    },
    "Tovey §6.1 — Figure 6.1 (2D geometry)": {
        "source": "Tovey §6.1, Figure 6.1; PDF pages 232–233. The textbook's three slack/surplus variables are added automatically here.",
        "sense": "min",
        "num_vars": 2,
        "num_constraints": 3,
        "c": [-1.0, -10.0],
        "A": [[1.0, 1.0], [1.0, 1.0], [-1.0, 3.0]],
        "ineq": ["<=", ">=", "<="],
        "b": [12.0, -2.0, 15.0],
        "lb": [-6.0, 2.0],
        "ub": [8.0, 6.0],
        "ub_inf": [False, False],
    },
    "Tovey Example 6.1 (bounded-variable tableau)": {
        "source": "Tovey Example 6.1; PDF pages 236 onward. Four original variables and three slack variables give N − m = 4: use either calculation method; the graph shows a two-variable projection of the point and path.",
        "sense": "min",
        "num_vars": 4,
        "num_constraints": 3,
        "c": [50.0, 100.0, 150.0, -50.0],
        "A": [[1.0, -1.0, 1.0, -2.0], [-1.0, 1.0, -1.0, 1.0], [-2.0, 1.0, 1.0, 0.0]],
        "ineq": ["<=", "<=", "<="],
        "b": [5.0, 9.0, 0.0],
        "lb": [-1.0, 1.0, 0.0, 2.0],
        "ub": [2.0, 4.0, 10.0, 5.0],
        "ub_inf": [False, False, False, False],
    },
}


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------
def init_session_state():
    if "problem" not in st.session_state:
        st.session_state.problem = None
    if "history" not in st.session_state:
        st.session_state.history = []  # Stack of SimplexState for Undo support
    if "form_version" not in st.session_state:
        st.session_state.form_version = 0
    if "preset_data" not in st.session_state:
        st.session_state.preset_data = PRESETS["Tovey §6.1 — Figure 6.1 (2D geometry)"]
    if "hint_text" not in st.session_state:
        st.session_state.hint_text = ""


init_session_state()

# Update existing tableau displays without changing the current solution.
for saved_state in st.session_state.history:
    if "z" in saved_state.tableau_df.index:
        table = saved_state.tableau_df.rename(index={"z": "x0"})
        saved_state.tableau_df = table.loc[["x0"] + [name for name in table.index if name != "x0"]]

# Discard pre-rename session states; their column names no longer match the model.
if st.session_state.history:
    previous = st.session_state.history[-1]
    if any(name.startswith("s") for name in previous.basic_vars + previous.nonbasic_lower + previous.nonbasic_upper):
        st.session_state.problem = None
        st.session_state.history = []
        st.session_state.hint_text = ""


# ---------------------------------------------------------------------------
# Header & User Instructions
# ---------------------------------------------------------------------------
st.title("Bounded Variable Simplex — Practice")
with st.expander("How to Use This Tool (Student Instructions)", expanded=False):
    st.markdown(
        """
        **1. Define Your Linear Program (Left Sidebar)**
        * Choose **Maximize** or **Minimize**, the number of input variables ($n$), and the number of constraint rows ($m$).
        * $n$ is the number of variables **before** adding slack/surplus variables, and $m$ is the number of input constraint rows (excluding variable bounds). Define $N = n +$ the number of inequality rows: $N$ counts variables **after** adding slack/surplus variables. Each inequality becomes an equality; the number of rows remains $m$.
        * With independent equality-form rows, there are $m$ basic variables and $N-m$ nonbasic variables. Full **2D plotting** is available when $N-m=2$. Dependent equality-form rows are rejected, with the dependent constraints identified. Remove or revise them before building.
        * For plotting, we choose a basis and use its two **nonbasic variables** as the horizontal and vertical axes. The equations express the **basic variables** in terms of those two nonbasic variables. As simplex pivots change which variables are basic and nonbasic, the graph keeps the original axis variables so you can follow the path on the same graph; an axis variable may become basic after a pivot.
        * Enter objective coefficients $c_j$, variable bounds $l_j \\le x_j \\le u_j$ (check **∞** if there is no upper bound), and each constraint row.
        * Click **Build Problem & Start** to lock in the problem and generate the initial extreme point.

        **2. Execute Bounded-Variable Simplex Steps**
        * Every non-basic variable is either at its **Lower Bound ($L$)** or **Upper Bound ($U$)**.
        * **Entering Variable:** Pick a non-basic variable from $L \\cup U$ whose reduced cost improves the objective.
          * For maximization: enter a variable in $L$ with positive reduced cost (increasing from $l_j$), or a variable in $U$ with negative reduced cost (decreasing from $u_j$). For minimization, reverse these signs.
        * **Leaving Action:** Perform the bounded ratio test and select either:
          * A **Basic Variable ($B$)** that hits its lower or upper bound first (and specify which bound it leaves to), **OR**
          * **BOUND_FLIP** if the entering variable hits its own opposite bound first (basis $B$ stays unchanged).
        * Click **Check / apply decision** to check your choice and apply a valid step to the graph and tableau.
        * Use **Undo Step** or **Reset** anytime to try a different pivot choice.
        * Under **What should happen next?**, choose whether to take a step, stop at an optimum, or report an unbounded objective.
        * **Get Hint** explains what to calculate without giving the answer. **Show solution** reveals the calculations using **Without tableau** or **With tableau**.
        * The graph stays beside the scrollable practice panel. When $N-m\\neq2$, it shows a labeled projection of the current point and completed path, rather than the full feasible region.
        """
    )

# ---------------------------------------------------------------------------
# Sidebar: Structured Problem Builder
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Problem Setup")

    selected_preset = st.selectbox("Load Preset Example", list(PRESETS.keys()) + ["Random practice problem"])
    chosen_problem = None
    if selected_preset == "Random practice problem":
        random_mode = st.radio("Random problem type", ["2D graph (N − m = 2)", "Any small problem"], key="random_mode")
        st.caption("2–4 original variables, 1–3 constraint rows; N ≤ 7 and N − m ≤ 4. Integer coefficients of magnitude ≤ 5, finite bounds, and a feasible starting basis. The 2D option uses two original variables.")
        if st.button("Generate problem", key="generate_problem", use_container_width=True):
            chosen_problem = generate_problem(graph_only=random_mode == "2D graph (N − m = 2)")
    elif st.button("Apply Preset", use_container_width=True):
        chosen_problem = PRESETS[selected_preset]
    if chosen_problem is not None:
        st.session_state.build_error = ""
        st.session_state.preset_data = chosen_problem
        st.session_state.form_version += 1
        st.session_state.problem = None
        st.session_state.practice_revision = st.session_state.get("practice_revision", 0) + 1
        st.session_state.practice_notice = ""
        st.session_state.hint_text = ""
        st.session_state.history = []
        st.rerun()

    st.divider()

    p = st.session_state.preset_data
    v = st.session_state.form_version  # Forces clean widget refresh on preset load
    if p and p.get("source"):
        st.caption(p["source"])

    sense = st.radio(
        "Objective",
        options=["max", "min"],
        index=0 if (p is None or p["sense"] == "max") else 1,
        horizontal=True,
        key=f"sense_{v}",
    )

    col_n, col_m = st.columns(2)
    with col_n:
        num_vars = st.number_input(
            "Variables (n)",
            min_value=2,
            max_value=5,
            value=p["num_vars"] if p else 2,
            step=1,
            help="n counts variables before slacks/surplus variables. N counts them afterward. Plotting requires N − m = 2. Dependent rows are rejected.",
            key=f"n_{v}",
        )
    with col_m:
        num_constraints = st.number_input(
            "Constraint rows (m)",
            min_value=1,
            max_value=6,
            value=p["num_constraints"] if p else 2,
            step=1,
            key=f"m_{v}",
        )

    var_names = [f"x{j+1}" for j in range(num_vars)]

    # Objective Coefficients
    st.subheader("Objective Function")
    c_vals = []
    obj_cols = st.columns(num_vars)
    for j in range(num_vars):
        default_c = p["c"][j] if (p and j < len(p["c"])) else 1.0
        with obj_cols[j]:
            val = st.number_input(f"c ({var_names[j]})", value=float(default_c), step=1.0, key=f"c_{j}_{v}")
            c_vals.append(val)

    # Variable Bounds: l_j <= x_j <= u_j
    st.subheader("Variable Bounds (l ≤ x ≤ u)")
    lb_vals = []
    ub_vals = []
    for j in range(num_vars):
        default_lb = p["lb"][j] if (p and j < len(p["lb"])) else 0.0
        default_ub = p["ub"][j] if (p and j < len(p["ub"])) else 5.0
        default_inf = p["ub_inf"][j] if (p and j < len(p["ub_inf"])) else False

        b_col1, b_col2, b_col3 = st.columns([2, 2, 1.3])
        with b_col1:
            lb = st.number_input(f"l ({var_names[j]})", value=float(default_lb), step=1.0, key=f"lb_{j}_{v}")
        with b_col3:
            is_inf = st.checkbox("u=∞", value=default_inf, key=f"inf_{j}_{v}")
        with b_col2:
            if is_inf:
                st.text_input(f"u ({var_names[j]})", value="∞", disabled=True, key=f"ub_disp_{j}_{v}")
                ub = np.inf
            else:
                ub = st.number_input(f"u ({var_names[j]})", value=float(default_ub), step=1.0, key=f"ub_{j}_{v}")

        lb_vals.append(lb)
        ub_vals.append(ub)

    # Constraint Matrix A, Sense, RHS b
    st.subheader("Constraints")
    A_mat = np.zeros((num_constraints, num_vars))
    ineq_list = []
    b_vals = []

    for i in range(num_constraints):
        st.caption(f"Constraint {i + 1}")
        row_cols = st.columns(num_vars + 2)
        for j in range(num_vars):
            default_a = p["A"][i][j] if (p and i < len(p["A"]) and j < len(p["A"][i])) else 1.0
            with row_cols[j]:
                A_mat[i, j] = st.number_input(
                    f"{var_names[j]}",
                    value=float(default_a),
                    step=1.0,
                    key=f"a_{i}_{j}_{v}",
                )
        with row_cols[num_vars]:
            default_sense = p["ineq"][i] if (p and i < len(p["ineq"])) else "<="
            sense_idx = ["<=", "=", ">="].index(default_sense)
            ineq_list.append(
                st.selectbox("Sign", ["<=", "=", ">="], index=sense_idx, key=f"ineq_{i}_{v}")
            )
        with row_cols[num_vars + 1]:
            default_b = p["b"][i] if (p and i < len(p["b"])) else 5.0
            b_vals.append(st.number_input("RHS", value=float(default_b), step=1.0, key=f"b_{i}_{v}"))

    if "build_error" not in st.session_state:
        st.session_state.build_error = ""

    # Build / Validate Button
    st.divider()
    if st.button("Build Problem & Start", type="primary", use_container_width=True):
        st.session_state.practice_revision = st.session_state.get("practice_revision", 0) + 1
        st.session_state.practice_notice = ""
        # Clear previous results so rejected input never shows an old plot/tableau.
        st.session_state.problem = None
        st.session_state.history = []
        st.session_state.hint_text = ""
        st.session_state.build_error = ""
        if any(lo > hi for lo, hi in zip(lb_vals, ub_vals)):
            st.session_state.build_error = "No feasible region. The given constraints must have a feasible region."
            st.rerun()
        else:
            prob = LPProblem(
                sense=sense,
                num_vars=int(num_vars),
                num_constraints=int(num_constraints),
                c=np.array(c_vals, dtype=float),
                A=A_mat,
                ineq_senses=ineq_list,
                b=np.array(b_vals, dtype=float),
                lower_bounds=np.array(lb_vals, dtype=float),
                upper_bounds=np.array(ub_vals, dtype=float),
                var_names=var_names,
            )
            try:
                feasible = has_feasible_region(prob)
            except (ValueError, RuntimeError) as exc:
                st.session_state.build_error = str(exc)
                st.rerun()
            if not feasible:
                st.session_state.build_error = "No feasible region. The given constraints must have a feasible region."
                st.rerun()
            dependencies = dependent_constraint_rows(prob)
            if dependencies:
                st.session_state.build_error = (
                    "Dependent constraint rows. The given constraints must have linearly independent rows after adding slack/surplus variables. "
                    + " ".join(dependencies)
                    + " Remove or revise the listed dependent constraints and build again."
                )
                st.rerun()
            st.session_state.pop("algorithm_problem", None)
            try:
                initial_state = tableau_engine.initialize_simplex(prob)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                st.session_state.build_error = f"Could not initialize the simplex basis: {exc}"
                st.rerun()
            st.session_state.problem = prob
            st.session_state.history = [initial_state]
            st.session_state.hint_text = ""
            st.rerun()


# One practice workspace: decisions and optional solution on the left, graph on the right.
if st.session_state.get("build_error"):
    st.error(st.session_state.build_error)
    st.stop()
if st.session_state.problem is None or not st.session_state.history:
    st.info("Configure your LP in the sidebar, then click Build Problem & Start.")
    st.stop()

prob = st.session_state.problem
current_state = st.session_state.history[-1]
# Recover visited signatures for sessions started before cycle tracking was added.
visited = []
for saved in st.session_state.history:
    visited.append(basis_signature(tableau_engine.numerical_state(prob, saved)))
    saved.basis_history = list(visited)
revision = st.session_state.get('practice_revision', 0)
objective_terms = []
for j, coefficient in enumerate(prob.c):
    if coefficient == 0:
        continue
    magnitude = '' if abs(coefficient) == 1 else f'{abs(coefficient):g}'
    term = magnitude + rf'x_{{{j+1}}}'
    if not objective_terms:
        objective_terms.append(('-' if coefficient < 0 else '') + term)
    else:
        objective_terms.append((' - ' if coefficient < 0 else ' + ') + term)
objective_expression = ''.join(objective_terms) or '0'
st.latex(r'\operatorname{' + prob.sense + r'}\quad x_0 = ' + objective_expression)
N = prob.num_vars + sum(sign != '=' for sign in prob.ineq_senses)
st.caption(f'n = {prob.num_vars} input variables · m = {prob.num_constraints} constraint rows · N = {N} after slacks/surplus · N − m = {N-prob.num_constraints}')


def clear_practice():
    st.session_state.practice_revision = st.session_state.get('practice_revision', 0) + 1
    st.session_state.practice_notice = ''
    st.session_state.hint_text = ''


def populate_solution_fields():
    # Toggle callbacks run before widgets are rendered, so their values can be set.
    if not st.session_state.get(f'show_solution_{revision}'):
        return
    state = st.session_state.history[-1]
    if state.status in ('OPTIMAL', 'UNBOUNDED'):
        st.session_state[f'decision_{revision}'] = (
            'The current solution is optimal' if state.status == 'OPTIMAL'
            else 'The objective is unbounded'
        )
    else:
        model = equality_form(prob)
        data = tableau_engine.numerical_state(prob, state)
        candidates = [j for j, gain in improving_variables(model, data)]
        selected = st.session_state.get(f'entering_{revision}')
        k = model.names.index(selected) if selected in model.names else None
        if k not in candidates:
            k = candidates[0]
        details = unseen_step(model, data, getattr(state, 'basis_history', []), preferred=k)
        if details is None:
            st.session_state.practice_notice = 'No unseen improving step remains from this basis. Use Undo Step and try another choice.'
            return
        k = details['k']
        winner = details['winner']
        st.session_state[f'decision_{revision}'] = 'Take a step'
        st.session_state[f'entering_{revision}'] = model.names[k]
        st.session_state[f'leaving_{revision}'] = (
            'BOUND_FLIP' if winner['flip'] else model.names[winner['j']]
        )
        st.session_state[f'bound_{revision}'] = winner['bound']
    st.session_state.practice_notice = ''


work, visual = st.columns([1.35, 1], gap='large')
with visual:
    st.subheader('Problem graph')
    dimension = N-prob.num_constraints
    if dimension == 2:
        fig = graph_engine.render_feasible_region(prob, current_state)
    else:
        st.caption(f'N − m = {dimension}: showing the current point and path in two selected variables. This is a projection, not the full feasible region.')
        axis_a, axis_b = st.columns(2)
        first = axis_a.selectbox('Horizontal axis',range(prob.num_vars),format_func=lambda j:prob.var_names[j],key=f'plot_first_{prob.num_vars}')
        second = axis_b.selectbox('Vertical axis',[j for j in range(prob.num_vars) if j != first],format_func=lambda j:prob.var_names[j],key=f'plot_second_{prob.num_vars}_{first}')
        fig = graph_engine.render_projected_path(prob,current_state,first,second)
    # Embed the image in the page, avoiding a separate /media URL request.
    buffer = BytesIO()
    try:
        fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    finally:
        graph_engine.plt.close(fig)
    st.markdown(
        f'<img alt="Problem graph" src="data:image/png;base64,{encoded}" '
        'style="display:block;width:100%;height:auto;" />',
        unsafe_allow_html=True,
    )
    st.caption('The graph shows the current solution and completed steps only.')

with work:
    # Scroll calculations within this panel so the graph remains beside them.
    with st.container(height=700, border=False):
        st.subheader(f'Iteration {current_state.iteration}')
        st.markdown(f'**Current objective:** x₀ = {current_state.objective_value:.6g}')
        current_model = equality_form(prob)
        current_data = tableau_engine.numerical_state(prob,current_state)
        if degenerate_variables(current_model,current_data):
            st.info('Degenerate basic solution: a basic variable is at a bound. A valid pivot may change the basis without moving the point or changing the objective.')
        st.markdown(f"**Basic variables:** {', '.join(current_state.basic_vars)}  \n**L:** {', '.join(current_state.nonbasic_lower) or '∅'} · **U:** {', '.join(current_state.nonbasic_upper) or '∅'}")
        with st.expander('Current values and bounds (given)'):
            model = equality_form(prob)
            data = tableau_engine.numerical_state(prob,current_state)
            st.dataframe(pd.DataFrame({'Variable':model.names,'Current value':data['x'],'Lower':model.lower,'Upper':model.upper}),hide_index=True,use_container_width=True)
        mode = st.radio('Calculation method',['Without tableau','With tableau'],horizontal=True,key='calculation_method')
        st.caption('Make your choices first. Show solution reveals the calculations and fills in a valid decision. Click Check / apply decision when you are ready to continue.')
        decision = st.selectbox('What should happen next?', ['Take a step','The current solution is optimal','The objective is unbounded'],index=None,placeholder='Choose your conclusion',key=f'decision_{revision}')
        entering = leaving = bound = None
        if decision == 'Take a step':
            entering = st.selectbox('Entering variable (from L ∪ U)',current_state.nonbasic_lower+current_state.nonbasic_upper,index=None,placeholder='Choose a variable',key=f'entering_{revision}')
            leaving = st.selectbox('Leaving variable / bound flip',current_state.basic_vars+['BOUND_FLIP'],index=None,placeholder='Choose a variable or bound flip',format_func=lambda name:'Bound flip' if name=='BOUND_FLIP' else name,key=f'leaving_{revision}')
            if leaving == 'BOUND_FLIP':
                bound = 'UPPER' if entering in current_state.nonbasic_lower else 'LOWER'
                if entering:
                    st.caption('A bound flip moves the entering variable to its opposite bound.')
            elif leaving:
                bound = st.selectbox('Leaving variable reaches',['LOWER','UPPER'],index=None,placeholder='Choose a bound',key=f'bound_{revision}')
        if st.button('Check / apply decision',type='primary',key='check_decision'):
            if decision is None:
                st.session_state.practice_notice = 'Choose what should happen next.'
            elif decision == 'Take a step':
                if not entering or not leaving or not bound:
                    st.session_state.practice_notice = 'Select an entering variable, a leaving action, and its bound.'
                else:
                    result = tableau_engine.execute_pivot_step(prob,current_state,PivotAction(entering,leaving,bound))
                    if result.is_valid_step:
                        st.session_state.history.append(result)
                        clear_practice()
                        st.session_state.practice_notice = ('Correct. Zero-length pivot applied: the basis changed; the point and objective stayed unchanged.' if np.allclose(result.current_x,current_state.current_x,atol=1e-8,rtol=0) else 'Correct. Your step has been applied.')
                        st.rerun()
                    else:
                        # The engine retains detailed feedback; practice does not reveal it.
                        st.session_state.practice_notice = (result.feedback_message if result.feedback_message.startswith('Cycle prevented:') else 'That step is not valid. Recheck the reduced-cost signs and the minimum ratio test, or request a hint.')
            else:
                expected = 'OPTIMAL' if decision == 'The current solution is optimal' else 'UNBOUNDED'
                st.session_state.practice_notice = ('Correct. '+decision+'.' if current_state.status==expected else 'That conclusion is not correct. Check the reduced costs and finite step limits, or request a hint.')
        if st.session_state.get('practice_notice'):
            notice = st.session_state.practice_notice
            if notice.startswith('Correct.'):
                st.success(notice)
            else:
                st.warning(notice)
        undo, reset = st.columns(2)
        if undo.button('Undo Step',disabled=len(st.session_state.history)<=1):
            st.session_state.history.pop(); clear_practice(); st.rerun()
        if reset.button('Reset to Iter 0',disabled=len(st.session_state.history)<=1):
            st.session_state.history=[st.session_state.history[0]]; clear_practice(); st.rerun()
        st.divider()
        topic = st.selectbox('Hint about',['Entering variable','Leaving variable / bounds','Optimality / unboundedness'],key='hint_topic')
        if st.button('Get Hint',key='get_hint'):
            st.session_state.hint_text = (revision, mode, topic)
        if st.session_state.hint_text == (revision,mode,topic):
            st.info(tableau_engine.get_hint(prob,current_state,mode,topic))
        if st.toggle('Show solution',key=f'show_solution_{revision}',on_change=populate_solution_fields):
            render_solution(prob,mode,entering)
