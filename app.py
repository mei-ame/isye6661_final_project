import numpy as np
import streamlit as st

from state_schema import LPProblem, PivotAction
import tableau_engine
import graph_engine

st.set_page_config(page_title="Bounded Variable Simplex Lab", layout="wide")


# ---------------------------------------------------------------------------
# Preset Teaching Problems (Great for class demos & testing bound flips)
# ---------------------------------------------------------------------------
PRESETS = {
    "Custom Problem": None,
    "2D Bound-Flip Example": {
        "sense": "max",
        "num_vars": 2,
        "num_constraints": 2,
        "c": [3.0, 2.0],
        "A": [[1.0, 1.0], [1.0, 2.0]],
        "ineq": ["<=", "<="],
        "b": [6.0, 10.0],
        "lb": [0.0, 0.0],
        "ub": [2.0, 4.0],
        "ub_inf": [False, False],
    },
    "2D Mixed Unbounded Upper": {
        "sense": "max",
        "num_vars": 2,
        "num_constraints": 2,
        "c": [5.0, 4.0],
        "A": [[1.0, 1.0], [2.0, 1.0]],
        "ineq": ["<=", "<="],
        "b": [5.0, 8.0],
        "lb": [1.0, 0.0],
        "ub": [3.0, 10.0],
        "ub_inf": [False, True],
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
        st.session_state.preset_data = PRESETS["2D Bound-Flip Example"]
    if "hint_text" not in st.session_state:
        st.session_state.hint_text = ""


init_session_state()


# ---------------------------------------------------------------------------
# Header & User Instructions
# ---------------------------------------------------------------------------
st.title("Bounded Variable Simplex — Interactive Trainer")

with st.expander("How to Use This Tool (Student Instructions)", expanded=False):
    st.markdown(
        """
        **1. Define Your Linear Program (Left Sidebar)**
        * Choose **Maximize** or **Minimize**, the number of decision variables ($n$), and the number of constraints ($m$).
        * For a **2D feasible region graph**, keep $n = 2$. Higher dimensions ($n > 2$) still support the interactive tableau.
        * Enter objective coefficients $c_j$, variable bounds $l_j \\le x_j \\le u_j$ (check **∞** if there is no upper bound), and each constraint row.
        * Click **Build Problem & Start** to lock in the problem and generate the initial extreme point.

        **2. Execute Bounded-Variable Simplex Steps**
        * Every non-basic variable is either at its **Lower Bound ($L$)** or **Upper Bound ($U$)**.
        * **Entering Variable:** Pick a non-basic variable from $L \\cup U$ whose reduced cost improves the objective.
          * For maximization: enter a variable in $L$ with positive reduced cost (increasing from $l_j$), or a variable in $U$ with negative reduced cost (decreasing from $u_j$).
        * **Leaving Action:** Perform the bounded ratio test and select either:
          * A **Basic Variable ($B$)** that hits its lower or upper bound first (and specify which bound it leaves to), **OR**
          * **BOUND_FLIP** if the entering variable hits its own opposite bound first (basis $B$ stays unchanged).
        * Click **Apply Step** to move along the edge to the next extreme point on the graph and update the tableau.
        * Use **Undo Step** or **Reset** anytime to try a different pivot choice.
        """
    )


# ---------------------------------------------------------------------------
# Sidebar: Structured Problem Builder
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Problem Setup")

    selected_preset = st.selectbox("Load Preset Example", list(PRESETS.keys()))
    if st.button("Apply Preset", use_container_width=True):
        if PRESETS[selected_preset] is not None:
            st.session_state.preset_data = PRESETS[selected_preset]
            st.session_state.form_version += 1
            st.session_state.problem = None
            st.session_state.history = []
            st.rerun()

    st.divider()

    p = st.session_state.preset_data
    v = st.session_state.form_version  # Forces clean widget refresh on preset load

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
            help="Use n = 2 to display the 2D feasible region graph.",
            key=f"n_{v}",
        )
    with col_m:
        num_constraints = st.number_input(
            "Constraints (m)",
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

    # Build / Validate Button
    st.divider()
    if st.button("Build Problem & Start", type="primary", use_container_width=True):
        # Input validation
        errors = []
        for j in range(num_vars):
            if lb_vals[j] > ub_vals[j]:
                errors.append(f"Lower bound exceeds upper bound for {var_names[j]}.")
        for i in range(num_constraints):
            if np.allclose(A_mat[i], 0):
                errors.append(f"Constraint {i+1} has all-zero coefficients.")

        if errors:
            for err in errors:
                st.error(err)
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
            st.session_state.problem = prob
            initial_state = tableau_engine.initialize_simplex(prob)
            st.session_state.history = [initial_state]
            st.session_state.hint_text = ""
            st.rerun()


# ---------------------------------------------------------------------------
# Main Workspace: Display Problem, Controls, Graph, and Tableau
# ---------------------------------------------------------------------------
if st.session_state.problem is None or not st.session_state.history:
    st.info("Configure your LP in the sidebar (or load a preset) and click **Build Problem & Start**.")
    st.stop()

prob = st.session_state.problem
current_state = st.session_state.history[-1]

# 1. Formatted LP Summary Bar
obj_terms = " + ".join([f"{prob.c[j]:g}{prob.var_names[j]}" for j in range(prob.num_vars)])
bounds_str = ", ".join(
    [
        f"{prob.lower_bounds[j]:g} ≤ {prob.var_names[j]} ≤ {'∞' if np.isinf(prob.upper_bounds[j]) else f'{prob.upper_bounds[j]:g}'}"
        for j in range(prob.num_vars)
    ]
)
st.markdown(f"**Active Problem:** `{prob.sense.upper()} z = {obj_terms}` &nbsp;|&nbsp; **Bounds:** `{bounds_str}`")

# 2. Status Metrics Row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Iteration", current_state.iteration)
m2.metric("Objective Value (z)", f"{current_state.objective_value:.3f}")
x_coords = ", ".join([f"{val:.2f}" for val in current_state.current_x])
m3.metric("Current Extreme Point", f"({x_coords})")
m4.metric("Status", current_state.status)

# Feedback banner from partner's engine
if current_state.feedback_message:
    if current_state.status == "OPTIMAL":
        st.success(current_state.feedback_message)
    elif not current_state.is_valid_step:
        st.warning(current_state.feedback_message)
    else:
        st.info(current_state.feedback_message)

st.divider()

# 3. Interactive Pivot Control Panel
st.subheader("2. Choose Next Bounded-Simplex Step")

nonbasic_all = current_state.nonbasic_lower + current_state.nonbasic_upper
leaving_options = ["BOUND_FLIP"] + current_state.basic_vars

ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 2.2, 2, 1.8])

with ctrl1:
    entering_var = st.selectbox(
        "Entering Variable (from L ∪ U)",
        options=nonbasic_all if nonbasic_all else ["None"],
        disabled=current_state.status != "IN_PROGRESS",
        format_func=lambda v: f"{v} (in L)" if v in current_state.nonbasic_lower else f"{v} (in U)",
    )

with ctrl2:
    leaving_var = st.selectbox(
        "Leaving Variable / Bound Flip",
        options=leaving_options,
        disabled=current_state.status != "IN_PROGRESS",
        format_func=lambda v: "Bound Flip (entering hits opposite bound)" if v == "BOUND_FLIP" else f"{v} (Basic)",
    )

with ctrl3:
    if leaving_var == "BOUND_FLIP":
        target_bound = "UPPER" if entering_var in current_state.nonbasic_lower else "LOWER"
        st.selectbox(
            "Target Bound",
            options=[target_bound],
            disabled=True,
            help="Automatically flips to the opposite bound.",
        )
    else:
        target_bound = st.selectbox(
            "Leaving Variable Hits Bound",
            options=["LOWER", "UPPER"],
            disabled=current_state.status != "IN_PROGRESS",
        )

with ctrl4:
    st.write("")  # Vertical alignment spacer
    st.write("")
    step_clicked = st.button(
        "Apply Step",
        type="primary",
        use_container_width=True,
        disabled=current_state.status != "IN_PROGRESS" or not nonbasic_all,
    )

# Secondary action buttons (Undo, Reset, Hint)
b1, b2, b3, _ = st.columns([1.2, 1.2, 1.2, 4])
with b1:
    if st.button("Undo Step", use_container_width=True, disabled=len(st.session_state.history) <= 1):
        st.session_state.history.pop()
        st.session_state.hint_text = ""
        st.rerun()
with b2:
    if st.button("Reset to Iter 0", use_container_width=True, disabled=len(st.session_state.history) <= 1):
        st.session_state.history = [st.session_state.history[0]]
        st.session_state.hint_text = ""
        st.rerun()
with b3:
    if st.button("Get Hint", use_container_width=True):
        st.session_state.hint_text = tableau_engine.get_hint(prob, current_state)

if st.session_state.hint_text:
    st.info(f"**Hint:** {st.session_state.hint_text}")

if step_clicked:
    action = PivotAction(
        entering_var=entering_var,
        leaving_var=leaving_var,
        leaving_bound=target_bound,
    )
    next_state = tableau_engine.execute_pivot_step(prob, current_state, action)
    st.session_state.hint_text = ""

    if next_state.is_valid_step:
        st.session_state.history.append(next_state)
    else:
        # Keep current state on stack, but display the partner's validation warning
        st.session_state.history[-1].feedback_message = next_state.feedback_message
        st.session_state.history[-1].is_valid_step = False
    st.rerun()

st.divider()

# 4. Split View: Partner's Graph (Left) + Partner's Tableau (Right)
left_col, right_col = st.columns([1.05, 1.15])

with left_col:
    st.subheader("Feasible Region & Extreme Point")
    fig = graph_engine.render_feasible_region(prob, current_state)
    st.pyplot(fig, use_container_width=True)

with right_col:
    st.subheader("Interactive Bounded-Simplex Tableau")
    st.markdown(
        f"**Basic ($B$):** `{', '.join(current_state.basic_vars)}` &nbsp;|&nbsp; "
        f"**At Lower ($L$):** `{', '.join(current_state.nonbasic_lower) or '∅'}` &nbsp;|&nbsp; "
        f"**At Upper ($U$):** `{', '.join(current_state.nonbasic_upper) or '∅'}`"
    )
    st.dataframe(
        current_state.tableau_df.style.format("{:.3f}"),
        use_container_width=True,
    )