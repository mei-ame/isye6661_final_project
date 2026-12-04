# Bounded Variable Simplex — Interactive Trainer

An interactive GUI for learning and practicing the **Bounded Variable Simplex Method**. Enter a structured linear program (LP), choose entering and leaving variables (including bound flips) at each iteration, and watch both the **simplex tableau** and the **feasible region extreme point** update step by step.

---

## Features

* **Structured LP Builder:** Define maximization or minimization problems by selecting the number of variables ($n$) and constraints ($m$), entering numeric coefficients, choosing inequality signs ($\le, =, \ge$), and setting explicit lower and upper bounds ($l_j \le x_j \le u_j$, including $-\infty$ and $+\infty$).
* **Preset Teaching Examples:** Load **Example 1** (2D geometry) or **Example 2** (four-variable bounded problem), both from Tovey §6.1. Random practice problems are also available.
* **Interactive Bounded-Simplex Controls:** Partition variables across the Basic ($B$), Non-basic Lower ($L$), and Non-basic Upper ($U$) sets, execute basis pivots or `BOUND_FLIP` moves, and receive validation feedback on illegal steps.
* **Live Visualization:** View the feasible region, constraint boundaries, variable box bounds, simplex path history, and current extreme point (available when $N-m=2$).
* **Exploration Tools:** Built-in **Undo Step**, **Reset to Iter 0**, and **Get Hint** controls.

---

## Notation

* $n$: input variables before adding slack/surplus variables; the input is **Variables (n)**.
* $m$: input constraint rows, excluding variable bounds; the input is **Constraint rows (m)**.
* $N = n +$ the number of inequality rows: total variables after adding slack/surplus variables, excluding any temporary artificial variables.

Each inequality is replaced by an equality with one additional slack/surplus variable. The number of rows stays $m$. Dependent equality-form rows are rejected. A basis therefore has $m$ basic variables and $N-m$ nonbasic variables.

The graph supports two nonbasic variables: $N-m=2$. It chooses a basis for plotting, expresses its basic variables in terms of its two nonbasic variables, and keeps those axis variables unchanged as pivots change the simplex basis.

## Prerequisites

* **Python 3.9 or higher** ([Download Python](https://www.python.org/downloads/))
* **pip** (included with standard Python installations)

Verify your installation in a terminal:

```bash
python --version
pip --version
```

---

## Installation

### 1. Download or Clone the Project

```bash
git clone https://github.com/mei-ame/isye6661_final_project.git
cd isye6661_final_project
```

*(If you received the project as a ZIP folder, extract it and navigate into the extracted project folder in your terminal.)*

### 2. Create a Virtual Environment (Recommended)

Keeping dependencies isolated avoids conflicts with other Python packages on your machine.

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install Streamlit, NumPy, Pandas, Matplotlib, and SciPy from `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## Running the App

With your virtual environment active, launch the GUI:

```bash
streamlit run app.py
```

Your default web browser will automatically open to `http://localhost:8501`. To stop the app, press `Ctrl + C` in the terminal.

---

## How to Use the Trainer

### Step 1: Set Up Your Problem (Left Sidebar)
1. **Use a Preset (Optional):** Select a preset example from the dropdown and click **Apply Preset** to pre-fill a working problem.
2. **Choose problem size and objective:** Under **Objective**, select **max** to maximize or **min** to minimize. Set **Variables (n)** to 2–5 input variables before adding slacks/surplus variables and **Constraint rows (m)** to 1–6 rows, excluding variable bounds. These are the manual input limits; random generation uses smaller limits (see below).
   * *Note:* Full 2D plotting requires **$N-m=2$**. Other models support both calculation methods, with no graph.
3. **Enter Objective & Bounds:** Fill in the objective coefficients $c_j$ and bounds $l_j \le x_j \le u_j$. Check **l=−∞** for a missing lower bound or **u=∞** for a missing upper bound. Check both for an unrestricted variable.
4. **Enter Constraints:** Fill in each constraint row ($A_{ij}$, inequality sign, and RHS $b_i$).
5. Under **Initial basic solution**, keep **Automatic** or select **Choose my own**. For a manual start, assign exactly $N-m$ variables to finite bounds and leave the rest basic. Slack and surplus variables can be selected. An unrestricted variable must be basic. Click **Build Problem & Start**. If a basic value violates a bound, review the computed solution, revise your choices, and build again.

### Step 2: Step Through Bounded-Variable Simplex
At every iteration, nonbasic variables are split into **Lower Bound ($L$)** and **Upper Bound ($U$)**. First choose whether to **Take a step**, declare **The current solution is optimal**, or declare **The objective is unbounded**. For a step, make the following choices.

1. **Select an Entering Variable (from $L \cup U$):**
   * For **maximization**, choose a variable in $L$ with a positive reduced cost (increasing from $l_j$) or a variable in $U$ with a negative reduced cost (decreasing from $u_j$).
   * For **minimization**, reverse the sign condition.
2. **Select a Leaving Action (Ratio Test):**
   * Choose a **Basic Variable ($B$)** that hits its lower or upper bound first, and specify whether it exits to **LOWER** or **UPPER**.
   * Choose **Bound Flip** if the entering variable reaches its own opposite bound before any basic variable hits a bound (the basis $B$ does not change, and the variable swaps between $L$ and $U$).
3. **Click Check / apply decision:**
   * If the move is valid, the current solution updates, along with the graph when available. A zero-length pivot changes the basis without moving the point.
   * If the move is invalid, a warning asks you to recheck the method without revealing the answer or changing the current solution.
4. **Explore Freely:** Use **Undo Step** to backtrack one pivot, **Reset to Iter 0** to restart the problem, or **Get Hint** if you get stuck.

---

## Project Structure

```text
isye6661_final_project/
├── requirements.txt    # Python package dependencies
├── app.py              # Inputs, practice controls, and session history
├── state_schema.py     # Shared problem, action, and state dataclasses
├── algorithm_math.py   # Shared bounded-simplex calculations
├── tableau_engine.py   # Initialization, decision validation, and hints
├── algorithm_page.py   # Worked solutions and interactive RREF explanations
├── graph_engine.py     # 2D feasible region and solution path
├── feasibility.py      # Feasibility and dependent-row checks
├── random_problems.py  # Small random practice problems
├── display_format.py   # Subscripts and numerical display formatting
└── tests/              # Engine, interface, generation, and degeneracy checks
```

---

## Troubleshooting

* **`streamlit: command not found` (or not recognized on Windows):**
  Run Streamlit through the Python module directly:
  ```bash
  python -m streamlit run app.py
  ```
* **PowerShell blocks virtual environment activation (`running scripts is disabled`):**
  Run this once in PowerShell, then retry activation:
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  ```
* **Port 8501 is already in use:**
  Specify a different port:
  ```bash
  streamlit run app.py --server.port 8502
  ```
* **Validation error on "Build Problem & Start":**
  Verify that every variable satisfies $l_j \le u_j$ and no constraint row has all-zero coefficients.

On **Build Problem & Start**, a zero-objective LP checks all constraints and bounds for feasibility before rendering the graph or tableau. Infeasible input clears previous results and displays: “No feasible region. The given constraints must have a feasible region.” Numerical solver failures are reported separately. For an automatic start, the engine minimizes the stated objective for a maximization problem and maximizes it for a minimization problem. If this opposite objective is unbounded, a zero-objective solve supplies a feasible start. All practice steps use the original objective. A feasible region containing a line has no vertex from which this method can start.

Dependent equality-form rows are also rejected on **Build Problem & Start**. The error identifies dependent constraint numbers and their linear combinations of earlier independent rows. Remove or revise those constraints before continuing. This check runs after feasibility: contradictory equations receive the infeasibility error. Each inequality has its own slack/surplus column, so duplicate inequalities are not dependent equality-form rows. No graph or tableau is displayed for rejected input.


## Practice view and worked solution

Build the problem, then choose the next action: take a step, declare optimality, or declare unboundedness. For a step, choose the entering variable, leaving variable or bound flip, and the leaving bound. No answer is selected for you. **Check / apply decision** validates the choice; incorrect attempts do not reveal the correct variable or ratio.

**Get Hint** explains the equation or tableau entries to use, without naming the answer. Choose the hint topic and calculation method. **Show solution** reveals definitions, initialization, and steps 1–6 using the current problem's numbers. **Without tableau** uses matrix calculations; **With tableau** reads reduced costs and entering columns from the tableau and shows a preview of the updated tableau. Revealing a solution fills in a valid next decision, entering variable, leaving action, and bound (or the correct stopping conclusion). An already valid entering choice is retained. It does not apply a step; click **Check / apply decision** to continue. The solution is hidden again after a step, undo, reset, or rebuild.

In **With tableau**, step 6 includes an **RREF and Value-column calculations** dropdown. Expand each row-operation arrow to see its calculation and the resulting coefficient table, including changes to the x₀ row. The **Update values using θ** dropdown shows the arithmetic for the current variable values and objective. The Value column stores current values, not a conventional RHS, so it is updated separately from the coefficient row operations. Bound flips update values and bound assignments without RREF.

The graph stays to the right of the scrollable practice panel on a wide screen. If N − m = 2, it shows the full feasible region within the viewing window. Otherwise no graph is shown and the practice panel uses the full width. On narrow screens, the layout may stack vertically.

Notation and the six-step order follow the supplied primal-simplex notes, with bounds from Tovey §6.1. B is the basis matrix; calligraphic B and N are index sets; scalar N counts variables after slacks/surplus variables.

## Degeneracy and cycling safeguards

A basic variable at a bound triggers a degeneracy explanation. Zero-length pivots are allowed and update the basis even when the point and objective stay unchanged. The revealed solution identifies tied minimum ratios; manual tied choices are accepted unless they repeat a previous basis and L/U assignments. Repeated states are blocked before modifying history.

Automatic solution choices prefer the smallest-index improving variable and smallest-index tied leaving candidate, including bound flips, skipping visited states. This is a bounded-aware no-repeat safeguard, not a claim that ordinary Bland's theorem directly covers every bounded-variable case (Tovey §6.8, problem 34 asks that question separately). If all available moves revisit states, the app asks the user to undo and try another branch. Using Undo or Reset discards the abandoned path. Floating-point comparisons use the engine tolerance.

Regression checks cover zero-length progress, the classic six-pivot cycle, automatic termination on that example, and basis signatures that distinguish lower/upper assignments. Manual paths may require backtracking. There is no separate degeneracy preset.

### Numerical tableau

Following Tovey §6.1, columns contain $B^{-1}A$, the first row, x₀, contains negative reduced costs, and the Value column contains current basic-variable values and the objective value. Nonbasic variables are held at their specified lower or upper bounds. The engine validates improvement and every basic/entering bound limit, permits any tied minimum chosen by the user, and updates values even on a bound flip. Optimality and unboundedness stop further pivots. Invalid actions preserve the current solution. Degeneracy and repeated-state safeguards are described above.


### Textbook presets

- **Example 1 — Tovey §6.1, Figure 6.1** (PDF pages 232–233): minimize −x₁ − 10x₂ with x₁+x₂ ≤ 12, x₁+x₂ ≥ −2, −x₁+3x₂ ≤ 15, −6 ≤ x₁ ≤ 8, and 2 ≤ x₂ ≤ 6. The app adds the textbook's slack/surplus columns automatically. N=5, m=3, so the full feasible region can be plotted.
- **Example 2 — Tovey Example 6.1** (PDF page 236 onward): the four-variable bounded problem with objective 50x₁+100x₂+150x₃−50x₄ and the book's constraints and bounds. N=7, m=3, so use either calculation method without a graph; the full feasible region is not two-dimensional.

These presets reproduce the textbook LPs. Slack/surplus variables continue the original variable numbering as xₙ₊₁, …, xₙ₊ₖ, where k is the number of inequality rows and N = n + k, matching Tovey’s notation. Equality rows do not add a variable.


### Random practice problems

Select **Random practice problem**, choose **2D graph (N − m = 2)** or **Any small problem**, and click **Generate problem**. Review or edit the generated inputs, then click **Build Problem & Start**. Generate again for a fresh problem.

Generated problems have 2–4 original variables, 1–6 inequality rows, at most 10 total variables after slacks, and at most 4 nonbasic variables. The 2D option fixes n=2. Each variable independently has a 20% chance of no lower bound and a 20% chance of no upper bound; both may be absent. Finite lower bounds are integers from −5 to 5, and finite upper bounds are 2–5 units above the sampled lower value. Constraint coefficients are small integers, and objective coefficients have magnitude at most 5. After the constraints needed for boundedness, 1–4 coupled inequalities with varied orientations cut different parts of the region while preserving a strictly interior point (capped at 6 rows). Their right-hand sides use integers or halves when possible. Redundant constraint rows are then removed, taking variable bounds into account, so each remaining row affects the feasible region. Constraints are constructed to keep the feasible region bounded and nonempty, with independent equality-form rows and a nonconstant objective. These caps apply to generated problems, not manually entered models.

For 2D problems, target extreme-point counts are sampled with weights 3: 5%, 4: 15%, 5: 40%, 6: 30%, and 7: 10%. Geometry is regenerated while keeping the sampled variable bounds fixed. The six-row cap can limit achievable shapes (in particular, two unrestricted variables allow at most six sides); if needed, the nearest shape found is used.
