# Bounded Variable Simplex — Interactive Trainer

An interactive GUI for learning and practicing the **Bounded Variable Simplex Method**. Enter a structured linear program (LP), choose entering and leaving variables (including bound flips) at each iteration, and watch both the **simplex tableau** and the **feasible region extreme point** update step by step.

---

## Features

* **Structured LP Builder:** Define maximization or minimization problems by selecting the number of variables ($n$) and constraints ($m$), entering numeric coefficients, choosing inequality signs ($\le, =, \ge$), and setting explicit lower and upper bounds ($l_j \le x_j \le u_j$, including $+\infty$).
* **Preset Teaching Examples:** Load built-in 2D problems designed to demonstrate standard pivots and bound flips in one click.
* **Interactive Bounded-Simplex Controls:** Partition variables across the Basic ($B$), Non-basic Lower ($L$), and Non-basic Upper ($U$) sets, execute basis pivots or `BOUND_FLIP` moves, and receive validation feedback on illegal steps.
* **Live Visualization:** View the feasible region, constraint boundaries, variable box bounds, simplex path history, and current extreme point (available for $n = 2$).
* **Exploration Tools:** Built-in **Undo Step**, **Reset to Iter 0**, and **Get Hint** controls.

---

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
git clone <isye6661_final_project>
cd bounded_simplex_gui
```

*(If you received the project as a ZIP folder, extract it and navigate into `bounded_simplex_gui` in your terminal.)*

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

Install Streamlit, NumPy, Pandas, and Matplotlib from `requirements.txt`:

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
2. **Choose Dimensions & Sense:** Select **max** or **min**, the number of decision variables ($n \in [2, 5]$), and the number of constraints ($m \in [1, 6]$).
   * *Note:* Keep **$n = 2$** to view the 2D feasible region graph. Higher dimensions ($n > 2$) still run the interactive tableau.
3. **Enter Objective & Bounds:** Fill in the objective coefficients $c_j$ and bounds $l_j \le x_j \le u_j$. Check the **u = ∞** box if a variable has no finite upper bound.
4. **Enter Constraints:** Fill in each constraint row ($A_{ij}$, inequality sign, and RHS $b_i$).
5. Click **Build Problem & Start** to validate your LP and generate Iteration 0.

### Step 2: Step Through Bounded-Variable Simplex
At every iteration, non-basic variables are split into **Lower Bound ($L$)** and **Upper Bound ($U$)**.

1. **Select an Entering Variable (from $L \cup U$):**
   * For **maximization**, choose a variable in $L$ with a positive reduced cost (increasing from $l_j$) or a variable in $U$ with a negative reduced cost (decreasing from $u_j$).
   * For **minimization**, reverse the sign condition.
2. **Select a Leaving Action (Ratio Test):**
   * Choose a **Basic Variable ($B$)** that hits its lower or upper bound first, and specify whether it exits to **LOWER** or **UPPER**.
   * Choose **Bound Flip** if the entering variable reaches its own opposite bound before any basic variable hits a bound (the basis $B$ does not change, and the variable swaps between $L$ and $U$).
3. **Click Apply Step:**
   * If the move is valid, the tableau updates and the graph advances to the new extreme point.
   * If the move is invalid, a warning explains why without losing your current state.
4. **Explore Freely:** Use **Undo Step** to backtrack one pivot, **Reset to Iter 0** to restart the problem, or **Get Hint** if you get stuck.

---

## Project Structure

```text
bounded_simplex_gui/
├── requirements.txt    # Python package dependencies
├── state_schema.py     # Shared dataclasses (LPProblem, PivotAction, SimplexState)
├── app.py              # Streamlit GUI, input validation, instructions, and controls
├── tableau_engine.py   # Bounded-variable simplex algorithm, pivot validation, and hints
└── graph_engine.py     # 2D feasible region and extreme-point trajectory plotting
```

### Contributor Integration Guide
* **`app.py` & `state_schema.py`**: Frontend layout, structured inputs, session history, and shared data contract.
* **`tableau_engine.py`**: Implement `initialize_simplex`, `execute_pivot_step`, and `get_hint` (look for `# TODO (PARTNER)` docstrings).
* **`graph_engine.py`**: Implement `render_feasible_region` returning a Matplotlib `Figure`.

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