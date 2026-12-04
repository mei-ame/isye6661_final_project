"""A six-step numerical explanation using the user's notes and Tovey §6.1."""
import numpy as np
import pandas as pd
import streamlit as st
from algorithm_math import equality_form, reduced_costs, improving_variables, step_details, advance, unseen_step
from tableau_engine import numerical_state, execute_pivot_step
from state_schema import PivotAction
from display_format import display_name, display_number, display_table


def number(value):
    if np.isposinf(value): return r'\infty'
    if np.isneginf(value): return r'-\infty'
    return f'{0 if abs(value)<1e-10 else value:.6g}'


def matrix(values):
    values=np.asarray(values)
    if values.ndim==1: values=values.reshape(-1,1)
    if not values.size: return r'\varnothing'
    return r'\begin{bmatrix}'+r'\\'.join(' & '.join(number(v) for v in row) for row in values)+r'\end{bmatrix}'


def variable(name):
    return name[0]+'_{'+name[1:]+'}'


def indices(items):
    return r'\{'+','.join(str(j+1) for j in items)+r'\}'


def render_solution(problem, mode="Without tableau", entering_name=None):
    model=equality_form(problem)
    history=st.session_state.history
    current_state=history[-1]
    state=numerical_state(problem,current_state)
    initial=numerical_state(problem,history[0])
    basis, nonbasic=state['basis'],state['nonbasic']
    x=state['x']; B=model.A[:,basis]; cB=model.c[basis]
    st.subheader('Solution for this iteration')
    st.latex(r'\operatorname{' + model.sense + r'}\ x_0=c^Tx\qquad Ax=b,\quad l\leq x\leq u')
    st.markdown('**Notation**')
    st.markdown('$n$: number of original variables, before slacks/surplus.')
    st.markdown('$m$: number of constraint rows.')
    st.markdown('$N$: total number of variables after slacks/surplus.')
    st.markdown('$\\mathcal B$: set of basic-variable indices.')
    st.markdown('$B=A_{:,\\mathcal B}$: basis matrix.')
    st.markdown('$\\mathcal N$: set of nonbasic-variable indices (distinct from the count $N$).')
    st.markdown('$L$: nonbasic indices at their lower bounds.')
    st.markdown('$U$: nonbasic indices at their upper bounds.')
    st.markdown(r'$l_j$: lower bound of variable $x_j$ (for example, $l_1$ bounds $x_1$).')
    st.markdown(r'$u_j$: upper bound of variable $x_j$ (for example, $u_1$ bounds $x_1$).')
    st.markdown('$x_B$: current values of the basic variables.')
    st.markdown('$x_{\\mathcal N}$: current values of the nonbasic variables.')
    st.markdown('$c_B$: objective coefficients of the basic variables.')
    st.markdown('$k$: index of the entering variable.')
    st.markdown('$r$: row of the leaving basic variable in the basis.')
    st.markdown('$\\theta$: step length.')
    st.markdown('$h_B$: vector used to update the basic variables: $x_B(\\theta)=x_B-\\theta h_B$. Its component $h_{B_i}$ corresponds to basic variable $x_{B_i}$.')
    st.latex(fr'n={model.n},\quad m={model.A.shape[0]},\quad N={model.A.shape[1]}')
    with st.expander('Problem numbers after adding slacks/surplus variables'):
        st.caption('Column order: '+', '.join(f'{i+1}: {display_name(name)}' for i,name in enumerate(model.names)))
        st.latex('A='+matrix(model.A)+r',\quad b='+matrix(model.b)+r',\quad c='+matrix(model.c))
        st.latex('l='+matrix(model.lower)+r',\quad u='+matrix(model.upper))
    st.markdown('**Initialization** — Choose a basis and put each nonbasic variable at a finite lower or upper bound. Check that the basic variables satisfy their bounds.')
    st.latex(r'x_L=l_L,\quad x_U=u_U,\quad x_B=B^{-1}(b-A_{:,L}l_L-A_{:,U}u_U),\quad l_B\leq x_B\leq u_B')
    st.latex(r'\mathcal B_0='+indices(initial['basis'])+r',\quad x^{(0)}='+matrix(initial['x']))
    st.caption('The starting point is shown above. The sets below describe the current iteration.')
    st.latex(r'\mathcal B='+indices(basis)+r',\quad \mathcal N='+indices(nonbasic)+r',\quad L='+indices(state['lower'])+r',\quad U='+indices(state['upper']))
    if mode == 'Without tableau':
        st.latex('B='+matrix(B)+r',\quad x_B='+matrix(x[basis])+r',\quad x_{\mathcal N}='+matrix(x[nonbasic])+r',\quad c_B='+matrix(cB))
    else:
        st.caption('Current tableau: x₀ is the first row. Its entries are negative reduced costs. The other columns contain B⁻¹A; Value contains current basic values and the objective.')
        st.dataframe(display_table(current_state.tableau_df), use_container_width=True)
    costs=reduced_costs(model,state)
    candidates=improving_variables(model,state)
    if current_state.status == 'UNBOUNDED':
        candidates=[(j,gain) for j,gain in candidates if np.isinf(step_details(model,state,j)['theta'])]
    st.markdown('**1. Calculate reduced costs.**')
    st.latex(r'\pi_j=c_j-c_B^TB^{-1}A_{:,j}\qquad(j\in\mathcal N)')
    if mode == 'Without tableau':
        for j in nonbasic:
            column=np.linalg.solve(B,model.A[:,j])
            st.latex(fr'\pi_{{{j+1}}}={number(model.c[j])}-{matrix(cB.reshape(1,-1))}{matrix(column)}={number(costs[j])}')
    else:
        st.markdown(r'The $x_0$ row stores $-\pi_j$, not $\pi_j$, because the objective terms are moved to the left-hand side. Therefore, the reduced cost is the negative of the displayed entry: $\pi_j=-(x_0\text{-row entry})$.')
        st.dataframe(pd.DataFrame([{'Variable':display_name(model.names[j]), 'x₀ row':-costs[j], 'Reduced cost':costs[j], 'Bound':'lower' if j in state['lower'] else 'upper'} for j in nonbasic]),hide_index=True,use_container_width=True)
    st.markdown('**2. Check optimality.**')
    if model.sense=='max':
        st.latex(r'\pi_j\leq0\ (j\in L),\qquad \pi_j\geq0\ (j\in U)\quad\Longrightarrow\quad\text{optimal}')
    else:
        st.latex(r'\pi_j\geq0\ (j\in L),\qquad \pi_j\leq0\ (j\in U)\quad\Longrightarrow\quad\text{optimal}')
    if any(model.lower[j]==model.upper[j] for j in nonbasic):
        st.caption('Variables with equal lower and upper bounds cannot move and are omitted from the optimality test.')
    if not candidates:
        st.success('No nonbasic variable can improve the objective. The current solution is optimal.')
        st.latex('x^*='+matrix(x)+r',\qquad x_0^*='+number(model.c@x))
        st.markdown('**3–6.** Stop; no entering variable or pivot is needed.')
        return
    st.write('The current solution is not yet optimal; an improving entering variable exists.')
    st.markdown('**3. Select the entering variable.**')
    eligible=[j for j,gain in candidates]
    chosen=model.names.index(entering_name) if entering_name in model.names else None
    k=chosen if chosen in eligible else eligible[0]
    st.write('Improving choices: '+', '.join(display_name(model.names[j]) for j in eligible)+'.')
    details=unseen_step(model,state,getattr(current_state,'basis_history',[]),preferred=k)
    if details is None:
        st.warning('Every improving choice repeats a previous basis and L/U assignments. Undo a step and try another choice.')
        return
    k=details['k']; theta=details['theta']; direction=details['direction']
    st.write(('Using your entering choice: ' if chosen == k else 'One valid unseen entering choice: ')+display_name(model.names[k])+'.')
    st.caption('Automatic choices prefer the smallest variable index and avoid previously visited basis/bound assignments.')
    st.latex(fr'k={k+1},\qquad \Delta x_0=({number(direction*costs[k])})\theta')
    st.markdown('**4. Compute the change in the basic variables.**')
    st.markdown(r'Define $h_B$ so that $x_B(\theta)=x_B-\theta h_B$. A positive component makes that basic variable decrease; a negative component makes it increase.')
    st.latex(r'h_B=B^{-1}A_{:,k}\ \text{if }k\in L;\qquad h_B=-B^{-1}A_{:,k}\ \text{if }k\in U')
    if mode == 'With tableau':
        st.markdown(r'Read the entering column below the $x_0$ row. If the entering variable is in $U$, reverse its sign to obtain $h_B$.')
        st.markdown(r'Read $x_B$ from the **Value** column in the basic-variable rows, below the $x_0$ row, in the same row order as $B$. These are current variable values. The $x_0$ row’s Value is the objective, not a component of $x_B$.')
    st.latex('h_B='+matrix(details['h'])+r',\qquad x_B(\theta)='+matrix(x[basis])+r'-\theta'+matrix(details['h']))
    st.latex(variable(model.names[k])+r'(\theta)='+number(x[k])+('+' if direction==1 else '-')+r'\theta')
    st.markdown('**5. Minimum ratio test.** Move until a basic variable reaches a bound, or the entering variable reaches its opposite bound.')
    st.latex(r'\theta=\min\left\{\frac{x_{B_i}-l_{B_i}}{h_{B_i}}:h_{B_i}>0;\quad\frac{u_{B_i}-x_{B_i}}{-h_{B_i}}:h_{B_i}<0;\quad u_k-l_k\right\}')
    records=[]
    for item in details['ratios']:
        j = item['j']
        subscript = str(j+1).translate(str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉'))
        if item['bound'] == 'LOWER':
            subtraction = f"{display_number(x[j])} − {display_number(model.lower[j])}"
            expression = f'x{subscript} − l{subscript}'
        else:
            subtraction = f"{display_number(model.upper[j])} − {display_number(x[j])}"
            expression = f'u{subscript} − x{subscript}'
        records.append({
            'Variable':display_name(model.names[j]),
            'Hits':'opposite bound (bound flip)' if item['flip'] else item['bound'].lower()+' bound',
            'Numerator':f"{expression}: {subtraction} = {display_number(item['numerator'])}",
            'Ratio':f"{display_number(item['numerator'])} / {display_number(item['denominator'])}",
            'Step length':display_number(item['theta']),
        })
    st.dataframe(pd.DataFrame(records),hide_index=True,use_container_width=True)
    st.markdown(r'If $h_{B_i}=0$, basic variable $x_{B_i}$ does not change, so it gives no step limit. An infinite bound also gives no finite limit.')
    st.latex(r'\theta='+number(theta))
    tied=[item for item in details['ratios'] if np.isfinite(theta) and abs(item['theta']-theta)<=1e-8]
    if len(tied)>1:
        st.info('Minimum-ratio tie: '+', '.join(display_name(model.names[item['j']])+(' (bound flip)' if item['flip'] else ' at its '+item['bound'].lower()+' bound') for item in tied)+'. Any tied action is valid unless it repeats an earlier basis and bound assignments.')
    st.markdown('**6. Update and repeat step 1.**')
    if not np.isfinite(theta):
        st.warning('No finite bound stops this improving movement. The objective is unbounded. Stop.')
        return
    next_state=advance(model,state,details)
    winner=details['winner']
    if winner['flip']:
        st.write(f"Bound flip: {display_name(model.names[k])} reaches its {winner['bound'].lower()} bound. Move its index from {'L to U' if direction==1 else 'U to L'}. B stays unchanged; the basic-variable values still change.")
    else:
        st.write(f"Leaving variable: {display_name(model.names[winner['j']])}, in basis row r = {winner['row']+1}. It attains the minimum ratio θ = {display_number(theta)}, so it reaches its {winner['bound'].lower()} bound first (possibly tied) and leaves. Replace column r of B with the column of {display_name(model.names[k])}.")
    st.latex(r'x^{\mathrm{new}}='+matrix(next_state['x'])+r',\qquad x_0^{\mathrm{new}}='+number(model.c@next_state['x']))
    if theta <= 1e-8:
        st.info('This is a valid zero-length pivot: the basis changes, but the point and objective do not.')
    if mode == 'With tableau':
        action=PivotAction(model.names[k], 'BOUND_FLIP' if winner['flip'] else model.names[winner['j']], winner['bound'])
        preview=execute_pivot_step(problem,current_state,action)
        with st.expander('RREF and Value-column calculations', expanded=False):
            render_tableau_update(model, state, next_state, details, current_state)
        st.caption('Tableau after this proposed step (not yet applied):')
        st.dataframe(display_table(preview.tableau_df),use_container_width=True)
    st.caption('This is a worked solution, not an applied step. Use your decision controls above to advance.')


def render_tableau_update(model, state, next_state, details, current_state):
    """Reveal each coefficient operation and update current values by the step."""
    winner, k = details['winner'], details['k']
    theta, direction = details['theta'], details['direction']
    basis = state['basis']
    st.markdown('**Value column:** update each value using θ, then put it in its new basic-variable row.')
    changes = [(0, float(model.c@state['x']), direction*reduced_costs(model,state)[k])]
    changes += [(j+1, state['x'][j], -details['h'][i]) for i,j in enumerate(basis)]
    changes += [(k+1, state['x'][k], direction)]
    value_rows=[]
    for j, old, rate in changes:
        result=old+theta*rate
        expression=f'{display_number(old)} {"+" if rate>=0 else "−"} {display_number(theta)} × {display_number(abs(rate))} = {display_number(result)}'
        value_rows.append({'Variable':display_name('x'+str(j)), 'Calculation':expression})
    with st.expander('Update values using θ = '+display_number(theta), expanded=False):
        st.dataframe(pd.DataFrame(value_rows),hide_index=True,use_container_width=True)
        if not winner['flip']:
            st.caption(display_name(model.names[winner['j']])+' leaves; '+display_name(model.names[k])+' takes its row in the new tableau.')
    if winner['flip']:
        st.markdown(r'**Bound flip:** $B$ is unchanged, so no RREF is needed. Only the values and the entering variable’s bound assignment change.')
        return
    st.markdown(r'**RREF:** click each arrow to see the operation and its result, in order. $R_0$ is the objective row.')
    st.caption('These are coefficient columns. The Value column is updated using θ above.')
    coefficients=current_state.tableau_df.iloc[:,:-1].to_numpy().copy()
    rows=np.column_stack((np.r_[1.,np.zeros(len(basis))],coefficients))
    columns=[display_name('x0')]+[display_name(name) for name in model.names]
    labels=['R'+str(i) for i in range(len(rows))]
    def show_rows():
        st.dataframe(pd.DataFrame(rows.copy(),index=labels,columns=columns).style.format(lambda v: display_number(v)),use_container_width=True)
    with st.expander('Starting coefficients', expanded=False):
        show_rows()
    r=winner['row']+1
    pivot=rows[r,k+1]
    original=rows[r].copy()
    rows[r]=original/pivot
    with st.expander(f'R{r} ← R{r} ÷ ({display_number(pivot)})', expanded=False):
        st.latex(fr'R_{{{r}}}\leftarrow\frac{{R_{{{r}}}}}{{{number(pivot)}}}='
                 +r'\frac{1}{'+number(pivot)+'}'+matrix(original.reshape(1,-1))
                 +'='+matrix(rows[r].reshape(1,-1)))
        show_rows()
    for i in range(len(rows)):
        if i==r: continue
        factor=rows[i,k+1]
        if abs(factor)<1e-10: continue
        before=rows[i].copy()
        rows[i]-=factor*rows[r]
        with st.expander(f'R{i} ← R{i} − ({display_number(factor)}) R{r}', expanded=False):
            st.latex(fr'R_{{{i}}}\leftarrow R_{{{i}}}-({number(factor)})R_{{{r}}}')
            st.latex(matrix(before.reshape(1,-1))+'-('+number(factor)+')'
                     +matrix(rows[r].reshape(1,-1))+'='+matrix(rows[i].reshape(1,-1)))
            show_rows()
    st.caption('Rows with zero in the entering column need no operation.')
