"""A six-step numerical explanation using the user's notes and Tovey §6.1."""
import numpy as np
import pandas as pd
import streamlit as st
from algorithm_math import equality_form, reduced_costs, improving_variables, step_details, advance, unseen_step
from tableau_engine import numerical_state, execute_pivot_step
from state_schema import PivotAction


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
    st.caption('Definitions → initialization → steps 1–6. Based on your primal-simplex notes and Tovey §6.1 (PDF pages 231–235). Numbers use the problem built in the sidebar.')
    st.latex(r'\operatorname{' + model.sense + r'}\ x_0=c^Tx\qquad Ax=b,\quad l\leq x\leq u')
    st.markdown('**Notation**')
    st.markdown(r'$n$: variables before slacks/surplus; $m$: constraint rows; $N$: variables after slacks/surplus. $\mathcal B$: basic indices; $B=A_{:,\mathcal B}$: basis matrix. $\mathcal N$: nonbasic indices (a set, unlike the count $N$). $L,U$: nonbasic indices at lower/upper bounds. $x_B,x_{\mathcal N}$: their current values; $c_B$: objective coefficients of the basic variables. $k$: entering index; $r$: row of the leaving basic variable; $\theta$: step length.')
    st.latex(fr'n={model.n},\quad m={model.A.shape[0]},\quad N={model.A.shape[1]}')
    with st.expander('Problem numbers after adding slacks/surplus variables'):
        st.caption('Column order: '+', '.join(f'{i+1}: {name}' for i,name in enumerate(model.names)))
        st.latex('A='+matrix(model.A)+r',\quad b='+matrix(model.b)+r',\quad c='+matrix(model.c))
        st.latex('l='+matrix(model.lower)+r',\quad u='+matrix(model.upper))
    st.markdown('**Initialization** — Choose a basis and put each nonbasic variable at a finite lower or upper bound. Check that the basic variables satisfy their bounds.')
    st.latex(r'x_L=l_L,\quad x_U=u_U,\quad x_B=B^{-1}(b-A_{:,L}l_L-A_{:,U}u_U),\quad l_B\leq x_B\leq u_B')
    st.latex(r'\mathcal B_0='+indices(initial['basis'])+r',\quad x^{(0)}='+matrix(initial['x']))
    st.caption('Initialization is automatic. These are the current practice solution and basis.')
    st.latex(r'\mathcal B='+indices(basis)+r',\quad \mathcal N='+indices(nonbasic)+r',\quad L='+indices(state['lower'])+r',\quad U='+indices(state['upper']))
    if mode == 'Without tableau':
        st.latex('B='+matrix(B)+r',\quad x_B='+matrix(x[basis])+r',\quad x_{\mathcal N}='+matrix(x[nonbasic])+r',\quad c_B='+matrix(cB))
    else:
        st.caption('Current tableau: x₀ is the first row. Its entries are negative reduced costs. The other columns contain B⁻¹A; Value contains current basic values and the objective.')
        st.dataframe(current_state.tableau_df.style.format('{:.4g}'), use_container_width=True)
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
        st.write('Negate each nonbasic-variable entry in the x₀ row to obtain its reduced cost.')
        st.dataframe(pd.DataFrame([{'Variable':model.names[j], 'x₀ row':-costs[j], 'Reduced cost':costs[j], 'Bound':'lower' if j in state['lower'] else 'upper'} for j in nonbasic]),hide_index=True,use_container_width=True)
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
    st.write('Improving choices: '+', '.join(model.names[j] for j in eligible)+'.')
    details=unseen_step(model,state,getattr(current_state,'basis_history',[]),preferred=k)
    if details is None:
        st.warning('Every improving choice repeats a previous basis and L/U assignments. Undo a step and try another choice.')
        return
    k=details['k']; theta=details['theta']; direction=details['direction']
    st.write(('Using your entering choice: ' if chosen == k else 'One valid unseen entering choice: ')+model.names[k]+'.')
    st.caption('Automatic choices prefer the smallest variable index and avoid previously visited basis/bound assignments.')
    st.latex(fr'k={k+1},\qquad \Delta x_0=({number(direction*costs[k])})\theta')
    st.markdown('**4. Compute the change in the basic variables.**')
    st.latex(r'h_B=B^{-1}A_{:,k}\ \text{if }k\in L;\qquad h_B=-B^{-1}A_{:,k}\ \text{if }k\in U')
    if mode == 'With tableau':
        st.write('Read the entering column below the x₀ row. If the entering variable is in U, reverse its sign to obtain h_B.')
    st.latex('h_B='+matrix(details['h'])+r',\qquad x_B(\theta)='+matrix(x[basis])+r'-\theta'+matrix(details['h']))
    st.latex(variable(model.names[k])+r'(\theta)='+number(x[k])+('+' if direction==1 else '-')+r'\theta')
    st.markdown('**5. Minimum ratio test.** Move until a basic variable reaches a bound, or the entering variable reaches its opposite bound.')
    st.latex(r'\theta=\min\left\{\frac{x_{B_i}-l_{B_i}}{h_{B_i}}:h_{B_i}>0;\quad\frac{u_{B_i}-x_{B_i}}{-h_{B_i}}:h_{B_i}<0;\quad u_k-l_k\right\}')
    records=[]
    for item in details['ratios']:
        records.append({'Variable':model.names[item['j']], 'Hits':'opposite bound (bound flip)' if item['flip'] else item['bound'].lower()+' bound', 'Ratio':f"{number(item['numerator'])} / {number(item['denominator'])}", 'Step length':number(item['theta'])})
    st.dataframe(pd.DataFrame(records),hide_index=True,use_container_width=True)
    st.caption('A basic variable with h = 0 does not change and imposes no step limit. Infinite bounds impose no finite limit.')
    st.latex(r'\theta='+number(theta))
    tied=[item for item in details['ratios'] if np.isfinite(theta) and abs(item['theta']-theta)<=1e-8]
    if len(tied)>1:
        st.info('Minimum-ratio tie: '+', '.join(model.names[item['j']]+(' (bound flip)' if item['flip'] else ' at its '+item['bound'].lower()+' bound') for item in tied)+'. Any tied action is valid unless it repeats an earlier basis and bound assignments.')
    st.markdown('**6. Update and repeat step 1.**')
    if not np.isfinite(theta):
        st.warning('No finite bound stops this improving movement. The objective is unbounded. Stop.')
        return
    next_state=advance(model,state,details)
    winner=details['winner']
    if winner['flip']:
        st.write(f"Bound flip: {model.names[k]} reaches its {winner['bound'].lower()} bound. Move its index from {'L to U' if direction==1 else 'U to L'}. B stays unchanged; the basic-variable values still change.")
    else:
        st.write(f"r = {winner['row']+1}: {model.names[winner['j']]} reaches its {winner['bound'].lower()} bound and leaves. Replace column r of B with the column of {model.names[k]}.")
    st.latex(r'x^{\mathrm{new}}='+matrix(next_state['x'])+r',\qquad x_0^{\mathrm{new}}='+number(model.c@next_state['x']))
    if theta <= 1e-8:
        st.info('This is a valid zero-length pivot: the basis changes, but the point and objective do not.')
    if mode == 'With tableau':
        action=PivotAction(model.names[k], 'BOUND_FLIP' if winner['flip'] else model.names[winner['j']], winner['bound'])
        preview=execute_pivot_step(problem,current_state,action)
        st.caption('Tableau after this proposed step (not yet applied):')
        st.dataframe(preview.tableau_df.style.format('{:.4g}'),use_container_width=True)
    st.caption('This is a worked solution, not an applied step. Use your decision controls above to advance.')
    st.caption('Reference: your Primal/Dual Simplex notes, page 1; Tovey, Linear Optimization and Duality, §6.1 (PDF pages 231–235). Values are rounded for display.')
