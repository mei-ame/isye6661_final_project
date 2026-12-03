"""Display-only formatting; solver variable names remain unchanged."""
import re
import numpy as np

_SUBS = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')

def display_name(name):
    return re.sub(r'\bx([0-9]+)\b', lambda match: 'x'+match[1].translate(_SUBS), str(name))

def display_number(value):
    if np.isposinf(value): return '∞'
    if np.isneginf(value): return '−∞'
    return f'{0 if abs(value)<1e-10 else value:.6g}'

def display_table(table):
    return table.rename(index=display_name, columns=display_name).style.format(display_number)
