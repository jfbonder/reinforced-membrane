"""The bathtub principle.

For masses m > 0, a weight w and 0 < beta <= sum(m), ``bathtub(m, w, beta)``
returns a maximizer of  sum_i m_i w_i s_i  over  {0 <= s <= 1, m.s = beta}:
s = 1 on the largest values of w, one fractional entry, s = 0 elsewhere.
It is the linear minimization oracle of the Frank--Wolfe method and the
inner maximization in the saddle-point formulation.
"""
import numpy as np


def bathtub(m, w, beta):
    """argmax_{0<=s<=1, m.s=beta} sum m_i w_i s_i"""
    order = np.argsort(-w, kind="stable")
    cm = np.cumsum(m[order])
    s = np.zeros_like(w)
    k = np.searchsorted(cm, beta)          # first index where cumulative mass >= beta
    s[order[:k]] = 1.0
    if k < len(w):
        prev = cm[k - 1] if k > 0 else 0.0
        s[order[k]] = (beta - prev) / m[order[k]]
    return s
