"""Diagnostics of a computed design."""
import numpy as np


def design_parts(m, ell, beta, tol=1e-6):
    """Split a discrete design into its classical and relaxed parts.

    Returns a dict with
      relaxed  = |{tol < ell < 1 - tol}| / beta   (measure of the relaxed set),
      full     = |{ell >= 1 - tol}| / beta        (measure of the classical part),
      is_relaxed = relaxed > 0.05 (an interface layer of one cell is not counted).
    For a classical optimum `relaxed` is O(h) (one interface cell); for a relaxed
    one it exceeds 1, since ell < 1 on the plateau.
    """
    m = np.asarray(m); ell = np.asarray(ell)
    rel = m[(ell > tol) & (ell < 1 - tol)].sum() / beta
    full = m[ell >= 1 - tol].sum() / beta
    return dict(relaxed=rel, full=full, is_relaxed=rel > 0.05)
