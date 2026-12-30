"""
Controle optimal de FitzHugh-Nagumo avec cout terminal penalise.

    min  J_K = 1/2 int_t0^T I(t)^2 dt + K/2 |x(T) - x_f|^2
    delta v' = v (v + a)(1 - v) - w + I,   w' = v - 0.5 w,   x(t0) = x0 donne

L'etat final n'est plus impose : s'en ecarter coute cher (K grand).
Consequence : V(t0, x0) = min J_K est finie pour tout x0.

Pontryagin : I* = -alpha/delta, et la condition finale devient
    (alpha, beta)(T) = K (x(T) - x_f)        (gradient du cout terminal)
"""
import numpy as np
from scipy.integrate import solve_bvp

A, DELTA, T = 0.6, 1.0, 0.2
XF = np.array([0.0, 0.0])


def cubic(v):
    """f(v) = v (v + a)(1 - v)."""
    return v * (v + A) * (1 - v)


def dcubic(v):
    """f'(v)."""
    return -3 * v**2 + 2 * (1 - A) * v + A


def hamilton(t, z):
    """Systeme de Pontryagin, z = (v, w, alpha, beta, c).

    c est l'energie depensee depuis t0 : c' = 1/2 I^2, c(t0) = 0.
    L'ajouter comme 5e inconnue donne J avec la precision du solveur.
    """
    v, w, a, b, _ = z
    I = -a / DELTA
    return np.vstack([
        (cubic(v) - w + I) / DELTA,
        v - 0.5 * w,
        -a * dcubic(v) / DELTA - b,
        a / DELTA + 0.5 * b,
        0.5 * I**2,
    ])


def resoudre(x0, K, t0=0.0, init=None, tol=1e-8):
    """Resout le probleme penalise depuis (t0, x0).

    init : solution voisine (renvoyee par un appel precedent) servant de
    devinette ; sinon on augmente K peu a peu depuis 1 (continuation).
    Renvoie un dictionnaire : sol (fonction t -> z), V, energie, E, p0.
    """
    x0 = np.asarray(x0, float)

    def bords(za, zb):
        return np.array([za[0] - x0[0], za[1] - x0[1],
                         zb[2] - K * (zb[0] - XF[0]),
                         zb[3] - K * (zb[1] - XF[1]),
                         za[4]])

    if init is None and K > 1:
        init = resoudre(x0, max(1.0, K / 10), t0, tol=1e-6)
    if init is None:
        t = np.linspace(t0, T, 30)
        z = np.zeros((5, t.size))
        z[0], z[1] = x0[0], x0[1]
    else:
        t, z = init["t"], init["z"]

    s = solve_bvp(hamilton, bords, t, z, tol=tol, max_nodes=20000)
    if not s.success:
        raise RuntimeError(f"solve_bvp a echoue (x0={x0}, K={K}) : {s.message}")
    fin = s.y[:, -1]
    E = np.linalg.norm(fin[:2] - XF)
    return {"t": s.x, "z": s.y, "sol": s.sol, "K": K,
            "energie": fin[4], "E": E,
            "V": fin[4] + K / 2 * E**2,      # fonction valeur V(t0, x0)
            "p0": s.y[2:4, 0]}               # co-etat initial (alpha, beta)(t0)
