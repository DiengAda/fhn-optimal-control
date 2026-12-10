"""
Premier controle optimal sur FitzHugh-Nagumo (experience de la section 5.1
de Lou & Swamy, 2017), par deux methodes classiques :

  1. methode INDIRECTE : principe de Pontryagin -> probleme aux limites
     a 4 inconnues (v, w, alpha, beta), resolu avec scipy.integrate.solve_bvp ;
  2. methode DIRECTE : on discretise I(t) sur une grille et on minimise
     J sous contrainte x(T) = x_f (scipy.optimize.minimize, SLSQP).

Probleme :
    min J = 1/2 int_0^T I(t)^2 dt
    delta v' = v (v+0.6)(1-v) - w + I,   w' = v - 0.5 w
    (v, w)(0) = (1, -0.1),   (v, w)(T) = (0, 0),   T = 0.2,  delta = 1
"""
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp, solve_ivp, quad
from scipy.optimize import minimize

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

A, DELTA, T = 0.6, 1.0, 0.2
X0, XF = np.array([1.0, -0.1]), np.array([0.0, 0.0])


def cubic(v):
    """Non-linearite cubique de FHN : f(v) = v (v + a)(1 - v)."""
    return v * (v + A) * (1 - v)


def dcubic(v):
    """Derivee f'(v) = -3 v^2 + 2 (1 - a) v + a.
    Sert dans l'equation adjointe de alpha (methode indirecte)."""
    return -3 * v**2 + 2 * (1 - A) * v + A


def fhn(t, x, I):
    """Second membre du systeme FHN controle, au format attendu par solve_ivp.

    t : temps ; x = (v, w) : etat ; I : fonction du temps (la commande).
    Renvoie [v', w'] avec delta v' = f(v) - w + I(t) et w' = v - 0.5 w.
    """
    v, w = x
    return [(cubic(v) - w + I(t)) / DELTA, v - 0.5 * w]


def simuler(I, n=2001):
    """Applique une commande I(t) au neurone et renvoie la trajectoire.

    Integration precise (rtol=1e-10) depuis X0 sur [0, T], evaluee sur n
    points. Sert a VERIFIER a posteriori chaque commande trouvee.
    Renvoie (t, y) avec y[0] = v(t) et y[1] = w(t).
    """
    t = np.linspace(0, T, n)
    s = solve_ivp(fhn, (0, T), X0, args=(I,), t_eval=t, rtol=1e-10, atol=1e-12)
    return s.t, s.y


def bilan(nom, I, temps):
    """Evalue une commande I(t) et affiche une ligne de resultats.

    - J : cout 1/2 int_0^T I^2 dt, calcule par la methode des trapezes ;
    - E : erreur a l'arrivee ||x(T) - x_f|| (la cible est-elle atteinte ?) ;
    - temps : temps de calcul de la methode (fourni par l'appelant).
    Renvoie (J, E).
    """
    tt = np.linspace(0, T, 20001)
    y2 = I(tt)**2
    J = 0.5 * np.sum((y2[1:] + y2[:-1]) * np.diff(tt)) / 2
    _, y = simuler(I)
    E = np.linalg.norm(y[:, -1] - XF)
    print(f"{nom:<28} J = {J:8.4f}   E = {E:.2e}   temps = {temps:.2f} s")
    return J, E


# ---------------------------------------------------------------
# 1. Methode indirecte (Pontryagin + solve_bvp)
# ---------------------------------------------------------------
# z = (v, w, alpha, beta) ;  I* = -alpha / delta
def hamilton(t, z):
    """Systeme d'optimalite de Pontryagin (etat + adjoint), pour solve_bvp.

    Hamiltonien : H = 1/2 I^2 + alpha (f(v) - w + I)/delta + beta (v - 0.5 w).
    dH/dI = 0  =>  I* = -alpha / delta  (commande optimale).
    On injecte I* dans les equations d'etat (x' = dH/dlambda) et dans les
    equations adjointes (lambda' = -dH/dx).
    z est un tableau (4, m) : solve_bvp evalue tous les noeuds d'un coup.
    """
    v, w, a, b = z
    I = -a / DELTA
    return np.vstack([
        (cubic(v) - w + I) / DELTA,          # v'     =  dH/dalpha
        v - 0.5 * w,                         # w'     =  dH/dbeta
        -a * dcubic(v) / DELTA - b,          # alpha' = -dH/dv
        a / DELTA + 0.5 * b,                 # beta'  = -dH/dw
    ])


def bords(za, zb):
    """Conditions aux limites pour solve_bvp (residus qui doivent valoir 0).

    za = z(0), zb = z(T). On impose (v, w)(0) = X0 et (v, w)(T) = XF.
    """
    # 4 conditions, toutes sur l'etat ; alpha et beta libres aux deux bouts
    return np.array([za[0] - X0[0], za[1] - X0[1], zb[0] - XF[0], zb[1] - XF[1]])


t0 = time.perf_counter()
tm = np.linspace(0, T, 50)
z_init = np.zeros((4, tm.size))
z_init[0] = X0[0] + (XF[0] - X0[0]) * tm / T          # devinette : droite x0 -> xf
z_init[1] = X0[1] + (XF[1] - X0[1]) * tm / T
z_init[2] = 5.0                                         # alpha ~ constant
bvp = solve_bvp(hamilton, bords, tm, z_init, tol=1e-8, max_nodes=10000)
t_ind = time.perf_counter() - t0
print("solve_bvp :", bvp.message)
I_ind = lambda t: -bvp.sol(t)[2] / DELTA
print(f"alpha(0) = {bvp.sol(0)[2]:.4f},  beta(0) = {bvp.sol(0)[3]:.4f}")


# ---------------------------------------------------------------
# 2. Methode directe (discretisation + optimisation)
# ---------------------------------------------------------------
N = 40                                   # nombre d'intervalles pour I(t)
tg = np.linspace(0, T, N + 1)
h = T / N


def I_lin(c):
    """Construit la commande affine par morceaux qui vaut c[k] au noeud tg[k].
    Renvoie une fonction t -> I(t) (interpolation lineaire)."""
    return lambda t: np.interp(t, tg, c)


def cout(c):
    """Cout J = 1/2 int_0^T I^2 dt, calcule EXACTEMENT pour I affine par morceaux.

    Sur un intervalle de longueur h ou I va lineairement de c0 a c1 :
    int I^2 = h/3 (c0^2 + c0 c1 + c1^2). On somme sur les N intervalles.
    C'est la fonction objectif minimisee par SLSQP(Sequential Least Squares Programming).
    """
    return 0.5 * h / 3 * np.sum(c[:-1]**2 + c[:-1] * c[1:] + c[1:]**2)


def rk4_final(c, m=10):
    """Integre la dynamique par RK4 a pas fixe (m sous-pas par intervalle),
    avec I affine par morceaux. Rapide : utilise pour la contrainte.

    Dans chaque sous-pas, I est evalue au debut (Ia), au milieu (Im, pour
    k2 et k3) et a la fin (Ib), comme le demande le schema RK4.
    Pas fixe => resultat deterministe, donc gradients par differences
    finies plus propres qu'avec solve_ivp (pas adaptatif).
    Renvoie seulement l'etat final x(T) = (v(T), w(T)).
    """
    x = X0.copy()
    dt = h / m
    f = lambda x, I: np.array([(cubic(x[0]) - x[1] + I) / DELTA, x[0] - 0.5 * x[1]])
    for k in range(N):
        for j in range(m):
            s = j / m
            Ia = c[k] + (c[k + 1] - c[k]) * s
            Im = c[k] + (c[k + 1] - c[k]) * (s + 0.5 / m)
            Ib = c[k] + (c[k + 1] - c[k]) * (s + 1 / m)
            k1 = f(x, Ia); k2 = f(x + dt / 2 * k1, Im)
            k3 = f(x + dt / 2 * k2, Im); k4 = f(x + dt * k3, Ib)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def contrainte(c):
    """Contrainte d'egalite pour SLSQP : x(T) - x_f = 0 (vecteur de taille 2).
    Impose que la commande c amene bien le neurone dans l'etat cible."""
    return rk4_final(c) - XF


t0 = time.perf_counter()
opt = minimize(cout, np.full(N + 1, -5.0), method="SLSQP",
               constraints={"type": "eq", "fun": contrainte},
               options={"maxiter": 300, "ftol": 1e-12})
t_dir = time.perf_counter() - t0
print("SLSQP :", opt.message, f"({opt.nit} iterations)")
I_dir = I_lin(opt.x)


# ---------------------------------------------------------------
# 3. Commande publiee par le papier (eq. 39)
# ---------------------------------------------------------------
I_pap = lambda t: -109.816 * t**3 + 80.3195 * t**2 - 3.4157 * t - 5.5591

print()
res = {
    "Indirecte (solve_bvp)": (I_ind, *bilan("Indirecte (solve_bvp)", I_ind, t_ind)),
    "Directe (SLSQP, N=40)": (I_dir, *bilan("Directe (SLSQP, N=40)", I_dir, t_dir)),
    "Papier, eq. (39)":      (I_pap, *bilan("Papier, eq. (39)", I_pap, 0.0)),
}


# ---------------------------------------------------------------
# 4. Figures (equivalent des Fig. 2 et 3 du papier)
# ---------------------------------------------------------------
styles = {"Indirecte (solve_bvp)": "b-", "Directe (SLSQP, N=40)": "g--",
          "Papier, eq. (39)": "r:"}
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for nom, (I, J, E) in res.items():
    t, (v, w) = simuler(I)
    ax[0].plot(t, v, styles[nom], lw=1.5, label=nom)
    ax[1].plot(t, w, styles[nom], lw=1.5, label=nom)
    ax[2].plot(t, I(t), styles[nom], lw=1.5, label=f"{nom} (J = {J:.3f})")
for a_, lab in zip(ax, ["v(t)", "w(t)", "I(t)"]):
    a_.set_xlabel("t"); a_.set_ylabel(lab); a_.grid(alpha=0.3); a_.legend(fontsize=7)
ax[0].set_title("Potentiel de membrane"); ax[1].set_title("Variable de récupération")
ax[2].set_title("Commande (courant injecté)")
fig.tight_layout()
fig.savefig(FIG_DIR / "controle_optimal_fhn.png", dpi=150)
print("\nFigure enregistree :", FIG_DIR / "controle_optimal_fhn.png")
