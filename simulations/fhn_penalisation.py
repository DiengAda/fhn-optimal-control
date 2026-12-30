"""
Phase 2, etape 1 : passage de l'etat final impose au cout terminal penalise.

  1. quand K augmente, retrouve-t-on la reference J = 2.731 (x(T) = x_f) ?
  2. le co-etat initial est-il bien le gradient de V ? (differences finies)
  3. quelle taille prend V ailleurs que depuis x0 ? (utile pour choisir K)
"""
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src.fhn_penalise import resoudre, T  # noqa: E402

X0 = np.array([1.0, -0.1])
# Etat final impose (fhn_controle_optimal.py) : cout et co-etat final
J_REF = 2.730863
P_T = np.array([4.46681, 6.13226])
# Theorie, K grand : x(T) - x_f ~ p(T)/K, donc J_REF - V ~ |p(T)|^2 / (2K)

# --- 1. Convergence en K --------------------------------------------------
Ks = [1, 10, 100, 1e3, 1e4, 1e5, 1e6]
res, prec = [], None
print("       K    energie         V         E    J_REF - V    theorie")
for K in Ks:
    prec = resoudre(X0, K, init=prec)
    res.append(prec)
    print(f"{K:8.0e}  {prec['energie']:9.5f} {prec['V']:9.5f}  {prec['E']:.2e}  {J_REF - prec['V']:9.6f}  {P_T @ P_T / (2 * K):9.6f}")

# --- 2. Co-etat = gradient de V -------------------------------------------
print("\nCo-etat p(0) contre gradient de V (differences finies centrees)")
h = 1e-3
for K in (100, 1e3, 1e4):
    r = resoudre(X0, K)
    grad = [(resoudre(X0 + h * e, K, init=r)["V"]
             - resoudre(X0 - h * e, K, init=r)["V"]) / (2 * h) for e in np.eye(2)]
    print(f"K = {K:6.0f}   p(0) = ({r['p0'][0]:9.5f}, {r['p0'][1]:9.5f})"
          f"   grad V = ({grad[0]:9.5f}, {grad[1]:9.5f})")

# --- 3. Taille de V autour de x0 ------------------------------------------
print("\nV(0, x0) et erreur finale E pour d'autres etats initiaux")
pts = [(1, -0.1), (1, 0), (1, 0.3), (0.5, 0), (0, 0.3), (-0.5, 0.3), (-0.5, -0.3)]
print("   (v0, w0)     " + "".join(f"      K = {K:<12.0f}" for K in (100, 1e3, 1e4)))
for p in pts:
    rr = [resoudre(p, K) for K in (100, 1e3, 1e4)]
    print(f"({p[0]:5.1f},{p[1]:5.1f})  " + "".join(f"  V={r['V']:8.2f} E={r['E']:.3f}" for r in rr))

# --- Figure ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
t = np.linspace(0, T, 400)
choix = [r for r in res if r["K"] in (10, 100, 1e3, 1e6)]
for r, c in zip(choix, plt.cm.viridis(np.linspace(0, 0.85, len(choix)))):
    z = r["sol"](t)
    ax[0].plot(z[0], z[1], color=c, label=f"K = {r['K']:.0f}")
    ax[1].plot(t, -z[2], color=c, label=f"K = {r['K']:.0f}")
ax[0].plot(*X0, "ko"); ax[0].plot(0, 0, "r*", ms=11, label="cible")
ax[0].set(xlabel="v", ylabel="w", title="Trajectoires optimales")
ax[1].set(xlabel="t", ylabel="I(t)", title="Commande optimale")
ax[2].semilogx(Ks, [r["V"] for r in res], "o-", label="V = énergie + pénalité")
ax[2].semilogx(Ks, [r["energie"] for r in res], "s--", label="énergie seule")
ax[2].axhline(J_REF, color="k", lw=1, ls=":", label="référence, état final imposé")
ax[2].set(xlabel="K", ylabel="coût", title="Convergence quand K augmente")
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RACINE / "figures" / "penalisation_K.png", dpi=150)
