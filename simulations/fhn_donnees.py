"""
Phase 2, etape 2 : generation des donnees d'apprentissage.

Pour chaque etat initial x0 tire au hasard dans le domaine, on resout le
probleme penalise (src/fhn_penalise.py), puis on releve, a plusieurs instants
de la trajectoire optimale :

    t, v, w          entree du reseau
    V(t, x)          cout restant = energie restante + penalite finale
    alpha, beta      co-etat = gradient de V par rapport a (v, w)
    u                commande optimale = -alpha / delta

Principe de Bellman : la fin d'une trajectoire optimale est optimale. Chaque
point (t, x(t)) d'une trajectoire est donc un exemple valable a lui seul.

Trois jeux : train (apprentissage), val (reglages), test (note finale).
Ils sont separes par TRAJECTOIRES, jamais par points.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import qmc

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src.fhn_penalise import resoudre, T, DELTA  # noqa: E402

K = 1000.0
V_BORNES, W_BORNES = (-0.5, 1.2), (-0.3, 0.3)
COLONNES = ["t", "v", "w", "V", "alpha", "beta", "u"]
N_POINTS = 21                                    # instants gardes par trajectoire
TAILLES = {"train": 400, "val": 100, "test": 100}


def tirer(n, graine):
    """n etats initiaux bien repartis dans le rectangle (hypercube latin).
       On utilise un procédé de Monte-Carlo quasi-aleatoire pour eviter les regroupements.
    """
    u = qmc.LatinHypercube(d=2, seed=graine).random(n)
    return qmc.scale(u, [V_BORNES[0], W_BORNES[0]], [V_BORNES[1], W_BORNES[1]])


def echantillonner(r):
    """Transforme une solution en tableau (N_POINTS, 7) : t v w V alpha beta u."""
    t = np.linspace(0, T, N_POINTS)
    v, w, a, b, c = r["sol"](t)
    return np.column_stack([t, v, w, r["V"] - c, a, b, -a / DELTA])


def generer(n, graine):
    """Renvoie un tableau (trajectoires, instants, 7) et le nombre d'echecs."""
    trajs, echecs = [], 0
    for x0 in tirer(n, graine):
        try:
            trajs.append(echantillonner(resoudre(x0, K)))
        except RuntimeError as e:
            echecs += 1
            print("  echec :", e)
    return np.array(trajs), echecs


def verifier(D, n=40, h=1e-3):
    """Recalcule V et son gradient en partant de points (t, x) pris au hasard
    au milieu des trajectoires : on doit retrouver ce qui est stocke."""
    rng = np.random.default_rng(0)
    eV, eG = [], []
    for _ in range(n):
        t, v, w, V, a, b, _ = D[rng.integers(len(D)), rng.integers(1, N_POINTS - 3)]
        x = np.array([v, w])
        r = resoudre(x, K, t0=t)
        g = [(resoudre(x + h * e, K, t, r)["V"] - resoudre(x - h * e, K, t, r)["V"])
             / (2 * h) for e in np.eye(2)]
        eV.append(abs(r["V"] - V) / max(1, V))
        eG.append(np.linalg.norm(np.array(g) - [a, b]) / max(1, np.hypot(a, b)))
    return max(eV), max(eG)


def enregistrer(jeux, chemin):
    """Ecrit les trois jeux dans un seul CSV, une ligne par point.
    Format francais (; et virgule decimale) pour s'ouvrir dans Excel."""
    tables = []
    for nom, D in jeux.items():
        df = pd.DataFrame(D.reshape(-1, len(COLONNES)), columns=COLONNES)
        df.insert(0, "jeu", nom)
        df.insert(1, "trajectoire", np.repeat(np.arange(1, len(D) + 1), N_POINTS))
        tables.append(df)
    pd.concat(tables).to_csv(chemin, sep=";", decimal=",", index=False)


def main():
    jeux = {}
    for graine, (nom, n) in enumerate(TAILLES.items()):
        t0 = time.perf_counter()
        jeux[nom], echecs = generer(n, graine)
        print(f"{nom:5s} : {len(jeux[nom])} trajectoires, "
              f"{jeux[nom].shape[0] * N_POINTS} points, {echecs} echec(s), "
              f"{time.perf_counter() - t0:.1f} s")
    (RACINE / "data").mkdir(exist_ok=True)
    enregistrer(jeux, RACINE / "data" / "fhn_K1000.csv")

    D = jeux["train"]
    print("\ncolonne       min   mediane       max")
    for j, nom in enumerate(COLONNES):
        x = D[..., j]
        print(f"{nom:6s} {x.min():10.3f}{np.median(x):10.3f}{x.max():10.3f}")
    eV, eG = verifier(D)
    print(f"\nVerification sur 40 points : ecart relatif max  V {eV:.1e},  gradient {eG:.1e}")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for tr in D[::4]:
        ax[0].plot(tr[:, 1], tr[:, 2], color="0.6", lw=0.6)
    ax[0].plot(D[::4, 0, 1], D[::4, 0, 2], "o", ms=3, label="départs")
    ax[0].plot(D[::4, -1, 1], D[::4, -1, 2], "s", ms=3, label="arrivées")
    ax[0].plot(0, 0, "r*", ms=11, label="cible")
    ax[0].set(xlabel="v", ylabel="w", title="100 des 400 trajectoires")
    ax[0].legend(fontsize=8)
    for a, j, titre in ((ax[1], 3, "Fonction valeur V(0, x)"),
                        (ax[2], 6, "Commande optimale u(0, x)")):
        s = a.scatter(D[:, 0, 1], D[:, 0, 2], c=D[:, 0, j], s=18,
                      cmap="viridis" if j == 3 else "RdBu_r",
                      **({} if j == 3 else dict(vmin=-abs(D[:, 0, 6]).max(), vmax=abs(D[:, 0, 6]).max())))
        fig.colorbar(s, ax=a)
        a.set(xlabel="v", ylabel="w", title=titre)
    fig.tight_layout()
    fig.savefig(RACINE / "figures" / "donnees_K1000.png", dpi=150)


if __name__ == "__main__":
    main()
