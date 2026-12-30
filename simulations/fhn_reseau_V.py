"""
Phase 2, etape 3 : premier reseau, cote fonction valeur.
Le reseau recoit (t, v, w) et predit V(t, v, w), le cout restant.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

RACINE = Path(__file__).resolve().parent.parent
torch.set_default_dtype(torch.float64)      # calculs en double precision
torch.manual_seed(0)                        # memes resultats a chaque execution

# ---------------------------------------------------------------
# Morceau 1 : lire les donnees et les mettre a la meme echelle
# ---------------------------------------------------------------
df = pd.read_csv(RACINE / "data" / "fhn_K1000.csv", sep=";", decimal=",")


def charger(jeu):
    """Renvoie les questions X = (t, v, w) et les reponses V et G = (alpha, beta)."""
    d = df[df["jeu"] == jeu]
    X = torch.tensor(d[["t", "v", "w"]].to_numpy())
    V = torch.tensor(d[["V"]].to_numpy())
    G = torch.tensor(d[["alpha", "beta"]].to_numpy())
    return X, V, G


X_train, V_train, G_train = charger("train")
X_val, V_val, G_val = charger("val")

# moyenne et ecart-type, calcules sur le jeu d'entrainement seulement
X_moy, X_ect = X_train.mean(0), X_train.std(0)
V_moy, V_ect = V_train.mean(0), V_train.std(0)
G_ect = G_train.std(0)


# ---------------------------------------------------------------
# Morceau 2 : creer le reseau
# ---------------------------------------------------------------
reseau = nn.Sequential(
    nn.Linear(3, 64), nn.Tanh(),            # entree : t, v, w
    nn.Linear(64, 64), nn.Tanh(),
    nn.Linear(64, 64), nn.Tanh(),
    nn.Linear(64, 1),                       # sortie : V
)


def predire_V(X):
    """Questions X = (t, v, w) -> cout restant V predit, a la vraie echelle."""
    Z = (X - X_moy) / X_ect                 # meme echelle que l'entrainement
    return V_moy + V_ect * reseau(Z)        # on revient a l'echelle de V


# ---------------------------------------------------------------
# Morceau 3 : mesurer les erreurs
# ---------------------------------------------------------------
MU = 1.0                                    # importance donnee au gradient


def predire(X):
    """Renvoie V predit et son gradient (dV/dv, dV/dw), qui doit valoir
    (alpha, beta). PyTorch calcule ce gradient automatiquement."""
    X = X.clone().requires_grad_(True)
    V = predire_V(X)
    dV = torch.autograd.grad(V.sum(), X, create_graph=True)[0]
    return V, dV[:, 1:]                     # colonnes v et w (on laisse t)


def erreurs(X, V, G):
    """Erreur moyenne au carre sur V, puis sur (alpha, beta).
    On divise par les ecarts-types : chaque grandeur compte autant."""
    V_pred, G_pred = predire(X)
    err_V = (((V_pred - V) / V_ect) ** 2).mean()
    err_G = (((G_pred - G) / G_ect) ** 2).mean()
    return err_V, err_G


def perte(X, V, G):
    """Une seule note a minimiser (Kang et al., section 2.2)."""
    err_V, err_G = erreurs(X, V, G)
    return err_V + MU * err_G


# ---------------------------------------------------------------
# Morceau 4 : entrainer le reseau
# ---------------------------------------------------------------
def entrainer(tours=15, corrections=100):
    """Corrige les poids pour faire baisser la perte (methode L-BFGS).
    Renvoie l'historique : (corrections faites, perte train, perte val)."""
    optim = torch.optim.LBFGS(reseau.parameters(), max_iter=corrections,
                              history_size=50, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-9, tolerance_change=1e-12)

    def calculer():
        optim.zero_grad()                   # on efface l'ancien calcul
        p = perte(X_train, V_train, G_train)
        p.backward()                        # dans quel sens corriger les poids ?
        return p

    historique = []
    for tour in range(tours + 1):
        if tour > 0:
            optim.step(calculer)            # au plus 100 corrections des poids
        p_train = perte(X_train, V_train, G_train).item()
        p_val = perte(X_val, V_val, G_val).item()
        historique.append((tour * corrections, p_train, p_val))
        print(f"{tour * corrections:5d} corrections   train {p_train:.6f}   val {p_val:.6f}")
    return historique


def comparer():
    """Affiche le vrai V et le V predit pour quatre questions."""
    print("\n     t       v       w  |  vrai V   V predit")
    with torch.no_grad():
        for i in (0, 2100, 4200, 6300):
            t, v, w = X_train[i].tolist()
            print(f"{t:6.2f}  {v:6.3f}  {w:6.3f}  | {V_train[i].item():7.3f}"
                  f"  {predire_V(X_train[i:i+1]).item():7.3f}")


if __name__ == "__main__":
    historique = entrainer()
    comparer()
    torch.save(reseau.state_dict(), RACINE / "data" / "reseau_V.pt")

    n, p_train, p_val = zip(*historique)
    plt.semilogy(n, p_train, "o-", label="train")
    plt.semilogy(n, p_val, "s--", label="val")
    plt.xlabel("nombre de corrections"); plt.ylabel("perte")
    plt.title("Entraînement du réseau V"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(RACINE / "figures" / "entrainement_V.png", dpi=150)