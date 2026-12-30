"""
Phase 2, etape 4 : deuxieme reseau, cote PMP.
Le reseau recoit (t, v, w) et predit directement le courant optimal u.
Meme taille, memes donnees et meme entrainement que le reseau V.
"""
import matplotlib.pyplot as plt
import torch
from torch import nn

from fhn_reseau_V import RACINE, X_ect, X_moy, charger

torch.manual_seed(0)

# ---------------------------------------------------------------
# 1. Les donnees : memes questions, mais la reponse est u
# ---------------------------------------------------------------
def charger_u(jeu):
    """Questions X = (t, v, w) et reponses u = -alpha (car delta = 1)."""
    X, _, G = charger(jeu)
    return X, -G[:, :1]


X_train, u_train = charger_u("train")
X_val, u_val = charger_u("val")
u_moy, u_ect = u_train.mean(0), u_train.std(0)

# ---------------------------------------------------------------
# 2. Le reseau : exactement la meme taille que le reseau V
# ---------------------------------------------------------------
reseau_u = nn.Sequential(
    nn.Linear(3, 64), nn.Tanh(),
    nn.Linear(64, 64), nn.Tanh(),
    nn.Linear(64, 64), nn.Tanh(),
    nn.Linear(64, 1),                       # sortie : u
)


def predire_u(X):
    """Questions X = (t, v, w) -> courant u predit. Pas de pente a calculer."""
    return u_moy + u_ect * reseau_u((X - X_moy) / X_ect)


# ---------------------------------------------------------------
# 3. L'erreur : une seule chose a verifier, le courant
# ---------------------------------------------------------------
def perte_u(X, u):
    return (((predire_u(X) - u) / u_ect) ** 2).mean()


# ---------------------------------------------------------------
# 4. L'entrainement : meme methode que pour le reseau V
# ---------------------------------------------------------------
def entrainer(tours=15, corrections=100):
    optim = torch.optim.LBFGS(reseau_u.parameters(), max_iter=corrections,
                              history_size=50, line_search_fn="strong_wolfe",
                              tolerance_grad=1e-9, tolerance_change=1e-12)

    def calculer():
        optim.zero_grad()
        p = perte_u(X_train, u_train)
        p.backward()
        return p

    historique = []
    for tour in range(tours + 1):
        if tour > 0:
            optim.step(calculer)
        with torch.no_grad():
            p_train = perte_u(X_train, u_train).item()
            p_val = perte_u(X_val, u_val).item()
        historique.append((tour * corrections, p_train, p_val))
        print(f"{tour * corrections:5d} corrections   train {p_train:.7f}   val {p_val:.7f}")
    return historique


def comparer():
    """Affiche le vrai courant et le courant predit pour quatre questions."""
    print("\n     t       v       w  |  vrai u   u predit")
    with torch.no_grad():
        for i in (0, 2100, 4200, 6300):
            t, v, w = X_train[i].tolist()
            print(f"{t:6.2f}  {v:6.3f}  {w:6.3f}  | {u_train[i].item():7.3f}"
                  f"  {predire_u(X_train[i:i+1]).item():7.3f}")


if __name__ == "__main__":
    comparer()                              # avant : le reseau ne sait rien
    print()
    historique = entrainer()
    comparer()                              # apres
    torch.save(reseau_u.state_dict(), RACINE / "data" / "reseau_u.pt")

    n, p_train, p_val = zip(*historique)
    plt.semilogy(n, p_train, "o-", label="train")
    plt.semilogy(n, p_val, "s--", label="val")
    plt.xlabel("nombre de corrections"); plt.ylabel("perte")
    plt.title("Entraînement du réseau u"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(RACINE / "figures" / "entrainement_u.png", dpi=150)
