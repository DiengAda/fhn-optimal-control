"""
Phase 2, etape 3, morceau 5 : noter le reseau V deja entraine.
  1. la note sur le jeu test (jamais vu) ;
  2. le reseau pilote le neurone (boucle fermee), compare au solveur.
"""
import matplotlib.pyplot as plt
import torch

from fhn_reseau_V import RACINE, charger, predire, reseau
import sys
sys.path.insert(0, str(RACINE))
from src.fhn_penalise import DELTA, T, cubic, resoudre  # noqa: E402

K = 1000.0
reseau.load_state_dict(torch.load(RACINE / "data" / "reseau_V.pt"))


def courant(t, x):
    """Le courant choisi par le reseau : u = -alpha/delta, alpha = pente de V."""
    X = torch.cat([torch.full((len(x), 1), t), x], dim=1)
    return -predire(X)[1][:, 0].detach() / DELTA


def piloter(x0, N=200):
    """Le reseau pilote le neurone de t = 0 a T. A chaque instant, il regarde
    l'etat (v, w) et choisit le courant. Integration par RK4, N pas.
    x0 : tableau (n, 2). Renvoie l'historique (v, w, energie) et des courants."""
    def f(t, y):
        v, w = y[:, 0], y[:, 1]
        u = courant(t, y[:, :2])
        return torch.stack([(cubic(v) - w + u) / DELTA, v - 0.5 * w, 0.5 * u**2], 1)

    h, y = T / N, torch.cat([x0, torch.zeros(len(x0), 1)], 1)
    ys, us = [y], [courant(0.0, x0)]
    for k in range(N):
        t = k * h
        k1 = f(t, y); k2 = f(t + h/2, y + h/2 * k1)
        k3 = f(t + h/2, y + h/2 * k2); k4 = f(t + h, y + h * k3)
        y = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        ys.append(y); us.append(courant(t + h, y[:, :2]))
    return torch.stack(ys), torch.stack(us)


def cout_total(y):
    """Energie depensee + amende a l'arrivee."""
    return y[:, 2] + K / 2 * (y[:, 0]**2 + y[:, 1]**2)


# --- 1. La note sur le jeu test -------------------------------------------
X, V, G = charger("test")
V_pred, G_pred = predire(X)
err_V = (V_pred - V).abs().detach()
err_u = (G_pred[:, 0] - G[:, 0]).abs().detach() / DELTA
print("1. Jeu test (2100 questions jamais vues)")
print(f"   erreur sur V : moyenne {err_V.mean():.3f}, max {err_V.max():.3f}")
print(f"   erreur sur u : moyenne {err_u.mean():.3f}, max {err_u.max():.3f}")

# --- 2. Le reseau pilote depuis x0 = (1, -0.1) ----------------------------
x0 = torch.tensor([[1.0, -0.1]])
ref = resoudre(x0[0].numpy(), K)
ys, us = piloter(x0)
E = ys[-1, 0, :2].norm().item()
print("\n2. Pilotage depuis (1, -0.1)")
print("             cout total   erreur finale E")
print(f"   solveur   {ref['V']:9.4f}   {ref['E']:12.4f}")
print(f"   reseau    {cout_total(ys[-1]).item():9.4f}   {E:12.4f}")

# --- 3. Meme chose depuis les 100 departs du jeu test ---------------------
debut = X[:, 0] == 0
y_fin = piloter(X[debut][:, 1:])[0][-1]
ecart = cout_total(y_fin) - V[debut][:, 0]
print("\n3. Pilotage depuis les 100 departs du jeu test")
print(f"   cout en plus par rapport au solveur : "
      f"moyenne {ecart.mean():.4f}, max {ecart.max():.4f}")

# --- Figure ---------------------------------------------------------------
t = torch.linspace(0, T, len(ys)).numpy()
z = ref["sol"](t)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, solv, res, nom in ((ax[0], z[0], ys[:, 0, 0], "v(t)"),
                          (ax[1], z[1], ys[:, 0, 1], "w(t)"),
                          (ax[2], -z[2] / DELTA, us[:, 0], "courant u(t)")):
    a.plot(t, solv, "k-", lw=3, alpha=0.4, label="solveur")
    a.plot(t, res.numpy(), "r--", label="réseau")
    a.set(xlabel="t", title=nom); a.grid(alpha=0.3); a.legend()
fig.tight_layout()
fig.savefig(RACINE / "figures" / "pilotage_reseau_V.png", dpi=150)
