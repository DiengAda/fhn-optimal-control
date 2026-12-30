"""
Pontryagin donne des conditions NECESSAIRES : solve_bvp pourrait trouver une
solution qui n'est pas le minimum. Test : on relance le solveur depuis des
devinettes aleatoires tres differentes et on compare les valeurs obtenues.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.fhn_penalise import resoudre, T  # noqa: E402

df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "fhn_K1000.csv",
                 sep=";", decimal=",")
departs = df[(df["jeu"] == "test") & (df["t"] == 0)]      # 1 ligne par trajectoire
rng = np.random.default_rng(1)
conv = rates = mieux = autres = 0
for v0, w0, V in departs[["v", "w", "V"]].to_numpy()[:60]:
    x0 = np.array([v0, w0])
    for _ in range(10):
        t = np.linspace(0, T, 30)
        z = np.zeros((5, 30))
        fin = rng.uniform(-3, 3, 2)                    # etat final devine
        z[0] = x0[0] + (fin[0] - x0[0]) * t / T
        z[1] = x0[1] + (fin[1] - x0[1]) * t / T
        z[2], z[3] = rng.uniform(-60, 60), rng.uniform(-300, 300)
        try:
            Vb = resoudre(x0, 1000.0, init={"t": t, "z": z}, tol=1e-6)["V"]
        except RuntimeError:
            rates += 1
            continue
        conv += 1
        mieux += Vb < V - 1e-3
        autres += Vb > V + 1e-3
print(f"{conv} resolutions convergees, {rates} non convergees")
print(f"valeur plus basse trouvee : {mieux} fois ; valeur plus haute : {autres} fois")
