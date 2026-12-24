"""check_11_problems.py — ответы к вычислительным задачам 11.8 (З1–З6).

З1  Сколько наблюдений нужно медиане нормальной выборки, чтобы сравняться по дисперсии со средним при n = 100.
З2  U(0, θ), выборка {0.8, 2.3, 4.1, 1.7, 3.6}: 2X̄ и (n+1)/n·max, их стандартные ошибки (подстановкой θ̂).
З3  Poisson: n = 20, S = 30 — оценки P(X = 0): подстановка e^{−X̄} и несмещённая ((n−1)/n)^S; MC-проверка
    несмещённости при λ = 1.5.
З4  Bernoulli, n = 100, p = 0.2: граница Крамера–Рао для p и для p².
З5  AR(1), φ = 0.8, n = 1000: точный эффективный объём выборки и асимптотика n(1 − φ)/(1 + φ).
З6  N(μ, σ²), n = 10: MSE/σ⁴ оценок Σ(X − X̄)²/c при c = 9, 10, 11 (точно).
"""
import math
from fractions import Fraction as Fr

import numpy as np

from common import rng, save

R = rng(6)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# З1
n = 100
out["Z1"] = {"n_mean": n, "n_median": n * math.pi / 2, "n_median_int": math.ceil(n * math.pi / 2)}

# З2
x = [0.8, 2.3, 4.1, 1.7, 3.6]
k = len(x)
t_mom = 2 * sum(x) / k
t_max = (k + 1) / k * max(x)
out["Z2"] = {"data": x, "n": k, "mom": t_mom, "adj": t_max, "se_mom": t_mom / math.sqrt(3 * k),
             "se_adj": t_max / math.sqrt(k * (k + 2))}

# З3
n, S = 20, 30
lam_hat = S / n
out["Z3"] = {"n": n, "S": S, "lam_hat": lam_hat, "plugin": math.exp(-lam_hat), "umvue": ((n - 1) / n) ** S}
Xs = R.poisson(1.5, (200_000, n)).sum(axis=1)
est = ((n - 1) / n) ** Xs
out["Z3"]["mc"] = {"mc_mean": float(est.mean()), "mc_mean_se": float(est.std(ddof=1) / math.sqrt(len(est))),
                   "mean": math.exp(-1.5)}

# З4
p, n = Fr(1, 5), 100
out["Z4"] = {"crlb_p": p * (1 - p) / n, "se_p": math.sqrt(p * (1 - p) / n), "crlb_p2": (2 * p) ** 2 * p * (1 - p) / n}

# З5
phi, n = 0.8, 1000
g0 = 1 / (1 - phi * phi)
h = np.arange(1, n)
vx = g0 / n * (1 + 2 * np.sum((1 - h / n) * phi**h))
out["Z5"] = {"n_eff": float(g0 / vx), "n_eff_asym": n * (1 - phi) / (1 + phi), "ratio": float(vx / (g0 / n))}

# З6
n = 10
mse = {c: Fr(2 * (n - 1), c * c) + (Fr(n - 1, c) - 1) ** 2 for c in (9, 10, 11)}
chk("Z6_order", mse[11] < mse[10] < mse[9])
out["Z6"] = {str(c): v for c, v in mse.items()}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for k_ in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6"):
    print(k_, out[k_])
save("problems", out)
