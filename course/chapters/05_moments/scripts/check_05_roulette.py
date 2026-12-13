"""check_05_roulette.py — европейская рулетка (37 секторов): одно ожидание, разные моменты.

Ставка 1 на «красное»: +1 с вероятностью 18/37, −1 с вероятностью 19/37.
Ставка 1 на одно число: +35 с вероятностью 1/37, −1 с вероятностью 36/37.
1) Точно (Fraction): E, Var, μ₃, асимметрия, эксцесс для обеих ставок.
2) n ставок: E S_n = −n/37, sd = √(n Var); P(S_n > 0) точно через биномиальное
   распределение (scipy.stats.binom), n = 10, 100, 1000, 10 000.
3) Монте-Карло для n = 100 (10^5 вечеров): P(S_n > 0) — сверка с точным значением.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(8)
out = {}


def mom(pmf):
    m = sum(x * p for x, p in pmf.items())
    v = sum((x - m) ** 2 * p for x, p in pmf.items())
    mu3 = sum((x - m) ** 3 * p for x, p in pmf.items())
    mu4 = sum((x - m) ** 4 * p for x, p in pmf.items())
    return {"mean": m, "var": v, "sd": math.sqrt(v), "mu3": mu3,
            "skew": float(mu3) / float(v) ** 1.5, "excess": float(mu4 / v**2 - 3)}


bets = {"red": ({1: Fr(18, 37), -1: Fr(19, 37)}, Fr(18, 37), 2, 1),       # S = 2W − n
        "number": ({35: Fr(1, 37), -1: Fr(36, 37)}, Fr(1, 37), 36, 1)}     # S = 36W − n
for name, (pmf, p, a, _) in bets.items():
    out[name] = mom(pmf)
    # Чебышёв: P(S_n > 0) ≤ P(|S_n − nμ| ≥ n|μ|) ≤ Var/(n μ²); граница < 1 только при n > Var/μ²
    out[name]["var_over_mean2"] = out[name]["var"] / out[name]["mean"] ** 2
    out[name]["by_n"] = {}
    for n in (10, 100, 1000, 10000):
        # S_n = a·W − n > 0  ⇔  W > n/a  ⇔  W ≥ ⌊n/a⌋ + 1
        w_min = n // a + 1
        p_ahead = float(stats.binom(n, float(p)).sf(w_min - 1))
        out[name]["by_n"][str(n)] = {"mean": -n / 37, "sd": math.sqrt(n * float(out[name]["var"])),
                                     "P_ahead": p_ahead}
    n, reps = 100, 10**5
    W = R.binomial(n, float(p), reps)
    S = a * W - n
    out[name]["mc_100"] = mc_check(int((S > 0).sum()), reps, out[name]["by_n"]["100"]["P_ahead"])
    out[name]["mc_100"]["mean_S"] = float(S.mean())
    if name == "number":
        np.savez_compressed(f"{DATA}/roulette.npz", red=2 * R.binomial(n, 18 / 37, reps) - n, number=S)
print(out)
save("roulette", out)
