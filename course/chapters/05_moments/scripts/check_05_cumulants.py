"""check_05_cumulants.py — кумулянты и суммы независимых величин (Th. 5.9).

κ₁ = m, κ₂ = μ₂, κ₃ = μ₃, κ₄ = μ₄ − 3μ₂².
1) Точно (Fraction, свёртка распределений): суммы k = 1 … 12 костей и
   k = 1 … 30 величин Бернулли(1/5): κ_j(S_k) = k κ_j(X) при j = 1 … 4;
   γ₁(S_k) = γ₁/√k, γ₂(S_k) = γ₂/k; сверка с формулами биномиального распределения.
2) Суммы Exp(1) = Gamma(n): γ₁ = 2/√n, γ₂ = 6/n против scipy и Монте-Карло.
3) Осадки (гл. 4): суммы за 7, 30, 365 независимых дней — асимметрия и эксцесс
   по формуле и Монте-Карло.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import DATA, rng, save

R = rng(5)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def batch_se(x, f, nb=20):
    """Стандартная ошибка статистики f по nb независимым батчам: sd(f по батчам)/√nb."""
    v = [f(b) for b in np.array_split(x, nb)]
    return float(np.std(v, ddof=1) / math.sqrt(nb))


def cumulants(pmf):
    m = sum(x * p for x, p in pmf.items())
    mu = {j: sum((x - m) ** j * p for x, p in pmf.items()) for j in (2, 3, 4)}
    return [m, mu[2], mu[3], mu[4] - 3 * mu[2] ** 2]


def convolve(a, b):
    c = {}
    for x, p in a.items():
        for y, q in b.items():
            c[x + y] = c.get(x + y, 0) + p * q
    return c


def sum_table(base, K):
    k1 = cumulants(base)
    S = dict(base)
    rows = []
    for k in range(1, K + 1):
        if k > 1:
            S = convolve(S, base)
        ck = cumulants(S)
        chk("additivity", all(ck[j] == k * k1[j] for j in range(4)))
        rows.append({"k": k, "kappa": ck,
                     "skew": float(ck[2]) / float(ck[1]) ** 1.5, "excess": ck[3] / ck[1] ** 2})
    return k1, rows


die = {x: Fr(1, 6) for x in range(1, 7)}
k_die, rows_die = sum_table(die, 12)
for r in rows_die:
    chk("die_excess_1_over_k", r["excess"] == Fr(-222, 175) / r["k"])
p = Fr(1, 5)
bern = {0: 1 - p, 1: p}
k_b, rows_b = sum_table(bern, 30)
for r in rows_b:
    n = r["k"]
    npq = n * p * (1 - p)
    chk("binom_formula", r["excess"] == (1 - 6 * p * (1 - p)) / npq
        and abs(r["skew"] - float(1 - 2 * p) / math.sqrt(float(npq))) < 1e-12)
out["dice"] = {"kappa1": k_die, "rows": [{"k": r["k"], "skew": r["skew"], "excess": r["excess"]} for r in rows_die]}
out["bernoulli"] = {"p": p, "kappa1": k_b, "rows": [{"k": r["k"], "skew": r["skew"], "excess": r["excess"]}
                                                    for r in rows_b]}

# ---------- 2) суммы экспонент ------------------------------------------------------------
gam = {}
reps = 10**5
for n in (1, 2, 4, 8, 16, 32, 64):
    sm, sv, ss, sk = (float(x) for x in stats.gamma(n).stats(moments="mvsk"))
    S = R.exponential(1.0, size=(reps, n)).sum(axis=1)
    gam[str(n)] = {"skew_formula": 2 / math.sqrt(n), "excess_formula": 6 / n, "skew_scipy": ss,
                   "excess_scipy": sk, "skew_mc": float(stats.skew(S)), "excess_mc": float(stats.kurtosis(S)),
                   "skew_mc_se": batch_se(S, stats.skew), "excess_mc_se": batch_se(S, stats.kurtosis)}
    chk("gamma_scipy", abs(ss - 2 / math.sqrt(n)) < 1e-12 and abs(sk - 6 / n) < 1e-12)
out["exp_sums"] = {"reps": reps, "by_n": gam}
# стандартизованные суммы для рисунка: хранится гистограмма-плотность (80 бинов на [−3, 5]),
# а не сами 4 × 200 000 значений — это экономит ~6 МБ в репозитории
bins = np.linspace(-3, 5, 81)
stdz = {"bins": bins}
for n in (1, 4, 16, 64):
    S = R.exponential(1.0, size=(200000, n)).sum(axis=1)
    stdz[f"n{n}"] = np.histogram((S - n) / math.sqrt(n), bins=bins, density=True)[0]
np.savez_compressed(f"{DATA}/exp_sums.npz", **stdz)

# ---------- 3) осадки ---------------------------------------------------------------------
g1_day, g2_day = 3.0625, 12.75                      # из check_05_definitions.py (точно)
rain = {}
for n in (1, 7, 30, 365):
    reps_n = 200000 if n <= 30 else 40000
    days = np.where(R.random((reps_n, n)) < 0.6, 0.0, R.exponential(4.0, (reps_n, n)))
    tot = days.sum(axis=1)
    rain[str(n)] = {"skew_formula": g1_day / math.sqrt(n), "excess_formula": g2_day / n,
                    "skew_mc": float(stats.skew(tot)), "excess_mc": float(stats.kurtosis(tot)),
                    "skew_mc_se": batch_se(tot, stats.skew), "excess_mc_se": batch_se(tot, stats.kurtosis),
                    "mean": 1.6 * n, "sd": 3.2 * math.sqrt(n), "reps": reps_n}
out["rain_sums"] = rain

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(gam, rain)
save("cumulants", out)
