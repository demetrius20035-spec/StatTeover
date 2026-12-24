"""check_11_consistency.py — состоятельность: P(|θ̂_n − θ| > ε) как функция n.

Точные вероятности (n нечётное, n = 11 … 10 001):
  X̄ для N(0,1), ε = 0.1:            2Φ(−ε√n);
  s² для N(0,1), ε = 0.1:            P(|χ²_{n−1}/(n−1) − 1| > ε);
  медиана N(0,1), ε = 0.1:           P(med ≤ a) = P(Bin(n, Φ(a)) ≥ (n+1)/2);
  (n+1)/n·max для U(0,1), ε = 0.01:  через P(max ≤ m) = mⁿ;
  X₁ (первое наблюдение), ε = 0.1:   2Φ(−0.1) при любом n — несостоятельна, хотя несмещённая;
  X̄ для Коши, ε = 0.1:              1 − (2/π)·arctg 0.1 при любом n.
Монте-Карло (M = 10 000) при n = 101 и 1001 — сверка с точными значениями.
Скорость: Var X̄ = 1/n и Var((n+1)/n·max) = 1/(n(n+2)) — наклоны в логарифмическом масштабе.
"""
import math

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(4)
EPS, EPS_U = 0.1, 0.01
NS = [11, 31, 101, 301, 1001, 3001, 10001]
out = {"eps": EPS, "eps_unif": EPS_U, "ns": NS}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def p_xbar(n):
    return float(2 * stats.norm.cdf(-EPS * math.sqrt(n)))


def p_s2(n):
    d = stats.chi2(n - 1)
    return float(d.cdf((1 - EPS) * (n - 1)) + d.sf((1 + EPS) * (n - 1)))


def p_median(n):
    k = (n + 1) // 2
    lo = stats.binom.sf(k - 1, n, stats.norm.cdf(-EPS))          # P(med ≤ −ε)
    hi = stats.binom.cdf(k - 1, n, stats.norm.cdf(EPS))          # P(med > ε)
    return float(lo + hi)


def p_unif(n):
    c = (n + 1) / n
    return float(((1 - EPS_U) / c) ** n + (1 - min(1.0, ((1 + EPS_U) / c)) ** n))


P_X1 = float(2 * stats.norm.cdf(-EPS))
P_CAUCHY = float(1 - 2 / math.pi * math.atan(EPS))
exact = {"xbar": [p_xbar(n) for n in NS], "s2": [p_s2(n) for n in NS], "median": [p_median(n) for n in NS],
         "unif_max": [p_unif(n) for n in NS], "x1": [P_X1] * len(NS), "cauchy_mean": [P_CAUCHY] * len(NS)}
out["exact"] = exact
for key in ("xbar", "s2", "median", "unif_max"):
    chk("decreasing_to_zero", all(a > b for a, b in zip(exact[key], exact[key][1:])) and exact[key][-1] < 1e-3)

# ---------- Монте-Карло -----------------------------------------------------------------------------------
M = 10_000
mc = {}
for n in (101, 1001):
    X = R.standard_normal((M, n))
    xb = X.mean(axis=1)
    s2 = X.var(axis=1, ddof=1)
    md = np.median(X, axis=1)
    U = R.random((M, n))
    T = (n + 1) / n * U.max(axis=1)
    C = R.standard_cauchy((M, n)).mean(axis=1)
    i = NS.index(n)
    mc[str(n)] = {
        "xbar": mc_check(int((np.abs(xb) > EPS).sum()), M, exact["xbar"][i]),
        "s2": mc_check(int((np.abs(s2 - 1) > EPS).sum()), M, exact["s2"][i]),
        "median": mc_check(int((np.abs(md) > EPS).sum()), M, exact["median"][i]),
        "unif_max": mc_check(int((np.abs(T - 1) > EPS_U).sum()), M, exact["unif_max"][i]),
        "x1": mc_check(int((np.abs(X[:, 0]) > EPS).sum()), M, P_X1),
        "cauchy_mean": mc_check(int((np.abs(C) > EPS).sum()), M, P_CAUCHY),
    }
out["mc"] = mc

# ---------- скорость: дисперсия против n --------------------------------------------------------------
ln = np.log(NS)
var_xbar = [1 / n for n in NS]
var_u = [1 / (n * (n + 2)) for n in NS]
out["rate"] = {"slope_xbar": float(np.polyfit(ln, np.log(var_xbar), 1)[0]),
               "slope_unif": float(np.polyfit(ln, np.log(var_u), 1)[0]),
               "var_xbar": var_xbar, "var_unif": var_u}
chk("slope_xbar_minus1", abs(out["rate"]["slope_xbar"] + 1) < 1e-12)
chk("slope_unif_near_minus2", abs(out["rate"]["slope_unif"] + 2) < 0.02)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for k, v in exact.items():
    print(k, [f"{x:.3g}" for x in v])
for n, d in mc.items():
    print(n, {k: (round(v["p_hat"], 4), round(v["p_true"], 4), v["covered"]) for k, v in d.items()})
print(out["rate"]["slope_unif"], viol)
save("consistency", out)
