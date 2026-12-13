"""check_05_distributions.py — моменты стандартных распределений.

1) Для 14 распределений: среднее, дисперсия, асимметрия γ₁, эксцесс γ₂
   (а) по формуле из главы, (б) scipy.stats .stats('mvsk'),
   (в) численно по LOTUS: Σ (x − m)^k p(x) или ∫ (x − m)^k f(x) dx.
2) Неравенство Пирсона β₂ ≥ 1 + γ₁² (Th. 5.8) для всех; равенство для Бернулли.
3) Существование моментов: E|X|^k по [−L, L] при L = 10², 10⁴, 10⁶
   для t(3) (k = 1…4), Коши (k = 1), Парето(α = 1.5) (k = 1, 2).
"""
import math

import numpy as np
from scipy import integrate, stats

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def beta_f(a, b):
    s = a + b
    return (a / s, a * b / (s * s * (s + 1)),
            2 * (b - a) * math.sqrt(s + 1) / ((s + 2) * math.sqrt(a * b)),
            6 * ((a - b) ** 2 * (s + 1) - a * b * (s + 2)) / (a * b * (s + 2) * (s + 3)))


def lognorm_f(s):
    w = math.exp(s * s)
    return (math.exp(s * s / 2), (w - 1) * w, (w + 2) * math.sqrt(w - 1), w**4 + 2 * w**3 + 3 * w**2 - 6)


def pareto_f(a):
    return (a / (a - 1), a / ((a - 1) ** 2 * (a - 2)),
            2 * (1 + a) / (a - 3) * math.sqrt((a - 2) / a),
            6 * (a**3 + a**2 - 6 * a - 2) / (a * (a - 3) * (a - 4)))


p, n, lam, pg, k, nu = 0.3, 10, 3.0, 1 / 6, 2.5, 5
pq = p * (1 - p)
D = [
    ("Бернулли(0.3)", stats.bernoulli(p), "d", (p, pq, (1 - 2 * p) / math.sqrt(pq), (1 - 6 * pq) / pq)),
    ("Bin(10, 0.3)", stats.binom(n, p), "d",
     (n * p, n * pq, (1 - 2 * p) / math.sqrt(n * pq), (1 - 6 * pq) / (n * pq))),
    ("Пуассон(3)", stats.poisson(lam), "d", (lam, lam, 1 / math.sqrt(lam), 1 / lam)),
    ("Geom(1/6)", stats.geom(pg), "d",
     (1 / pg, (1 - pg) / pg**2, (2 - pg) / math.sqrt(1 - pg), 6 + pg**2 / (1 - pg))),
    ("U(0, 1)", stats.uniform(), "c", (0.5, 1 / 12, 0.0, -1.2)),
    ("Exp(1)", stats.expon(), "c", (1.0, 1.0, 2.0, 6.0)),
    ("N(0, 1)", stats.norm(), "c", (0.0, 1.0, 0.0, 0.0)),
    ("Gamma(2.5)", stats.gamma(k), "c", (k, k, 2 / math.sqrt(k), 6 / k)),
    ("Beta(2, 5)", stats.beta(2, 5), "c", beta_f(2, 5)),
    ("LogN(0, 0.5)", stats.lognorm(0.5), "c", lognorm_f(0.5)),
    ("Лаплас(0, 1)", stats.laplace(), "c", (0.0, 2.0, 0.0, 3.0)),
    ("t(5)", stats.t(nu), "c", (0.0, nu / (nu - 2), 0.0, 6 / (nu - 4))),
    ("арксинус", stats.arcsine(), "c", (0.5, 0.125, 0.0, -1.5)),
    ("Парето(α = 5)", stats.pareto(5), "c", pareto_f(5)),
]
rows = []
for name, d, kind, (m, v, g1, g2) in D:
    sm, sv, ss, sk = (float(x) for x in d.stats(moments="mvsk"))
    if kind == "d":
        lo, hi = d.support()
        hi = min(hi, 2000)
        xs = np.arange(max(lo, 0), hi + 1)
        pm = d.pmf(xs)
        mu = {j: float(np.sum((xs - m) ** j * pm)) for j in (2, 3, 4)}
        m_num = float(np.sum(xs * pm))
    else:
        lo, hi = d.support()
        # кусочное интегрирование по квантилям (для точности на тяжёлых хвостах)
        pts = [lo] + list(d.ppf(np.linspace(0.001, 0.999, 41))) + [hi]

        def integ(g):
            return sum(integrate.quad(lambda x: g(x) * d.pdf(x), a, b, limit=200)[0]
                       for a, b in zip(pts[:-1], pts[1:]))
        m_num = integ(lambda x: x)
        mu = {j: integ(lambda x, j=j: (x - m) ** j) for j in (2, 3, 4)}
    g1_num = mu[3] / mu[2] ** 1.5
    g2_num = mu[4] / mu[2] ** 2 - 3
    row = {"name": name, "mean": m, "var": v, "skew": g1, "excess": g2,
           "scipy": [sm, sv, ss, sk], "numeric": [m_num, mu[2], g1_num, g2_num]}
    for a, b, c in ((m, sm, m_num), (v, sv, mu[2]), (g1, ss, g1_num), (g2, sk, g2_num)):
        tol = 1e-6 * max(1, abs(a))
        chk("formula_vs_scipy", abs(a - b) < tol)
        chk("formula_vs_numeric", abs(a - c) < tol)
        row["max_err"] = max(row.get("max_err", 0.0), abs(a - b), abs(a - c))
    # неравенство Пирсона
    row["pearson_gap"] = (g2 + 3) - (1 + g1**2)
    chk("pearson", row["pearson_gap"] >= -1e-12)
    rows.append(row)
out["rows"] = rows
out["max_err_all"] = max(r["max_err"] for r in rows)
out["pearson_bernoulli_gap"] = rows[0]["pearson_gap"]
chk("pearson_equality_bernoulli", abs(rows[0]["pearson_gap"]) < 1e-12)

# ---------- 3) существование моментов --------------------------------------------------


def abs_moment_trunc(pdf, k, L, x0=0.0):
    """∫_{|x|≤L} |x|^k f(x) dx по декадам (симметричные распределения — удвоение)."""
    edges = [0.0] + [10.0**e for e in np.arange(-2, math.log10(L) + 1e-9, 0.5)]
    return 2 * sum(integrate.quad(lambda x: x**k * pdf(x), a, b, limit=200)[0]
                   for a, b in zip(edges[:-1], edges[1:]))


Ls = [1e2, 1e4, 1e6]
ex = {}
t3 = stats.t(3)
for kk in (1, 2, 3, 4):
    ex[f"t3_k{kk}"] = [abs_moment_trunc(t3.pdf, kk, L) for L in Ls]
ex["cauchy_k1"] = [abs_moment_trunc(stats.cauchy.pdf, 1, L) for L in Ls]
ex["cauchy_k1_formula"] = [math.log(1 + L * L) / math.pi for L in Ls]
par = stats.pareto(1.5)
for kk in (1, 2):
    ex[f"pareto15_k{kk}"] = [sum(integrate.quad(lambda x: x**kk * par.pdf(x), a, b, limit=200)[0]
                                 for a, b in zip([1] + [10.0**e for e in range(1, int(math.log10(L)) + 1)][:-1],
                                                 [10.0**e for e in range(1, int(math.log10(L)) + 1)]))
                             for L in Ls]
ex["t3_E_X2_exact"] = 3.0
ex["pareto15_mean_exact"] = 3.0
chk("t3_k2_converges", abs(ex["t3_k2"][-1] - 3) < 1e-3)
chk("cauchy_log", all(abs(a - b) < 1e-6 * b for a, b in zip(ex["cauchy_k1"], ex["cauchy_k1_formula"])))
out["existence"] = {"L": Ls, **ex}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
for r in rows:
    print(r["name"], r["max_err"], r["pearson_gap"])
print(out["existence"])
save("distributions", out)
