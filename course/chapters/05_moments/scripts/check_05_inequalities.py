"""check_05_inequalities.py — неравенства Маркова, Чебышёва, Йенсена, Ляпунова, Коши–Шварца.

1) Чебышёв: P(|X − m| ≥ kσ) точно против 1/k² для N(0,1), Exp(1), U(0,1),
   Лапласа и t(5) при k = 1.5, 2, 3; Марков: P(X ≥ a) против E X/a для Exp(1).
2) Точность Чебышёва: трёхточечное распределение {−k, 0, k}, P(±k) = 1/(2k²),
   даёт равенство (Fraction).
3) Йенсен: E e^X ≥ e^{E X}, E X² ≥ (E X)², E ln X ≤ ln E X, E(1/X) ≥ 1/E X —
   численно для нескольких распределений.
4) Ляпунов: r ↦ (E|X|^r)^{1/r} не убывает (r = 0.5 … 4, шаг 0.5).
5) Коши–Шварц: (E XY)² ≤ E X² · E Y² на 1000 случайных совместных
   распределениях (Fraction).
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, stats

from common import rng, save

R = rng(3)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) Чебышёв ------------------------------------------------------------------
dists = {"N(0,1)": stats.norm(), "Exp(1)": stats.expon(), "U(0,1)": stats.uniform(),
         "Лаплас": stats.laplace(), "t(5)": stats.t(5)}
cheb = {}
for name, d in dists.items():
    m, s = float(d.mean()), float(d.std())
    cheb[name] = {}
    for k in (1.5, 2, 3):
        p = float(d.sf(m + k * s) + d.cdf(m - k * s))
        cheb[name][str(k)] = p
        chk("chebyshev", p <= 1 / k**2)
out["chebyshev"] = cheb
out["chebyshev_bound"] = {str(k): 1 / k**2 for k in (1.5, 2, 3)}
mark = {}
for a in (1, 2, 3, 5):
    mark[str(a)] = {"exact": math.exp(-a), "bound": 1 / a}
    chk("markov", math.exp(-a) <= 1 / a)
out["markov_exp"] = mark

# ---------- 2) точность ------------------------------------------------------------------
tight = {}
for k in (2, 3, 5):
    pmf = {Fr(-k): Fr(1, 2 * k * k), Fr(0): 1 - Fr(1, k * k), Fr(k): Fr(1, 2 * k * k)}
    m = sum(x * p for x, p in pmf.items())
    var = sum((x - m) ** 2 * p for x, p in pmf.items())
    prob = sum(p for x, p in pmf.items() if abs(x - m) >= k * 1)       # σ = 1
    tight[str(k)] = {"var": var, "P": prob, "bound": Fr(1, k * k)}
    chk("cheb_tight", var == 1 and prob == Fr(1, k * k))
out["chebyshev_tight"] = tight

# ---------- 3) Йенсен ------------------------------------------------------------------
jen = {}
for name, d in {"Exp(1)": stats.expon(), "U(0,1)": stats.uniform(), "Gamma(2.5)": stats.gamma(2.5),
                "LogN(0,0.5)": stats.lognorm(0.5)}.items():
    m = float(d.mean())
    lo, hi = d.support()
    E = lambda g: integrate.quad(lambda x: g(x) * d.pdf(x), lo, hi, limit=200)[0]
    row = {"E_X": m, "E_X2": E(lambda x: x * x), "E_lnX": E(lambda x: math.log(x) if x > 0 else 0.0)}
    if name != "Exp(1)":                                       # у Exp(1) E e^X = ∞
        row["E_expX_bounded"] = E(lambda x: math.exp(min(x, 50))) if name != "LogN(0,0.5)" else None
    row["E_invX"] = E(lambda x: 1 / x) if name in ("Gamma(2.5)", "LogN(0,0.5)") else None
    chk("jensen_sq", row["E_X2"] >= m * m)
    chk("jensen_log", row["E_lnX"] <= math.log(m))
    if row["E_invX"] is not None:
        chk("jensen_inv", row["E_invX"] >= 1 / m)
    if row.get("E_expX_bounded") is not None:
        chk("jensen_exp", row["E_expX_bounded"] >= math.exp(m))
    jen[name] = row
out["jensen"] = jen

# ---------- 4) Ляпунов -----------------------------------------------------------------
lyap = {}
for name, d in {"N(0,1)": stats.norm(), "Exp(1)": stats.expon(), "U(-1,2)": stats.uniform(-1, 3),
                "Лаплас": stats.laplace()}.items():
    lo, hi = d.support()
    vals = []
    for r in np.arange(0.5, 4.01, 0.5):
        pts = [lo, 0.0, hi] if lo < 0 < hi else [lo, hi]
        er = sum(integrate.quad(lambda x: abs(x) ** r * d.pdf(x), a, b, limit=200)[0]
                 for a, b in zip(pts[:-1], pts[1:]))
        vals.append(er ** (1 / r))
    lyap[name] = vals
    for a, b in zip(vals[:-1], vals[1:]):
        chk("lyapunov", a <= b + 1e-12)
out["lyapunov"] = {"r": list(np.arange(0.5, 4.01, 0.5)), "norms": lyap}

# ---------- 5) Коши–Шварц ------------------------------------------------------------
worst = Fr(0)
for t in range(1000):
    xs = [Fr(int(v)) for v in R.integers(-4, 5, 4)]
    ys = [Fr(int(v)) for v in R.integers(-4, 5, 4)]
    w = R.integers(1, 10, size=(4, 4))
    tot = int(w.sum())
    P = [[Fr(int(w[i, j]), tot) for j in range(4)] for i in range(4)]
    exy = sum(xs[i] * ys[j] * P[i][j] for i in range(4) for j in range(4))
    ex2 = sum(xs[i] ** 2 * P[i][j] for i in range(4) for j in range(4))
    ey2 = sum(ys[j] ** 2 * P[i][j] for i in range(4) for j in range(4))
    chk("cauchy_schwarz", exy * exy <= ex2 * ey2)
out["cauchy_schwarz_n"] = 1000

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(cheb, jen)
save("inequalities", out)
