"""check_12_problems.py — ответы к вычислительным задачам 12.8 (З1–З6).

З1  Геометрический закон (число попыток до первого успеха): выборка → p̂, SE по информации Фишера.
З2  Закон Рэлея: выборка → σ̂ = √(Σx²/(2n)), SE = σ̂/(2√n) (из I(σ) = 4/σ²).
З3  Цензурирование: 20 приборов, 12 отказов, суммарное время испытаний 15 400 ч → λ̂, средний ресурс, SE.
З4  Пуассон: S = 122 за n = 200 (данные Борткевича) — интервал отношения правдоподобия для λ (численно);
    проверка H0: λ = 0.5 статистикой 2Δℓ.
З5  Вейбулл по 8 наработкам — ОМП (k, λ) численно; сверка со scipy.stats.weibull_min.fit.
З6  U(θ, θ + 1): множество ОМП — отрезок [max − 1, min].
"""
import math

import numpy as np
from scipy import optimize, stats

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# З1
x = np.array([3, 1, 4, 2, 6, 1, 2, 5, 3, 3])
p = 1 / x.mean()
out["Z1"] = {"data": x.tolist(), "n": len(x), "p": p, "se": math.sqrt(p * p * (1 - p) / len(x))}

# З2
x = np.array([1.2, 2.9, 0.8, 2.1, 1.7, 3.4, 1.1, 2.5])
s = math.sqrt(np.sum(x * x) / (2 * len(x)))
out["Z2"] = {"data": x.tolist(), "n": len(x), "sigma": s, "se": s / (2 * math.sqrt(len(x))),
             "scipy": float(stats.rayleigh.fit(x, floc=0)[1])}
chk("Z2_scipy", abs(out["Z2"]["scipy"] - s) < 1e-4)

# З3
n, d, ttt = 20, 12, 15400.0
lam = d / ttt
out["Z3"] = {"n": n, "d": d, "ttt": ttt, "lam": lam, "mean_life": ttt / d, "se_lam": math.sqrt(d) / ttt,
             "se_mean_life": (ttt / d) / math.sqrt(d)}

# З4
S, n = 122, 200
lh = S / n
ll = lambda l: S * math.log(l) - n * l
C = stats.chi2.ppf(0.95, 1)
lo = optimize.brentq(lambda l: 2 * (ll(lh) - ll(l)) - C, 1e-6, lh)
hi = optimize.brentq(lambda l: 2 * (ll(lh) - ll(l)) - C, lh, 5)
lr05 = 2 * (ll(lh) - ll(0.5))
out["Z4"] = {"S": S, "n": n, "lam": lh, "lr_ci": [lo, hi], "lr_stat_05": lr05, "pvalue_05": float(stats.chi2.sf(lr05, 1))}

# З5
x = np.array([410.0, 1150.0, 730.0, 1820.0, 960.0, 590.0, 1390.0, 870.0])
lx = np.log(x)
k = 2.0
for _ in range(100):
    xk = x**k
    a, b, c = xk.sum(), (xk * lx).sum(), (xk * lx * lx).sum()
    k -= (1 / k + lx.mean() - b / a) / (-1 / k**2 - (c * a - b * b) / a**2)
lam_w = np.mean(x**k) ** (1 / k)
sf = stats.weibull_min.fit(x, floc=0)
out["Z5"] = {"data": x.tolist(), "k": k, "lam": float(lam_w), "scipy_k": float(sf[0]), "scipy_lam": float(sf[2])}
chk("Z5_scipy", abs(sf[0] - k) / k < 1e-4 and abs(sf[2] - lam_w) / lam_w < 1e-4)

# З6
x = np.array([3.41, 3.87, 3.12, 3.95, 3.58])
out["Z6"] = {"data": x.tolist(), "lo": float(x.max() - 1), "hi": float(x.min())}
chk("Z6_nonempty", out["Z6"]["lo"] <= out["Z6"]["hi"])

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for k_ in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6"):
    print(k_, out[k_])
save("problems", out)
