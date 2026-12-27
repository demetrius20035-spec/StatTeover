"""check_13_problems.py — ответы к вычислительным задачам З1–З6 главы 13 (сверка со scipy/statsmodels)."""
import math

import numpy as np
from scipy import integrate, optimize, stats

from common import save

ALPHA = 0.05
Z = stats.norm.ppf(1 - ALPHA / 2)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True


# З1: t-интервал для среднего и χ²-интервал для σ
x = np.array([9.8, 10.2, 10.4, 9.9, 10.0, 10.3, 9.7, 10.1, 10.5, 9.9, 10.2, 10.0])
n = len(x)
xb, s = x.mean(), x.std(ddof=1)
tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
ci = [xb - tq * s / math.sqrt(n), xb + tq * s / math.sqrt(n)]
sc = stats.t.interval(1 - ALPHA, n - 1, loc=xb, scale=s / math.sqrt(n))
chk("Z1_scipy", max(abs(ci[0] - sc[0]), abs(ci[1] - sc[1])) < 1e-12)
out["Z1"] = {"data": x, "n": n, "mean": xb, "sd": s, "tq": tq, "ci": ci,
             "sigma_ci": [math.sqrt((n - 1) * s**2 / stats.chi2.ppf(1 - ALPHA / 2, n - 1)),
                          math.sqrt((n - 1) * s**2 / stats.chi2.ppf(ALPHA / 2, n - 1))]}

# З2: опрос
from statsmodels.stats.proportion import proportion_confint

k, n = 384, 1200
w = proportion_confint(k, n, alpha=ALPHA, method="wilson")
c = proportion_confint(k, n, alpha=ALPHA, method="beta")
out["Z2"] = {"k": k, "n": n, "p_hat": k / n, "wilson": list(w), "cp": list(c),
             "n_for_2pct": math.ceil(Z**2 * 0.25 / 0.02**2),
             "n_for_2pct_p032": math.ceil(Z**2 * (k / n) * (1 - k / n) / 0.02**2)}

# З3: ноль отказов
n = 200
out["Z3"] = {"n": n, "cp_upper_one_sided": 1 - ALPHA ** (1 / n), "rule3": 3 / n,
             "n_needed_05pct": math.ceil(math.log(ALPHA) / math.log(1 - 0.005))}
chk("Z3_beta", abs(stats.beta.ppf(1 - ALPHA, 1, n) - out["Z3"]["cp_upper_one_sided"]) < 1e-12)

# З4: медиана по порядковым статистикам, n = 25
n = 25
best = None
for j in range(1, n // 2 + 1):
    cv = stats.binom.cdf(n - j, n, 0.5) - stats.binom.cdf(j - 1, n, 0.5)
    if cv >= 1 - ALPHA:
        best = (j, cv)
out["Z4"] = {"n": n, "j": best[0], "k": n + 1 - best[0], "cover": best[1],
             "cover_next": float(stats.binom.cdf(n - best[0] - 1, n, 0.5) - stats.binom.cdf(best[0], n, 0.5))}

# З5: n = 30, x̄ = 50.2, s = 1.4 — CI, PI, нормальный толерантный интервал (90 % / 95 %)
n, xb, s = 30, 50.2, 1.4
tq = stats.t.ppf(1 - ALPHA / 2, n - 1)


_RCACHE = {}


def r_grid(n, beta):
    """сетка z = X̄-μ (в единицах σ) и r(z): Φ(z+r) - Φ(z-r) = beta (векторный Ньютон)."""
    key = (n, beta)
    if key not in _RCACHE:
        z = np.linspace(-9 / math.sqrt(n), 9 / math.sqrt(n), 4001)
        r = stats.norm.ppf((1 + beta) / 2) + np.abs(z)
        for _ in range(60):
            f = stats.norm.cdf(z + r) - stats.norm.cdf(z - r) - beta
            r = r - f / (stats.norm.pdf(z + r) + stats.norm.pdf(z - r))
        _RCACHE[key] = (z, r)
    return _RCACHE[key]


def tol_conf(k, n, beta):
    """P(доля закона в x̄ ± k s не меньше beta) — интеграл по z = X̄ (Симпсон на сетке)."""
    z, r = r_grid(n, beta)
    f = stats.norm.pdf(z * math.sqrt(n)) * math.sqrt(n) * stats.chi2.sf((n - 1) * r**2 / k**2, n - 1)
    return integrate.simpson(f, x=z)


ktol = optimize.brentq(lambda k: tol_conf(k, n, 0.9) - 0.95, 1.0, 10.0, xtol=1e-10)
out["Z5"] = {"n": n, "mean": xb, "sd": s, "tq": tq,
             "ci": [xb - tq * s / math.sqrt(n), xb + tq * s / math.sqrt(n)],
             "pi": [xb - tq * s * math.sqrt(1 + 1 / n), xb + tq * s * math.sqrt(1 + 1 / n)],
             "k_tol": ktol, "tol": [xb - ktol * s, xb + ktol * s]}

# З6: Пуассон, 7 событий
x = 7
lo, hi = stats.chi2.ppf(ALPHA / 2, 2 * x) / 2, stats.chi2.ppf(1 - ALPHA / 2, 2 * x + 2) / 2
# эквивалентное определение: P(X >= 7 | lo) = 0.025, P(X <= 7 | hi) = 0.025
chk("Z6_garwood_def", abs(stats.poisson.sf(x - 1, lo) - ALPHA / 2) < 1e-10
    and abs(stats.poisson.cdf(x, hi) - ALPHA / 2) < 1e-10)
out["Z6"] = {"x": x, "garwood": [lo, hi], "wald": [x - Z * math.sqrt(x), x + Z * math.sqrt(x)],
             "score": [x + Z**2 / 2 - Z * math.sqrt(x + Z**2 / 4), x + Z**2 / 2 + Z * math.sqrt(x + Z**2 / 4)]}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = len(checked)
out["total_violations"] = len(viol)
print("checks:", len(checked), "violations:", viol)
save("problems", out)
