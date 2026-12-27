"""check_13_robustness.py — что происходит с «нормальными» интервалами, если данные не нормальны.

1. t-интервал для среднего: покрытие и асимметрия промахов для 7 законов, n = 5…300.
2. χ²-интервал для дисперсии: покрытие для 5 законов, n = 10…1000, против предела
   Утв. 13.14: 2Φ(z·sqrt(2/(2+γ₂))) - 1, где γ₂ — эксцесс.
3. Точная формула Var s² = σ⁴(2/(n-1) + γ₂/n) для любого закона (z-сверки).
Монте-Карло: M = 20 000 повторов на точку.
"""
import math

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(3)
M = 20000
CH = 4000
ALPHA = 0.05
Z = stats.norm.ppf(1 - ALPHA / 2)
out = {"M": M, "alpha": ALPHA}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True


# name: (генератор, среднее, дисперсия, эксцесс γ₂, подпись)
D = {
    "normal": (lambda s: R.normal(0, 1, s), 0.0, 1.0, 0.0, "N(0, 1)"),
    "uniform": (lambda s: R.uniform(0, 1, s), 0.5, 1 / 12, -1.2, "U(0, 1)"),
    "laplace": (lambda s: R.laplace(0, 1, s), 0.0, 2.0, 3.0, "Laplace(0, 1)"),
    "exponential": (lambda s: R.exponential(1, s), 1.0, 1.0, 6.0, "Exp(1)"),
    "t5": (lambda s: R.standard_t(5, s), 0.0, 5 / 3, 6.0, "t₅"),
    "lognormal": (lambda s: R.lognormal(0, 1, s), math.exp(0.5), (math.e - 1) * math.e,
                  math.exp(4) + 2 * math.exp(3) + 3 * math.exp(2) - 6, "LogN(0, 1)"),
    "t3": (lambda s: R.standard_t(3, s), 0.0, 3.0, float("inf"), "t₃"),
}
out["dists"] = {k: {"label": v[4], "mean": v[1], "var": v[2], "kurt": v[3]} for k, v in D.items()}

# ----------------------------------------------------------- 1. t-interval
NT = (5, 10, 30, 100, 300)
tint = {}
for name, (gen, mu, var, g2, lab) in D.items():
    rows = []
    for n in NT:
        tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
        cov = left = right = 0
        for _ in range(M // CH):
            X = gen((CH, n))
            xb, s = X.mean(1), X.std(1, ddof=1)
            h = tq * s / math.sqrt(n)
            right += int((xb - h > mu).sum())  # интервал целиком правее μ
            left += int((xb + h < mu).sum())   # целиком левее
        cov = M - left - right
        row = {"n": n, "cover": cov / M, "miss_left": left / M, "miss_right": right / M,
               "corr_mean_sd_last_chunk": float(np.corrcoef(xb, s)[0, 1])}
        if name == "normal":
            row["check"] = mc_check(cov, M, 1 - ALPHA)
        rows.append(row)
    tint[name] = rows
out["t_interval"] = tint
chk("t_normal_symmetric", all(abs(r["miss_left"] - r["miss_right"]) < 0.01 for r in tint["normal"]))

# ----------------------------------------------------------- 2. variance interval
NV = (10, 30, 100, 1000)
vint = {}
for name in ("normal", "uniform", "laplace", "exponential", "t5"):
    gen, mu, var, g2, lab = D[name]
    limit = 2 * stats.norm.cdf(Z * math.sqrt(2 / (2 + g2))) - 1
    rows = []
    for n in NV + ((10000,) if name == "t5" else ()):
        a = stats.chi2.ppf(ALPHA / 2, n - 1)
        b = stats.chi2.ppf(1 - ALPHA / 2, n - 1)
        cov = 0
        s2all = []
        for _ in range(M // CH):
            X = gen((CH, n))
            s2 = X.var(1, ddof=1)
            cov += int((((n - 1) * s2 / b <= var) & (var <= (n - 1) * s2 / a)).sum())
            s2all.append(s2)
        s2all = np.concatenate(s2all)
        row = {"n": n, "cover": cov / M}
        if name == "normal":
            row["check"] = mc_check(cov, M, 1 - ALPHA)
        if n in (10, 30):
            # точные E s² = σ² и Var s² = σ⁴(2/(n-1) + γ₂/n): z-сверки
            c = s2all - s2all.mean()
            row["est"] = {
                "mc_mean": float(s2all.mean()), "mc_mean_se": float(s2all.std(ddof=1) / math.sqrt(M)),
                "mean": var,
            }
            if name != "t5":  # у t₅ нет 8-го момента: SE оценки Var s² не определена
                row["est"].update({
                    "var_mc": float(s2all.var(ddof=1)),
                    "var_mc_se": float(math.sqrt(max(np.mean(c**4) - np.mean(c**2) ** 2, 0) / M)),
                    "var_formula": var**2 * (2 / (n - 1) + g2 / n),
                })
            else:
                row["est"]["var_mc_info"] = float(s2all.var(ddof=1))
                row["est"]["var_formula_info"] = var**2 * (2 / (n - 1) + g2 / n)
        rows.append(row)
    vint[name] = {"kurt": g2, "limit": limit, "rows": rows}
out["var_interval"] = vint
chk("limit_normal_095", abs(vint["normal"]["limit"] - (1 - ALPHA)) < 1e-12)
# при n = 1000 покрытие должно быть близко к пределу (асимптотика, не точная сверка)
# (для t₅ сходимость медленная: конечны лишь моменты порядка < 5, см. текст)
for name, v in vint.items():
    if name != "t5":
        chk(f"var_{name}_near_limit_n1000", abs(v["rows"][-1]["cover"] - v["limit"]) < 0.03)
g2s = np.linspace(-1.9, 12, 300)
out["var_limit_curve"] = {"kurt": g2s, "cover": 2 * stats.norm.cdf(Z * np.sqrt(2 / (2 + g2s))) - 1}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = len(checked)
out["total_violations"] = len(viol)
print("checks:", len(checked), "violations:", viol)
save("robustness", out)
