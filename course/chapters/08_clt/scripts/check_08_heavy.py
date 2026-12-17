"""check_08_heavy.py — когда ЦПТ не работает: тяжёлые хвосты.

  * Лемма 8.5 (неравенство симметризации Леви): P(|S_n| > x) ≥ ½ P(max_k |X_k| > x) — точно (Fraction)
    для независимых симметричных X_k ∈ {0, ±w_k, ±2w_k} при n ≤ 6 и случайных весах, во всех порогах x;
  * Коши: X̄_n ~ Cauchy(0,1) (KS при n = 1, 10, 100, 1000), P(|X̄_n| > 1) = 1/2 против нижней границы
    Th. 8.8;
  * Pareto(α = 1.5): конечное среднее, бесконечная дисперсия. Межквартильный размах X̄_n − μ ~ n^{1/α − 1}
    (наклон −1/3 против −1/2 у Exp), стабилизация квантилей (X̄_n − μ) n^{1 − 1/α}, рост медианы S²,
    покрытие t-интервала;
  * траектории скользящего среднего (рис. 8.6) → data/heavy_paths.npz.
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(5)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- Лемма 8.5 точно ------------------------------------------------------------------------------
vals = (-2, -1, 0, 1, 2)
probs = {-2: Fr(1, 6), -1: Fr(1, 6), 0: Fr(1, 3), 1: Fr(1, 6), 2: Fr(1, 6)}
lemma_min_slack = None
for trial in range(12):
    n = 2 + trial % 5
    w = [Fr(int(v), 4) for v in R.integers(1, 9, n)]
    distS, distM = {}, {}
    for combo in itertools.product(vals, repeat=n):
        p = Fr(1)
        for v in combo:
            p *= probs[v]
        x = [v * wk for v, wk in zip(combo, w)]
        s = abs(sum(x))
        mx = max(abs(t) for t in x)
        distS[s] = distS.get(s, Fr(0)) + p
        distM[mx] = distM.get(mx, Fr(0)) + p
    thresholds = sorted(set(distS) | set(distM))
    for th in thresholds:
        pS = sum(p for s, p in distS.items() if s > th)
        pM = sum(p for m, p in distM.items() if m > th)
        chk("levy_symmetrization", pS >= pM / 2)
        slack = pS - pM / 2
        if pM > 0 and (lemma_min_slack is None or slack < lemma_min_slack):
            lemma_min_slack = slack
out["levy_min_slack"] = lemma_min_slack

# ---------- Коши ------------------------------------------------------------------------------------------
REPS = 10**5
cauchy = []
for n in (1, 10, 100, 1000):
    xb = np.empty(REPS)
    block = max(1, 2 * 10**7 // n)
    for i in range(0, REPS, block):
        m = min(block, REPS - i)
        xb[i:i + m] = R.standard_cauchy((m, n)).mean(axis=1)
    bound = 0.5 * (1 - (1 - (2 / math.pi) * math.atan(1 / n)) ** n)
    row = {"n": n, "ks_p": float(stats.kstest(xb, stats.cauchy.cdf).pvalue),
           "P_gt_1": mc_check(int((np.abs(xb) > 1).sum()), REPS, 0.5), "lower_bound": bound,
           "iqr": float(np.subtract(*np.percentile(xb, [75, 25])))}
    chk("cauchy_bound", 0.5 >= bound)
    cauchy.append(row)
    print("cauchy", n, row["ks_p"], row["P_gt_1"]["p_hat"], bound)
out["cauchy"] = cauchy
out["cauchy_bound_limit"] = 0.5 * (1 - math.exp(-2 / math.pi))

# ---------- Pareto(1.5) против Exp(1) -------------------------------------------------------------------
ALPHA = 1.5
MU = ALPHA / (ALPHA - 1)
REP2 = 20000
par, ex = [], []
for n in (10, 100, 1000, 10**4):
    xb = np.empty(REP2)
    s2med = np.empty(REP2)
    cov = 0
    tq = stats.t.ppf(0.975, n - 1)
    block = max(1, 2 * 10**7 // n)
    for i in range(0, REP2, block):
        m = min(block, REP2 - i)
        x = (1.0 - R.random((m, n))) ** (-1 / ALPHA)
        b = x.mean(axis=1)
        s = x.std(axis=1, ddof=1)
        xb[i:i + m] = b
        s2med[i:i + m] = s**2
        cov += int((np.abs(b - MU) <= tq * s / math.sqrt(n)).sum())
    d = xb - MU
    q = np.percentile(d, [10, 25, 50, 75, 90])
    scaled = d * n ** (1 - 1 / ALPHA)
    qs = np.percentile(scaled, [10, 50, 90])
    par.append({"n": n, "iqr": float(q[3] - q[1]), "q10_scaled": float(qs[0]), "q50_scaled": float(qs[1]),
                "q90_scaled": float(qs[2]), "median_s2": float(np.median(s2med)), "t_coverage": cov / REP2})
    e = R.gamma(n, 1.0, REP2) / n - 1
    qe = np.percentile(e, [25, 75])
    ex.append({"n": n, "iqr": float(qe[1] - qe[0])})
    print("pareto", par[-1], ex[-1])


def slope(rows, key="iqr"):
    x = np.log([r["n"] for r in rows])
    y = np.log([r[key] for r in rows])
    return float(np.polyfit(x, y, 1)[0])


def local_slopes(rows, key="iqr"):
    """Наклоны log(key) по log n между соседними n (n растёт в 10 раз)."""
    return [float(math.log(b[key] / a[key]) / math.log(b["n"] / a["n"])) for a, b in zip(rows, rows[1:])]


out["pareto"] = {"alpha": ALPHA, "mu": MU, "rows": par, "slope_iqr": slope(par), "slope_theory": 1 / ALPHA - 1,
                 "local_slopes_iqr": local_slopes(par), "local_slopes_s2": local_slopes(par, "median_s2")}
out["exp_iqr"] = {"rows": ex, "slope_iqr": slope(ex), "local_slopes_iqr": local_slopes(ex)}
# асимптотический наклон −1/3 достигается медленно: проверяем последний локальный наклон
chk("pareto_slope", abs(out["pareto"]["local_slopes_iqr"][-1] - (1 / ALPHA - 1)) < 0.03)
chk("exp_slope", abs(out["exp_iqr"]["slope_iqr"] + 0.5) < 0.02)
# медиана S² растёт как n^{2/α − 1} (асимптотически)
out["pareto"]["slope_median_s2"] = slope(par, "median_s2")
out["pareto"]["slope_median_s2_theory"] = 2 / ALPHA - 1

# ---------- траектории скользящего среднего ----------------------------------------------------------------
N = 10**5
k = np.arange(1, N + 1)
paths = {
    "N(0,1)": np.cumsum(R.standard_normal(N)) / k,
    "Exp(1) − 1": np.cumsum(R.exponential(1.0, N) - 1) / k,
    "Pareto(1.5) − 3": np.cumsum((1.0 - R.random(N)) ** (-1 / ALPHA) - MU) / k,
    "Cauchy": np.cumsum(R.standard_cauchy(N)) / k,
}
idx = np.unique(np.round(np.geomspace(1, N, 600)).astype(int)) - 1
np.savez_compressed(f"{DATA}/heavy_paths.npz", n=k[idx], names=np.array(list(paths.keys())),
                    **{f"p{i}": v[idx] for i, v in enumerate(paths.values())})

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol, out["pareto"]["slope_iqr"], out["exp_iqr"]["slope_iqr"], out["pareto"]["slope_median_s2"])
save("heavy", out)
