"""check_06_robust.py — устойчивость медианы: засорение и точка срыва.

1) Модель засорения (1 − ε)·N(0, 1) + ε·N(10, 1), n = 100, 5000 повторений:
   смещение и RMSE среднего, медианы и усечённого на 10% среднего; оценки масштаба
   s, 1.4826·MAD, IQR/1.349. Предел медианы m_ε — корень (1−ε)Φ(m) + εΦ(m − 10) = 1/2
   (сверка с Монте-Карло, z-статистика); предел среднего 10ε.
2) Константы 1/Φ⁻¹(3/4) и 2Φ⁻¹(3/4).
3) Точка срыва (Th. 6.7), точно на одной выборке n = 101: минимальное число
   заменённых наблюдений, уводящее оценку за пределы ±100.
"""
import math

import numpy as np
from scipy import optimize, stats

from common import DATA, rng, save

R = rng(4)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


C_MAD = 1 / stats.norm.ppf(0.75)
C_IQR = 2 * stats.norm.ppf(0.75)
out["constants"] = {"c_mad": C_MAD, "c_iqr": C_IQR}


def mad(x, axis):
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis)


n, reps = 100, 5000
rows = []
for eps in (0.0, 0.01, 0.05, 0.1, 0.2, 0.3):
    bad = R.random((reps, n)) < eps
    X = R.standard_normal((reps, n)) + 10.0 * bad
    est = {"mean": X.mean(axis=1), "median": np.median(X, axis=1),
           "trim10": stats.trim_mean(X, 0.1, axis=1)}
    scale = {"sd": X.std(axis=1, ddof=1), "mad": C_MAD * mad(X, 1),
             "iqr": np.subtract(*np.quantile(X, [0.75, 0.25], axis=1)) / C_IQR}
    m_lim = optimize.brentq(lambda m: (1 - eps) * stats.norm.cdf(m) + eps * stats.norm.cdf(m - 10) - 0.5, -5, 5)
    row = {"eps": eps, "median_limit": m_lim, "mean_limit": 10 * eps}
    for k, v in est.items():
        row[k] = {"avg": float(v.mean()), "rmse": float(np.sqrt((v**2).mean())), "se": float(v.std() / math.sqrt(reps))}
    for k, v in scale.items():
        row[k] = float(v.mean())
    # медиана при n = 100 смещена к пределу m_ε; z — грубая проверка (конечное n)
    row["median"]["z_vs_limit"] = (row["median"]["avg"] - m_lim) / row["median"]["se"]
    row["mean"]["z_vs_limit"] = (row["mean"]["avg"] - 10 * eps) / row["mean"]["se"]
    rows.append(row)
out["contamination"] = rows
out["contamination_setup"] = {"n": n, "reps": reps, "shift": 10.0}

# ---------- точка срыва ---------------------------------------------------------------------
n = 101
x0 = R.standard_normal(n)


def breakdown(fn):
    for k in range(0, n + 1):
        x = x0.copy()
        # заменяем k наименьших на разные огромные значения (разные — чтобы MAD не «схлопнулся» в 0)
        x[np.argsort(x0)[:k]] = 1e6 * (1 + np.arange(k))
        if abs(fn(x)) > 100:
            return k
    return None


bd = {"mean": breakdown(np.mean), "median": breakdown(np.median),
      "trim10": breakdown(lambda x: stats.trim_mean(x, 0.1)),
      "mad": breakdown(lambda x: C_MAD * np.median(np.abs(x - np.median(x)))),
      "sd": breakdown(lambda x: np.std(x, ddof=1))}
out["breakdown"] = {"n": n, **bd}
chk("breakdown_mean", bd["mean"] == 1)
chk("breakdown_median", bd["median"] == (n + 1) // 2)
chk("breakdown_trim", bd["trim10"] == math.floor(0.1 * n) + 1)
chk("breakdown_mad", bd["mad"] == (n + 1) // 2)
# граница Th. 6.7: при k ≤ (n−1)/2 медиана остаётся в [min x0, max x0]
for k in range(0, (n - 1) // 2 + 1):
    x = x0.copy()
    x[np.argsort(x0)[:k]] = 1e6 * (1 + np.arange(k))
    chk("th67_bound", x0.min() <= np.median(x) <= x0.max())

np.savez_compressed(f"{DATA}/contamination.npz",
                    eps=np.array([r["eps"] for r in rows]),
                    mean=np.array([r["mean"]["avg"] for r in rows]),
                    median=np.array([r["median"]["avg"] for r in rows]),
                    trim10=np.array([r["trim10"]["avg"] for r in rows]),
                    sd=np.array([r["sd"] for r in rows]), mad=np.array([r["mad"] for r in rows]),
                    iqr=np.array([r["iqr"] for r in rows]),
                    median_limit=np.array([r["median_limit"] for r in rows]))

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol, out["breakdown"], out["constants"])
for r in rows:
    print(r["eps"], {k: (round(r[k]["avg"], 4), round(r[k]["rmse"], 4)) for k in ("mean", "median", "trim10")},
          round(r["median_limit"], 4), round(r["median"]["z_vs_limit"], 2), round(r["sd"], 3), round(r["mad"], 3), round(r["iqr"], 3))
save("robust", out)
