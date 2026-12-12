"""check_04_pit.py — калибровка вероятностных прогнозов через PIT (пример 4.7).

Ряд AR(1): y_t = 0.8 y_{t−1} + ε_t, ε_t ~ N(0,1), T = 5000 после прогрева 500.
Прогноз на шаг вперёд — распределение с CDF F_t; PIT: u_t = F_t(y_t).
Модели прогноза:
  correct        N(0.8 y_{t−1}, 1)         — истинное условное распределение;
  overconfident  N(0.8 y_{t−1}, 0.5²)      — слишком узкий;
  underconfident N(0.8 y_{t−1}, 2²)        — слишком широкий;
  climatological N(0, 1/(1−0.64))          — безусловное (стационарное) распределение;
  biased         N(0.8 y_{t−1} + 0.5, 1)   — со смещением.
Для каждой: KS-тест равномерности u_t, частота попадания в центральный
90%-интервал (сверка с 0.9 — mc_check), ширина интервала (резкость),
автокорреляция z_t = Φ^{−1}(u_t) на лаге 1.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(7)
phi, T, burn = 0.8, 5000, 500
eps = R.standard_normal(T + burn + 1)
y = np.zeros(T + burn + 1)
for t in range(1, T + burn + 1):
    y[t] = phi * y[t - 1] + eps[t]
y = y[burn:]
prev, cur = y[:-1], y[1:]
sd_stat = 1 / math.sqrt(1 - phi**2)
models = {
    "correct": (phi * prev, 1.0),
    "overconfident": (phi * prev, 0.5),
    "underconfident": (phi * prev, 2.0),
    "climatological": (np.zeros_like(prev), sd_stat),
    "biased": (phi * prev + 0.5, 1.0),
}
z90 = stats.norm.ppf(0.95)
out = {"phi": phi, "T": int(cur.size), "sd_stationary": sd_stat, "models": {}}
pits = {}
for name, (m, s) in models.items():
    u = stats.norm.cdf(cur, loc=m, scale=s)
    pits[name] = u
    inside = int(((u > 0.05) & (u < 0.95)).sum())
    zz = stats.norm.ppf(u)
    hist, _ = np.histogram(u, np.linspace(0, 1, 11))
    out["models"][name] = {
        "sd": s,
        "ks_D": float(stats.kstest(u, "uniform").statistic),
        "ks_p": float(stats.kstest(u, "uniform").pvalue),
        "cover90": mc_check(inside, cur.size, 0.9) if name == "correct" else
        {"rate": inside / cur.size},
        "width90": 2 * z90 * s,
        "lag1_corr_z": float(np.corrcoef(zz[:-1], zz[1:])[0, 1]),
        # округлённое до 3 знаков значение для таблицы (+0.0 убирает «−0.000»)
        "lag1_corr_z_r": round(float(np.corrcoef(zz[:-1], zz[1:])[0, 1]), 3) + 0.0,
        "share_u_lt_0.1": float((u < 0.1).mean()), "share_u_gt_0.9": float((u > 0.9).mean()),
        "hist10": hist.tolist(),
    }
out["models"]["climatological"]["cover90_check"] = mc_check(
    int(((pits["climatological"] > 0.05) & (pits["climatological"] < 0.95)).sum()), cur.size, 0.9)
# Маргинально климатологический PIT равномерен (y_t ~ N(0, sd_stat²) в стационаре),
# но u_t сильно автокоррелированы, и KS-тест (предполагает независимость) отвергает.
# Корректные проверки: (а) прореживание через 50 шагов (корреляция 0.8^50 ≈ 1.4e-5);
# (б) 10^4 независимых рядов, PIT в последний момент.
uc = pits["climatological"]
M = 10**4
ys = R.standard_normal(M) * sd_stat           # старт из стационарного распределения
for _ in range(200):
    ys = phi * ys + R.standard_normal(M)
out["models"]["climatological"]["thinned_50"] = {
    "n": int(uc[::50].size), "ks_p": float(stats.kstest(uc[::50], "uniform").pvalue),
    "corr_at_lag_50": phi**50}
out["models"]["climatological"]["independent_series"] = {
    "M": M, "ks_p": float(stats.kstest(stats.norm.cdf(ys, 0, sd_stat), "uniform").pvalue)}
out["lag1_se_approx"] = 1 / math.sqrt(cur.size)
np.savez_compressed(f"{DATA}/pit.npz", **pits)
for k, v in out["models"].items():
    print(k, {kk: vv for kk, vv in v.items() if kk != "hist10"})
save("pit", out)
