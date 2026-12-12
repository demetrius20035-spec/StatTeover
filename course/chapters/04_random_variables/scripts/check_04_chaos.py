"""check_04_chaos.py — плотность и CDF как описание детерминированного хаоса.

Логистическое отображение x_{n+1} = 4 x_n (1 − x_n).
1) Одна орбита длины 10^7 (x_0 = 0.1234, прогрев 1000 шагов): доли времени,
   проведённые в интервалах, сравниваются с арксинус-распределением
   F(x) = (2/π) arcsin √x, f(x) = 1/(π √(x(1−x))).
   Точки орбиты зависимы, поэтому p-value KS-теста здесь НЕ применяется —
   сообщаем только расстояние sup|F_n − F| и отклонения долей по бинам.
2) Ансамбль: 10^5 независимых x_0 ~ U(0,1), 30 итераций. Точки независимы,
   KS-тест корректен.
3) Сопряжение с тент-отображением: θ = (2/π) arcsin √x равномерно на [0,1]
   (Th. 4.5 + замена переменной); проверяется точным тождеством
   T(θ) = θ' для 10^4 точек и KS для θ на ансамбле.
4) Типичная ошибка: тент-отображение θ ↦ 1 − |1 − 2θ| в двоичной арифметике
   с плавающей точкой за ≤ 60 шагов попадает в 0 и остаётся там.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, rng, save

R = rng(5)
out = {}
F_arc = stats.arcsine.cdf

# ---------- 1) одна орбита ---------------------------------------------------------------
N = 10**7
x = 0.1234
for _ in range(1000):
    x = 4 * x * (1 - x)
orb = np.empty(N)
for k in range(N):
    x = 4 * x * (1 - x)
    orb[k] = x
srt = np.sort(orb)
i = np.arange(1, N + 1)
Fi = F_arc(srt)
D_orbit = float(max(np.max(i / N - Fi), np.max(Fi - (i - 1) / N)))
edges = np.linspace(0, 1, 21)
cnt, _ = np.histogram(orb, edges)
p_bins = np.diff(F_arc(edges))
out["orbit"] = {
    "N": N, "x0": 0.1234, "burn_in": 1000,
    "D": D_orbit, "inv_sqrt_N": 1 / math.sqrt(N),
    "bins": 20, "max_abs_dev_bin_prob": float(np.max(np.abs(cnt / N - p_bins))),
    "p_bin_edge": float(p_bins[0]), "p_bin_mid": float(p_bins[9]),
    "frac_bin_edge": float(cnt[0] / N), "frac_bin_mid": float(cnt[9] / N),
    "time_mean": float(orb.mean()), "time_var": float(orb.var()),
    "mean_true": 0.5, "var_true": 1 / 8,
    "frac_below_0.1": float((orb < 0.1).mean()), "F_0.1": float(F_arc(0.1)),
    "frac_0.45_0.55": float(((orb > 0.45) & (orb < 0.55)).mean()),
    "P_0.45_0.55": float(F_arc(0.55) - F_arc(0.45)),
    "lag1_corr": float(np.corrcoef(orb[:-1], orb[1:])[0, 1]),
}
np.savez_compressed(f"{DATA}/logistic_orbit.npz", orbit=orb[:1000], counts=cnt, edges=edges)

# ---------- 2) ансамбль --------------------------------------------------------------------
M = 10**5
xe = R.random(M)
ks_by_step = {}
for t in range(1, 31):
    xe = 4 * xe * (1 - xe)
    if t in (1, 2, 5, 30):
        r = stats.kstest(xe, F_arc)
        ks_by_step[str(t)] = {"D": float(r.statistic), "p": float(r.pvalue)}
theta = 2 / np.pi * np.arcsin(np.sqrt(xe))
out["ensemble"] = {"M": M, "steps": 30, "ks": ks_by_step,
                   "theta_ks_p": float(stats.kstest(theta, "uniform").pvalue)}

# ---------- 3) сопряжение ------------------------------------------------------------------
th = R.random(10**4)
xx = np.sin(np.pi * th / 2) ** 2
lhs = 4 * xx * (1 - xx)
rhs = np.sin(np.pi * (1 - np.abs(1 - 2 * th)) / 2) ** 2
out["conjugacy"] = {"n": th.size, "max_abs_err": float(np.max(np.abs(lhs - rhs)))}

# ---------- 4) тент в плавающей точке -------------------------------------------------
starts = R.random(1000)
steps_to_zero = []
for s in starts:
    y, k = float(s), 0
    while y != 0.0 and k < 10**4:
        y = 1 - abs(1 - 2 * y)
        k += 1
    steps_to_zero.append(k)
steps_to_zero = np.array(steps_to_zero)
out["tent_float"] = {"n_starts": 1000, "all_hit_zero": bool(np.all(steps_to_zero < 10**4)),
                     "max_steps": int(steps_to_zero.max()), "min_steps": int(steps_to_zero.min()),
                     "median_steps": float(np.median(steps_to_zero))}
print(out)
save("chaos", out)
