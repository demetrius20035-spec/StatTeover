"""check_06_skew_mode.py — мода, порядок «мода–медиана–среднее» и почему среднее врёт.

1) Логнормальная модель доходов (медиана 50 000): среднее, мода, доля людей с доходом
   ниже среднего Φ(σ/2), доля дохода у верхних 10% 1 − Φ(z₀.₉ − σ) — формула,
   численный интеграл, Монте-Карло (10⁶) — для σ = 0.5, 0.8, 1.2.
2) Оценка моды по выборке (σ = 0.8, n = 10⁴): ядерная оценка с тремя ширинами окна и
   argmax гистограммы с 20, 50, 200 бинами; мода не эквивариантна: mode(ln X) ≠ ln mode(X).
3) Бимодальная смесь ½N(−2, 0.6²) + ½N(2, 0.6²): плотность в среднем против плотности в моде.
4) Правило Пирсона для Gamma(k): (среднее − мода)/(среднее − медиана) → 3;
   приближение медианы k − 1/3 + 8/(405k).
5) Контрпримеры к «γ₁ > 0 ⇒ мода < медиана < среднее»:
   Weibull(k) при k между корнями «среднее = медиана» и «γ₁ = 0»; точный дискретный
   пример (Fraction) с γ₁ > 0 и средним меньше медианы.
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, special, stats

from common import DATA, mc_check, rng, save

R = rng(5)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) доходы ------------------------------------------------------------------------
M = 50000.0
inc = []
z90 = stats.norm.ppf(0.9)
for s in (0.5, 0.8, 1.2):
    d = stats.lognorm(s, scale=M)
    mean, mode = M * math.exp(s**2 / 2), M * math.exp(-s**2)
    p_below = stats.norm.cdf(s / 2)
    top10 = 1 - stats.norm.cdf(z90 - s)
    q90 = float(d.ppf(0.9))
    # ∫_{q90}^∞ x f(x) dx в переменной x = M e^{σz}: M ∫_{z90}^∞ e^{σz} φ(z) dz
    top10_int = M * integrate.quad(lambda z: math.exp(s * z) * stats.norm.pdf(z), z90, 40)[0] / mean
    x = d.rvs(size=10**6, random_state=R)
    xs = np.sort(x)
    top10_mc = float(xs[int(0.9 * len(xs)):].sum() / xs.sum())
    row = {"sigma": s, "median": float(d.median()), "mean": mean, "mode": mode,
           "P_below_mean": p_below, "P_below_mean_mc": float((x < mean).mean()),
           "top10_share": top10, "top10_share_int": top10_int, "top10_share_mc": top10_mc,
           "mean_mc": float(x.mean()), "q90": q90,
           "below_mean_check": mc_check(int((x < mean).sum()), len(x), float(p_below))}
    chk("income_mean", abs(mean - d.mean()) < 1e-6 * mean)
    chk("income_mode", abs(optimize.minimize_scalar(lambda t: -d.pdf(t), bounds=(1, 3 * M),
                                                   method="bounded", options={"xatol": 1e-6}).x - mode) < 1e-2)
    chk("income_top10", abs(top10 - top10_int) < 1e-8)
    inc.append(row)
out["income"] = inc

# ---------- 2) оценка моды по выборке --------------------------------------------------------
s = 0.8
d = stats.lognorm(s, scale=M)
true_mode = M * math.exp(-s**2)
x = d.rvs(size=10**4, random_state=R)
grid = np.linspace(1000, 200000, 4000)
kde_modes = {}
for nm, factor in (("bw_0.5", 0.5), ("bw_1", 1.0), ("bw_2", 2.0)):
    k = stats.gaussian_kde(x)
    k.set_bandwidth(k.scotts_factor() * factor)
    kde_modes[nm] = float(grid[np.argmax(k(grid))])
hist_modes = {}
for nb in (20, 50, 200):
    h, e = np.histogram(x, bins=nb, range=(0, 300000))
    i = int(np.argmax(h))
    hist_modes[str(nb)] = float((e[i] + e[i + 1]) / 2)
out["mode_estimation"] = {"n": len(x), "true_mode": true_mode, "kde": kde_modes, "hist": hist_modes,
                          "median_sample": float(np.median(x)), "median_true": M,
                          "mode_of_log_exp": M, "log_of_mode": math.log(true_mode), "mu": math.log(M)}

# ---------- 3) бимодальная смесь -------------------------------------------------------------
mix_pdf = lambda t: 0.5 * stats.norm.pdf(t, -2, 0.6) + 0.5 * stats.norm.pdf(t, 2, 0.6)
mix_cdf = lambda t: 0.5 * stats.norm.cdf(t, -2, 0.6) + 0.5 * stats.norm.cdf(t, 2, 0.6)
mode_mix = float(optimize.minimize_scalar(lambda t: -mix_pdf(t), bounds=(1, 3), method="bounded",
                                          options={"xatol": 1e-10}).x)
out["bimodal"] = {"mean": 0.0, "median": 0.0, "mode": mode_mix, "pdf_at_mean": float(mix_pdf(0.0)),
                  "pdf_at_mode": float(mix_pdf(mode_mix)),
                  "P_near_mean": float(mix_cdf(0.5) - mix_cdf(-0.5)),
                  "P_near_mode": float(mix_cdf(mode_mix + 0.5) - mix_cdf(mode_mix - 0.5))}
chk("bimodal_median", abs(mix_cdf(0.0) - 0.5) < 1e-15)

# ---------- 4) правило Пирсона для гаммы -----------------------------------------------------
pr = []
for kk in (1, 2, 3, 5, 10, 30, 100):
    med = float(stats.gamma(kk).median())
    approx = kk - 1 / 3 + 8 / (405 * kk)
    pr.append({"k": kk, "mean": kk, "median": med, "mode": kk - 1, "ratio": (kk - (kk - 1)) / (kk - med),
               "median_approx": approx, "approx_err": abs(med - approx), "skew": 2 / math.sqrt(kk)})
    chk("gamma_order", kk - 1 < med < kk)
out["gamma_pearson"] = pr

# ---------- 5) контрпримеры --------------------------------------------------------------------
wb_mean_med = optimize.brentq(lambda k: special.gamma(1 + 1 / k) - math.log(2) ** (1 / k), 3.0, 4.0, xtol=1e-12)
wb_skew0 = optimize.brentq(lambda k: float(stats.weibull_min(k).stats(moments="s")), 3.0, 4.0, xtol=1e-12)
k = 3.5
w = stats.weibull_min(k)
out["weibull"] = {"k_mean_eq_median": wb_mean_med, "k_skew_zero": wb_skew0, "k": k,
                  "skew": float(w.stats(moments="s")), "mean": float(w.mean()), "median": float(w.median()),
                  "mode": ((k - 1) / k) ** (1 / k)}
chk("weibull_counter", out["weibull"]["skew"] > 0 and out["weibull"]["mean"] < out["weibull"]["median"])

best = None
for ws in itertools.product(range(1, 7), repeat=4):
    tot = sum(ws)
    pmf = {v: Fr(wi, tot) for v, wi in zip((0, 1, 2, 3), ws)}
    mu = sum(v * p for v, p in pmf.items())
    var = sum((v - mu) ** 2 * p for v, p in pmf.items())
    mu3 = sum((v - mu) ** 3 * p for v, p in pmf.items())
    Fv, med = Fr(0), None
    for v in (0, 1, 2, 3):
        prev = Fv
        Fv += pmf[v]
        if prev < Fr(1, 2) < Fv:
            med = v
    if med is not None and mu3 > 0 and mu < med:
        key = (tot, ws)
        if best is None or key < best[0]:
            best = (key, pmf, mu, var, mu3, med)
_, pmf, mu, var, mu3, med = best
out["discrete_counter"] = {"pmf": {str(v): p for v, p in pmf.items()}, "mean": mu, "median": med,
                           "mu3": mu3, "skew": float(mu3) / float(var) ** 1.5,
                           "mode": max(pmf, key=lambda v: pmf[v])}
chk("discrete_counter", mu3 > 0 and mu < med)

np.savez_compressed(f"{DATA}/weibull_scan.npz", k=np.linspace(2.5, 4.5, 201),
                    skew=np.array([float(stats.weibull_min(kk).stats(moments="s")) for kk in np.linspace(2.5, 4.5, 201)]),
                    mean_minus_median=np.array([special.gamma(1 + 1 / kk) - math.log(2) ** (1 / kk)
                                                for kk in np.linspace(2.5, 4.5, 201)]))

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
for r in inc:
    print(r)
print(out["mode_estimation"])
print(out["bimodal"])
for r in pr:
    print(r)
print(out["weibull"])
print(out["discrete_counter"])
save("skew_mode", out)
