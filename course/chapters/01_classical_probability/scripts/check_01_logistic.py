"""check_01_logistic.py — частотный подход на детерминированном хаосе.

Логистическое отображение x_{n+1} = 4 x_n (1 - x_n) на [0,1].
Инвариантная мера — арксинус-распределение:
    ρ(x) = 1 / (π sqrt(x(1-x))),   μ([a,b]) = (2/π)(arcsin√b - arcsin√a).

Проверяется:
  * частота попаданий орбиты (N = 10^7) в интервалы A1=[0,0.1], A2=[0.4,0.6],
    A3=[0.9,1] сходится к μ(A);
  * ансамблевое среднее (10^6 начальных точек из μ) сохраняет μ(A) по шагам
    (инвариантность), а ансамбль из равномерного начального распределения
    сходится к μ(A) за несколько шагов;
  * нетипичные начальные условия: неподвижная точка x*=3/4 (и x0=1/4)
    дают частоту 0 для A1 — частотное «определение» зависит от траектории;
  * символьная динамика s_n = 1{x_n >= 1/2}: частоты блоков длины 1..3
    близки к 2^{-L}; формула умножения P(s1=1,s2=1)=P(s1=1)P(s2=1|s1=1);
  * KS-статистика прорежённой орбиты против арксинус-CDF (ориентировочно:
    наблюдения орбиты зависимы).
"""
import os

import numpy as np
from scipy import stats

from common import DATA, rng, save

R = rng(5)
out = {}


def mu(a, b):
    return (2 / np.pi) * (np.arcsin(np.sqrt(b)) - np.arcsin(np.sqrt(a)))


INTERVALS = {"A1": (0.0, 0.1), "A2": (0.4, 0.6), "A3": (0.9, 1.0)}


def orbit(x0, n, burn=1000):
    x = float(x0)
    for _ in range(burn):
        x = 4.0 * x * (1.0 - x)
    xs = np.empty(n)
    for i in range(n):
        x = 4.0 * x * (1.0 - x)
        xs[i] = x
    return xs


N = 10**7
x0 = float(R.uniform(0.01, 0.99))
xs = orbit(x0, N)
checkpoints = [10**k for k in range(2, 8)]
freq = {}
for name, (a, b) in INTERVALS.items():
    inA = (xs >= a) & (xs <= b)
    cs = np.cumsum(inA)
    freq[name] = {"mu": float(mu(a, b)),
                  "freq_at": {n: float(cs[n - 1] / n) for n in checkpoints},
                  "abs_err_final": float(abs(cs[-1] / N - mu(a, b)))}
out["time_average"] = {"x0": x0, "N": N, "intervals": freq,
                       "hit_zero": bool(np.any(xs == 0.0)),
                       "min": float(xs.min()), "max": float(xs.max())}

# траектория частоты для рисунка
idx = np.unique(np.round(np.logspace(1, 7, 300)).astype(int))
a, b = INTERVALS["A1"]
freq_curve = np.cumsum((xs >= a) & (xs <= b))[idx - 1] / idx

# KS (прорежённая орбита, каждые 100 шагов -> 10^5 точек)
thin = xs[::100]
ks = stats.kstest(thin, stats.arcsine.cdf)
out["ks_thinned"] = {"n": int(len(thin)), "D": float(ks.statistic), "pvalue": float(ks.pvalue)}
# моменты: E x = 1/2, Var x = 1/8 для арксинус-распределения
out["moments"] = {"mean": float(xs.mean()), "var": float(xs.var()), "mean_theory": 0.5, "var_theory": 0.125}
# автокорреляция x_n на лагах 1..5 (для арксинус-меры и r=4 она равна 0)
xc = xs[:10**6] - xs[:10**6].mean()
out["acf_lags_1_5"] = [float(np.dot(xc[:-k], xc[k:]) / np.dot(xc, xc)) for k in range(1, 6)]

# ---------- ансамбль ----------------------------------------------------
M = 10**6
u = R.random(M)
X = np.sin(np.pi * u / 2) ** 2          # выборка из арксинус-меры
Y = R.random(M)                          # равномерное начальное распределение
ens_inv, ens_unif = {k: [] for k in INTERVALS}, {k: [] for k in INTERVALS}
for t in range(0, 21):
    for name, (a, b) in INTERVALS.items():
        ens_inv[name].append(float(np.mean((X >= a) & (X <= b))))
        ens_unif[name].append(float(np.mean((Y >= a) & (Y <= b))))
    X = 4 * X * (1 - X)
    Y = 4 * Y * (1 - Y)
out["ensemble"] = {
    "M": M,
    "invariant_start": ens_inv,
    "uniform_start": ens_unif,
    "max_dev_invariant_A1": float(max(abs(v - mu(0, 0.1)) for v in ens_inv["A1"])),
    "uniform_t0_A1": ens_unif["A1"][0],
    "uniform_t10_A1": ens_unif["A1"][10],
    "se_binomial_A1": float(np.sqrt(mu(0, 0.1) * (1 - mu(0, 0.1)) / M)),
}

# ---------- нетипичные начальные точки -----------------------------------
fixed = {}
for x0_bad in (0.75, 0.25, 0.0):
    o = orbit(x0_bad, 10**5, burn=0)
    fixed[str(x0_bad)] = {"freq_A1": float(np.mean((o >= 0) & (o <= 0.1))),
                          "unique_values": int(len(np.unique(o)))}
out["atypical"] = fixed

# ---------- символьная динамика -----------------------------------------
s = (xs >= 0.5).astype(np.int8)
blocks = {}
for L in (1, 2, 3):
    codes = np.zeros(N - L + 1, dtype=np.int64)
    for j in range(L):
        codes = codes * 2 + s[j:N - L + 1 + j]
    cnt = np.bincount(codes, minlength=2**L) / (N - L + 1)
    blocks[L] = {"freqs": cnt.tolist(), "max_abs_dev": float(np.max(np.abs(cnt - 2.0**-L)))}
p1 = float(s.mean())
p11 = float(np.mean((s[:-1] == 1) & (s[1:] == 1)))
p_cond = p11 / float(np.mean(s[:-1] == 1))
out["symbolic"] = {"blocks": blocks, "P_s1": p1, "P_11": p11, "P_s2_given_s1": p_cond,
                   "product_rule": p1 * p_cond}

np.savez_compressed(os.path.join(DATA, "logistic_samples.npz"),
                    orbit_head=xs[:300], thin=thin, idx=idx, freq_curve=freq_curve,
                    mu_A1=mu(0, 0.1), ens_inv_A1=np.array(ens_inv["A1"]),
                    ens_unif_A1=np.array(ens_unif["A1"]))

print({k: v for k, v in out.items() if k != "ensemble"})
print("ensemble A1 inv:", out["ensemble"]["invariant_start"]["A1"][:5])
print("ensemble A1 unif:", out["ensemble"]["uniform_start"]["A1"][:12])
save("logistic", out)
