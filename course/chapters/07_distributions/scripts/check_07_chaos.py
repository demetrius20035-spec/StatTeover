"""check_07_chaos.py — нормальное, экспоненциальное и пуассоновское в хаосе.

Логистическое отображение f(x) = 4x(1 − x) со стартом из инвариантной меры (арксинус);
орбиты — точные, через сопряжение с удвоением θ → 2θ mod 1 (см. exact_step).
1) Утв. 7.13: Cov(x_0, x_k) = 0 при всех k ≥ 1 (интеграл в переменной y, x = sin²(πy/2));
   для g(x) = x²: Var g = 17/128, Cov(g_0, g_1) = −1/32, Cov(g_0, g_k) = 0 при k ≥ 2,
   отсюда σ²_GK = 9/128 (а не 17/128). Выборочные автокорреляции по орбите 10^7.
2) ЦПТ для сумм Биркгофа: 10^5 орбит длины 1000; (Σx − n/2)/√(n/8) против N(0,1);
   (Σx² − 3n/8)/√(9n/128) против N(0,1) и «наивная» нормировка √(17n/128).
3) Редкие события: время попадания τ в отрезок A длины ε; τ·μ(A) ≈ Exp(1) для a = 0.3
   и ≈ Exp(θ = 1/2) около неподвижной точки 3/4; числа посещений в окнах — Пуассон
   и сложный Пуассон (индекс дисперсии ≈ 3).
"""
import math

import numpy as np
from scipy import integrate, stats

from common import DATA, rng, save

R = rng(7)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


F = lambda x: 2 / math.pi * math.asin(math.sqrt(x))       # CDF арксинуса


def tent_k(y, k):
    for _ in range(k):
        y = 1 - abs(1 - 2 * y)
    return y


X = lambda y: math.sin(math.pi * y / 2) ** 2

# Точные орбиты. f сопряжено с удвоением: x = sin²(πθ), θ → 2θ mod 1. Храним θ = k·2^{-53}
# (k < 2^53 — целое): удвоение — сдвиг k влево, новый младший бит — случайный. Арифметика
# целочисленная и точная, поэтому ошибки округления не размножаются хаосом (в отличие от
# итерации x → 4x(1 − x) в double). θ_t равномерно на сетке 2^{-53}, x_t ~ арксинус.
MASK = (1 << 53) - 1


def exact_init(M):
    return R.integers(0, 1 << 53, M, dtype=np.int64)


def exact_step(k):
    return ((k << 1) & MASK) | R.integers(0, 2, k.size, dtype=np.int64)


def exact_x(k):
    return np.sin(np.pi * (k.astype(np.float64) * 2.0**-53)) ** 2

# ---------- 1) ковариации точно (интегралы по y ∈ [0,1], T^k кусочно-линейно) ---------------------------
cov_x, cov_g = [], []
for k in range(1, 9):
    pts = [j / 2**k for j in range(1, 2**k)]
    Exx, _ = integrate.quad(lambda y: X(y) * X(tent_k(y, k)), 0, 1, points=pts[:200], limit=2000, epsabs=1e-14)
    Egg, _ = integrate.quad(lambda y: X(y) ** 2 * X(tent_k(y, k)) ** 2, 0, 1, points=pts[:200], limit=2000, epsabs=1e-14)
    cx = Exx - 0.25
    cg = Egg - (3 / 8) ** 2
    cov_x.append(cx)
    cov_g.append(cg)
    chk("cov_x_zero", abs(cx) < 1e-10)
    chk("cov_g_formula", abs(cg - (-1 / 32 if k == 1 else 0.0)) < 1e-10)
Ex2, _ = integrate.quad(lambda y: X(y) ** 2, 0, 1)
Ex4, _ = integrate.quad(lambda y: X(y) ** 4, 0, 1)
chk("moments", abs(Ex2 - 3 / 8) < 1e-13 and abs(Ex4 - 35 / 128) < 1e-13)
out["cov_exact"] = {"cov_x": cov_x, "cov_g": cov_g, "var_x": Ex2 - 0.25, "var_g": Ex4 - (3 / 8) ** 2,
                    "sigma2_gk_g": (Ex4 - 9 / 64) + 2 * cov_g[0], "sigma2_gk_g_formula": 9 / 128,
                    "var_g_formula": 17 / 128}

# орбита 10^7: выборочные автокорреляции
# κ2, κ3 сумм S_n = Σ_{t<n} (x_t − 1/2) точно: S_n — тригонометрический многочлен от θ,
# правило средних точек на сетке 2^20 точно для частот < 2^20
th = (np.arange(2**20) + 0.5) / 2**20
k3 = []
for n_ in range(1, 13):
    S = sum(np.sin(np.pi * ((2**t * th) % 1)) ** 2 for t in range(n_)) - n_ / 2
    m2, m3 = float((S**2).mean()), float((S**3).mean())
    chk("kappa_exact", abs(m2 - n_ / 8) < 1e-12 and abs(m3 + 3 * (n_ - 1) / 32) < 1e-12)
    k3.append({"n": n_, "k2": m2, "k3": m3})
out["kappa_exact"] = k3

# 1000 орбит длины 10^4 (всего 10^7 точек), векторизовано по стартам
M, L = 1000, 10**4
kk = exact_init(M)
orb = np.empty((L, M))
for t in range(L):
    orb[t] = exact_x(kk)
    kk = exact_step(kk)
acf_x, acf_g = [], []
for k in range(1, 6):
    a, b = orb[:-k] - 0.5, orb[k:] - 0.5
    acf_x.append(float((a * b).mean() / 0.125))
    g0, gk = orb[:-k] ** 2 - 3 / 8, orb[k:] ** 2 - 3 / 8
    acf_g.append(float((g0 * gk).mean() / (17 / 128)))
out["acf_orbit"] = {"M": M, "L": L, "acf_x": acf_x, "acf_g": acf_g, "acf_g1_formula": (-1 / 32) / (17 / 128)}
del orb

# ---------- 2) ЦПТ для сумм Биркгофа -----------------------------------------------------------------
Mc, n = 10**5, 1000
kk = exact_init(Mc)
S1 = np.zeros(Mc)
S2 = np.zeros(Mc)
for t in range(n):
    xs = exact_x(kk)
    S1 += xs
    S2 += xs * xs
    kk = exact_step(kk)
# для сравнения: те же суммы при итерации x → 4x(1 − x) в double
xf = np.sin(np.pi * R.uniform(size=Mc) / 2) ** 2
S1f = np.zeros(Mc)
for t in range(n):
    S1f += xf
    xf = 4 * xf * (1 - xf)
Z1f = (S1f - n / 2) / math.sqrt(n / 8)
Z1 = (S1 - n / 2) / math.sqrt(n / 8)
Z2 = (S2 - 3 * n / 8) / math.sqrt(9 * n / 128)
Z2_naive = (S2 - 3 * n / 8) / math.sqrt(17 * n / 128)
clt = {"M": Mc, "n": n,
       "Z1_var_mc": float(Z1.var(ddof=1)), "Z1_var_mc_se": float(Z1.var(ddof=1) * math.sqrt(2 / (Mc - 1))),
       "Z1_var_formula": 1.0, "Z1_ks_p": float(stats.kstest(Z1, stats.norm.cdf).pvalue),
       "Z1_skew_mc": float(stats.skew(Z1)), "Z1_skew_mc_se": math.sqrt(6 / Mc),
       # κ3(S_n) = −3(n − 1)/32 (тройки индексов {t, t, t+1}), σ² = n/8
       "Z1_skew_formula": -3 * (n - 1) / 32 / (n / 8) ** 1.5,
       "Z1_exkurt": float(stats.kurtosis(Z1)),
       "Z2_var_mc": float(Z2.var(ddof=1)), "Z2_var_mc_se": float(Z2.var(ddof=1) * math.sqrt(2 / (Mc - 1))),
       "Z2_var_formula": 1.0, "Z2_ks_p": float(stats.kstest(Z2, stats.norm.cdf).pvalue),
       "Z2_naive_var": float(Z2_naive.var(ddof=1)), "naive_ratio": 9 / 17,
       "Z2_naive_ks_p": float(stats.kstest(Z2_naive, stats.norm.cdf).pvalue),
       "Z2_naive_P_gt_196": float((np.abs(Z2_naive) > 1.96).mean()),
       "Z2_P_gt_196": float((np.abs(Z2) > 1.96).mean())}
# средние: E S1 = n/2 точно (стационарность)
clt["Z1_mean_mc"] = float(Z1.mean())
clt["Z1_mean_mc_se"] = float(Z1.std(ddof=1) / math.sqrt(Mc))
clt["Z1_mean_formula"] = 0.0
clt["float_iter"] = {"mean": float(Z1f.mean()), "mean_se": float(Z1f.std(ddof=1) / math.sqrt(Mc)),
                     "zscore_mean": float(Z1f.mean() / (Z1f.std(ddof=1) / math.sqrt(Mc))),
                     "var": float(Z1f.var(ddof=1)), "ks_p": float(stats.kstest(Z1f, stats.norm.cdf).pvalue)}
print(clt)
out["birkhoff_clt"] = clt
np.savez_compressed(f"{DATA}/chaos_clt.npz", Z1=Z1[:50000], Z2=Z2[:50000], Z2_naive=Z2_naive[:50000])

# ---------- 3) редкие события: время попадания ------------------------------------------------------
def hitting_times(lo, hi, M, max_steps):
    kk = exact_init(M)
    tau = np.full(M, -1, dtype=np.int64)
    active = np.arange(M)
    for t in range(max_steps):
        xs = exact_x(kk)
        inA = (xs >= lo) & (xs <= hi)
        if inA.any():
            tau[active[inA]] = t
            keep = ~inA
            active, kk = active[keep], kk[keep]
        if active.size == 0:
            break
        kk = exact_step(kk)
    return tau


hit = []
surv_curves = {}
for label, center, eps, theta in [("a=0.3, ε=0.01", 0.3 + 0.005, 0.01, 1.0),
                                  ("a=0.3, ε=0.001", 0.3 + 0.0005, 0.001, 1.0),
                                  ("около 3/4, ε=0.01", 0.75, 0.01, 0.5),
                                  ("около 3/4, ε=0.001", 0.75, 0.001, 0.5)]:
    lo, hi = center - eps / 2, center + eps / 2
    mu = F(hi) - F(lo)
    M = 20000
    tau = hitting_times(lo, hi, M, int(40 / (theta * mu)))
    done = tau >= 0
    s = tau[done] * mu
    row = {"label": label, "lo": lo, "hi": hi, "mu": mu, "theta": theta, "M": M,
           "censored": int((~done).sum()),
           "mean_scaled_mc": float(s.mean()), "mean_scaled_mc_se": float(s.std(ddof=1) / math.sqrt(len(s))),
           "mean_scaled_theory": 1 / theta,
           "ks_D": float(stats.kstest(s, stats.expon(scale=1 / theta).cdf).statistic),
           "P_gt_1": float((s > 1).mean()), "P_gt_1_theory": math.exp(-theta)}
    hit.append(row)
    tgrid = np.linspace(0, 6, 61)
    surv_curves[label] = np.array([(s > t).mean() for t in tgrid])
    print(row)
out["hitting"] = hit
np.savez_compressed(f"{DATA}/chaos_hitting.npz", t=np.linspace(0, 6, 61),
                    **{f"c{i}": v for i, v in enumerate(surv_curves.values())},
                    labels=np.array(list(surv_curves.keys())))

# ---------- числа посещений в окнах --------------------------------------------------------------------
Mw, Lw = 2000, 50000
kk = exact_init(Mw)
regions = {"a=0.3": (0.3, 0.301), "3/4": (0.7495, 0.7505)}
cnt = {k: np.zeros((Mw, 10), dtype=np.int64) for k in regions}
mus = {k: F(hi) - F(lo) for k, (lo, hi) in regions.items()}
win = {k: int(round(5 / mus[k])) for k in regions}       # ожидаемое число посещений в окне ≈ 5
for t in range(Lw):
    xs = exact_x(kk)
    for k, (lo, hi) in regions.items():
        w = t // win[k]
        if w < 10:
            cnt[k][:, w] += (xs >= lo) & (xs <= hi)
    kk = exact_step(kk)
counts = {}
for k in regions:
    c = cnt[k][:, : min(10, Lw // win[k])].ravel()
    counts[k] = {"window": win[k], "mean": float(c.mean()), "var": float(c.var(ddof=1)),
                 "dispersion": float(c.var(ddof=1) / c.mean()), "n_windows": int(c.size),
                 "P0": float((c == 0).mean())}
    if k == "a=0.3":
        lam = c.mean()
        hi_k = int(c.max())
        obs = np.bincount(c, minlength=hi_k + 1).astype(float)
        exp_ = stats.poisson.pmf(np.arange(hi_k + 1), lam) * c.size
        exp_[-1] += stats.poisson.sf(hi_k, lam) * c.size
        while exp_[-1] < 5:
            exp_[-2] += exp_[-1]
            obs[-2] += obs[-1]
            exp_, obs = exp_[:-1], obs[:-1]
        while exp_[0] < 5:
            exp_[1] += exp_[0]
            obs[1] += obs[0]
            exp_, obs = exp_[1:], obs[1:]
        counts[k]["chi2_p"] = float(stats.chisquare(obs, exp_, ddof=1).pvalue)
        counts[k]["P0_poisson"] = math.exp(-lam)
    else:
        counts[k]["dispersion_theory"] = 3.0          # кластеры ~ Geom(θ = 1/2): E K² / E K = (2 − θ)/θ
print(counts)
out["window_counts"] = counts

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
save("chaos", out)
