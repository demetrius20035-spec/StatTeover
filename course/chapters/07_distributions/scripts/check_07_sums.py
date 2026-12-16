"""check_07_sums.py — замкнутость относительно сумм, пуассоновский поток, отсутствие памяти.

Th. 7.3  (a) Bin(n,p) + Bin(m,p) = Bin(n+m,p): свёртка точно (Fraction);
         (b) Pois(λ1) + Pois(λ2) = Pois(λ1+λ2): свёртка до 1e-12;
         (c) N + N: свёртка плотностей численным интегралом + выборка (KS);
         (d) сумма n независимых Exp(λ) — Gamma(n, λ): свёртка численно + KS.
Th. 7.6  min независимых экспонент: Exp(Σλ), P(argmin = i) = λ_i/Σλ.
Th. 7.7  P(S_n ≤ t) = P(Pois(λt) ≥ n) (тождество Gamma–Пуассон) на сетке;
         моделирование потока: N(t) ~ Pois(λt), приращения независимы.
Th. 7.5  отсутствие памяти: экспонента и геометрическое распределение (точно);
         средняя остаточная жизнь E[X − s | X > s] для Exp, Weibull(2), Weibull(0.5), U(0,2).
Пример  некоррелированные нормальные величины X и SX, сумма которых не нормальна.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, stats

from common import mc_check, rng, save

R = rng(2)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- (a) биномиальные, точно --------------------------------------------------------------
def bpmf(n, p):
    return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


for n in range(0, 9):
    for m in range(0, 9):
        for p in (Fr(3, 10), Fr(1, 2)):
            A, B = bpmf(n, p), bpmf(m, p)
            conv = [sum(A[i] * B[k - i] for i in range(max(0, k - m), min(n, k) + 1)) for k in range(n + m + 1)]
            chk("binom_conv_exact", conv == bpmf(n + m, p))

# ---------- (b) пуассоновские -----------------------------------------------------------------------
maxerr = 0.0
for l1, l2 in [(0.3, 0.7), (1.0, 2.5), (3.5, 6.0), (10.0, 20.0)]:
    K = 80
    p1 = stats.poisson.pmf(np.arange(K), l1)
    p2 = stats.poisson.pmf(np.arange(K), l2)
    conv = np.convolve(p1, p2)[:K]
    target = stats.poisson.pmf(np.arange(K), l1 + l2)
    mask = target > 1e-300
    err = float(np.max(np.abs(conv[mask] - target[mask]) / target[mask]))
    maxerr = max(maxerr, err)
    chk("poisson_conv", err < 1e-12)
out["poisson_conv_max_rel_err"] = maxerr

# ---------- (c) нормальные: свёртка плотностей ---------------------------------------------------
norm_err = 0.0
for (m1, s1, m2, s2) in [(0, 1, 0, 1), (1, 2, -3, 0.5), (10, 3, 5, 4)]:
    for z in np.linspace(m1 + m2 - 4 * math.hypot(s1, s2), m1 + m2 + 4 * math.hypot(s1, s2), 9):
        val, _ = integrate.quad(lambda x: stats.norm.pdf(x, m1, s1) * stats.norm.pdf(z - x, m2, s2),
                                -np.inf, np.inf, epsabs=0, epsrel=1e-12)
        target = stats.norm.pdf(z, m1 + m2, math.hypot(s1, s2))
        e = abs(val - target) / target
        norm_err = max(norm_err, e)
        chk("normal_conv", e < 1e-8)
x = R.normal(1, 2, 10**5) + R.normal(-3, 0.5, 10**5)
ks = stats.kstest(x, stats.norm(-2, math.hypot(2, 0.5)).cdf)
out["normal_conv"] = {"max_rel_err": norm_err, "ks_p": float(ks.pvalue)}

# ---------- (d) сумма экспонент = Gamma ------------------------------------------------------------
gam_err = 0.0
lam = 2.0
for n in (2, 3, 5):
    # f_n = f_{n-1} * f_1 в точках сетки (численная свёртка через quad)
    for t in (0.3, 1.0, 2.5, 4.0):
        val, _ = integrate.quad(lambda s: stats.gamma.pdf(s, n - 1, scale=1 / lam) * lam * math.exp(-lam * (t - s)),
                                0, t, epsabs=0, epsrel=1e-12)
        target = stats.gamma.pdf(t, n, scale=1 / lam)
        e = abs(val - target) / target
        gam_err = max(gam_err, e)
        chk("gamma_conv", e < 1e-9)
gam_ks = {}
for n in (2, 5, 10):
    s = R.exponential(1 / lam, (10**5, n)).sum(axis=1)
    gam_ks[str(n)] = float(stats.kstest(s, stats.gamma(n, scale=1 / lam).cdf).pvalue)
out["gamma_sum"] = {"max_rel_err": gam_err, "ks_p": gam_ks, "lam": lam}

# ---------- Th. 7.7: тождество Gamma–Пуассон -------------------------------------------------------
idmax = 0.0
for n in range(1, 31):
    for t in np.linspace(0.01, 40, 200):
        lhs = stats.gamma.cdf(t, n, scale=1.0)       # λ = 1 без ограничения общности (λt)
        rhs = stats.poisson.sf(n - 1, t)
        idmax = max(idmax, abs(lhs - rhs))
        chk("gamma_poisson_identity", abs(lhs - rhs) < 1e-12)
out["gamma_poisson_identity_max_err"] = idmax

# ---------- моделирование пуассоновского потока --------------------------------------------------
lam_pp, T1, T = 2.0, 1.0, 3.0
reps = 10**5
gaps = R.exponential(1 / lam_pp, (reps, 40))      # 40 интервалов хватает: P(N(3) ≥ 40) ~ 1e-17
arr = np.cumsum(gaps, axis=1)
chk("pp_enough_gaps", bool((arr[:, -1] > T).all()))
N1 = (arr <= T1).sum(axis=1)
N3 = (arr <= T).sum(axis=1)
inc = N3 - N1


def chi2_pois(xs, mu_):
    lo, hi = 0, int(xs.max())
    obs = np.bincount(xs, minlength=hi + 1).astype(float)
    exp_ = stats.poisson.pmf(np.arange(hi + 1), mu_) * len(xs)
    exp_[-1] += stats.poisson.sf(hi, mu_) * len(xs)
    # пул до ожидаемых ≥ 5 справа
    while exp_[-1] < 5:
        exp_[-2] += exp_[-1]
        obs[-2] += obs[-1]
        exp_, obs = exp_[:-1], obs[:-1]
    return float(stats.chisquare(obs, exp_).pvalue)


pp = {"lam": lam_pp, "t": T, "reps": reps,
      "N3_mean": float(N3.mean()), "N3_var": float(N3.var(ddof=1)),
      "N3_chi2_p": chi2_pois(N3, lam_pp * T),
      "inc_chi2_p": chi2_pois(inc, lam_pp * (T - T1)),
      "corr_N1_inc": float(np.corrcoef(N1, inc)[0, 1]),
      "both_zero": mc_check(int(((N1 == 0) & (inc == 0)).sum()), reps, math.exp(-lam_pp * T))}
pp["corr_z"] = pp["corr_N1_inc"] * math.sqrt(reps)
out["poisson_process"] = pp
print(pp)

# ---------- Th. 7.6: минимум экспонент -------------------------------------------------------------
lams = np.array([0.5, 1.0, 2.5])
X = R.exponential(1 / lams, (10**5, 3))
mn = X.min(axis=1)
am = X.argmin(axis=1)
out["min_exp"] = {"lams": lams.tolist(), "ks_p": float(stats.kstest(mn, stats.expon(scale=1 / lams.sum()).cdf).pvalue),
                  "argmin": [mc_check(int((am == i).sum()), len(am), float(lams[i] / lams.sum())) for i in range(3)]}

# ---------- отсутствие памяти ------------------------------------------------------------------------
# геометрическое на {1,2,...}: P(X > k) = (1−p)^k, точно
for p in (Fr(1, 6), Fr(1, 2), Fr(2, 7)):
    for s in range(0, 8):
        for t in range(0, 8):
            chk("geometric_memoryless", (1 - p) ** (s + t) / (1 - p) ** s == (1 - p) ** t)
# экспонента: MC P(X > s + t | X > s) = P(X > t)
x = R.exponential(1.0, 10**6)
cond = x[x > 1.0]
out["exp_memoryless_mc"] = mc_check(int((cond > 2.0).sum()), len(cond), math.exp(-1.0))

# средняя остаточная жизнь (все распределения со средним 1)
dists = {
    "Exp(1)": stats.expon(),
    "Weibull(2)": stats.weibull_min(2, scale=1 / math.gamma(1.5)),
    "Weibull(0.5)": stats.weibull_min(0.5, scale=1 / math.gamma(3.0)),
    "U(0,2)": stats.uniform(0, 2),
}
mrl = []
for name, d in dists.items():
    row = {"name": name, "mean": float(d.mean())}
    for s in (0.0, 0.5, 1.0, 1.5):
        sf = d.sf(s)
        hi = d.support()[1]
        if sf <= 0:
            row[str(s)] = None
            continue
        val, _ = integrate.quad(lambda t: d.sf(t), s, hi, epsabs=1e-13, epsrel=1e-11, limit=200)
        row[str(s)] = val / sf                        # E[X − s | X > s] = ∫_s^∞ P(X > t) dt / P(X > s)
        row["P_more1_" + str(s)] = float(d.sf(s + 1) / sf)
    mrl.append(row)
    print(row)
chk("exp_mrl_const", all(abs(mrl[0][str(s)] - 1) < 1e-9 for s in (0.0, 0.5, 1.0, 1.5)))
chk("mrl_at_0_is_mean", all(abs(r["0.0"] - r["mean"]) < 1e-8 for r in mrl))
out["mrl"] = mrl

# ---------- некоррелированные нормальные, не совместно нормальные -------------------------------
n = 10**6
X = R.standard_normal(n)
S = R.choice([-1.0, 1.0], n)
Y = S * X
corr = float(np.corrcoef(X, Y)[0, 1])
out["sx_example"] = {"ks_p_Y": float(stats.kstest(Y, stats.norm.cdf).pvalue), "corr": corr,
                     "corr_z": corr * math.sqrt(n),
                     "sum_zero": mc_check(int(((X + Y) == 0).sum()), n, 0.5)}
print(out["sx_example"])

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
save("sums", out)
