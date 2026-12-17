"""check_08_chaos.py — пример 8.4: ЦПТ для показателя Ляпунова на конечном времени.

λ_n = (1/n) Σ_{t<n} ln|f'(x_t)|, x_0 из инвариантной меры.

  (A) Косая палатка T_p(x) = x/p (x < p), (x − p)/(1 − p) (x ≥ p), p = 0.3; инвариантная мера — Лебегова.
      Утв. 8.11: символы s_t = 1{x_t ≥ p} независимы, P(s_t = 1) = 1 − p, поэтому
      n λ_n = N_0 ln(1/p) + N_1 ln(1/q), N_1 ~ Bin(n, q): λ = H(p) (энтропия), Var(√n λ_n) = pq ln²(q/p).
      * точное расстояние Колмогорова √n(λ_n − λ)/σ_λ до N(0,1);
      * итерация в double (M = 10⁴ орбит, n = 1000): N_1 против Bin(n, q) (χ²), пары символов (независимость),
        покрытие интервала λ_n ± 1.96 σ̂/√n с σ̂ по одной орбите.
  (B) Логистическое f(x) = 4x(1 − x): точные орбиты (сопряжение с удвоением, как в гл. 7).
      Th. 8.12: n(λ_n − ln 2) = ln|sin 2πθ_n| − ln|sin 2πθ_0| (телескопическая сумма) →
      L' − L, L, L' независимы ~ ln|sin 2πU|; E L = −ln 2, Var L = π²/12.
      * проверка тождества на каждой орбите; sd(λ_n) ~ 1/n (а не 1/√n);
      * KS n(λ_n − ln 2) против L' − L; сверка E L, Var L квадратурой;
      * итерация в double: как ведёт себя sd(λ_n).
"""
import math

import numpy as np
from scipy import integrate, special, stats

from common import DATA, mc_check, rng, save

R = rng(8)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ===================== (A) косая палатка ================================================================
P = 0.3
Q = 1 - P
LAM_T = -P * math.log(P) - Q * math.log(Q)
SIG_T = math.sqrt(P * Q) * abs(math.log(Q / P))
out["tent"] = {"p": P, "lam": LAM_T, "sigma": SIG_T, "sigma2": SIG_T**2}

# точное D_n: λ_n affine в N_1; √n(λ_n − λ)/σ = (N_1 − nq)/√(npq) · sign
kolm = []
for n in (10, 100, 1000, 10**4):
    k = np.arange(n + 1)
    x = (k - n * Q) / math.sqrt(n * P * Q)
    F = stats.binom.cdf(k, n, Q)
    Fm = F - stats.binom.pmf(k, n, Q)
    G = special.ndtr(x)
    kolm.append({"n": n, "kolm": float(max(np.abs(F - G).max(), np.abs(Fm - G).max()))})
out["tent"]["kolm_exact"] = kolm


def tent_orbits(M, n):
    x = R.random(M)
    lsum = np.zeros(M)
    ones = np.zeros(M, dtype=np.int64)
    pairs = np.zeros((2, 2), dtype=np.int64)
    s_prev = None
    lp, lq = math.log(1 / P), math.log(1 / Q)
    ls = np.empty((M, n))
    for t in range(n):
        s = x >= P
        ls[:, t] = np.where(s, lq, lp)
        ones += s
        if s_prev is not None:
            for a in (0, 1):
                for b in (0, 1):
                    pairs[a, b] += int(((s_prev == a) & (s == b)).sum())
        s_prev = s
        x = np.where(s, (x - P) / Q, x / P)
    return ls, ones, pairs, x


M, n = 10**4, 1000
ls, ones, pairs, xlast = tent_orbits(M, n)
lam_n = ls.mean(axis=1)
# N_1 против Bin(n, q): χ² по ячейкам с ожидаемым ≥ 5
kk = np.arange(n + 1)
pm = stats.binom.pmf(kk, n, Q)
obs = np.bincount(ones, minlength=n + 1)
lo = int(np.argmax(pm * M >= 5))
hi = int(len(pm) - np.argmax(pm[::-1] * M >= 5) - 1)
o = np.concatenate([[obs[:lo].sum()], obs[lo:hi + 1], [obs[hi + 1:].sum()]])
e = np.concatenate([[pm[:lo].sum()], pm[lo:hi + 1], [pm[hi + 1:].sum()]]) * M
chi = float(((o - e) ** 2 / e).sum())
out["tent"]["float_N1_chi2_p"] = float(stats.chi2.sf(chi, len(o) - 1))
# независимость соседних символов: таблица 2×2
tot = pairs.sum()
exp_pairs = np.outer([P, Q], [P, Q]) * tot
chi2_pairs = float(((pairs - exp_pairs) ** 2 / exp_pairs).sum())
out["tent"]["pairs_p11"] = float(pairs[1, 1] / tot)
out["tent"]["pairs_p11_theory"] = Q * Q
out["tent"]["pairs_chi2_p"] = float(stats.chi2.sf(chi2_pairs, 3))
out["tent"]["float_x_last_ks"] = float(stats.kstest(xlast, "uniform").pvalue)
out["tent"]["float_lam_mean_mc"] = float(lam_n.mean())
out["tent"]["float_lam_mean_mc_se"] = float(lam_n.std(ddof=1) / math.sqrt(M))
out["tent"]["float_lam_mean_formula"] = LAM_T
out["tent"]["float_nvar"] = float(n * lam_n.var(ddof=1))
# покрытие CI по одной орбите
sig_hat = ls.std(axis=1, ddof=1)
cov = int((np.abs(lam_n - LAM_T) <= 1.959963984540054 * sig_hat / math.sqrt(n)).sum())
out["tent"]["ci_coverage"] = mc_check(cov, M, 0.95)
# данные для рис.: √n(λ_n − λ)/σ
tent_z = math.sqrt(n) * (lam_n - LAM_T) / SIG_T
# sd(λ_n) при разных n (точная формула σ/√n)
out["tent"]["sd_rows"] = [{"n": m, "sd": SIG_T / math.sqrt(m)} for m in (10, 100, 1000, 10**4)]
print(out["tent"])

# ===================== (B) логистическое отображение ===================================================
MASK = (1 << 53) - 1


def exact_init(M):
    return R.integers(0, 1 << 53, M, dtype=np.int64)


def exact_step(k):
    return ((k << 1) & MASK) | R.integers(0, 2, k.size, dtype=np.int64)


def theta(k):
    return k.astype(np.float64) * 2.0**-53


Lfun = lambda th: np.log(np.abs(np.sin(2 * np.pi * th)))
EL, _ = integrate.quad(lambda u: math.log(abs(math.sin(2 * math.pi * u))), 0, 1, points=[0.25, 0.5, 0.75], limit=400)
EL2, _ = integrate.quad(lambda u: math.log(abs(math.sin(2 * math.pi * u))) ** 2, 0, 1, points=[0.25, 0.5, 0.75],
                        limit=400)
VL = EL2 - EL**2
chk("EL", abs(EL + math.log(2)) < 1e-8)
chk("VL", abs(VL - math.pi**2 / 12) < 1e-8)
out["logistic"] = {"EL": EL, "VL": VL, "VL_formula": math.pi**2 / 12, "var_limit": math.pi**2 / 6,
                   "sd_limit": math.sqrt(math.pi**2 / 6)}

# Cov(L(θ), L(2^m θ)) = 2^{−m} π²/12 (ряд Фурье + Парсеваль) → n² Var λ_n = (π²/6)(1 − 2^{−n}) точно
cov_rows = []
for m in (1, 2, 3, 4):
    K = 2 ** (m + 1)
    g = lambda u, m=m: math.log(abs(math.sin(2 * math.pi * u))) * math.log(abs(math.sin(2 * math.pi * 2**m * u)))
    I = sum(integrate.quad(g, j / K, (j + 1) / K, limit=200)[0] for j in range(K))
    cov = I - EL**2
    cov_rows.append({"m": m, "cov_quad": cov, "cov_formula": math.pi**2 / 12 / 2**m})
    chk("cov_L", abs(cov - math.pi**2 / 12 / 2**m) < 1e-7)
out["logistic"]["cov_rows"] = cov_rows

MLOG = 10**5
rows = []
store = {}
k = exact_init(MLOG)
k0 = k.copy()
lsum = np.zeros(MLOG)
t = 0
max_id_err = 0.0
for n_target in (10, 100, 1000):
    while t < n_target:
        x = np.sin(np.pi * theta(k)) ** 2
        lsum += np.log(np.abs(4 * (1 - 2 * x)))
        k = exact_step(k)
        t += 1
    dev = lsum - n_target * math.log(2)               # n(λ_n − ln 2)
    tele = Lfun(theta(k)) - Lfun(theta(k0))
    good = (np.abs(np.sin(2 * np.pi * theta(k))) > 1e-6) & (np.abs(np.sin(2 * np.pi * theta(k0))) > 1e-6)
    err = float(np.abs(dev - tele)[good].max())
    max_id_err = max(max_id_err, err)
    rows.append({"n": n_target, "sd_lam": float((dev / n_target).std(ddof=1)), "n_sd_lam": float(dev.std(ddof=1)),
                 "sqrt_n_sd_lam": float(dev.std(ddof=1) / math.sqrt(n_target)), "id_max_err": err,
                 "mean_dev_mc": float(dev.mean()), "mean_dev_mc_se": float(dev.std(ddof=1) / math.sqrt(MLOG)),
                 "mean_dev_formula": 0.0})
    store[n_target] = dev.copy()
chk("telescoping", max_id_err < 1e-6)
# L' − L из независимых равномерных
ref = Lfun(R.random(MLOG)) - Lfun(R.random(MLOG))
out["logistic"]["ks_dev_vs_ref_n1000"] = float(stats.ks_2samp(store[1000], ref).pvalue)
out["logistic"]["ks_dev_vs_ref_n10"] = float(stats.ks_2samp(store[10], ref).pvalue)
out["logistic"]["exact_rows"] = rows
out["logistic"]["id_max_err"] = max_id_err
out["logistic"]["M"] = MLOG
# P(|λ_n − ln 2| > 0.01) при n = 1000: логистика против палатки с той же «шириной» не сравнимы,
# поэтому квантиль 0.95 |λ_n − ln 2|
out["logistic"]["q95_abs_dev_lam_n1000"] = float(np.quantile(np.abs(store[1000]) / 1000, 0.95))
out["tent"]["q95_abs_dev_lam_n1000"] = float(np.quantile(np.abs(lam_n - LAM_T), 0.95))
print(rows)

# итерация в double
MF = 10**4
fl = []
x = np.sin(np.pi * R.random(MF)) ** 2
lsum = np.zeros(MF)
t = 0
for n_target in (10, 100, 1000, 10**4):
    while t < n_target:
        lsum += np.log(np.abs(4 * (1 - 2 * x)))
        x = 4 * x * (1 - x)
        t += 1
    dev = lsum - n_target * math.log(2)
    dead = x == 0.0                     # орбита в double упала в неподвижную точку 0 (через x = 1)
    fl.append({"n": n_target, "n_sd_lam": float(dev.std(ddof=1)), "sqrt_n_sd_lam": float(dev.std(ddof=1) / math.sqrt(n_target)),
               "ks_vs_ref": float(stats.ks_2samp(dev, ref).pvalue), "n_dead": int(dead.sum()),
               "n_sd_lam_alive": float(dev[~dead].std(ddof=1)) if (~dead).sum() > 1 else None})
out["logistic"]["float_rows"] = fl
print(fl)

np.savez_compressed(f"{DATA}/chaos_lyap.npz", tent_z=tent_z, log_dev=store[1000][:20000], log_dev10=store[10][:20000],
                    ref=ref[:20000])

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
save("chaos", out)
