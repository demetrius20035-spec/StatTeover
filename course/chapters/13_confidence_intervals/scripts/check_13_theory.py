"""check_13_theory.py — теоремы главы 13 (раздел 13.4).

1. Центральные статистики (Th. 13.1, Лемма 13.2, Следствие 13.3): точное покрытие
   z-интервала с s вместо σ; Монте-Карло для t-интервала, χ²-интервала дисперсии и
   точного интервала для интенсивности экспоненциального закона.
2. Обращение функции распределения (Лемма 13.4, Th. 13.5): монотонность биномиальной CDF по p;
   неравенство P(F(T) <= u) <= u для дискретной T.
3. Условное покрытие (Утв. 13.11): пример Уэлча с двумя наблюдениями U(θ-1/2, θ+1/2).
4. Интервал для медианы и квантиля по порядковым статистикам (Th. 13.8):
   точная формула против Монте-Карло для разных законов.
5. Интервалы предсказания (Th. 13.9): нормальный и непараметрический.
6. Толерантные интервалы (Th. 13.10): закон Уилкса Beta(n-1, 2) и нормальный
   толерантный множитель (точное численное решение).
7. Одновременное покрытие (Th. 13.13): Бонферрони и Шидак.
8. Справочные числа: «перекрытие интервалов», объём выборки.
"""
import math
import warnings

import numpy as np
from scipy import integrate, optimize, stats

from common import mc_check, rng, save

warnings.filterwarnings("ignore", category=integrate.IntegrationWarning)

R = rng(1)
M = 20000
ALPHA = 0.05
Z = stats.norm.ppf(1 - ALPHA / 2)
out = {"M": M, "alpha": ALPHA, "z_crit": Z}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True


# ---------------------------------------------------------------- 1. pivots
piv = {"rows": []}
mu, sigma = 10.0, 2.0
for n in (5, 10, 30):
    X = R.normal(mu, sigma, (M, n))
    xb = X.mean(1)
    s = X.std(1, ddof=1)
    tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
    cov_t = np.abs(xb - mu) <= tq * s / math.sqrt(n)
    cov_zs = np.abs(xb - mu) <= Z * s / math.sqrt(n)
    cov_zk = np.abs(xb - mu) <= Z * sigma / math.sqrt(n)
    lo_v = (n - 1) * s**2 / stats.chi2.ppf(1 - ALPHA / 2, n - 1)
    hi_v = (n - 1) * s**2 / stats.chi2.ppf(ALPHA / 2, n - 1)
    cov_v = (lo_v <= sigma**2) & (sigma**2 <= hi_v)
    exact_zs = 2 * stats.t.cdf(Z, n - 1) - 1
    # Лемма 13.2: X̄ и s² независимы, (n-1)s²/σ² ~ χ²_{n-1}
    q = (n - 1) * s**2 / sigma**2
    corr = float(np.corrcoef(xb, s**2)[0, 1])
    row = {
        "n": n,
        "tq": tq,
        "cover_t": mc_check(int(cov_t.sum()), M, 1 - ALPHA),
        "cover_z_known": mc_check(int(cov_zk.sum()), M, 1 - ALPHA),
        "cover_z_s": mc_check(int(cov_zs.sum()), M, exact_zs),
        "exact_z_s": exact_zs,
        "cover_var": mc_check(int(cov_v.sum()), M, 1 - ALPHA),
        "t_to_zq_ratio": tq / Z,
        "corr_xbar_s2": corr,
        "corr_z": corr * math.sqrt(M),
        "chi2_ks_pvalue": float(stats.kstest(q, stats.chi2(n - 1).cdf).pvalue),
    }
    piv["rows"].append(row)
    chk(f"pivot_n{n}_corr", abs(row["corr_z"]) < 4)
    chk(f"pivot_n{n}_ks", row["chi2_ks_pvalue"] > 1e-3)
# точное покрытие z-интервала с s как функция n (для рисунка)
ns_curve = np.arange(2, 61)
piv["curve"] = {"n": ns_curve, "exact_z_s": 2 * stats.t.cdf(Z, ns_curve - 1) - 1,
                "t_over_z": stats.t.ppf(1 - ALPHA / 2, ns_curve - 1) / Z}
# экспоненциальный закон: 2λS ~ χ²_{2n}
lam, n = 0.5, 5
S = R.exponential(1 / lam, (M, n)).sum(1)
lo = stats.chi2.ppf(ALPHA / 2, 2 * n) / (2 * S)
hi = stats.chi2.ppf(1 - ALPHA / 2, 2 * n) / (2 * S)
lam_hat = n / S
wald_lo, wald_hi = lam_hat * (1 - Z / math.sqrt(n)), lam_hat * (1 + Z / math.sqrt(n))
piv["exp"] = {
    "lam": lam, "n": n,
    "cover_exact": mc_check(int(((lo <= lam) & (lam <= hi)).sum()), M, 1 - ALPHA),
    "cover_wald_mc": float(((wald_lo <= lam) & (lam <= wald_hi)).mean()),
    # точное покрытие Вальда: n(1-c) <= λS <= n(1+c), c = z/√n, λS ~ Gamma(n,1)
    "cover_wald_exact": float(stats.gamma.cdf(n * (1 + Z / math.sqrt(n)), n)
                              - stats.gamma.cdf(n * (1 - Z / math.sqrt(n)), n)),
}
# промахи по хвостам: λ ниже нижней границы (λS < n(1-c)) и выше верхней (λS > n(1+c))
piv["exp"]["wald_miss_lam_below_lower"] = float(stats.gamma.cdf(n * (1 - Z / math.sqrt(n)), n))
piv["exp"]["wald_miss_lam_above_upper"] = float(stats.gamma.sf(n * (1 + Z / math.sqrt(n)), n))
piv["exp"]["exact_miss_each"] = ALPHA / 2
piv["exp"]["cover_wald"] = mc_check(int(((wald_lo <= lam) & (lam <= wald_hi)).sum()), M,
                                    piv["exp"]["cover_wald_exact"])
out["pivots"] = piv

# ------------------------------------------------------- 2. CDF inversion
pg = np.linspace(0.001, 0.999, 999)
mono = True
for nb in (5, 20, 100):
    for x in range(nb):
        F = stats.binom.cdf(x, nb, pg)
        mono &= bool(np.all(np.diff(F) <= 1e-15))  # невозрастание (на краях F может быть 0 или 1)
chk("binom_cdf_decreasing_in_p", mono)
ug = np.linspace(0, 1, 2001)
worst = -1.0
for nb, p in ((20, 0.3), (7, 0.5), (50, 0.02)):
    xs = np.arange(nb + 1)
    F = stats.binom.cdf(xs, nb, p)
    pm = stats.binom.pmf(xs, nb, p)
    P = np.array([pm[F <= u + 1e-15].sum() for u in ug])
    worst = max(worst, float((P - ug).max()))
out["cdf_inversion"] = {"binom_cdf_monotone": mono, "max_P_minus_u": worst}
chk("P_F_le_u", worst <= 1e-12)

# --------------------------------------------------- 3. Welch conditional
U = R.uniform(-0.5, 0.5, (M, 2))  # θ = 0
mn, mx = U.min(1), U.max(1)
cov = (mn <= 0) & (0 <= mx)
r = mx - mn
edges = np.linspace(0, 0.5, 11)
bins = []
for a, b in zip(edges[:-1], edges[1:]):
    sel = (r >= a) & (r < b)
    exact = (b**2 - a**2) / ((1 - a) ** 2 - (1 - b) ** 2)
    bins.append({"a": a, "b": b, "count": int(sel.sum()), "exact": exact,
                 "check": mc_check(int(cov[sel].sum()), int(sel.sum()), exact)})
big = r >= 0.5
out["welch"] = {
    "cover": mc_check(int(cov.sum()), M, 0.5),
    "share_r_ge_half": mc_check(int(big.sum()), M, 0.25),
    "cover_given_r_ge_half": float(cov[big].mean()),
    "cover_given_r_lt_half_exact": 1 / 3,
    "cover_given_r_lt_half_mc": float(cov[~big].mean()),
    "bins": bins,
}
# P(cov & r<1/2) = 1/2 - 1/4 = 1/4; P(r<1/2) = 3/4 -> 1/3
out["welch"]["cover_given_r_lt_half"] = mc_check(int(cov[~big].sum()), int((~big).sum()), 1 / 3)
chk("welch_certain_when_r_ge_half", out["welch"]["cover_given_r_ge_half"] == 1.0)


# ------------------------------------------------ 4. order statistics CI
def median_ci_j(n, alpha=ALPHA):
    """наибольшее j с P(j <= B <= n-j) >= 1-alpha, B ~ Bin(n, 1/2)."""
    best = None
    for j in range(1, n // 2 + 1):
        c = stats.binom.cdf(n - j, n, 0.5) - stats.binom.cdf(j - 1, n, 0.5)
        if c >= 1 - alpha:
            best = (j, c)
    return best


ost = {"rows": []}
dists = {
    "normal": (lambda size: R.normal(0, 1, size), 0.0),
    "exponential": (lambda size: R.exponential(1, size), math.log(2)),
    "cauchy": (lambda size: R.standard_cauchy(size), 0.0),
}
for n in (10, 20, 50, 100):
    j, c = median_ci_j(n)
    row = {"n": n, "j": j, "k": n + 1 - j, "exact": c, "mc": {}}
    for dn, (gen, med) in dists.items():
        Xs = np.sort(gen((M, n)), axis=1)
        cv = (Xs[:, j - 1] <= med) & (med <= Xs[:, n - j])
        row["mc"][dn] = mc_check(int(cv.sum()), M, c)
    ost["rows"].append(row)
ns_med = np.arange(5, 101)
ost["curve"] = {"n": ns_med, "exact": [median_ci_j(int(n))[1] if median_ci_j(int(n)) else None
                                       for n in ns_med]}
# квантиль 0.9, n = 100: интервал [X_(j), X_(k)], коэффициент P(j <= B <= k-1), B~Bin(n, 0.9)
n, qq = 100, 0.9
best = None
for j in range(1, n + 1):
    for k in range(j + 1, n + 1):
        c = stats.binom.cdf(k - 1, n, qq) - stats.binom.cdf(j - 1, n, qq)
        if c >= 1 - ALPHA and (best is None or k - j < best[1] - best[0]
                               or (k - j == best[1] - best[0] and c > best[2])):
            best = (j, k, c)
j, k, c = best
Xs = np.sort(R.exponential(1, (M, n)), axis=1)
q_true = -math.log(1 - qq)
cv = (Xs[:, j - 1] <= q_true) & (q_true <= Xs[:, k - 1])
ost["q90"] = {"n": n, "q": qq, "j": j, "k": k, "exact": c, "mc": mc_check(int(cv.sum()), M, c)}
out["order_stat"] = ost

# ----------------------------------------------------- 5. prediction intervals
pred = {}
n = 10
X = R.normal(mu, sigma, (M, n + 1))
xb = X[:, :n].mean(1)
s = X[:, :n].std(1, ddof=1)
tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
newx = X[:, n]
pi_cov = np.abs(newx - xb) <= tq * s * math.sqrt(1 + 1 / n)
ci_as_pi = np.abs(newx - xb) <= tq * s / math.sqrt(n)
exact_ci_as_pi = 2 * stats.t.cdf(tq / math.sqrt(n + 1), n - 1) - 1
pred["normal"] = {
    "n": n,
    "cover_pi": mc_check(int(pi_cov.sum()), M, 1 - ALPHA),
    "cover_ci_as_pi": mc_check(int(ci_as_pi.sum()), M, exact_ci_as_pi),
    "exact_ci_as_pi": exact_ci_as_pi,
    "width_ratio_pi_over_ci": math.sqrt(n + 1),
}
ns_w = np.array([5, 10, 20, 50, 100, 200, 500, 1000])
pred["widths"] = {
    "n": ns_w,
    "ci": 2 * stats.t.ppf(1 - ALPHA / 2, ns_w - 1) / np.sqrt(ns_w),
    "pi": 2 * stats.t.ppf(1 - ALPHA / 2, ns_w - 1) * np.sqrt(1 + 1 / ns_w),
    "pi_limit": 2 * Z,
}
for n, jj, kk in ((19, 1, 19), (39, 1, 39), (99, 3, 97)):
    Xs = np.sort(R.exponential(1, (M, n)), axis=1)
    newx = R.exponential(1, M)
    cv = (Xs[:, jj - 1] <= newx) & (newx <= Xs[:, kk - 1])
    pred[f"np_n{n}"] = {"n": n, "j": jj, "k": kk, "exact": (kk - jj) / (n + 1),
                        "mc": mc_check(int(cv.sum()), M, (kk - jj) / (n + 1))}
out["prediction"] = pred

# ------------------------------------------------------ 6. tolerance intervals
tol = {}


def wilks_conf(n, beta):
    return 1 - n * beta ** (n - 1) + (n - 1) * beta**n


beta, gamma_ = 0.95, 0.95
n_req = next(n for n in range(2, 1000) if wilks_conf(n, beta) >= gamma_)
tol["wilks"] = {"beta": beta, "gamma": gamma_, "n_required": n_req,
                "conf_at_n": wilks_conf(n_req, beta), "conf_at_n_minus_1": wilks_conf(n_req - 1, beta),
                "conf_n20": wilks_conf(20, beta), "conf_n59_beta90": wilks_conf(59, 0.9)}
n = n_req
X = R.normal(0, 1, (M, n))
content = stats.norm.cdf(X.max(1)) - stats.norm.cdf(X.min(1))
tol["wilks"]["mc_conf"] = mc_check(int((content >= beta).sum()), M, wilks_conf(n, beta))
tol["wilks"]["mc_mean"] = float(content.mean())
tol["wilks"]["mc_mean_se"] = float(content.std(ddof=1) / math.sqrt(M))
tol["wilks"]["mean"] = (n - 1) / (n + 1)
tol["wilks"]["ks_beta_pvalue"] = float(stats.kstest(content, stats.beta(n - 1, 2).cdf).pvalue)
chk("wilks_beta_ks", tol["wilks"]["ks_beta_pvalue"] > 1e-3)


_RCACHE = {}


def r_grid(n, beta):
    """сетка z = X̄-μ (в единицах σ) и r(z): Φ(z+r) - Φ(z-r) = beta (векторный Ньютон)."""
    key = (n, beta)
    if key not in _RCACHE:
        z = np.linspace(-9 / math.sqrt(n), 9 / math.sqrt(n), 4001)
        r = stats.norm.ppf((1 + beta) / 2) + np.abs(z)
        for _ in range(60):
            f = stats.norm.cdf(z + r) - stats.norm.cdf(z - r) - beta
            r = r - f / (stats.norm.pdf(z + r) + stats.norm.pdf(z - r))
        _RCACHE[key] = (z, r)
    return _RCACHE[key]


def tol_conf(k, n, beta):
    """P(доля закона в x̄ ± k s не меньше beta) — интеграл по z = X̄ (Симпсон на сетке)."""
    z, r = r_grid(n, beta)
    f = stats.norm.pdf(z * math.sqrt(n)) * math.sqrt(n) * stats.chi2.sf((n - 1) * r**2 / k**2, n - 1)
    return integrate.simpson(f, x=z)


normal_tol = []
for n, beta, gamma_ in ((20, 0.90, 0.95), (20, 0.95, 0.95), (50, 0.90, 0.95), (100, 0.95, 0.95)):
    k = optimize.brentq(lambda k: tol_conf(k, n, beta) - gamma_, 1.0, 20.0, xtol=1e-10)
    # приближение Хау
    zb = stats.norm.ppf((1 + beta) / 2)
    howe = zb * math.sqrt((n - 1) * (1 + 1 / n) / stats.chi2.ppf(1 - gamma_, n - 1))
    X = R.normal(0, 1, (M, n))
    xb, s = X.mean(1), X.std(1, ddof=1)
    cont = stats.norm.cdf(xb + k * s) - stats.norm.cdf(xb - k * s)
    normal_tol.append({"n": n, "beta": beta, "gamma": gamma_, "k": k, "howe": howe,
                       "z_beta": zb, "mc": mc_check(int((cont >= beta).sum()), M, gamma_)})
tol["normal"] = normal_tol
ns_tol = [5, 10, 20, 50, 100, 200, 500, 1000]
tol["k_curve"] = {"n": ns_tol, "beta": 0.9, "gamma": 0.95,
                  "k": [optimize.brentq(lambda k: tol_conf(k, n, 0.9) - 0.95, 1.0, 40.0, xtol=1e-8)
                        for n in ns_tol],
                  "limit": stats.norm.ppf(0.95)}
out["tolerance"] = tol

# -------------------------------------------------------- 7. simultaneous
sim = {"rows": []}
for kk in (1, 2, 5, 10, 20):
    Zs = R.normal(0, 1, (M, kk))
    zb = stats.norm.ppf(1 - ALPHA / (2 * kk))
    zs = stats.norm.ppf((1 + (1 - ALPHA) ** (1 / kk)) / 2)
    # эквикоррелированные ρ = 0.5: Z_i = √ρ W + √(1-ρ) e_i
    W = R.normal(0, 1, (M, 1))
    Zc = math.sqrt(0.5) * W + math.sqrt(0.5) * R.normal(0, 1, (M, kk))
    row = {
        "k": kk,
        "z_bonf": zb, "z_sidak": zs,
        "naive_exact": (1 - ALPHA) ** kk,
        "bonf_exact": (1 - ALPHA / kk) ** kk,
        "naive": mc_check(int((np.abs(Zs) <= Z).all(1).sum()), M, (1 - ALPHA) ** kk),
        "bonf": mc_check(int((np.abs(Zs) <= zb).all(1).sum()), M, (1 - ALPHA / kk) ** kk),
        "sidak": mc_check(int((np.abs(Zs) <= zs).all(1).sum()), M, 1 - ALPHA),
        "corr_naive": float((np.abs(Zc) <= Z).all(1).mean()),
        "corr_bonf": float((np.abs(Zc) <= zb).all(1).mean()),
    }
    chk(f"bonf_k{kk}_ge", row["bonf_exact"] >= 1 - ALPHA - 1e-15)
    sim["rows"].append(row)
ks_curve = np.arange(1, 51)
sim["curve"] = {"k": ks_curve, "naive": (1 - ALPHA) ** ks_curve, "bonf": (1 - ALPHA / ks_curve) ** ks_curve,
                "lower_bound": np.full(len(ks_curve), 1 - ALPHA)}
out["simultaneous"] = sim

# ------------------------------------------------------------- 8. misc
out["overlap"] = {
    "overlap_threshold_se": 2 * Z,
    "test_threshold_se": Z * math.sqrt(2),
    "size_of_overlap_rule": float(2 * stats.norm.sf(2 * Z / math.sqrt(2))),
    "ratio": 2 / math.sqrt(2),
}
E = 0.03
out["sample_size"] = {"margin": E, "n_prop": math.ceil(Z**2 * 0.25 / E**2),
                      "n_prop_raw": Z**2 * 0.25 / E**2,
                      "n_prop_p10": math.ceil(Z**2 * 0.09 / E**2),
                      "n_mean_sigma15_E5": math.ceil((Z * 15 / 5) ** 2)}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = len(checked)
out["total_violations"] = len(viol)
print("checks:", len(checked), "violations:", viol)
save("theory", out)
