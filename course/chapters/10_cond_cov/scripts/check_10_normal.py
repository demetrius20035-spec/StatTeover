"""check_10_normal.py — многомерное нормальное распределение, ранговые корреляции, преобразование Фишера.

  * Th. 10.8: условное распределение Y | (X₁, X₂) для случайной 3×3 ковариации: коэффициенты Σ_YX Σ_XX⁻¹ и
    остаточная дисперсия против МНК на 10⁶ наблюдениях (z-статистики по стандартным ошибкам МНК);
  * контрпример: X ~ N(0,1), Y = S·X (S = ±1): обе нормальны, Cov = 0, но зависимы, X + Y не нормальна;
  * Лемма 10.10 (Шеппард): P(X > 0, Y > 0) = 1/4 + arcsin ρ/(2π) против scipy.multivariate_normal.cdf;
  * Th. 10.11: τ = (2/π) arcsin ρ, ρ_S = (6/π) arcsin(ρ/2); несмещённость выборочного τ (z-сверки);
    E r_S по формуле Морана против MC;
  * Утв. 10.13: преобразование Фишера (решение задачи П2 гл. 8): sd √n(r̂ − r) против 1 − r², покрытие
    z-интервала и интервала Вальда (r = 0.9; n = 20, 100, 1000);
  * Th. 10.12: частная корреляция — формула, корреляция остатков, элементы обратной матрицы.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(2)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- условное распределение --------------------------------------------------------------------
A = R.normal(size=(3, 3))
S = A @ A.T + 0.5 * np.eye(3)
mu = np.array([1.0, -2.0, 0.5])
Sxx, Sxy, Syy = S[:2, :2], S[:2, 2], S[2, 2]
beta = np.linalg.solve(Sxx, Sxy)
alpha = mu[2] - beta @ mu[:2]
cvar = Syy - Sxy @ beta
n = 10**6
Z = R.standard_normal((n, 3))
L = np.linalg.cholesky(S)
D = mu + Z @ L.T
Xd = np.column_stack([np.ones(n), D[:, :2]])
coef, res, *_ = np.linalg.lstsq(Xd, D[:, 2], rcond=None)
resid = D[:, 2] - Xd @ coef
s2 = float(resid @ resid / (n - 3))
cov_coef = s2 * np.linalg.inv(Xd.T @ Xd)
se = np.sqrt(np.diag(cov_coef))
true = np.array([alpha, *beta])
cond = {"Sigma": S.tolist(), "mu": mu.tolist(), "beta_true": true.tolist(), "beta_hat": coef.tolist(),
        "se": se.tolist(), "cvar_true": float(cvar), "cvar_hat": s2,
        "a_z": float((coef[0] - true[0]) / se[0]), "b1_z": float((coef[1] - true[1]) / se[1]),
        "b2_z": float((coef[2] - true[2]) / se[2]),
        # s² остатков ~ cvar·χ²_{n−3}/(n−3): sd = cvar √(2/(n−3))
        "cvar_z": float((s2 - cvar) / (cvar * math.sqrt(2 / (n - 3)))),
        "R2_true": float(1 - cvar / Syy)}
out["conditional"] = cond

# ---------- контрпример Y = S X -------------------------------------------------------------------------
n = 10**5
X = R.standard_normal(n)
Sg = np.where(R.random(n) < 0.5, -1.0, 1.0)
Y = Sg * X
r_xy = float(np.corrcoef(X, Y)[0, 1])
ks_p = float(stats.kstest(Y, "norm").pvalue)
p1 = float(2 * stats.norm.sf(1))
both = mc_check(int(((np.abs(X) > 1) & (np.abs(Y) > 1)).sum()), n, p1)            # точно: P(|X|>1)
zero_sum = mc_check(int((X + Y == 0).sum()), n, 0.5)
out["sign_flip"] = {"r": r_xy, "r_se": 1 / math.sqrt(n), "ks_pvalue_Y_normal": ks_p, "P_abs_gt1": p1,
                    "P_both_if_indep": p1**2, "both": both, "sum_zero": zero_sum}
chk("sign_flip_uncorrelated", abs(r_xy) < 4 / math.sqrt(n))

# ---------- ортантная вероятность Шеппарда ----------------------------------------------------------------
orth = []
for rho in (-0.9, -0.5, 0.0, 0.3, 0.5, 0.8, 0.95):
    cdf = float(stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([0, 0]))
    form = 0.25 + math.asin(rho) / (2 * math.pi)
    chk("sheppard", abs(cdf - form) < 1e-5)
    orth.append({"rho": rho, "mvn_cdf": cdf, "formula": form})
out["sheppard"] = orth

# ---------- ранговые корреляции -----------------------------------------------------------------------
rk = []
M, nn = 2000, 50
for rho in (0.2, 0.5, 0.8, 0.95):
    C = np.array([[1, rho], [rho, 1]])
    Lc = np.linalg.cholesky(C)
    taus, sps, prs = np.empty(M), np.empty(M), np.empty(M)
    for i in range(M):
        d = R.standard_normal((nn, 2)) @ Lc.T
        taus[i] = stats.kendalltau(d[:, 0], d[:, 1]).statistic
        sps[i] = stats.spearmanr(d[:, 0], d[:, 1]).statistic
        prs[i] = np.corrcoef(d[:, 0], d[:, 1])[0, 1]
    tau = 2 / math.pi * math.asin(rho)
    rs = 6 / math.pi * math.asin(rho / 2)
    rs_moran = 6 / (math.pi * (nn + 1)) * (math.asin(rho) + (nn - 2) * math.asin(rho / 2))
    rk.append({"rho": rho, "tau": tau, "rho_s": rs, "rho_s_moran_n": rs_moran,
               "tau_check": {"mc_mean": float(taus.mean()), "mc_mean_se": float(taus.std(ddof=1) / math.sqrt(M)), "mean": tau},
               "rs_check": {"mc_mean": float(sps.mean()), "mc_mean_se": float(sps.std(ddof=1) / math.sqrt(M)), "mean": rs_moran},
               "pearson_mean": float(prs.mean()), "sd_pearson": float(prs.std(ddof=1)),
               "sd_tau": float(taus.std(ddof=1)), "sd_rs": float(sps.std(ddof=1))})
    chk("rho_s_between", tau <= rs <= rho + 1e-12 or rho < 0)
out["ranks"] = {"n": nn, "M": M, "rows": rk}
curve = np.linspace(-1, 1, 201)
out["rank_curves"] = {"rho": curve.tolist(), "tau": (2 / np.pi * np.arcsin(curve)).tolist(),
                      "rho_s": (6 / np.pi * np.arcsin(curve / 2)).tolist()}
max_gap = float(np.max(np.abs(6 / np.pi * np.arcsin(curve / 2) - curve)))
out["rank_curves"]["max_abs_rhoS_minus_rho"] = max_gap

# ---------- преобразование Фишера -----------------------------------------------------------------------
r0 = 0.9
C = np.array([[1, r0], [r0, 1]])
Lc = np.linalg.cholesky(C)
fz = []
z975 = stats.norm.isf(0.025)
fisher_store = {}
for n in (20, 100, 1000):
    Mf = 20_000
    rr = np.empty(Mf)
    per = max(1, 2_000_000 // n)
    for i in range(0, Mf, per):
        m = min(per, Mf - i)
        d = R.standard_normal((m, n, 2)) @ Lc.T
        x, y = d[..., 0], d[..., 1]
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        rr[i:i + m] = (x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    zz = np.arctanh(rr)
    lo, hi = np.tanh(zz - z975 / math.sqrt(n - 3)), np.tanh(zz + z975 / math.sqrt(n - 3))
    cov_z = mc_check(int(((lo <= r0) & (r0 <= hi)).sum()), Mf, 0.95)
    hw = z975 * (1 - rr**2) / math.sqrt(n)
    cov_w = int(((rr - hw <= r0) & (r0 <= rr + hw)).sum()) / Mf
    sd_sqrt = float(math.sqrt(n) * rr.std(ddof=1))
    fz.append({"n": n, "mean_r": float(rr.mean()), "sd_sqrtn": sd_sqrt, "asym_sd": 1 - r0**2,
               "skew_r": float(stats.skew(rr)), "skew_z": float(stats.skew(zz)),
               "sd_z_times_sqrt_n3": float(zz.std(ddof=1) * math.sqrt(n - 3)),
               "cov_fisher": cov_z, "cov_wald": cov_w})
    fisher_store[f"r_{n}"] = rr[:5000]
out["fisher"] = {"r": r0, "M": 20_000, "rows": fz}
chk("fisher_sd_converges", abs(fz[-1]["sd_sqrtn"] / (1 - r0**2) - 1) < 0.03)
np.savez_compressed(f"{DATA}/fisher_r.npz", **fisher_store)

# ---------- частная корреляция ----------------------------------------------------------------------
pc = []
for _ in range(5):
    A = R.normal(size=(3, 3))
    S3 = A @ A.T + 0.3 * np.eye(3)
    d = np.sqrt(np.diag(S3))
    Rm = S3 / np.outer(d, d)
    r12, r13, r23 = Rm[0, 1], Rm[0, 2], Rm[1, 2]
    form = (r12 - r13 * r23) / math.sqrt((1 - r13**2) * (1 - r23**2))
    P = np.linalg.inv(S3)
    prec = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    chk("partial_formula_vs_precision", abs(form - prec) < 1e-12)
    n = 200_000
    D3 = R.standard_normal((n, 3)) @ np.linalg.cholesky(S3).T
    z = np.column_stack([np.ones(n), D3[:, 2]])
    e1 = D3[:, 0] - z @ np.linalg.lstsq(z, D3[:, 0], rcond=None)[0]
    e2 = D3[:, 1] - z @ np.linalg.lstsq(z, D3[:, 1], rcond=None)[0]
    rres = float(np.corrcoef(e1, e2)[0, 1])
    # z-статистика через преобразование Фишера: sd ≈ 1/√(n − 4)
    pc.append({"r12": float(r12), "r13": float(r13), "r23": float(r23), "partial": form, "resid_corr": rres,
               "fisher_z": float((math.atanh(rres) - math.atanh(form)) * math.sqrt(n - 4))})
out["partial"] = pc

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print({k: v for k, v in cond.items() if k != "Sigma"})
print(out["sign_flip"])
for r in rk:
    print(r["rho"], r["tau"], r["rho_s"], r["tau_check"], r["rs_check"])
for r in fz:
    print(r)
for r in pc:
    print(r)
print(viol)
save("normal", out)
