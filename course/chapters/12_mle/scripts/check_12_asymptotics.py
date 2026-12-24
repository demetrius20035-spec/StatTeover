"""check_12_asymptotics.py — асимптотическая нормальность ОМП и теорема Уилкса (Монте-Карло + точные формулы).

Для n ∈ {20, 100, 500} и M повторов стандартизуем ошибку z = (θ̂ − θ)·√(n I(θ)) и сверяем с N(0, 1):
среднее, sd, асимметрия, критерий Колмогорова; n·Var(θ̂) против I(θ)^{-1} (Th. 12.4).
  * Exp(λ = 2), θ̂ = 1/X̄: точные E и Var (S ~ Gamma) — z-сверки; точные покрытия интервалов
    Вальда для λ и для 1/λ и отношения правдоподобия (Уилкс, Th. 12.7) через закон λS ~ Gamma(n, 1) —
    MC-сверки; score-интервал для λ совпадает с вальдовским (проверяется поэлементно);
  * Poisson(λ = 3): точные покрытия трёх интервалов суммированием по S ~ Poisson(nλ) — MC-сверки;
  * N(μ, σ² = 4), σ̂²: точные E и Var через χ²_{n−1} — z-сверки;
  * Gamma(k = 3, θ = 2) — двумерная ОМП (Ньютон); n·Cov против I^{-1}; ОМП против метода моментов
    (асимптотическая дисперсия метода моментов — дельта-метод, проверена численно);
    2[ℓ(θ̂) − ℓ(θ₀)] против χ²₂;
  * Weibull(k = 1.5, λ = 3) — форма k; Cauchy(θ = 0) — сдвиг, I = 1/2.
"""
import math

import numpy as np
from scipy import optimize, special, stats

from common import DATA, mc_check, rng, save

R = rng(2)
M = 20_000
NS = (20, 100, 500)
Z975 = float(stats.norm.ppf(0.975))
C95 = float(stats.chi2.ppf(0.95, 1))
out = {"M": M, "ns": NS}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def zsumm(zz):
    zz = np.asarray(zz)
    return {"z_mean": float(zz.mean()), "z_sd": float(zz.std(ddof=1)), "z_skew": float(stats.skew(zz)),
            "ks_pvalue": float(stats.kstest(zz, "norm").pvalue)}


def msumm(est, E, V):
    m, v = est.mean(), est.var(ddof=1)
    m4 = np.mean((est - m) ** 4)
    return {"mc_mean": float(m), "mc_mean_se": float(est.std(ddof=1) / math.sqrt(len(est))), "mean": float(E),
            "var_mc": float(v), "var_mc_se": float(math.sqrt((m4 - v * v) / len(est))), "var_formula": float(V)}


def gamma_mle_vec(X):
    xb = X.mean(axis=1)
    s = np.log(xb) - np.log(X).mean(axis=1)
    k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    for _ in range(30):
        k = k - (np.log(k) - special.digamma(k) - s) / (1 / k - special.polygamma(1, k))
    return k, xb / k


def weibull_k_vec(X):
    lx = np.log(X)
    k = 1.2 / lx.std(axis=1)
    mlx = lx.mean(axis=1)
    for _ in range(25):
        xk = X ** k[:, None]
        a, b, c = xk.sum(1), (xk * lx).sum(1), (xk * lx * lx).sum(1)
        k = k - (1 / k + mlx - b / a) / (-1 / k**2 - (c * a - b * b) / a**2)
    return k


def cauchy_vec(X):
    t = np.median(X, axis=1)
    n = X.shape[1]
    for _ in range(40):
        u = X - t[:, None]
        g = np.sum(2 * u / (1 + u * u), axis=1)
        h = np.sum(2 * (u * u - 1) / (1 + u * u) ** 2, axis=1)
        step = np.where(h < 0, -g / np.where(h < 0, h, -1), g / (n / 2))
        t = t + np.clip(step, -1, 1)
    u = X - t[:, None]
    return t, float(np.max(np.abs(np.sum(2 * u / (1 + u * u), axis=1))))


# ---------- Exp(λ): точные формулы и покрытия -----------------------------------------------------------
lam = 2.0


def exp_cover_exact(n):
    G = stats.gamma(n)
    c = Z975 / math.sqrt(n)
    wald = G.cdf(n * (1 + c)) - G.cdf(n * (1 - c))                       # λ̂(1 ± c) ∋ λ
    # Вальд для среднего θ = 1/λ: |θ̂ − θ| ≤ c θ̂ ⟺ 1/(1 + c) ≤ u ≤ 1/(1 − c), u = λS/n
    wmean = G.cdf(n / (1 - c)) - G.cdf(n / (1 + c)) if c < 1 else G.sf(n / (1 + c))
    f = lambda u: 2 * n * (u - 1 - math.log(u)) - C95                     # Уилкс: 2n(u − 1 − ln u) ≤ χ²
    lo = optimize.brentq(f, 1e-9, 1 - 1e-12)
    hi = optimize.brentq(f, 1 + 1e-12, 50)
    lr = G.cdf(n * hi) - G.cdf(n * lo)
    return float(wald), float(lr), float(wmean)


exp_rows = []
wilks_exp = {}
for n in NS:
    S = R.gamma(n, 1 / lam, M)                                             # сумма n экспоненциальных
    th = n / S
    u = lam * S / n
    w, l, sc = exp_cover_exact(n)
    z = (th - lam) * math.sqrt(n) / lam
    lr_stat = 2 * n * (u - 1 - np.log(u))
    thm = S / n
    exp_rows.append({"n": n, **zsumm(z), "est": msumm(th, n * lam / (n - 1), lam**2 * n**2 / ((n - 1) ** 2 * (n - 2))),
                     "nvar_ratio": float(n * th.var(ddof=1) / lam**2),
                     "nvar_exact_ratio": n**3 / ((n - 1) ** 2 * (n - 2)),
                     "cover_exact": {"wald": w, "lr": l, "wald_mean": sc},
                     "cover_wald": mc_check(int((np.abs(th - lam) <= Z975 * th / math.sqrt(n)).sum()), M, w),
                     "cover_lr": mc_check(int((lr_stat <= C95).sum()), M, l),
                     "cover_score_equals_wald": bool(np.array_equal(n * (1 - u) ** 2 <= Z975**2, np.abs(th - lam) <= Z975 * th / math.sqrt(n))),
                     "cover_wald_mean": mc_check(int((np.abs(thm - 1 / lam) <= Z975 * thm / math.sqrt(n)).sum()), M, sc),
                     "lr_ks_chi2_pvalue": float(stats.kstest(lr_stat, stats.chi2(1).cdf).pvalue)})
    if n == 20:
        np.save(f"{DATA}/wilks_exp_n20.npy", lr_stat[:20000])
nn = np.unique(np.round(np.logspace(np.log10(5), np.log10(1000), 40)).astype(int))
out["exp_cover_curve"] = {"n": nn.tolist(), "wald": [], "lr": [], "wald_mean": []}
for n in nn:
    w, l, sc = exp_cover_exact(int(n))
    out["exp_cover_curve"]["wald"].append(w)
    out["exp_cover_curve"]["lr"].append(l)
    out["exp_cover_curve"]["wald_mean"].append(sc)
out["exponential"] = {"lam": lam, "I": 1 / lam**2, "rows": exp_rows}

# ---------- Poisson(λ): точные покрытия --------------------------------------------------------------
mu = 3.0


def pois_intervals(S, n):
    lh = S / n
    wald = np.abs(lh - mu) <= Z975 * np.sqrt(lh / n)
    score = n * (lh - mu) ** 2 / mu <= Z975**2
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_stat = 2 * n * (mu - lh + np.where(S > 0, lh * np.log(lh / mu), 0.0))
    return wald, lr_stat <= C95, score


pois_rows = []
for n in NS:
    kk = np.arange(0, int(n * mu + 20 * math.sqrt(n * mu)) + 50)
    pk = stats.poisson.pmf(kk, n * mu)
    ew, el, es = (float(np.sum(pk * c)) for c in pois_intervals(kk, n))
    S = R.poisson(n * mu, M)
    w, l, sc = pois_intervals(S, n)
    th = S / n
    pois_rows.append({"n": n, **zsumm((th - mu) * math.sqrt(n / mu)), "est": msumm(th, mu, mu / n),
                      "cover_exact": {"wald": ew, "lr": el, "score": es},
                      "cover_wald": mc_check(int(w.sum()), M, ew), "cover_lr": mc_check(int(l.sum()), M, el),
                      "cover_score": mc_check(int(sc.sum()), M, es)})
out["poisson"] = {"lam": mu, "rows": pois_rows}

# ---------- N(μ, σ²): σ̂² ----------------------------------------------------------------------------------
sig2 = 4.0
nrows = []
for n in NS:
    X = R.normal(1.0, 2.0, (M, n))
    sh = X.var(axis=1)
    nrows.append({"n": n, **zsumm((sh - sig2) * math.sqrt(n / (2 * sig2**2))),
                  "est": msumm(sh, (n - 1) * sig2 / n, 2 * (n - 1) * sig2**2 / n**2)})
out["normal_var"] = {"sigma2": sig2, "rows": nrows}

# ---------- Gamma(k, θ) — двумерная ОМП ------------------------------------------------------------------
k0, t0 = 3.0, 2.0
I = np.array([[special.polygamma(1, k0), 1 / t0], [1 / t0, k0 / t0**2]])
Iinv = np.linalg.inv(I)
# асимптотическая дисперсия метода моментов k̃ = m1²/(m2 − m1²): дельта-метод по моментам гаммы
mom = [t0**j * math.exp(special.gammaln(k0 + j) - special.gammaln(k0)) for j in range(5)]
Sig = np.array([[mom[2] - mom[1] ** 2, mom[3] - mom[1] * mom[2]], [mom[3] - mom[1] * mom[2], mom[4] - mom[2] ** 2]])
m1, m2 = mom[1], mom[2]
grad = np.array([2 * m1 / (m2 - m1**2) + 2 * m1**3 / (m2 - m1**2) ** 2, -(m1**2) / (m2 - m1**2) ** 2])
avar_mom = float(grad @ Sig @ grad)
chk("gamma_mom_delta", abs(avar_mom - 2 * k0 * (k0 + 1)) < 1e-9)
grows = []
zk_store = {}
for n in NS:
    X = R.gamma(k0, t0, (M, n))
    k, th = gamma_mle_vec(X)
    xb, v = X.mean(1), X.var(1)
    kmom = xb**2 / v
    C = np.cov(np.vstack([k, th])) * n
    lx = np.log(X).sum(1)
    sx = X.sum(1)
    l_hat = -n * special.gammaln(k) - n * k * np.log(th) + (k - 1) * lx - sx / th
    l_0 = -n * special.gammaln(k0) - n * k0 * math.log(t0) + (k0 - 1) * lx - sx / t0
    w2 = 2 * (l_hat - l_0)
    zk = (k - k0) / math.sqrt(Iinv[0, 0] / n)
    zk_store[f"n{n}"] = zk
    grows.append({"n": n, **zsumm(zk), "ncov_kk": float(C[0, 0]), "nvar_ratio": float(C[0, 0] / Iinv[0, 0]), "ncov_kt": float(C[0, 1]), "ncov_tt": float(C[1, 1]),
                  "bias_k": float(k.mean() - k0), "bias_k_se": float(k.std(ddof=1) / math.sqrt(M)),
                  "nvar_mom": float(n * kmom.var(ddof=1)), "mse_ratio_mle_mom": float(np.mean((k - k0) ** 2) / np.mean((kmom - k0) ** 2)),
                  "wilks2_ks_pvalue": float(stats.kstest(w2, stats.chi2(2).cdf).pvalue),
                  "wilks2_cover": float((w2 <= stats.chi2.ppf(0.95, 2)).mean()),
                  "wald_k_cover": float((np.abs(k - k0) <= Z975 * np.sqrt(k / (k * special.polygamma(1, k) - 1) / n)).mean())})
    if n == 20:
        np.save(f"{DATA}/wilks_gamma_n20.npy", w2)
np.savez_compressed(f"{DATA}/gamma_zk.npz", **zk_store)
out["gamma"] = {"k": k0, "theta": t0, "I": I.tolist(), "Iinv": Iinv.tolist(), "avar_mom_k": avar_mom,
                "are_mom_vs_mle": float(Iinv[0, 0] / avar_mom), "rows": grows}

# ---------- Weibull: форма ---------------------------------------------------------------------------------
kw, lw = 1.5, 3.0
g = 0.5772156649015329
Iw = np.array([[(math.pi**2 / 6 + (1 - g) ** 2) / kw**2, -(1 - g) / lw], [-(1 - g) / lw, kw**2 / lw**2]])
avk = float(np.linalg.inv(Iw)[0, 0])
chk("weibull_avar_k", abs(avk - 6 * kw**2 / math.pi**2) < 1e-12)
wrows = []
for n in NS:
    Mw = 10_000
    X = lw * R.weibull(kw, (Mw, n))
    k = weibull_k_vec(X)
    wrows.append({"n": n, "M": Mw, **zsumm((k - kw) / math.sqrt(avk / n)), "nvar_ratio": float(n * k.var(ddof=1) / avk),
                  "bias_rel": float(k.mean() / kw - 1)})
out["weibull"] = {"k": kw, "lam": lw, "avar_k": avk, "rows": wrows}

# ---------- Cauchy: сдвиг --------------------------------------------------------------------------------
crows = []
for n in NS:
    X = R.standard_cauchy((M, n))
    t, gmax = cauchy_vec(X)
    md = np.median(X, axis=1)
    crows.append({"n": n, **zsumm(t * math.sqrt(n / 2)), "nvar_mle": float(n * t.var(ddof=1)),
                  "nvar_median": float(n * md.var(ddof=1)), "max_abs_score": gmax})
    chk("cauchy_converged", gmax < 1e-6)
out["cauchy"] = {"avar_mle": 2.0, "avar_median": math.pi**2 / 4, "rows": crows}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for r in exp_rows:
    print("exp", r["n"], round(r["z_mean"], 3), round(r["z_sd"], 3), round(r["z_skew"], 3), r["cover_exact"],
          r["cover_wald"]["p_hat"], r["cover_lr"]["p_hat"], r["cover_wald_mean"]["p_hat"], r["cover_score_equals_wald"], round(r["lr_ks_chi2_pvalue"], 3))
for r in pois_rows:
    print("pois", r["n"], r["cover_exact"], r["cover_wald"]["covered"], r["cover_lr"]["covered"], r["cover_score"]["covered"])
for r in grows:
    print("gamma", r["n"], round(r["z_skew"], 3), round(r["ncov_kk"], 2), Iinv[0, 0], round(r["nvar_mom"], 2), avar_mom,
          round(r["wilks2_ks_pvalue"], 3), r["wilks2_cover"], r["wald_k_cover"])
for r in wrows:
    print("weib", r["n"], round(r["nvar_ratio"], 3), round(r["z_skew"], 3), round(r["ks_pvalue"], 3))
for r in crows:
    print("cauchy", r["n"], round(r["nvar_mle"], 3), round(r["nvar_median"], 3), r["max_abs_score"], round(r["ks_pvalue"], 3))
print(viol)
save("asymptotics", out)
