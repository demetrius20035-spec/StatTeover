"""check_11_sampling.py — Монте-Карло: выборочные распределения оценок против точных формул.

Для каждой оценки и n ∈ {5, 10, 20}: M = 200 000 повторов; среднее оценки сверяется с точным
математическим ожиданием (z = (mean − E)/SE), выборочная дисперсия оценок — с точной дисперсией
(SE дисперсии через четвёртый центральный момент). Семейства:
  нормальное N(10, 2²): X̄, s², σ̂² = Σ(X − X̄)²/n, s (E s = c₄σ);
  экспоненциальное, λ = 2: (n−1)/S (несмещённая), n/S = 1/X̄ (подстановка);
  Пуассона, λ = 2, оценки e^{−λ}: 1{X₁ = 0}, Рао–Блэкуэлл ((n−1)/n)^S, подстановка e^{−X̄};
  равномерное U(0, 1): 2X̄, (n+1)/n·max, (n+2)/(n+1)·max (минимум MSE среди c·max);
  Бернулли p = 0.3, оценки p²: X̄², S(S−1)/(n(n−1)), X₁X₂.
"""
import math

import numpy as np
from scipy import special, stats

from common import DATA, rng, save

R = rng(2)
M = 200_000
NS = (5, 10, 20)
out = {"M": M}


def summ(est, E, V):
    est = np.asarray(est, dtype=float)
    m = est.mean()
    v = est.var(ddof=1)
    m4 = np.mean((est - m) ** 4)
    return {"mc_mean": float(m), "mc_mean_se": float(est.std(ddof=1) / math.sqrt(len(est))), "mean": float(E),
            "var_mc": float(v), "var_mc_se": float(math.sqrt(max(m4 - v * v, 0) / len(est))), "var_formula": float(V),
            "mse_mc": None}


def c4(n):
    return math.sqrt(2 / (n - 1)) * math.exp(special.gammaln(n / 2) - special.gammaln((n - 1) / 2))


fam = {}
store = {}
# ---------- нормальное ------------------------------------------------------------------------------------
mu, sig = 10.0, 2.0
rows = []
for n in NS:
    X = R.normal(mu, sig, (M, n))
    xb = X.mean(axis=1)
    ss = ((X - xb[:, None]) ** 2).sum(axis=1)
    s2 = ss / (n - 1)
    sh = ss / n
    s = np.sqrt(s2)
    k = c4(n)
    r = {"n": n,
         "xbar": summ(xb, mu, sig**2 / n),
         "s2": summ(s2, sig**2, 2 * sig**4 / (n - 1)),
         "sigma2_hat": summ(sh, (n - 1) / n * sig**2, 2 * (n - 1) * sig**4 / n**2),
         "s": summ(s, k * sig, sig**2 * (1 - k * k)), "c4": k}
    for key, est, tr in (("s2", s2, sig**2), ("sigma2_hat", sh, sig**2)):
        r[key]["mse_mc"] = float(np.mean((est - tr) ** 2))
    r["mse_s2_formula"] = 2 * sig**4 / (n - 1)
    r["mse_sigma2_hat_formula"] = sig**4 * (2 * n - 1) / n**2
    rows.append(r)
    if n == 5:
        store["normal_s2_n5"] = s2[:50_000]
        store["normal_sh_n5"] = sh[:50_000]
fam["normal"] = {"mu": mu, "sigma": sig, "rows": rows}

# ---------- экспоненциальное ------------------------------------------------------------------------------
lam = 2.0
rows = []
for n in NS:
    S = R.exponential(1 / lam, (M, n)).sum(axis=1)
    rows.append({"n": n, "unbiased": summ((n - 1) / S, lam, lam**2 / (n - 2)),
                 "plugin": summ(n / S, n * lam / (n - 1), n**2 * lam**2 / ((n - 1) ** 2 * (n - 2))),
                 "crlb": lam**2 / n})
    if n == 10:
        store["exp_unb_n10"] = ((n - 1) / S)[:50_000]
        store["exp_mle_n10"] = (n / S)[:50_000]
fam["exponential"] = {"lam": lam, "rows": rows}

# ---------- Пуассон, g = e^{−λ} ------------------------------------------------------------------------
lam = 2.0
g = math.exp(-lam)
rows = []
for n in NS:
    X = R.poisson(lam, (M, n))
    S = X.sum(axis=1)
    naive = (X[:, 0] == 0).astype(float)
    rb = ((n - 1) / n) ** S
    pl = np.exp(-S / n)
    E_pl = math.exp(n * lam * (math.exp(-1 / n) - 1))
    E_pl2 = math.exp(n * lam * (math.exp(-2 / n) - 1))
    rows.append({"n": n, "naive": summ(naive, g, g * (1 - g)),
                 "rb": summ(rb, g, math.exp(-2 * lam) * (math.exp(lam / n) - 1)),
                 "plugin": summ(pl, E_pl, E_pl2 - E_pl**2),
                 "crlb": math.exp(-2 * lam) * lam / n})
fam["poisson"] = {"lam": lam, "g": g, "rows": rows}

# ---------- равномерное U(0, 1) -------------------------------------------------------------------------
rows = []
for n in NS:
    U = R.random((M, n))
    mx = U.max(axis=1)
    mom = 2 * U.mean(axis=1)
    adj = (n + 1) / n * mx
    c = (n + 2) / (n + 1)
    opt = c * mx
    EM, VM = n / (n + 1), n / ((n + 1) ** 2 * (n + 2))
    r = {"n": n, "mom": summ(mom, 1, 1 / (3 * n)), "adj": summ(adj, 1, 1 / (n * (n + 2))),
         "opt": summ(opt, c * EM, c * c * VM)}
    r["opt"]["mse_mc"] = float(np.mean((opt - 1) ** 2))
    r["opt_mse_formula"] = 1 / (n + 1) ** 2
    rows.append(r)
    if n == 10:
        store["unif_mom_n10"] = mom[:50_000]
        store["unif_adj_n10"] = adj[:50_000]
fam["uniform"] = {"theta": 1.0, "rows": rows}

# ---------- Бернулли, p² --------------------------------------------------------------------------------
p = 0.3
rows = []
for n in NS:
    X = (R.random((M, n)) < p).astype(int)
    S = X.sum(axis=1)
    ks = np.arange(n + 1)
    pm = stats.binom.pmf(ks, n, p)
    pl_v, u_v = (ks / n) ** 2, ks * (ks - 1) / (n * (n - 1))
    E_pl = float(pm @ pl_v)
    rows.append({"n": n, "plugin": summ((S / n) ** 2, E_pl, float(pm @ pl_v**2) - E_pl**2),
                 "rb": summ(S * (S - 1) / (n * (n - 1)), p * p, float(pm @ u_v**2) - p**4),
                 "naive": summ(X[:, 0] * X[:, 1], p * p, p * p * (1 - p * p)),
                 "crlb": (2 * p) ** 2 * p * (1 - p) / n})
fam["bernoulli_p2"] = {"p": p, "rows": rows}

out["families"] = fam
np.savez_compressed(f"{DATA}/sampling.npz", **store)

# итог: сколько z-сверок и сколько вне ±1.96 — считает render_chapter.py (summary.json)
zs = []
for f in fam.values():
    for r in f["rows"]:
        for v in r.values():
            if isinstance(v, dict) and "mc_mean" in v:
                zs.append((v["mc_mean"] - v["mean"]) / v["mc_mean_se"])
                zs.append((v["var_mc"] - v["var_formula"]) / v["var_mc_se"])
out["n_zcount"] = len(zs)
out["max_abs_z_local"] = float(max(abs(z) for z in zs))
out["total_checked"] = 0
out["total_violations"] = 0
print(len(zs), "z; |z|>1.96:", sum(abs(z) > 1.96 for z in zs), "max", max(abs(z) for z in zs))
save("sampling", out)
