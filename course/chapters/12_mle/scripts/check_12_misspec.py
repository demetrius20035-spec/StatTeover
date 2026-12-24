"""check_12_misspec.py — ОМП при неверной модели (Th. 12.6) и рост числа параметров (Нейман–Скотт).

Псевдоистинный параметр θ* = argmin KL(g ‖ f_θ) и «сэндвич» J^{-1} K J^{-1} против наивной дисперсии 1/(n I):
  (a) модель Пуассона, данные — отрицательное биномиальное (среднее 3, дисперсия 7.5): λ* = E X;
      наивное покрытие — точно (сумма NB тоже NB), сэндвич — Монте-Карло;
  (b) модель Exp(λ), данные — Gamma(2, 1): λ* = 1/E X = 0.5; наивное покрытие — точно (S ~ Gamma);
  (c) модель N(μ, σ²), данные — t₅: (μ*, σ²*) = (0, 5/3) численной минимизацией KL; покрытие для σ²;
  (d) Нейман–Скотт: m пар N(μ_i, σ²): σ̂² → σ²/2; точные E и Var — z-сверки.
Сэндвич считается по выборке: Ĵ = −mean ℓ″(θ̂; X_i), K̂ = mean ℓ′(θ̂; X_i)².
"""
import math

import numpy as np
from scipy import integrate, optimize, stats

from common import mc_check, rng, save

R = rng(3)
M = 20_000
NS = (20, 100, 1000)
Z = float(stats.norm.ppf(0.975))
out = {"M": M, "ns": NS}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- (a) Пуассон против NB -------------------------------------------------------------------------
r, mu = 2.0, 3.0
p = r / (r + mu)
varx = r * (1 - p) / p**2
rows = []
for n in NS:
    dS = stats.nbinom(n * r, p)
    s = np.arange(0, int(dS.ppf(1 - 1e-13)) + 1)
    lh = s / n
    naive_exact = float(np.sum(dS.pmf(s) * (np.abs(lh - mu) <= Z * np.sqrt(lh / n))))
    X = R.negative_binomial(r, p, (M, n))
    lh = X.mean(1)
    J = 1 / lh                                                            # −mean ℓ″ = mean X / λ̂²
    K = ((X / lh[:, None] - 1) ** 2).mean(1)                              # mean (X/λ̂ − 1)²
    se_naive = np.sqrt(1 / (n * J))
    se_sand = np.sqrt(K / J**2 / n)
    rows.append({"n": n, "naive_exact": naive_exact,
                 "cover_naive": mc_check(int((np.abs(lh - mu) <= Z * se_naive).sum()), M, naive_exact),
                 "cover_sandwich": float((np.abs(lh - mu) <= Z * se_sand).mean()),
                 "nvar_mc": float(n * lh.var(ddof=1)), "mean_se_ratio": float(np.mean(se_sand / se_naive))})
out["poisson_nb"] = {"r": r, "mu": mu, "var": varx, "lam_star": mu, "avar_naive": mu, "avar_sandwich": varx, "rows": rows}

# ---------- (b) Exp против Gamma(2, 1) ---------------------------------------------------------------------
kg, tg = 2.0, 1.0
EX, VX = kg * tg, kg * tg**2
ls = 1 / EX
kl = optimize.minimize_scalar(lambda l: -(math.log(l) - l * EX), bounds=(1e-3, 10), method="bounded",
                              options={"xatol": 1e-12}).x
chk("exp_gamma_pseudo_true", abs(kl - ls) < 1e-8)
rows = []
for n in NS:
    c = Z / math.sqrt(n)
    G = stats.gamma(n * kg, scale=tg)
    naive_exact = float(G.cdf(n * (1 + c) / ls) - G.cdf(max(n * (1 - c), 0) / ls))
    X = R.gamma(kg, tg, (M, n))
    xb = X.mean(1)
    lh = 1 / xb
    # ℓ(λ; x) = ln λ − λx: ℓ′ = 1/λ − x, ℓ″ = −1/λ²; Ĵ = 1/λ̂², K̂ = mean (1/λ̂ − x)² = σ̂²
    se_naive = lh / math.sqrt(n)
    se_sand = np.sqrt(X.var(1) * lh**4 / n)
    rows.append({"n": n, "naive_exact": naive_exact,
                 "cover_naive": mc_check(int((np.abs(lh - ls) <= Z * se_naive).sum()), M, naive_exact),
                 "cover_sandwich": float((np.abs(lh - ls) <= Z * se_sand).mean()),
                 "nvar_mc": float(n * lh.var(ddof=1)), "mean_lh": float(lh.mean())})
out["exp_gamma"] = {"k": kg, "theta": tg, "lam_star": ls, "lam_star_numeric": float(kl), "avar_naive": ls**2,
                    "avar_sandwich": VX / EX**4, "rows": rows}

# ---------- (c) нормальная модель против t₅ ----------------------------------------------------------------
nu = 5
t5 = stats.t(nu)


def neg_cross_entropy(par):
    m, lv = par
    return -integrate.quad(lambda x: t5.pdf(x) * stats.norm.logpdf(x, m, math.exp(lv / 2)), -np.inf, np.inf,
                           epsabs=1e-12)[0]


res = optimize.minimize(neg_cross_entropy, [0.3, 0.0], method="Nelder-Mead",
                        options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
s2_star = nu / (nu - 2)
mu4 = 3 * nu**2 / ((nu - 2) * (nu - 4))
chk("t5_pseudo_true", abs(res.x[0]) < 1e-5 and abs(math.exp(res.x[1]) - s2_star) < 1e-5)
rows = []
for n in NS:
    X = R.standard_t(nu, (M, n))
    sh = X.var(1)
    m4h = ((X - X.mean(1, keepdims=True)) ** 4).mean(1)
    se_naive = sh * math.sqrt(2 / n)
    se_sand = np.sqrt((m4h - sh**2) / n)
    rows.append({"n": n, "cover_naive": float((np.abs(sh - s2_star) <= Z * se_naive).mean()),
                 "cover_sandwich": float((np.abs(sh - s2_star) <= Z * se_sand).mean()),
                 "nvar_mc": float(n * sh.var(ddof=1))})
out["normal_t5"] = {"nu": nu, "mu_star_numeric": float(res.x[0]), "sigma2_star_numeric": float(math.exp(res.x[1])),
                    "sigma2_star": s2_star, "mu4": mu4, "avar_naive": 2 * s2_star**2, "avar_sandwich": mu4 - s2_star**2,
                    "rows": rows}

# ---------- (d) Нейман–Скотт ------------------------------------------------------------------------------
sig2 = 1.0
rows = []
for m in (10, 100, 1000):
    mus = R.normal(0, 5, m)
    X = mus[None, :, None] + R.normal(0, math.sqrt(sig2), (M // 4, m, 2))
    sh = ((X - X.mean(2, keepdims=True)) ** 2).sum((1, 2)) / (2 * m)
    e = sh
    m_, v_ = e.mean(), e.var(ddof=1)
    m4 = np.mean((e - m_) ** 4)
    rows.append({"m": m, "n_obs": 2 * m, "mc_mean": float(m_), "mc_mean_se": float(e.std(ddof=1) / math.sqrt(len(e))),
                 "mean": sig2 / 2, "var_mc": float(v_), "var_mc_se": float(math.sqrt((m4 - v_ * v_) / len(e))),
                 "var_formula": sig2**2 / (2 * m), "corrected_mean": float(2 * m_)})
out["neyman_scott"] = {"sigma2": sig2, "M": M // 4, "rows": rows}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for key in ("poisson_nb", "exp_gamma", "normal_t5"):
    for rr in out[key]["rows"]:
        cn = rr["cover_naive"]
        print(key, rr["n"], cn["p_hat"] if isinstance(cn, dict) else cn, rr.get("naive_exact"), rr["cover_sandwich"],
              round(rr["nvar_mc"], 3), out[key]["avar_sandwich"])
print(out["normal_t5"]["mu_star_numeric"], out["normal_t5"]["sigma2_star_numeric"])
for rr in out["neyman_scott"]["rows"]:
    print(rr["m"], rr["mc_mean"], rr["var_mc"], rr["var_formula"])
print(viol)
save("misspec", out)
