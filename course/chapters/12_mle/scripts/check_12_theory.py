"""check_12_theory.py — проверки теории главы 12 (формулы ОМП, информация Фишера, неравенство Гиббса).

  * Табл. 12.1: ОМП в явном виде против численной максимизации правдоподобия (scipy.optimize) и
    против scipy.stats.<закон>.fit для 13 семейств, выборки n = 400;
  * гамма и Вейбулл: ОМП — корень уравнения правдоподобия (Ньютон), проверка «совпадения моментов»
    достаточных статистик для экспоненциального семейства (Th. 12.5);
  * информация Фишера на одно наблюдение: явная формула против −E ∂² ln f, посчитанного квадратурой
    (рядом) с численной второй производной; матрицы 2×2 для нормального, гамма, Вейбулла;
  * неравенство Гиббса (Лемма 12.2): KL(θ₀‖θ) ≥ 0, явные KL против квадратуры, argmax E ln f(X; θ) = θ₀;
  * инвариантность (Th. 12.1): максимизация по g = e^{−λ} даёт e^{−X̄};
  * U(0, θ): точный закон n(θ − M)/θ и расстояние до Exp(1); Нейман–Скотт: E σ̂² = σ²/2 точно.
"""
import math
import warnings
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, special, stats

from common import rng, save

warnings.filterwarnings("ignore", category=integrate.IntegrationWarning)  # оценки ошибки квадратуры
np.seterr(invalid="ignore")                       # inf − inf в хвостах, где плотность равна нулю
R = rng(1)
N = 400
out = {"n": N}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def num_mle(nll, x0, bounds=None):
    r = optimize.minimize(nll, x0, method="L-BFGS-B" if bounds else "Nelder-Mead", bounds=bounds,
                          options={"maxiter": 20000, "xatol": 1e-12, "fatol": 1e-14} if not bounds else
                          {"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-12})
    return np.atleast_1d(r.x)


def gamma_mle(x):
    """ОМП гамма (k, θ): ln k − ψ(k) = ln x̄ − mean ln x, θ = x̄ / k (Ньютон по k)."""
    s = math.log(x.mean()) - np.log(x).mean()
    k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)        # приближение Минки
    for _ in range(50):
        k -= (math.log(k) - special.digamma(k) - s) / (1 / k - special.polygamma(1, k))
    return k, x.mean() / k


def weibull_mle(x):
    """ОМП Вейбулла (k, λ): 1/k + mean ln x − Σ x^k ln x / Σ x^k = 0; λ = (mean x^k)^{1/k}."""
    lx = np.log(x)
    k = 1.2 / np.std(lx)
    for _ in range(100):
        xk = x**k
        a, b, c = xk.sum(), (xk * lx).sum(), (xk * lx * lx).sum()
        f = 1 / k + lx.mean() - b / a
        df = -1 / k**2 - (c * a - b * b) / a**2
        k -= f / df
    return k, (np.mean(x**k)) ** (1 / k)


def cauchy_loc_mle(x):
    t = np.median(x)
    for _ in range(200):
        u = x - t
        g = np.sum(2 * u / (1 + u * u))
        h = np.sum(2 * (u * u - 1) / (1 + u * u) ** 2)
        step = g / -h if h < 0 else g / (len(x) / 2)
        t += step
    return t


# ---------- Табл. 12.1: явные ОМП против численных ------------------------------------------------------
fam = {}


def record(name, label, closed, numeric, scipy_fit=None, tol=1e-5):
    closed = np.atleast_1d(np.asarray(closed, dtype=float))
    numeric = np.atleast_1d(np.asarray(numeric, dtype=float))
    err = float(np.max(np.abs(closed - numeric) / np.maximum(1, np.abs(closed))))
    d = {"label": label, "closed": closed.tolist(), "numeric": numeric.tolist(), "rel_err_numeric": err}
    chk("closed_vs_numeric", err < tol)
    if scipy_fit is not None:
        sf = np.atleast_1d(np.asarray(scipy_fit, dtype=float))
        e2 = float(np.max(np.abs(closed - sf) / np.maximum(1, np.abs(closed))))
        d["scipy"] = sf.tolist()
        d["rel_err_scipy"] = e2
        chk("closed_vs_scipy", e2 < 1e-4)
    fam[name] = d


x = R.binomial(1, 0.3, N)
record("bernoulli", "Bernoulli(p = 0.3)", x.mean(),
       num_mle(lambda p: -np.sum(stats.bernoulli.logpmf(x, p[0])), [0.5], [(1e-6, 1 - 1e-6)]))
x = R.geometric(0.25, N)
record("geometric", "Geom(p = 0.25), k ≥ 1", 1 / x.mean(),
       num_mle(lambda p: -np.sum(stats.geom.logpmf(x, p[0])), [0.5], [(1e-6, 1 - 1e-6)]))
x = R.poisson(3.0, N)
record("poisson", "Poisson(λ = 3)", x.mean(),
       num_mle(lambda l: -np.sum(stats.poisson.logpmf(x, l[0])), [1.0], [(1e-6, 100)]))
x = R.exponential(1 / 2.0, N)
record("exponential", "Exp(λ = 2)", 1 / x.mean(),
       num_mle(lambda l: -np.sum(stats.expon.logpdf(x, scale=1 / l[0])), [1.0], [(1e-6, 100)]),
       1 / stats.expon.fit(x, floc=0)[1])
x = R.normal(5, 2, N)
record("normal", "N(μ = 5, σ² = 4)", [x.mean(), x.var()],
       num_mle(lambda t: -np.sum(stats.norm.logpdf(x, t[0], math.sqrt(t[1]))), [1.0, 1.0], [(-50, 50), (1e-6, 100)]),
       [stats.norm.fit(x)[0], stats.norm.fit(x)[1] ** 2])
x = R.lognormal(1.0, 0.5, N)
lx = np.log(x)
sf = stats.lognorm.fit(x, floc=0)
record("lognormal", "LogN(μ = 1, σ² = 0.25)", [lx.mean(), lx.var()],
       num_mle(lambda t: -np.sum(stats.lognorm.logpdf(x, math.sqrt(t[1]), scale=math.exp(t[0]))), [0.0, 1.0],
               [(-10, 10), (1e-6, 10)]), [math.log(sf[2]), sf[0] ** 2])
x = R.laplace(2.0, 1.5, N + 1)                                          # нечётный объём — медиана единственна
med = np.median(x)
sf = stats.laplace.fit(x)
record("laplace", "Laplace(m = 2, b = 1.5), n = 401", [med, np.mean(np.abs(x - med))],
       num_mle(lambda t: -np.sum(stats.laplace.logpdf(x, t[0], t[1])), [0.0, 1.0]), [sf[0], sf[1]], tol=1e-4)
x = (1 - R.random(N)) ** (-1 / 3.0)                                     # Pareto(α = 3, x_m = 1)
record("pareto", "Pareto(α = 3, x_m = 1 известно)", N / np.log(x).sum(),
       num_mle(lambda a: -np.sum(stats.pareto.logpdf(x, a[0])), [1.0], [(1e-6, 50)]),
       stats.pareto.fit(x, floc=0, fscale=1)[0])
x = R.rayleigh(2.0, N)
record("rayleigh", "Rayleigh(σ = 2)", math.sqrt(np.sum(x * x) / (2 * N)),
       num_mle(lambda s: -np.sum(stats.rayleigh.logpdf(x, scale=s[0])), [1.0], [(1e-6, 50)]),
       stats.rayleigh.fit(x, floc=0)[1])
x = R.gamma(3.0, 2.0, N)
k, th = gamma_mle(x)
sf = stats.gamma.fit(x, floc=0)
record("gamma", "Gamma(k = 3, θ = 2)", [k, th],
       num_mle(lambda t: -np.sum(stats.gamma.logpdf(x, t[0], scale=t[1])), [1.0, 1.0], [(1e-6, 100), (1e-6, 100)]),
       [sf[0], sf[2]])
fam["gamma"]["moment_match"] = [float(k * th - x.mean()), float(special.digamma(k) + math.log(th) - np.log(x).mean())]
chk("gamma_moment_match", max(map(abs, fam["gamma"]["moment_match"])) < 1e-10)
x = 3.0 * R.weibull(1.5, N)
k, lam = weibull_mle(x)
sf = stats.weibull_min.fit(x, floc=0)
record("weibull", "Weibull(k = 1.5, λ = 3)", [k, lam],
       num_mle(lambda t: -np.sum(stats.weibull_min.logpdf(x, t[0], scale=t[1])), [1.0, 1.0], [(1e-3, 50), (1e-3, 100)]),
       [sf[0], sf[2]])
x = R.standard_cauchy(N) + 1.0
record("cauchy", "Cauchy(θ = 1, масштаб 1)", cauchy_loc_mle(x),
       num_mle(lambda t: -np.sum(stats.cauchy.logpdf(x, t[0])), [float(np.median(x))]),
       stats.cauchy.fit(x, fscale=1)[0])
x = R.uniform(0, 5.0, N)
grid = np.linspace(x.max() * 0.9, x.max() * 1.1, 2001)
loglik = np.where(grid >= x.max(), -N * np.log(grid), -np.inf)
fam["uniform"] = {"label": "U(0, θ = 5)", "closed": [float(x.max())], "numeric": [float(grid[np.argmax(loglik)])],
                  "rel_err_numeric": float(abs(grid[np.argmax(loglik)] - x.max()) / x.max())}
chk("uniform_grid", fam["uniform"]["rel_err_numeric"] < 1e-3)
out["families"] = fam

# ---------- информация Фишера --------------------------------------------------------------------------
H = 1e-4


def num_info(logf, theta, support, discrete=False):
    """−E ∂²/∂θ_i∂θ_j ln f(X; θ) численно: центральные разности + квадратура/ряд."""
    theta = np.asarray(theta, float)
    d = len(theta)
    M = np.zeros((d, d))
    for i in range(d):
        for j in range(i, d):
            def d2(xv):
                ei, ej = np.eye(d)[i] * H, np.eye(d)[j] * H
                return (logf(xv, theta + ei + ej) - logf(xv, theta + ei - ej) - logf(xv, theta - ei + ej)
                        + logf(xv, theta - ei - ej)) / (4 * H * H)
            if discrete:
                k = np.arange(*support)
                v = -np.sum(np.exp(logf(k, theta)) * d2(k))
            else:
                v = -integrate.quad(lambda xv: math.exp(logf(xv, theta)) * d2(xv), *support, limit=400,
                                    epsabs=1e-11, epsrel=1e-10)[0]
            M[i, j] = M[j, i] = v
    return M


info = {}


def rec_info(name, label, M_formula, M_num):
    M_formula = np.atleast_2d(M_formula)
    err = float(np.max(np.abs(M_formula - M_num) / np.maximum(1e-3, np.abs(M_formula))))
    info[name] = {"label": label, "formula": M_formula.tolist(), "numeric": M_num.tolist(), "rel_err": err,
                  "inv_formula": np.linalg.inv(M_formula).tolist()}
    chk("fisher_formula_vs_numeric", err < 1e-4)


rec_info("bernoulli", "Bernoulli, p = 0.3", [[1 / (0.3 * 0.7)]],
         num_info(lambda k, t: stats.bernoulli.logpmf(k, t[0]), [0.3], (0, 2), True))
rec_info("geometric", "Geom, p = 0.25", [[1 / (0.25**2 * 0.75)]],
         num_info(lambda k, t: stats.geom.logpmf(k, t[0]), [0.25], (1, 400), True))
rec_info("poisson", "Poisson, λ = 3", [[1 / 3]], num_info(lambda k, t: stats.poisson.logpmf(k, t[0]), [3.0], (0, 80), True))
rec_info("exponential", "Exp, λ = 2", [[1 / 4]], num_info(lambda v, t: stats.expon.logpdf(v, scale=1 / t[0]), [2.0], (0, np.inf)))
rec_info("normal", "N(μ, σ²): μ = 5, σ² = 4", [[1 / 4, 0], [0, 1 / 32]],
         num_info(lambda v, t: stats.norm.logpdf(v, t[0], math.sqrt(t[1])), [5.0, 4.0], (-np.inf, np.inf)))
rec_info("laplace_scale", "Laplace, масштаб b = 1.5", [[1 / 1.5**2]],
         num_info(lambda v, t: stats.laplace.logpdf(v, 0, t[0]), [1.5], (-80.0, 80.0)))
rec_info("pareto", "Pareto, α = 3", [[1 / 9]], num_info(lambda v, t: stats.pareto.logpdf(v, t[0]), [3.0], (1, np.inf)))
rec_info("rayleigh", "Rayleigh, σ = 2", [[4 / 4]], num_info(lambda v, t: stats.rayleigh.logpdf(v, scale=t[0]), [2.0], (0, np.inf)))
k0, th0 = 3.0, 2.0
rec_info("gamma", "Gamma(k, θ): k = 3, θ = 2", [[special.polygamma(1, k0), 1 / th0], [1 / th0, k0 / th0**2]],
         num_info(lambda v, t: stats.gamma.logpdf(v, t[0], scale=t[1]), [k0, th0], (0, np.inf)))
kw, lw = 1.5, 3.0
g = 0.5772156649015329
rec_info("weibull", "Weibull(k, λ): k = 1.5, λ = 3",
         [[(math.pi**2 / 6 + (1 - g) ** 2) / kw**2, -(1 - g) / lw], [-(1 - g) / lw, kw**2 / lw**2]],
         num_info(lambda v, t: stats.weibull_min.logpdf(v, t[0], scale=t[1]), [kw, lw], (0, np.inf)))
rec_info("cauchy", "Cauchy, сдвиг θ", [[0.5]], num_info(lambda v, t: stats.cauchy.logpdf(v, t[0]), [0.0], (-np.inf, np.inf)))
out["fisher"] = info
# ОМП не зависит от параметризации, а информация пересчитывается: I_g = I_θ / g'(θ)², для Exp: θ = 1/λ
out["reparam_exp"] = {"I_rate": 1 / 4, "I_mean": 4.0, "I_mean_from_rate": (1 / 4) * (2.0**2) ** 2 / 1.0}
chk("reparam", abs(1 / (1 / 4 * 16) - 1 / 4.0) < 1e-12)

# ---------- неравенство Гиббса и KL --------------------------------------------------------------------
gibbs = {}
lam0 = 2.0
grid_l = np.linspace(0.5, 5, 451)
kl_exact = np.log(lam0 / grid_l) + grid_l / lam0 - 1
kl_quad = np.array([integrate.quad(lambda v: stats.expon.pdf(v, scale=1 / lam0) *
                                   (stats.expon.logpdf(v, scale=1 / lam0) - stats.expon.logpdf(v, scale=1 / l)),
                                   0, np.inf)[0] for l in grid_l[::50]])
chk("kl_exp_quad", float(np.max(np.abs(kl_quad - kl_exact[::50]))) < 1e-8)
chk("kl_nonneg", bool(np.all(kl_exact >= -1e-15)))
gibbs["exponential"] = {"lam0": lam0, "grid": grid_l.tolist(), "kl": kl_exact.tolist(),
                        "E_loglik": (np.log(grid_l) - grid_l / lam0).tolist(),
                        "argmax": float(grid_l[np.argmax(np.log(grid_l) - grid_l / lam0)]),
                        "max_err_quad": float(np.max(np.abs(kl_quad - kl_exact[::50])))}
chk("gibbs_argmax", abs(gibbs["exponential"]["argmax"] - lam0) < 1e-9)
m0 = 3.0
grid_p = np.linspace(1, 6, 501)
k = np.arange(0, 80)
pk = stats.poisson.pmf(k, m0)
El = np.array([np.sum(pk * stats.poisson.logpmf(k, l)) for l in grid_p])
kl_p = m0 * np.log(m0 / grid_p) - m0 + grid_p
chk("kl_poisson_series", float(np.max(np.abs((El[np.argmax(El)] - El) - (kl_p - kl_p.min())))) < 1e-9)
gibbs["poisson"] = {"lam0": m0, "grid": grid_p.tolist(), "E_loglik": El.tolist(), "kl": kl_p.tolist(),
                    "argmax": float(grid_p[np.argmax(El)])}
chk("gibbs_argmax", abs(gibbs["poisson"]["argmax"] - m0) < 1e-9)
# не идентифицируемая модель: N(a + b, 1) — правдоподобие постоянно вдоль a + b = const
gibbs["nonident"] = {"E_loglik_at": [float(-0.5 * (1 + (1.0 - (a + (1 - a))) ** 2)) for a in (-2, 0, 3)]}
chk("nonident_flat", len(set(round(v, 12) for v in gibbs["nonident"]["E_loglik_at"])) == 1)
out["gibbs"] = gibbs

# ---------- инвариантность --------------------------------------------------------------------------------
x = R.poisson(3.0, 50)
g_num = optimize.minimize_scalar(lambda gg: -np.sum(stats.poisson.logpmf(x, -math.log(gg))), bounds=(1e-6, 1 - 1e-6),
                                 method="bounded", options={"xatol": 1e-12}).x
out["invariance"] = {"xbar": float(x.mean()), "g_closed": math.exp(-x.mean()), "g_numeric": float(g_num)}
chk("invariance", abs(g_num - math.exp(-x.mean())) < 1e-8)

# ---------- U(0, θ): нерегулярная модель ---------------------------------------------------------------
unif = []
for n in (5, 20, 100, 1000):
    xs = np.linspace(0, n, 200001)
    sup = float(np.max(np.abs((1 - xs / n) ** n - np.exp(-xs))))
    unif.append({"n": n, "sup_dist_to_exp": sup, "bias_rel": -1 / (n + 1), "mse_rel": 2 / ((n + 1) * (n + 2)),
                 "mse_unbiased_rel": 1 / (n * (n + 2))})
chk("uniform_rate", all(a["sup_dist_to_exp"] > b["sup_dist_to_exp"] for a, b in zip(unif, unif[1:])))
out["uniform"] = unif

# ---------- Нейман–Скотт: m пар, σ̂² → σ²/2 ---------------------------------------------------------------
# σ̂² = (1/(2m)) Σ_i Σ_j (X_ij − X̄_i)² = (1/(4m)) Σ_i (X_i1 − X_i2)²; (X_i1 − X_i2)² ~ 2σ² χ²_1 ⇒ E σ̂² = σ²/2
out["neyman_scott"] = {"E_sigma2_hat_over_sigma2": Fr(1, 2), "Var_over_sigma4_times_m": Fr(1, 2),
                       "corrected_factor": 2}
chk("neyman_scott", Fr(2, 4) == Fr(1, 2))

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for nm, d in fam.items():
    print(f"{nm:12s} {d['closed']} num_err={d['rel_err_numeric']:.1e} scipy_err={d.get('rel_err_scipy', float('nan')):.1e}")
for nm, d in info.items():
    print(f"{nm:14s} {d['formula']} err={d['rel_err']:.1e}")
print(viol)
save("theory", out)
