"""check_12_examples.py — разобранные примеры главы 12.

  * Пример 12.1 (канонический): гамма-распределение — Ньютон и подсчёт итераций; наблюдаемая и ожидаемая
    информация; сравнение со scipy.stats.gamma.fit (в check_12_theory.py) — здесь разбор одной выборки;
  * Пример 12.2 (реальные данные): гибель от удара копытом (Борткевич, 1898) и α-частицы (Резерфорд и
    Гейгер, 1910) — ОМП Пуассона, интервалы Вальда и отношения правдоподобия, критерий χ² Пирсона;
    данные — опубликованные таблицы частот;
  * Пример 12.3 (надёжность): экспоненциальные наработки с цензурированием по времени —
    ОМП d/ΣT_i против наивных оценок; Монте-Карло: смещение, RMSE, покрытие;
  * Пример 12.4 (временной ряд): AR(1) — условная ОМП (МНК), точная гауссовская ОМП, Юла–Уокера;
    сверка с statsmodels AutoReg на одном ряде;
  * Пример 12.5 (ML): смесь двух нормальных законов — EM-алгоритм: монотонность правдоподобия
    на каждой итерации (Th. 12.9), сверка с sklearn GaussianMixture, неограниченность правдоподобия.
"""
import math
import warnings

import numpy as np
from scipy import optimize, special, stats

from common import DATA, mc_check, rng, save

R = rng(4)
Z = float(stats.norm.ppf(0.975))
C95 = float(stats.chi2.ppf(0.95, 1))
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def msumm(est, E):
    return {"mc_mean": float(est.mean()), "mc_mean_se": float(est.std(ddof=1) / math.sqrt(len(est))), "mean": float(E)}


# ---------- Пример 12.1: гамма, одна выборка ---------------------------------------------------------------
x = R.gamma(3.0, 2.0, 60)
s = math.log(x.mean()) - np.log(x).mean()
k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
its = [k]
for _ in range(8):
    k -= (math.log(k) - special.digamma(k) - s) / (1 / k - special.polygamma(1, k))
    its.append(k)
th = x.mean() / k
n = len(x)
I1 = np.array([[special.polygamma(1, k), 1 / th], [1 / th, k / th**2]])              # ожидаемая в θ̂
# наблюдаемая: −∂² ℓ_n / n в θ̂ (ℓ = −ln Γ(k) − k ln θ + (k−1) ln x − x/θ)
Jobs = np.array([[special.polygamma(1, k), 1 / th], [1 / th, -k / th**2 + 2 * x.mean() / th**3]])
cov = np.linalg.inv(n * I1)
out["gamma_one"] = {"n": n, "xbar": float(x.mean()), "mean_log": float(np.log(x).mean()), "s": s,
                    "newton": [float(v) for v in its], "newton_steps_to_1e12": int(np.argmax(np.abs(np.diff(its)) < 1e-12) + 1),
                    "k": k, "theta": th, "se_k": float(math.sqrt(cov[0, 0])), "se_theta": float(math.sqrt(cov[1, 1])),
                    "corr": float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1])),
                    "obs_minus_exp_max": float(np.max(np.abs(Jobs - I1))),
                    "mom_k": float(x.mean() ** 2 / x.var()), "mom_theta": float(x.var() / x.mean())}
chk("gamma_obs_eq_exp", out["gamma_one"]["obs_minus_exp_max"] < 1e-12)     # в ОМП: x̄ = kθ ⇒ совпадают
np.save(f"{DATA}/gamma_one.npy", x)


# ---------- Пример 12.2: данные Пуассона ----------------------------------------------------------------
def poisson_fit(counts, pool_from):
    k = np.arange(len(counts))
    counts = np.asarray(counts)
    n = int(counts.sum())
    S = int((k * counts).sum())
    lam = S / n
    ll = lambda l: S * math.log(l) - n * l
    lo = optimize.brentq(lambda l: 2 * (ll(lam) - ll(l)) - C95, 1e-6, lam)
    hi = optimize.brentq(lambda l: 2 * (ll(lam) - ll(l)) - C95, lam, 10 * lam + 10)
    pk = stats.poisson.pmf(k, lam)
    pk[-1] = stats.poisson.sf(len(counts) - 2, lam)                     # последний класс — «и больше»
    exp_c = n * pk
    o = np.concatenate([counts[:pool_from], [counts[pool_from:].sum()]])
    e = np.concatenate([exp_c[:pool_from], [exp_c[pool_from:].sum()]])
    chi2 = float(np.sum((o - e) ** 2 / e))
    df = len(o) - 2
    return {"n": n, "S": S, "lam": lam, "se": math.sqrt(lam / n), "wald": [lam - Z * math.sqrt(lam / n), lam + Z * math.sqrt(lam / n)],
            "lr": [lo, hi], "observed": counts.tolist(), "expected": exp_c.tolist(), "pooled_from": pool_from,
            "chi2": chi2, "df": df, "pvalue": float(stats.chi2.sf(chi2, df)), "var_over_mean": float(
                np.sum(counts * (k - lam) ** 2) / (n - 1) / lam)}


horse = [109, 65, 22, 3, 1]                                              # 0, 1, 2, 3, 4 гибели за корпус-год
out["horse"] = poisson_fit(horse, 3)
out["horse"]["source"] = "Bortkiewicz (1898), 10 корпусов × 20 лет; таблица частот по Фишеру"
chk("horse_n", out["horse"]["n"] == 200)
rg = [57, 203, 383, 525, 532, 408, 273, 139, 45, 27, 10, 4, 0, 1, 1]     # 0 … 14 частиц за интервал 7.5 с
out["rutherford"] = poisson_fit(rg, 11)
out["rutherford"]["source"] = "Rutherford, Geiger (1910), 2608 интервалов по 1/8 минуты"
chk("rg_n", out["rutherford"]["n"] == 2608)

# ---------- Пример 12.3: цензурирование ---------------------------------------------------------------
lam_c, T, nc = 1 / 1000, 800.0, 50
M = 20_000
t = R.exponential(1 / lam_c, (M, nc))
obs = np.minimum(t, T)
d = (t <= T).sum(1)
ttt = obs.sum(1)                                                         # суммарное время испытаний
mle = d / ttt
naive_fail = np.array([1 / t[i][t[i] <= T].mean() if d[i] > 0 else np.nan for i in range(M)])
naive_all = 1 / obs.mean(1)                                              # «цензурированные — как отказы»
ok = d > 0
se = np.sqrt(d) / ttt                                                    # наблюдаемая информация d/λ̂²
cov = np.abs(mle - lam_c) <= Z * se
p_fail = 1 - math.exp(-lam_c * T)
out["censoring"] = {"lam": lam_c, "T": T, "n": nc, "M": M, "p_fail": p_fail,
                    "d": mc_check(int(d.sum()), M * nc, p_fail),
                    "share_no_failures": float(1 - ok.mean()),
                    "mean_life_true": 1 / lam_c,
                    "mle": {"mean_life_median": float(np.median(1 / mle[ok])), "bias_rel": float(mle[ok].mean() / lam_c - 1),
                            "rmse_rel": float(np.sqrt(np.mean((mle[ok] / lam_c - 1) ** 2)))},
                    "naive_fail": {"mean_life_median": float(np.median(1 / naive_fail[ok])),
                                   "bias_rel": float(np.nanmean(naive_fail) / lam_c - 1),
                                   "rmse_rel": float(np.sqrt(np.nanmean((naive_fail / lam_c - 1) ** 2)))},
                    "naive_all": {"mean_life_median": float(np.median(1 / naive_all)), "bias_rel": float(naive_all.mean() / lam_c - 1),
                                  "rmse_rel": float(np.sqrt(np.mean((naive_all / lam_c - 1) ** 2)))},
                    "wald_cover": float(cov[ok].mean()), "avar_rel": 1 / p_fail}
np.savez_compressed(f"{DATA}/censor_mc.npz", mle_life=1 / mle[ok], naive_fail_life=1 / naive_fail[ok],
                    naive_all_life=1 / naive_all[ok])
# одна выборка для рисунка
np.savez_compressed(f"{DATA}/censor_one.npz", t=t[0], T=T)
out["censoring"]["one"] = {"d": int(d[0]), "ttt": float(ttt[0]), "mle_life": float(ttt[0] / d[0]),
                           "naive_fail_life": float(t[0][t[0] <= T].mean()), "naive_all_life": float(obs[0].mean())}

# ---------- Пример 12.4: AR(1) ---------------------------------------------------------------------------
phi0 = 0.7
grid = np.linspace(-0.9995, 0.9995, 4001)
ar = []
for n in (50, 200, 1000):
    Ma = 4000
    x = np.empty((Ma, n))
    x[:, 0] = R.standard_normal(Ma) / math.sqrt(1 - phi0**2)
    e = R.standard_normal((Ma, n))
    for i in range(1, n):
        x[:, i] = phi0 * x[:, i - 1] + e[:, i]
    B = (x[:, 1:] * x[:, :-1]).sum(1)
    C = (x[:, :-1] ** 2).sum(1)
    A = (x[:, 1:] ** 2).sum(1)
    x1 = x[:, 0] ** 2
    cond = B / C
    yw = B / (x**2).sum(1)
    Q = (1 - grid[None, :] ** 2) * x1[:, None] + A[:, None] - 2 * grid[None, :] * B[:, None] + grid[None, :] ** 2 * C[:, None]
    prof = 0.5 * np.log(1 - grid[None, :] ** 2) - n / 2 * np.log(Q / n)
    j = np.clip(prof.argmax(1), 1, len(grid) - 2)
    y0, y1, y2 = prof[np.arange(Ma), j - 1], prof[np.arange(Ma), j], prof[np.arange(Ma), j + 1]
    h = grid[1] - grid[0]
    exact = grid[j] + h * (y0 - y2) / (2 * (y0 - 2 * y1 + y2))           # параболическое уточнение
    row = {"n": n, "M": Ma, "avar": 1 - phi0**2, "bias_approx": -2 * phi0 / n}
    for nm, est in (("cond", cond), ("exact", exact), ("yw", yw)):
        row[nm] = {"bias": float(est.mean() - phi0), "sd": float(est.std(ddof=1)),
                   "rmse": float(np.sqrt(np.mean((est - phi0) ** 2))), "nvar": float(n * est.var(ddof=1)),
                   "cover": float((np.abs(est - phi0) <= Z * np.sqrt((1 - np.clip(est, -0.999, 0.999) ** 2) / n)).mean())}
    row["max_abs_cond_minus_exact"] = float(np.max(np.abs(cond - exact)))
    ar.append(row)
    if n == 200:
        series = x[0].copy()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from statsmodels.tsa.ar_model import AutoReg
    sm_phi = float(AutoReg(series, lags=1, trend="n").fit().params[0])
my_phi = float((series[1:] * series[:-1]).sum() / (series[:-1] ** 2).sum())
out["ar1"] = {"phi": phi0, "rows": ar, "statsmodels_phi": sm_phi, "own_phi": my_phi}
chk("ar1_statsmodels", abs(sm_phi - my_phi) < 1e-10)

# ---------- Пример 12.5: EM для смеси двух нормальных ---------------------------------------------------
w0, m0, s0 = np.array([0.4, 0.6]), np.array([-1.0, 2.0]), np.array([0.6, 1.0])


def sample_mix(n, size=None):
    shape = (n,) if size is None else (size, n)
    z = R.random(shape) < w0[0]
    return np.where(z, R.normal(m0[0], s0[0], shape), R.normal(m0[1], s0[1], shape))


def npdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))


def loglik(x, w, m, s):
    dens = w[..., None, :] * npdf(x[..., :, None], m[..., None, :], s[..., None, :])
    return np.log(dens.sum(-1)).sum(-1)


def em(x, w, m, s, iters):
    lls = []
    for _ in range(iters):
        dens = w[..., None, :] * npdf(x[..., :, None], m[..., None, :], s[..., None, :])
        tot = dens.sum(-1, keepdims=True)
        lls.append(np.log(tot[..., 0]).sum(-1))                          # ℓ в текущих параметрах
        g = dens / tot                                                   # E-шаг: ответственности
        nk = g.sum(-2)
        w = nk / x.shape[-1]                                             # M-шаг: взвешенные ОМП
        m = (g * x[..., :, None]).sum(-2) / nk
        s = np.sqrt((g * (x[..., :, None] - m[..., None, :]) ** 2).sum(-2) / nk)
    lls.append(loglik(x, w, m, s))
    return w, m, s, np.array(lls)


x = sample_mix(500)
np.save(f"{DATA}/mix_x.npy", x)
starts = [([0.5, 0.5], [-3.0, 3.0], [1.0, 1.0]), ([0.5, 0.5], [0.0, 0.5], [2.0, 2.0]),
          ([0.9, 0.1], [1.5, 2.5], [0.5, 0.5]), ([0.5, 0.5], [x.min(), x.max()], [0.3, 0.3])]
runs = []
for st in starts:
    w, m, s, lls = em(x, *(np.array(v) for v in st), 300)
    order = np.argsort(m)
    dmono = np.diff(lls)
    chk("em_monotone", bool(np.all(dmono >= -1e-9)))
    runs.append({"start": [list(map(float, v)) for v in st], "w": w[order].tolist(), "m": m[order].tolist(),
                 "s": s[order].tolist(), "loglik": float(lls[-1]), "loglik_path": lls[:201].tolist(),
                 "min_increment": float(dmono.min()), "iters_to_1e8": int(np.argmax(np.abs(dmono) < 1e-8) + 1)})
best = max(runs, key=lambda r_: r_["loglik"])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(2, tol=1e-12, max_iter=5000, n_init=10, random_state=0).fit(x[:, None])
o = np.argsort(gm.means_.ravel())
sk = {"w": gm.weights_[o].tolist(), "m": gm.means_.ravel()[o].tolist(), "s": np.sqrt(gm.covariances_.ravel()[o]).tolist(),
      "loglik": float(gm.score(x[:, None]) * len(x))}
out["mixture"] = {"n": len(x), "true": {"w": w0.tolist(), "m": m0.tolist(), "s": s0.tolist()}, "runs": runs,
                  "best": best, "sklearn": sk,
                  "max_param_diff_sklearn": float(max(np.max(np.abs(np.array(best[k_]) - np.array(sk[k_]))) for k_ in ("w", "m", "s"))),
                  "true_loglik": float(loglik(x, w0, m0, s0))}
chk("em_vs_sklearn", out["mixture"]["max_param_diff_sklearn"] < 1e-4)
# неограниченность: компонента с центром в точке данных и σ → 0
sing = []
for sg in (1e-2, 1e-10, 1e-25, 1e-50):
    sing.append({"sigma1": sg, "loglik": float(loglik(x, np.array([0.01, 0.99]), np.array([x[0], x.mean()]),
                                                       np.array([sg, x.std()])))})
chk("unbounded", sing[-1]["loglik"] > best["loglik"])
out["mixture"]["singular"] = sing
# точность EM против n (MC, общий старт из квантилей)
acc = []
for n in (200, 2000):
    Mm = 300
    X = sample_mix(n, Mm)
    q = np.quantile(X, [0.25, 0.75], axis=1).T
    w, m, s, _ = em(X, np.full((Mm, 2), 0.5), q, np.full((Mm, 2), X.std(1)[:, None]), 300)
    order = np.argsort(m, axis=1)
    m = np.take_along_axis(m, order, 1)
    w = np.take_along_axis(w, order, 1)
    acc.append({"n": n, "M": Mm, "m1_bias": float(m[:, 0].mean() - m0[0]), "m1_sd": float(m[:, 0].std(ddof=1)),
                "w1_bias": float(w[:, 0].mean() - w0[0]), "w1_sd": float(w[:, 0].std(ddof=1)),
                "sqrt_n_sd_m1": float(math.sqrt(n) * m[:, 0].std(ddof=1))})
out["mixture"]["accuracy"] = acc

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out["gamma_one"]["k"], out["gamma_one"]["theta"], out["gamma_one"]["newton_steps_to_1e12"], out["gamma_one"]["se_k"])
for key in ("horse", "rutherford"):
    h = out[key]
    print(key, h["S"], h["lam"], h["wald"], h["lr"], h["chi2"], h["df"], h["pvalue"], h["var_over_mean"])
c = out["censoring"]
print(c["d"]["p_hat"], c["p_fail"], c["share_no_failures"], c["mle"], c["naive_fail"], c["naive_all"], c["wald_cover"])
for r_ in ar:
    print(r_["n"], {k_: (round(r_[k_]["bias"], 4), round(r_[k_]["rmse"], 4), round(r_[k_]["cover"], 3)) for k_ in ("cond", "exact", "yw")})
print(sm_phi, my_phi)
for r_ in runs:
    print(r_["loglik"], r_["m"], r_["iters_to_1e8"], r_["min_increment"])
print(sk, out["mixture"]["max_param_diff_sklearn"], sing, acc)
print(viol)
save("examples", out)
