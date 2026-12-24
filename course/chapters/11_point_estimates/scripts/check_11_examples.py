"""check_11_examples.py — разобранные примеры главы 11.

  * Пример 11.2 (немецкие танки): разобранный случай {19, 40, 42, 60}; Монте-Карло для N = 300, k = 15
    (выбор без возвращения): T = m(1 + 1/k) − 1 и 2X̄ − 1 — средние и дисперсии против точных формул;
    исторические данные (Ruggles & Brodie, 1947) — только хранятся, не вычисляются;
  * Пример 11.3 (AR(1), Утв. 11.14): точная Var X̄ и E s² для стационарного AR(1) против MC (M = 20 000 траекторий),
    эффективный объём выборки, покрытие наивного интервала X̄ ± 1.96 s/√n и интервала с верной дисперсией;
  * Пример 11.4 (Джеймс–Стейн): точный риск через ряд Пуассона для нецентрального χ², MC при d = 10;
    эмпирический Байес для d = 50 групп;
  * пример 11.5, складной нож (jackknife, Утв. 11.15) для λ̂ = 1/X̄ экспоненциального закона: точное смещение −λ/((n−1)(n−2)) и MC.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(5)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def summ(est, E, V):
    est = np.asarray(est, dtype=float)
    m, v = est.mean(), est.var(ddof=1)
    m4 = np.mean((est - m) ** 4)
    return {"mc_mean": float(m), "mc_mean_se": float(est.std(ddof=1) / math.sqrt(len(est))), "mean": float(E),
            "var_mc": float(v), "var_mc_se": float(math.sqrt(max(m4 - v * v, 0) / len(est))), "var_formula": float(V)}


# ---------- Пример 11.2: немецкие танки -------------------------------------------------------------------
serials = [19, 40, 42, 60]
k = len(serials)
m = max(serials)
tank = {"serials": serials, "k": k, "max": m, "T": m * (1 + 1 / k) - 1, "mom": 2 * sum(serials) / k - 1,
        "sd_T_plugin": math.sqrt((m - k) * (m + 1) / (k * (k + 2)))}
N, k2, M = 300, 15, 100_000
keys = R.random((M, N)).argsort(axis=1)[:, :k2] + 1                   # k2 различных номеров из 1..N
T = keys.max(axis=1) * (1 + 1 / k2) - 1
Mo = 2 * keys.mean(axis=1) - 1
tank["sim"] = {"N": N, "k": k2, "M": M, "sd_T": float(T.std(ddof=1)), "sd_mom": float(Mo.std(ddof=1)),
               "sd_T_exact": math.sqrt((N - k2) * (N + 1) / (k2 * (k2 + 2))),
               "sd_mom_exact": math.sqrt((N + 1) * (N - k2) / (3 * k2)), "T": summ(T, N, (N - k2) * (N + 1) / (k2 * (k2 + 2))),
               "mom": summ(Mo, N, (N + 1) * (N - k2) / (3 * k2)),
               "P_T_within_10pct": float((np.abs(T - N) <= 0.1 * N).mean()),
               "P_mom_within_10pct": float((np.abs(Mo - N) <= 0.1 * N).mean())}
np.savez_compressed(f"{DATA}/tanks.npz", T=T[:50_000], mom=Mo[:50_000])
# Исторические оценки выпуска танков в месяц (Ruggles & Brodie, 1947): данные, не результат вычислений
tank["history"] = [{"month": "июнь 1940", "statistical": 169, "intelligence": 1000, "records": 122},
                   {"month": "июнь 1941", "statistical": 244, "intelligence": 1550, "records": 271},
                   {"month": "август 1942", "statistical": 327, "intelligence": 1550, "records": 342}]
out["tanks"] = tank

# ---------- Пример 11.3: AR(1) ---------------------------------------------------------------------------
def var_xbar(phi, n):
    g0 = 1 / (1 - phi * phi)
    h = np.arange(1, n)
    return g0 / n * (1 + 2 * np.sum((1 - h / n) * phi**h))


ar = []
Mp = 20_000
for phi in (0.0, 0.5, 0.8, 0.95):
    for n in (100, 1000):
        g0 = 1 / (1 - phi * phi)
        vx = float(var_xbar(phi, n))
        Es2 = n / (n - 1) * (g0 - vx)
        x = np.empty((Mp, n))
        x[:, 0] = R.standard_normal(Mp) * math.sqrt(g0)
        e = R.standard_normal((Mp, n))
        for t in range(1, n):
            x[:, t] = phi * x[:, t - 1] + e[:, t]
        xb = x.mean(axis=1)
        s2 = x.var(axis=1, ddof=1)
        naive = np.abs(xb) <= 1.96 * np.sqrt(s2 / n)
        right = np.abs(xb) <= 1.96 * math.sqrt(vx)
        ar.append({"phi": phi, "n": n, "gamma0": g0, "var_xbar": vx, "naive_var": g0 / n, "ratio": vx / (g0 / n),
                   "n_eff": g0 / vx, "n_eff_asym": n * (1 - phi) / (1 + phi),
                   "Es2_over_g0": Es2 / g0, "xbar": summ(xb, 0.0, vx),
                   "s2": {"mc_mean": float(s2.mean()), "mc_mean_se": float(s2.std(ddof=1) / math.sqrt(Mp)), "mean": Es2},
                   "cover_naive": float(naive.mean()), "cover_right": mc_check(int(right.sum()), Mp, 0.95)})
        if n == 1000 and phi in (0.0, 0.95):
            np.save(f"{DATA}/ar1_path_{int(100 * phi)}.npy", x[0, :300])
out["ar1"] = ar

# ---------- Пример 11.4: Джеймс–Стейн -----------------------------------------------------------------
def js_risk(d, lam2):
    """Точный риск JS: d − (d−2)² E[1/χ'²_d(λ)], λ = |θ|²; E[1/χ'²] = Σ Pois(k; λ/2)/(d + 2k − 2)."""
    kk = np.arange(0, 4000)
    w = stats.poisson.pmf(kk, lam2 / 2)
    return d - (d - 2) ** 2 * float(np.sum(w / (d + 2 * kk - 2)))


d = 10
grid = [0, 1, 2, 5, 10, 20, 50, 100, 200]
js = {"d": d, "grid_theta2": grid, "risk_exact": [js_risk(d, g) for g in grid], "risk_mle": d}
chk("js_risk_zero", abs(js["risk_exact"][0] - 2) < 1e-12)
chk("js_dominates", all(r < d for r in js["risk_exact"]))
mcs = []
for g in (0, 5, 20, 50):
    th = np.zeros(d)
    th[0] = math.sqrt(g)
    Mj = 100_000
    X = th + R.standard_normal((Mj, d))
    nrm = (X * X).sum(axis=1)
    sh = 1 - (d - 2) / nrm
    dj = sh[:, None] * X
    dp = np.maximum(sh, 0)[:, None] * X
    lj = ((dj - th) ** 2).sum(axis=1)
    lp = ((dp - th) ** 2).sum(axis=1)
    lm = ((X - th) ** 2).sum(axis=1)
    mcs.append({"theta2": g, "js": {"mc_mean": float(lj.mean()), "mc_mean_se": float(lj.std(ddof=1) / math.sqrt(Mj)),
                                    "mean": js_risk(d, g)},
                "mle": {"mc_mean": float(lm.mean()), "mc_mean_se": float(lm.std(ddof=1) / math.sqrt(Mj)), "mean": float(d)},
                "js_plus_mc": float(lp.mean())})
js["mc"] = mcs
# эмпирический Байес: d = 50 групп, θ_i ~ N(0, τ²), X_i = θ_i + N(0, 1), сжатие к общему среднему (d − 3)
eb = []
D = 50
for tau in (0.5, 1.0, 2.0):
    Me = 20_000
    th = R.normal(0, tau, (Me, D))
    X = th + R.standard_normal((Me, D))
    xb = X.mean(axis=1, keepdims=True)
    S = ((X - xb) ** 2).sum(axis=1, keepdims=True)
    de = xb + np.maximum(1 - (D - 3) / S, 0) * (X - xb)
    eb.append({"tau": tau, "risk_mle": float(((X - th) ** 2).sum(axis=1).mean() / D),
               "risk_eb": float(((de - th) ** 2).sum(axis=1).mean() / D),
               "bayes_risk": tau**2 / (1 + tau**2)})
js["empirical_bayes"] = {"d": D, "rows": eb}
out["james_stein"] = js

# ---------- складной нож для λ̂ = 1/X̄ ---------------------------------------------------------------------
lam = 2.0
jk = []
for n in (5, 10, 20):
    Mk = 100_000
    X = R.exponential(1 / lam, (Mk, n))
    S = X.sum(axis=1)
    th = n / S
    loo = (n - 1) / (S[:, None] - X)
    thJ = n * th - (n - 1) * loo.mean(axis=1)
    jk.append({"n": n, "plugin": {"mc_mean": float(th.mean()), "mc_mean_se": float(th.std(ddof=1) / math.sqrt(Mk)),
                                  "mean": n * lam / (n - 1)},
               "jack": {"mc_mean": float(thJ.mean()), "mc_mean_se": float(thJ.std(ddof=1) / math.sqrt(Mk)),
                        "mean": lam - lam / ((n - 1) * (n - 2))},
               "bias_plugin": lam / (n - 1), "bias_jack": -lam / ((n - 1) * (n - 2)),
               "bias_plugin_mc": float(th.mean() - lam), "bias_jack_mc": float(thJ.mean() - lam),
               "sd_plugin": float(th.std(ddof=1)), "sd_jack": float(thJ.std(ddof=1)),
               "rmse_plugin": float(np.sqrt(np.mean((th - lam) ** 2))), "rmse_jack": float(np.sqrt(np.mean((thJ - lam) ** 2))),
               "rmse_unbiased": lam / math.sqrt(n - 2)})
out["jackknife"] = {"lam": lam, "rows": jk}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(tank["T"], tank["mom"], tank["sim"]["P_T_within_10pct"], tank["sim"]["P_mom_within_10pct"])
for r in ar:
    print(r["phi"], r["n"], round(r["ratio"], 2), round(r["n_eff"], 1), round(r["n_eff_asym"], 1),
          round(r["Es2_over_g0"], 4), round(r["cover_naive"], 3), r["cover_right"]["p_hat"])
print([round(x, 3) for x in js["risk_exact"]], [(m_["theta2"], round(m_["js"]["mc_mean"], 3), round(m_["js_plus_mc"], 3)) for m_ in mcs])
print(eb)
for r in jk:
    print(r["n"], r["plugin"]["mc_mean"], r["jack"]["mc_mean"], r["jack"]["mean"], r["rmse_plugin"], r["rmse_jack"])
print(viol)
save("examples", out)
