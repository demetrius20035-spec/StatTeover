"""check_13_binomial.py — интервалы для вероятности успеха и интенсивности Пуассона.

Покрытие считается ТОЧНО: C(p) = Σ_x P_p(X=x)·1{L(x) <= p <= U(x)}.
1. Шесть интервалов для биномиального p (Вальд, Уилсон, Агрести–Коулл,
   Клоппер–Пирсон, Джеффрис, отношение правдоподобия) при n = 10, 20, 50, 100, 500:
   минимальное и среднее покрытие, средняя ожидаемая длина.
2. Утв. 13.7: inf_p C_Wald(p) = 0 при любом n; осцилляция покрытия по n.
3. Утв. 13.12 — байесовский интервал при равномерном априорном: среднее по априорному покрытие = 1-α
   (численное интегрирование), но при фиксированном p покрытие бывает любым.
4. «Правило трёх» для нуля событий.
5. Пуассон: Вальд, score, точный интервал Гарвуда.
6. Монте-Карло-сверки нескольких точных покрытий.
"""
import math

import numpy as np
from scipy import optimize, stats

from common import mc_check, rng, save

R = rng(2)
ALPHA = 0.05
Z = stats.norm.ppf(1 - ALPHA / 2)
M = 20000
out = {"alpha": ALPHA, "M": M}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True


def binom_intervals(n):
    x = np.arange(n + 1)
    ph = x / n
    iv = {}
    se = np.sqrt(ph * (1 - ph) / n)
    iv["wald"] = (np.clip(ph - Z * se, 0, 1), np.clip(ph + Z * se, 0, 1))
    c = ph + Z**2 / (2 * n)
    h = Z * np.sqrt(ph * (1 - ph) / n + Z**2 / (4 * n**2))
    iv["wilson"] = ((c - h) / (1 + Z**2 / n), (c + h) / (1 + Z**2 / n))
    nt = n + Z**2
    pt = (x + Z**2 / 2) / nt
    st = np.sqrt(pt * (1 - pt) / nt)
    iv["ac"] = (np.clip(pt - Z * st, 0, 1), np.clip(pt + Z * st, 0, 1))
    lo = np.where(x > 0, stats.beta.ppf(ALPHA / 2, np.maximum(x, 1e-300), n - x + 1), 0.0)
    hi = np.where(x < n, stats.beta.ppf(1 - ALPHA / 2, x + 1, np.maximum(n - x, 1e-300)), 1.0)
    iv["cp"] = (lo, hi)
    lo = np.where(x > 0, stats.beta.ppf(ALPHA / 2, x + 0.5, n - x + 0.5), 0.0)
    hi = np.where(x < n, stats.beta.ppf(1 - ALPHA / 2, x + 0.5, n - x + 0.5), 1.0)
    iv["jeffreys"] = (lo, hi)
    # отношение правдоподобия
    c2 = stats.chi2.ppf(1 - ALPHA, 1)

    def ll(p, k):
        a = k * math.log(p) if k > 0 else 0.0
        b = (n - k) * math.log(1 - p) if k < n else 0.0
        return a + b

    lo, hi = np.zeros(n + 1), np.ones(n + 1)
    for k in range(n + 1):
        pk = k / n
        lmax = ll(pk, k) if 0 < k < n else 0.0
        f = lambda p: 2 * (lmax - ll(p, k)) - c2
        if k > 0:
            lo[k] = optimize.brentq(f, 1e-15, pk - 1e-15 if k < n else 1 - 1e-15, xtol=1e-14)
        if k < n:
            hi[k] = optimize.brentq(f, pk + 1e-15 if k > 0 else 1e-15, 1 - 1e-15, xtol=1e-14)
    iv["lr"] = (lo, hi)
    # байесовский (равномерное априорное, равнохвостый)
    iv["bayes_unif"] = (stats.beta.ppf(ALPHA / 2, x + 1, n - x + 1),
                        stats.beta.ppf(1 - ALPHA / 2, x + 1, n - x + 1))
    return iv


def coverage(iv, n, pgrid):
    x = np.arange(n + 1)
    pm = stats.binom.pmf(x[None, :], n, pgrid[:, None])
    lo, hi = iv
    inside = (lo[None, :] <= pgrid[:, None] + 1e-15) & (pgrid[:, None] <= hi[None, :] + 1e-15)
    cov = (pm * inside).sum(1)
    ewidth = (pm * (hi - lo)[None, :]).sum(1)
    return cov, ewidth


METHODS = ["wald", "wilson", "ac", "cp", "jeffreys", "lr", "bayes_unif"]
PG = np.round(np.arange(0.01, 0.9901, 0.001), 6)
table = []
curves = {}
for n in (10, 20, 50, 100, 500):
    iv = binom_intervals(n)
    row = {"n": n}
    for m in METHODS:
        cov, ew = coverage(iv[m], n, PG)
        row[m] = {"min": float(cov.min()), "argmin": float(PG[cov.argmin()]), "mean": float(cov.mean()),
                  "share_below_093": float((cov < 0.93).mean()), "mean_width": float(ew.mean())}
        if n == 50:
            curves[m] = cov
    # Клоппер–Пирсон консервативен: C(p) >= 1-α всюду (Th. 13.4)
    chk(f"cp_conservative_n{n}", row["cp"]["min"] >= 1 - ALPHA - 1e-9)
    table.append(row)
out["table"] = table
out["curve_n50"] = {"p": PG, **curves}

# Утв. 13.5: Вальд около нуля
wz = []
for n in (10, 100, 1000, 10000):
    p = 1 / (10 * n)
    iv = binom_intervals(n) if n <= 1000 else None
    if iv is None:  # n = 10000: только x <= 30 существенны; считаем Вальда напрямую
        x = np.arange(0, 60)
        ph = x / n
        se = np.sqrt(ph * (1 - ph) / n)
        lo, hi = ph - Z * se, ph + Z * se
        cov = float((stats.binom.pmf(x, n, p) * ((lo <= p) & (p <= hi))).sum())
    else:
        cov = float(coverage(iv["wald"], n, np.array([p]))[0][0])
    bound = 1 - (1 - p) ** n
    wz.append({"n": n, "p": p, "cover": cov, "bound": bound})
    chk(f"wald_bound_n{n}", cov <= bound + 1e-12)
out["wald_zero"] = wz

# осцилляция по n при p = 0.2 (Браун–Кай–ДасГупта)
ns = np.arange(10, 201)
osc = {"n": ns, "wald": [], "wilson": [], "cp": []}
for n in ns:
    iv = binom_intervals(int(n))
    for m in ("wald", "wilson", "cp"):
        osc[m].append(float(coverage(iv[m], int(n), np.array([0.2]))[0][0]))
osc["wald_nonmonotone_steps"] = int((np.diff(osc["wald"]) < 0).sum())
i_lo = int(np.argmin(osc["wald"][30:])) + 30
osc["wald_min_n_ge40"] = {"n": int(ns[i_lo]), "cover": osc["wald"][i_lo]}
osc["wald_at_n"] = {str(int(n)): osc["wald"][int(n) - 10] for n in (17, 18, 40, 41, 100, 101, 150, 200)}
out["oscillation_p02"] = osc

# байесовский интервал: среднее покрытие по априорному U(0,1) = 0.95
bay = []
for n in (10, 20, 50):
    iv = binom_intervals(n)
    pfine = np.linspace(0, 1, 200001)[1:-1]
    cov, _ = coverage(iv["bayes_unif"], n, pfine)
    avg = float(np.trapezoid(cov, pfine) / (pfine[-1] - pfine[0]))
    bay.append({"n": n, "avg_cover_prior": avg, "min_cover": float(cov.min()),
                "cover_p0005": float(coverage(iv["bayes_unif"], n, np.array([0.005]))[0][0]),
                "cover_p05": float(coverage(iv["bayes_unif"], n, np.array([0.5]))[0][0])})
    chk(f"bayes_avg_n{n}", abs(avg - (1 - ALPHA)) < 2e-4)
out["bayes"] = bay

# правило трёх
r3 = []
for n in (30, 100, 300, 1000):
    r3.append({"n": n, "cp_one_sided": 1 - ALPHA ** (1 / n), "three_over_n": 3 / n,
               "cp_two_sided_upper": 1 - (ALPHA / 2) ** (1 / n),
               "wilson_upper": float(binom_intervals(n)["wilson"][1][0]) if n <= 300 else
               (Z**2 / n) / (1 + Z**2 / n)})
out["rule_of_three"] = r3

# Пуассон: один счёт X ~ Poisson(μ)
xs = np.arange(0, 200)
pois = {}
wl = (np.maximum(xs - Z * np.sqrt(xs), 0), xs + Z * np.sqrt(xs))
sc = (xs + Z**2 / 2 - Z * np.sqrt(xs + Z**2 / 4), xs + Z**2 / 2 + Z * np.sqrt(xs + Z**2 / 4))
gw = (np.where(xs > 0, stats.chi2.ppf(ALPHA / 2, 2 * np.maximum(xs, 1)) / 2, 0.0),
      stats.chi2.ppf(1 - ALPHA / 2, 2 * xs + 2) / 2)
MU = np.round(np.arange(0.5, 50.0001, 0.01), 4)
pm = stats.poisson.pmf(xs[None, :], MU[:, None])
pcurves = {"mu": MU}
for name, (lo, hi) in (("wald", wl), ("score", sc), ("garwood", gw)):
    inside = (lo[None, :] <= MU[:, None]) & (MU[:, None] <= hi[None, :])
    cov = (pm * inside).sum(1)
    pois[name] = {"min": float(cov.min()), "argmin": float(MU[cov.argmin()]), "mean": float(cov.mean()),
                  "share_below_093": float((cov < 0.93).mean())}
    pcurves[name] = cov
chk("garwood_conservative", pois["garwood"]["min"] >= 1 - ALPHA - 1e-9)
out["poisson"] = pois
out["poisson_curve"] = {k: (v[::10] if k != "mu" else v[::10]) for k, v in pcurves.items()}

# Монте-Карло-сверки точных покрытий
mcs = {}
for n, p in ((50, 0.1), (20, 0.5), (100, 0.03)):
    X = R.binomial(n, p, M)
    iv = binom_intervals(n)
    d = {}
    for m in ("wald", "wilson", "cp", "jeffreys"):
        lo, hi = iv[m]
        hit = (lo[X] <= p) & (p <= hi[X])
        exact = float(coverage(iv[m], n, np.array([p]))[0][0])
        d[m] = mc_check(int(hit.sum()), M, exact)
    mcs[f"n{n}_p{int(round(p * 1000)):03d}"] = d  # без точки в ключе
mu = 3.0
X = R.poisson(mu, M)
mcs["poisson_mu3"] = {}
for name, (lo, hi) in (("wald", wl), ("score", sc), ("garwood", gw)):
    hit = (lo[X] <= mu) & (mu <= hi[X])
    exact = float((stats.poisson.pmf(xs, mu) * ((lo <= mu) & (mu <= hi))).sum())
    mcs["poisson_mu3"][name] = mc_check(int(hit.sum()), M, exact)
out["mc"] = mcs

# сверка с statsmodels.proportion_confint
from statsmodels.stats.proportion import proportion_confint

ivs = binom_intervals(50)
dif = 0.0
for k in (0, 3, 17, 25, 50):
    for m, sm in (("wald", "normal"), ("wilson", "wilson"), ("ac", "agresti_coull"),
                  ("cp", "beta"), ("jeffreys", "jeffreys")):
        lo, hi = proportion_confint(k, 50, alpha=ALPHA, method=sm)
        if m == "jeffreys" and k in (0, 50):
            # statsmodels не заменяет нижнюю границу на 0 при x = 0 (и верхнюю на 1 при x = n);
            # мы следуем соглашению Брауна–Кая–ДасГупты. Сравниваем другую границу.
            lo = ivs[m][0][k] if k == 0 else lo
            hi = ivs[m][1][k] if k == 50 else hi
        dif = max(dif, abs(lo - ivs[m][0][k]), abs(hi - ivs[m][1][k]))
out["statsmodels_max_diff"] = dif
chk("statsmodels_agree", dif < 1e-8)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = len(checked)
out["total_violations"] = len(viol)
print("checks:", len(checked), "violations:", viol)
save("binomial", out)
