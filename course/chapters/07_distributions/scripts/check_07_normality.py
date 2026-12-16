"""check_07_normality.py — как проверять нормальность (практика; теория — гл. 16).

Критерии (α = 0.05): Шапиро–Уилк (SW), Д'Агостино K², Жарк–Бера (JB),
Андерсон–Дарлинг (AD, p-value интерполяцией scipy), Колмогоров с известными
параметрами (KS), «наивный» Колмогоров с оценёнными по выборке μ, σ (KS-наив.)
и Лиллиефорс (statsmodels).

1) Размер критериев при H0 (N(0,1), n = 20, 50, 200, 1000; 10^4 повторов).
   Распределение p-value при H0: SW — равномерное, KS-наив. — нет.
2) Мощность против t(5), U(0,1), Exp(1), LogN(0, 0.5), смеси ½N(±1.5, 1) (n = 20, 50, 200; 5000 повторов).
3) Большие n: данные t(30) (почти нормальные) — K² и JB отвергают всё чаще,
   хотя расстояние Колмогорова до N(0,1) после стандартизации ~ 0.004.
4) Стандартные ошибки выборочных асимметрии и эксцесса при нормальности: √(6/n), √(24/n).
5) Выборки для QQ-графиков.
"""
import math
import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

from common import DATA, mc_check, rng, save

warnings.filterwarnings("ignore")
R = rng(5)
out = {}
ALPHA = 0.05


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return {"rate": k / n, "k": int(k), "n": int(n), "ci_lo": float(lo), "ci_hi": float(hi)}


def ks_pvalues(X, standardize):
    """KS против N(0,1) построчно (векторизовано): p = kstwo.sf(D, n)."""
    n = X.shape[1]
    if standardize:
        X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, ddof=1, keepdims=True)
    F = stats.norm.cdf(np.sort(X, axis=1))
    i = np.arange(1, n + 1)
    D = np.maximum((i / n - F).max(axis=1), (F - (i - 1) / n).max(axis=1))
    return stats.kstwo.sf(D, n), D


def all_pvalues(X, with_true=False):
    res = {"SW": stats.shapiro(X, axis=1).pvalue,
           "K2": stats.normaltest(X, axis=1).pvalue,
           "JB": stats.jarque_bera(X, axis=1).pvalue,
           "AD": np.array([stats.anderson(x, dist="norm", method="interpolate").pvalue for x in X]),
           "KS_naive": ks_pvalues(X, True)[0],
           "Lilliefors": np.array([lilliefors(x, dist="norm", pvalmethod="table")[1] for x in X])}
    if with_true:
        res["KS_true"] = ks_pvalues(X, False)[0]
    return res


TESTS = ["SW", "K2", "JB", "AD", "KS_true", "KS_naive", "Lilliefors"]

# ---------- 1) размер ---------------------------------------------------------------------------------
reps0 = 10**4
size = {}
pv_hist = {}
for n in (20, 50, 200, 1000):
    X = R.standard_normal((reps0, n))
    pv = all_pvalues(X, with_true=True)
    size[str(n)] = {t: cp(int((pv[t] < ALPHA).sum()), reps0) for t in TESTS}
    size[str(n)]["KS_true_check"] = mc_check(int((pv["KS_true"] < ALPHA).sum()), reps0, ALPHA)
    if n == 50:
        for t in ("SW", "KS_naive", "JB"):
            pv_hist[t] = np.histogram(pv[t], bins=20, range=(0, 1))[0]
        out["pvalue_uniformity_n50"] = {t: float(stats.kstest(pv[t], "uniform").pvalue) for t in TESTS}
        out["ks_naive_mean_p"] = float(pv["KS_naive"].mean())
    print(n, {t: round(size[str(n)][t]["rate"], 4) for t in TESTS})
out["size"] = size
out["size_reps"] = reps0

# ---------- 2) мощность --------------------------------------------------------------------------------
alts = {
    "t(5)": lambda s: R.standard_t(5, s),
    "U(0,1)": lambda s: R.uniform(size=s),
    "Exp(1)": lambda s: R.exponential(size=s),
    "LogN(0,0.5)": lambda s: R.lognormal(0, 0.5, s),
    "смесь ½N(±1.5,1)": lambda s: R.standard_normal(s) + np.where(R.uniform(size=s) < 0.5, -1.5, 1.5),
}
POW_TESTS = ["SW", "K2", "JB", "AD", "Lilliefors"]
reps1 = 5000
power = []
for name, gen in alts.items():
    for n in (20, 50, 200):
        X = gen((reps1, n))
        pv = all_pvalues(X)
        row = {"alt": name, "n": n}
        for t in POW_TESTS:
            row[t] = float((pv[t] < ALPHA).mean())
        power.append(row)
        print(row)
out["power"] = power
out["power_reps"] = reps1
# теоретические асимметрия и эксцесс альтернатив
mix_m4 = 3 + 6 * 1.5**2 + 1.5**4     # E (Z + c)^4 при c = ±1.5: 3 + 6c² + c⁴
mix_var = 1 + 1.5**2
out["alt_moments"] = {
    "t(5)": {"skew": 0.0, "exkurt": 6.0},
    "U(0,1)": {"skew": 0.0, "exkurt": -1.2},
    "Exp(1)": {"skew": 2.0, "exkurt": 6.0},
    "LogN(0,0.5)": {"skew": float(stats.lognorm(0.5).stats(moments="s")),
                    "exkurt": float(stats.lognorm(0.5).stats(moments="k"))},
    "смесь ½N(±1.5,1)": {"skew": 0.0, "exkurt": mix_m4 / mix_var**2 - 3},
}

# ---------- 3) большие n: t(30) ----------------------------------------------------------------------
nu = 30
d_t = stats.t(nu, scale=math.sqrt((nu - 2) / nu))      # стандартизовано к дисперсии 1
grid = np.linspace(-6, 6, 120001)
kolm = float(np.abs(d_t.cdf(grid) - stats.norm.cdf(grid)).max())
big = {"nu": nu, "exkurt": 6 / (nu - 4), "kolm": kolm,
       "q99_t": float(d_t.ppf(0.99)), "q99_norm": float(stats.norm.ppf(0.99)),
       "q999_t": float(d_t.ppf(0.999)), "q999_norm": float(stats.norm.ppf(0.999)), "rows": []}
reps2 = 500
for n in (100, 1000, 10**4, 10**5):
    rej = {"K2": 0, "JB": 0}
    for _ in range(10):                                 # блоками по 50 повторов (память)
        X = R.standard_t(nu, (reps2 // 10, n))
        rej["K2"] += int((stats.normaltest(X, axis=1).pvalue < ALPHA).sum())
        rej["JB"] += int((stats.jarque_bera(X, axis=1).pvalue < ALPHA).sum())
    big["rows"].append({"n": n, "K2": rej["K2"] / reps2, "JB": rej["JB"] / reps2})
    print(big["rows"][-1])
big["reps"] = reps2
out["big_n"] = big

# ---------- 4) SE асимметрии и эксцесса ------------------------------------------------------------
n = 200
X = R.standard_normal((20000, n))
sk = stats.skew(X, axis=1)
ku = stats.kurtosis(X, axis=1)
se_sk_exact = math.sqrt(6 * (n - 2) / ((n + 1) * (n + 3)))
out["skew_kurt_se"] = {"n": n, "sd_skew_mc": float(sk.std(ddof=1)), "sd_skew_exact": se_sk_exact,
                       "sd_skew_asym": math.sqrt(6 / n), "sd_kurt_mc": float(ku.std(ddof=1)),
                       "sd_kurt_asym": math.sqrt(24 / n), "mean_kurt_mc": float(ku.mean()),
                       "mean_kurt_exact": -6 / (n + 1)}
out["skew_kurt_se"]["mean_kurt_mc_se"] = float(ku.std(ddof=1) / math.sqrt(len(ku)))
# z для среднего эксцесса
out["skew_kurt_se"]["kurt_mean_z"] = (out["skew_kurt_se"]["mean_kurt_mc"] + 6 / (n + 1)) / out["skew_kurt_se"]["mean_kurt_mc_se"]
print(out["skew_kurt_se"])

# ---------- 5) выборки для QQ ------------------------------------------------------------------------
Rq = rng(55)
nq = 200
qq = {"N(0,1)": Rq.standard_normal(nq), "t(3)": Rq.standard_t(3, nq), "Exp(1)": Rq.exponential(size=nq),
      "U(0,1)": Rq.uniform(size=nq), "смесь": Rq.standard_normal(nq) + np.where(Rq.uniform(size=nq) < 0.5, -1.5, 1.5),
      "t(30), n=10^5": Rq.standard_t(30, 10**5)}
np.savez_compressed(f"{DATA}/qq_samples.npz", **{f"s{i}": v for i, v in enumerate(qq.values())},
                    names=np.array(list(qq.keys())))
out["qq_sw_p"] = {k: float(stats.shapiro(v[:5000]).pvalue) for k, v in qq.items()}
np.savez_compressed(f"{DATA}/pvalues_h0.npz", **pv_hist)

save("normality", out)
