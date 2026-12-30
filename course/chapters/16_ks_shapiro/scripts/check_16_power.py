"""check_16_power.py — размер реализаций и мощность критериев нормальности (раздел 16.5).

1. Фактический размер библиотечных реализаций при номинале 0.05 (данные нормальны):
   scipy.shapiro, scipy.anderson (interpolate), statsmodels.lilliefors (table), statsmodels
   normal_ad, scipy.jarque_bera, scipy.normaltest, «наивный» КС с оценёнными параметрами.
2. Мощность критериев нормальности (параметры неизвестны) против 9 альтернатив, n = 20…200;
   критические значения — квантили Монте-Карло при H0 (сравнение «при равном размере»).
3. Простая гипотеза N(0, 1): КС, Крамер–фон Мизес, Андерсон–Дарлинг против сдвига, изменения
   масштаба и «тяжёлых хвостов» при равной дисперсии; сравнение с оптимальными
   параметрическими критериями (z и χ² для дисперсии).
4. Большие n: доля отвержений для почти нормальных данных (t₃₀, лёгкая асимметрия).
"""
import math
import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors, normal_ad

from common import rng, save

warnings.filterwarnings("ignore", category=RuntimeWarning)
R = rng(2)
ALPHA = 0.05
out = {"alpha": ALPHA}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


def ks_stat(u):
    u = np.sort(u, -1)
    n = u.shape[-1]
    i = np.arange(1, n + 1)
    return np.maximum((i / n - u).max(-1), (u - (i - 1) / n).max(-1))


def cvm_stat(u):
    u = np.sort(u, -1)
    n = u.shape[-1]
    i = np.arange(1, n + 1)
    return 1 / (12 * n) + ((u - (2 * i - 1) / (2 * n)) ** 2).sum(-1)


def ad_stat(u):
    u = np.clip(np.sort(u, -1), 1e-300, 1 - 1e-16)
    n = u.shape[-1]
    i = np.arange(1, n + 1)
    return -n - ((2 * i - 1) * (np.log(u) + np.log(1 - u[..., ::-1]))).sum(-1) / n


def std_u(x):
    z = (x - x.mean(-1, keepdims=True)) / x.std(-1, ddof=1, keepdims=True)
    return stats.norm.cdf(z)


def chi2_stat(x):
    """X² Пирсона с k ≈ 2 n^{0.4} равновероятными ячейками для N(x̄, s²)."""
    n = x.shape[-1]
    k = int(math.ceil(2 * n ** 0.4))
    cell = np.minimum((std_u(x) * k).astype(int), k - 1)
    cnt = np.stack([(cell == j).sum(-1) for j in range(k)], -1)
    return ((cnt - n / k) ** 2).sum(-1) / (n / k)


def all_stats(x):
    """Статистики нормальности; знак выбран так, что большие значения — против H0."""
    u = std_u(x)
    return {"SW": -stats.shapiro(x, axis=1).statistic,
            "Lilliefors": ks_stat(u),
            "CvM": cvm_stat(u),
            "AD": ad_stat(u),
            "JB": stats.jarque_bera(x, axis=1).statistic,
            "K2": stats.normaltest(x, axis=1).statistic,
            "chi2": chi2_stat(x)}


TESTS = ["SW", "AD", "CvM", "Lilliefors", "JB", "K2", "chi2"]

# ------------------------------------------------------------------ 1. размер реализаций
impl = {"rows": []}
for n in [10, 20, 50, 100, 500]:
    Mn = 4000
    x = R.normal(3, 2, (Mn, n))
    pv = {
        "shapiro": stats.shapiro(x, axis=1).pvalue,
        "anderson": np.array([stats.anderson(r, method="interpolate").pvalue for r in x]),
        "lilliefors": np.array([lilliefors(r, pvalmethod="table")[1] for r in x]),
        "normal_ad": np.array([normal_ad(r)[1] for r in x]),
        "jarque_bera": stats.jarque_bera(x, axis=1).pvalue,
        "naive_ks": stats.kstest((x - x.mean(1, keepdims=True)) / x.std(1, ddof=1, keepdims=True),
                                 "norm", axis=1).pvalue,
    }
    if n >= 20:
        pv["normaltest"] = stats.normaltest(x, axis=1).pvalue
    row = {"n": n, "M": Mn, "se": math.sqrt(ALPHA * (1 - ALPHA) / Mn)}
    for k_, v in pv.items():
        row[k_] = float((v <= ALPHA).mean())
    impl["rows"].append(row)
impl["by"] = {f"n{r['n']}": r for r in impl["rows"]}
# критические значения scipy.anderson для нормального закона против Монте-Карло (n = 20, 100)
adc = {}
for n in [20, 100]:
    A = ad_stat(std_u(R.normal(0, 1, (40000, n))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crit = float(stats.anderson(R.normal(0, 1, n)).critical_values[2])  # таблица scipy, 5 %
    adc[f"n{n}"] = {"scipy_crit": crit, "mc_crit": float(np.quantile(A, 0.95)),
                    "size_scipy_crit": float((A > crit).mean()),
                    "stephens86": 0.752 / (1 + 0.75 / n + 2.25 / n ** 2)}
impl["ad_crit"] = adc
out["implementations"] = impl

# ------------------------------------------------------------------ 2. мощность (параметры неизвестны)
M0, M1 = 20000, 10000


def mix(size, w, s2, m2=0.0):
    z = R.normal(0, 1, size)
    b = R.random(size) < w
    return np.where(b, m2 + s2 * z, z)


ALTS = [
    ("t10", "$t_{10}$", lambda s: R.standard_t(10, s)),
    ("t5", "$t_5$", lambda s: R.standard_t(5, s)),
    ("laplace", "Лаплас", lambda s: R.laplace(0, 1, s)),
    ("contam", "$0.9\\,N(0,1)+0.1\\,N(0,3^2)$", lambda s: mix(s, 0.1, 3.0)),
    ("uniform", "равномерное", lambda s: R.random(s)),
    ("bimodal", "$0.5\\,N(-1.2,1)+0.5\\,N(1.2,1)$", lambda s: R.normal(0, 1, s) + np.where(R.random(s) < 0.5, -1.2, 1.2)),
    ("gamma4", "гамма, форма 4", lambda s: R.gamma(4.0, 1.0, s)),
    ("exp", "экспоненциальное", lambda s: R.exponential(1.0, s)),
    ("lognorm", "логнормальное, $\\sigma=0.5$", lambda s: R.lognormal(0, 0.5, s)),
]
pw = {"M0": M0, "M1": M1, "tests": TESTS, "alts": [{"key": a, "label": l} for a, l, _ in ALTS], "rows": []}
crit = {}
size_chk = {}
for n in [20, 50, 100, 200]:
    S0 = all_stats(R.normal(0, 1, (M0, n)))
    crit[n] = {t: float(np.quantile(S0[t], 1 - ALPHA)) for t in TESTS}
    S0v = all_stats(R.normal(0, 1, (M1, n)))  # независимая проверка размера
    size_chk[n] = {t: float((S0v[t] > crit[n][t]).mean()) for t in TESTS}
    for key, lab, gen in ALTS:
        S1 = all_stats(gen((M1, n)))
        row = {"n": n, "alt": key}
        for t in TESTS:
            row[t] = float((S1[t] > crit[n][t]).mean())
        pw["rows"].append(row)
pw["crit"] = {f"n{k}": v for k, v in crit.items()}
pw["size_check"] = {f"n{k}": v for k, v in size_chk.items()}
pw["size_check_maxdev"] = max(abs(v - ALPHA) for d in size_chk.values() for v in d.values())
pw["size_check_se"] = math.sqrt(ALPHA * (1 - ALPHA) / M1)
pw["by"] = {f"{r['alt']}_n{r['n']}": r for r in pw["rows"]}
# сводка: в скольких строках (альтернатива × n) каждый критерий лучший / в пределах 0.02 от лучшего
best = {t: 0 for t in TESTS}
near = {t: 0 for t in TESTS}
for r in pw["rows"]:
    m = max(r[t] for t in TESTS)
    for t in TESTS:
        best[t] += r[t] == m
        near[t] += r[t] >= m - 0.02
pw["n_best"] = best
pw["n_near"] = near
pw["n_rows"] = len(pw["rows"])
# Лиллиефорс уступает Шапиро–Уилку почти везде
pw["sw_ge_lil"] = int(sum(r["SW"] >= r["Lilliefors"] - 0.01 for r in pw["rows"]))
chk("sw_beats_lilliefors_mostly", pw["sw_ge_lil"] >= 0.8 * len(pw["rows"]))
# мощность растёт с n
grow = all(pw["by"][f"{a}_n200"][t] >= pw["by"][f"{a}_n20"][t] for a, _, _ in ALTS for t in TESTS)
chk("power_grows_with_n", grow)
out["power"] = pw

# ------------------------------------------------------------------ 3. простая гипотеза N(0,1)
n = 50
Ms = 20000
U0 = R.random((Ms, n))
z0 = stats.norm.ppf(U0)
c_simple = {"KS": float(stats.kstwo.ppf(0.95, n)),
            "CvM": float(np.quantile(cvm_stat(U0), 0.95)),
            "AD": float(np.quantile(ad_stat(U0), 0.95))}
c_simple["CvM_asym"] = 0.46136  # асимптотический 5%-квантиль W² (Anderson, Darling 1952)
c_simple["AD_asym"] = 2.4924
U0v = R.random((Ms, n))
c_simple["size_cvm_asym"] = float((cvm_stat(U0v) > c_simple["CvM_asym"]).mean())
c_simple["size_ad_asym"] = float((ad_stat(U0v) > c_simple["AD_asym"]).mean())
c_simple["cvm_scipy_size"] = float((np.array([stats.cramervonmises(r, "uniform").pvalue for r in U0v[:4000]])
                                    <= ALPHA).mean())
simple = {"n": n, "M": Ms, "crit": c_simple, "rows": []}
sd_t3 = math.sqrt(3.0)
SC = [("shift", "сдвиг $\\mu$", [0.1, 0.2, 0.3, 0.4, 0.5], lambda p, s: R.normal(p, 1, s)),
      ("scale", "масштаб $\\sigma$", [1.1, 1.2, 1.3, 1.4, 1.5], lambda p, s: R.normal(0, p, s)),
      ("tails", "смесь: доля $\\varepsilon$ компоненты $N(0,3^2)$, дисперсия 1",
       [0.02, 0.05, 0.1, 0.15, 0.2],
       lambda p, s: mix(s, p, 3.0) / math.sqrt(1 + 8 * p))]
for key, lab, pars, gen in SC:
    for p in pars:
        x = gen(p, (Ms, n))
        u = stats.norm.cdf(x)
        row = {"alt": key, "par": p,
               "KS": float((ks_stat(u) > c_simple["KS"]).mean()),
               "CvM": float((cvm_stat(u) > c_simple["CvM"]).mean()),
               "AD": float((ad_stat(u) > c_simple["AD"]).mean())}
        if key == "shift":  # оптимальный двусторонний z-критерий
            row["param"] = float(stats.norm.sf(1.96 - p * math.sqrt(n)) + stats.norm.cdf(-1.96 - p * math.sqrt(n)))
            row["param_name"] = "z"
        elif key == "scale":  # χ²-критерий для дисперсии при известном μ = 0, двусторонний
            q = (x ** 2).sum(1)
            lo, hi = stats.chi2.ppf([0.025, 0.975], n)
            row["param"] = float(stats.chi2.sf(hi / p ** 2, n) + stats.chi2.cdf(lo / p ** 2, n))
            row["param_mc"] = float(((q > hi) | (q < lo)).mean())
            row["param_name"] = "chi2"
        else:  # χ² для дисперсии не видит альтернативу с той же дисперсией
            q = (x ** 2).sum(1)
            lo, hi = stats.chi2.ppf([0.025, 0.975], n)
            row["param"] = float(((q > hi) | (q < lo)).mean())
            row["param_name"] = "chi2"
        simple["rows"].append(row)
simple["by"] = {f"{r['alt']}_{r['par']}": r for r in simple["rows"]}
chk("scale_ad_beats_ks", simple["by"]["scale_1.3"]["AD"] > simple["by"]["scale_1.3"]["KS"])
chk("param_beats_omnibus_shift", all(r["param"] > max(r["KS"], r["CvM"], r["AD"]) - 0.01
                                     for r in simple["rows"] if r["alt"] == "shift"))
# весовая функция: Var(F_n(x) − F(x)) = F(1 − F)/n; стандартизованное отклонение в центре и в хвостах
simple["weight"] = {"center": 0.5 * 0.5, "q01": 0.01 * 0.99,
                    "ratio_sd": math.sqrt(0.25 / (0.01 * 0.99))}
out["simple"] = simple

# ------------------------------------------------------------------ 4. большие n
big = {"rows": [], "reps": 1000}
c_jb = float(stats.chi2.ppf(0.95, 2))
NB = [50, 200, 1000, 5000, 20000, 100000]
BALT = [("t30", lambda s: R.standard_t(30, s)), ("gamma100", lambda s: R.gamma(100.0, 1.0, s))]
for key, gen in BALT:
    for n in NB:
        reps = big["reps"]
        rej_ad, rej_jb, rej_sw = 0, 0, 0
        chunk = max(1, min(reps, 2_000_000 // n))
        done = 0
        while done < reps:
            m = min(chunk, reps - done)
            x = gen((m, n))
            A = ad_stat(std_u(x)) * (1 + 0.75 / n + 2.25 / n ** 2)
            rej_ad += int((A > 0.752).sum())
            rej_jb += int((stats.jarque_bera(x, axis=1).statistic > c_jb).sum())
            if n <= 5000:
                rej_sw += int((stats.shapiro(x, axis=1).pvalue <= ALPHA).sum())
            done += m
        row = {"alt": key, "n": n, "AD": rej_ad / reps, "JB": rej_jb / reps}
        if n <= 5000:
            row["SW"] = rej_sw / reps
        big["rows"].append(row)
big["by"] = {f"{r['alt']}_n{r['n']}": r for r in big["rows"]}
# насколько «ненормальны» эти законы: квантиль 0.99 стандартизованного закона против 2.326
t30sd = math.sqrt(30 / 28)
big["t30_q99"] = float(stats.t.ppf(0.99, 30) / t30sd)
big["t30_kurt"] = 6 / 26
big["gamma100_skew"] = 2 / math.sqrt(100)
big["gamma100_q99"] = float((stats.gamma.ppf(0.99, 100) - 100) / 10)
big["norm_q99"] = float(stats.norm.ppf(0.99))
# размер AD с асимптотическим порогом 0.752 (проверка при H0, n = 1000)
xh = R.normal(0, 1, (4000, 1000))
big["ad_size_n1000"] = float((ad_stat(std_u(xh)) * (1 + 0.75 / 1000 + 2.25e-6) > 0.752).mean())
big["jb_size_n1000"] = float((stats.jarque_bera(xh, axis=1).statistic > c_jb).mean())
chk("big_n_rejects", big["by"]["t30_n100000"]["AD"] > 0.9 and big["by"]["t30_n50"]["AD"] < 0.15)
out["big_n"] = big

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("power", out)
