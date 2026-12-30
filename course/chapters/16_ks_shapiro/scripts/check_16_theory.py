"""check_16_theory.py — теоремы главы 16 (раздел 16.4).

1. Формулы через порядковые статистики для D_n, W² (Крамер–фон Мизес), A² (Андерсон–Дарлинг)
   против scipy; закон порядковых статистик равномерной выборки (Бета).
2. Точный закон D_n: собственная реализация матричного метода Марсальи–Цанга–Ванга против
   scipy.stats.kstwo; свобода от распределения (Монте-Карло для трёх законов F0);
   асимптотика Колмогорова (ряд против kstwobign), размер с асимптотическим порогом,
   поправка Стефенса; односторонний закон (формула Бирнбаума–Тингей против ksone).
3. Неравенство ДКВ: точное покрытие полосы F_n ± ε_n; E D_n → 0 (Гливенко–Кантелли).
4. Оценённые параметры (Лиллиефорс): точная инвариантность, критические значения
   Монте-Карло против Колмогорова, размер «наивного» критерия, statsmodels; AD и W² — против
   таблиц scipy.
5. Шапиро–Уилк: точный закон W при n = 3, коэффициенты Ройстона против scipy, W ≤ 1,
   инвариантность, Шапиро–Франсиа, фактический размер аппроксимации p-value.
6. Двухвыборочный критерий: точный закон перебором всех разбиений против scipy (exact).
7. Состоятельность: мощность КС против фиксированной альтернативы → 1.
"""
import itertools
import math
import os
import warnings

import numpy as np
from scipy import special, stats
from statsmodels.stats.diagnostic import lilliefors

from common import DATA, mc_check, rng, save

R = rng(1)
ALPHA = 0.05
M = 20000
out = {"alpha": ALPHA, "M": M}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


def ks_stat(u):
    """D_n по отсортированным значениям U_(i) = F0(X_(i)) (по последней оси)."""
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
    u = np.sort(u, -1)
    n = u.shape[-1]
    i = np.arange(1, n + 1)
    return -n - ((2 * i - 1) * (np.log(u) + np.log(1 - u[..., ::-1]))).sum(-1) / n


def std_norm_u(x):
    """U = Φ((x − x̄)/s) — подстановка оценок нормальных параметров."""
    z = (x - x.mean(-1, keepdims=True)) / x.std(-1, ddof=1, keepdims=True)
    return stats.norm.cdf(z)


# ------------------------------------------------------------------ 1. формулы
fm = {}
x = R.normal(0.3, 1.2, (200, 25))
u = stats.norm.cdf(x)
fm["ks"] = float(np.abs(ks_stat(u) - stats.kstest(x, "norm", axis=1).statistic).max())
fm["cvm"] = float(max(abs(cvm_stat(u[i]) - stats.cramervonmises(x[i], "norm").statistic) for i in range(200)))
fm["ad"] = float(max(abs(ad_stat(std_norm_u(x[i])) - stats.anderson(x[i], method="interpolate").statistic)
                     for i in range(200)))
fm["max"] = max(fm.values())
chk("formulas_vs_scipy", fm["max"] < 1e-10)
out["formulas"] = fm

# порядковые статистики: U_(i) ~ Beta(i, n − i + 1)
n = 10
U = np.sort(R.random((M, n)), 1)
ords = {}
for i_, t_ in [(1, 0.05), (3, 0.2), (10, 0.9)]:
    ords[f"u{i_}"] = {"i": i_, "t": t_, "exact": float(stats.beta.cdf(t_, i_, n - i_ + 1)),
                      "mc": mc_check(int((U[:, i_ - 1] <= t_).sum()), M, float(stats.beta.cdf(t_, i_, n - i_ + 1)))}
out["order_stats"] = {"n": n, "rows": ords}


# выборка для иллюстрации эмпирической функции распределения (рис. 16.1)
np.save(os.path.join(DATA, "ecdf_sample.npy"), R.normal(0, 1, 20))

# ------------------------------------------------------------------ 2. точный закон D_n
def ks_cdf_mtw(n, d):
    """P(D_n < d) — матричный метод Марсальи, Цанга и Ванга (2003)."""
    k = int(math.floor(n * d)) + 1
    m = 2 * k - 1
    h = k - n * d
    H = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i - j + 1 >= 0:
                H[i, j] = 1.0
    for i in range(m):
        H[i, 0] -= h ** (i + 1)
        H[m - 1, i] -= h ** (m - i)
    if 2 * h - 1 > 0:
        H[m - 1, 0] += (2 * h - 1) ** m
    for i in range(m):
        for j in range(m):
            if i - j + 1 > 0:
                H[i, j] /= math.factorial(i - j + 1)
    # (n!/n^n) H^n, множитель j/n вносится на каждом шаге — без переполнения
    P = np.eye(m)
    for j in range(1, n + 1):
        P = P @ H * (j / n)
    return float(P[k - 1, k - 1])


ex = {"rows": []}
maxdiff = 0.0
for n in [5, 10, 20, 50, 100]:
    for d in [0.05, 0.1, 0.15, 0.2, 0.3, 0.45]:
        if d <= 1 / (2 * n):
            continue
        a, b = ks_cdf_mtw(n, d), float(stats.kstwo.cdf(d, n))
        maxdiff = max(maxdiff, abs(a - b))
        ex["rows"].append({"n": n, "d": d, "mtw": a, "scipy": b})
ex["max_diff"] = maxdiff
ex["n_grid"] = len(ex["rows"])
chk("mtw_vs_kstwo", maxdiff < 1e-10)

# свобода от распределения: три закона F0, n = 20, порог — точный 95%-квантиль
n = 20
c20 = float(stats.kstwo.ppf(0.95, n))
dfree = {"n": n, "crit": c20}
samples = {"uniform": (R.random((M, n)), lambda v: v),
           "exp": (R.exponential(2.0, (M, n)), lambda v: stats.expon.cdf(v, scale=2.0)),
           "normal": (R.normal(5, 3, (M, n)), lambda v: stats.norm.cdf(v, 5, 3))}
Dvals = {}
for name, (xs, F) in samples.items():
    Dv = ks_stat(F(xs))
    Dvals[name] = Dv
    dfree[name] = mc_check(int((Dv > c20).sum()), M, ALPHA)
np.save(os.path.join(DATA, "kolmogorov_D20.npy"), Dvals["uniform"].astype(np.float32))
dfree["ks_exp_vs_normal"] = float(stats.ks_2samp(Dvals["exp"], Dvals["normal"]).pvalue)
dfree["ks_vs_kstwo"] = float(stats.kstest(Dvals["uniform"], stats.kstwo(n).cdf).pvalue)
ex["dist_free"] = dfree

# асимптотика Колмогорова


def kolm_cdf(x, terms=100):
    k = np.arange(1, terms + 1)
    return 1 - 2 * np.sum((-1) ** (k - 1) * np.exp(-2 * k ** 2 * x ** 2))


xs_ = [0.5, 0.8, 1.0, 1.36, 1.63]
ex["kolm_series_diff"] = float(max(abs(kolm_cdf(v) - stats.kstwobign.cdf(v)) for v in xs_))
chk("kolm_series", ex["kolm_series_diff"] < 1e-12)
k95 = float(stats.kstwobign.ppf(0.95))
ex["k95"] = k95
asy = []
for n in [5, 10, 20, 50, 100, 1000]:
    c_as = k95 / math.sqrt(n)
    c_st = k95 / (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n))
    asy.append({"n": n, "c_exact": float(stats.kstwo.ppf(0.95, n)), "c_asym": c_as,
                "size_asym": float(stats.kstwo.sf(c_as, n)), "size_stephens": float(stats.kstwo.sf(c_st, n))})
ex["asym"] = asy
ex["asym_by"] = {f"n{r['n']}": r for r in asy}
# √n D_n при n = 1000 против закона Колмогорова
n = 1000
Dbig = ks_stat(R.random((4000, n))) * math.sqrt(n)
ex["n1000_ks_vs_K"] = float(stats.kstest(Dbig, stats.kstwobign.cdf).pvalue)
ex["n1000_ks_vs_exact"] = float(stats.kstest(Dbig / math.sqrt(n), stats.kstwo(n).cdf).pvalue)


# односторонний закон: Бирнбаум–Тингей
def ksone_sf_bt(n, e):
    j = np.arange(0, int(math.floor(n * (1 - e))) + 1)
    j = j[1 - e - j / n > 1e-15]  # член с 1 − ε − j/n = 0 равен нулю
    lt = (special.gammaln(n + 1) - special.gammaln(j + 1) - special.gammaln(n - j + 1)
          + (n - j) * np.log(1 - e - j / n) + (j - 1) * np.log(e + j / n))
    return float(e * np.exp(lt).sum())


bt = 0.0
for n in [10, 50, 200]:
    for e in [0.05, 0.1, 0.2, 0.3]:
        bt = max(bt, abs(ksone_sf_bt(n, e) - stats.ksone.sf(e, n)))
ex["bt_vs_ksone"] = float(bt)
chk("birnbaum_tingey", bt < 1e-10)
# D+ Монте-Карло
n = 20
up = np.sort(R.random((M, n)), 1)
Dp = (np.arange(1, n + 1) / n - up).max(1)
cp = float(stats.ksone.isf(0.05, n))
ex["dplus_mc"] = mc_check(int((Dp > cp).sum()), M, ALPHA)
out["exact_ks"] = ex

# ------------------------------------------------------------------ 3. ДКВ, Гливенко–Кантелли
dkw = {"rows": []}
for n in [5, 10, 20, 50, 100, 200, 500, 1000, 5000]:
    eps = math.sqrt(math.log(2 / ALPHA) / (2 * n))
    dkw["rows"].append({"n": n, "eps": eps, "coverage": float(stats.kstwo.cdf(eps, n)),
                        "c_exact": float(stats.kstwo.ppf(0.95, n))})
chk("dkw_coverage", all(r["coverage"] >= 0.95 for r in dkw["rows"]))
ratio = 0.0
for n in [5, 10, 50, 100, 500]:
    for d in np.linspace(0.01, 0.6, 120):
        if d > 1 / (2 * n):
            ratio = max(ratio, stats.kstwo.sf(d, n) / (2 * math.exp(-2 * n * d * d)))
dkw["max_ratio"] = float(ratio)
chk("dkw_bound", ratio <= 1 + 1e-12)
dkw["by"] = {f"n{r['n']}": r for r in dkw["rows"]}
gc = []
for n in [10, 100, 1000, 10000, 100000]:
    md = float(stats.kstwo.mean(n))
    gc.append({"n": n, "mean_D": md, "scaled": md * math.sqrt(n)})
dkw["gc"] = gc
dkw["gc_by"] = {f"n{r['n']}": r for r in gc}
dkw["EK"] = math.sqrt(math.pi / 2) * math.log(2)
dkw["EK_scipy"] = float(stats.kstwobign.mean())
chk("EK", abs(dkw["EK"] - dkw["EK_scipy"]) < 1e-8)
out["dkw"] = dkw

# ------------------------------------------------------------------ 4. оценённые параметры
lil = {"rows": []}
z = R.normal(0, 1, (M, 20))
inv = float(np.abs(ks_stat(std_norm_u(z)) - ks_stat(std_norm_u(5 + 3 * z))).max())
lil["invariance_maxdiff"] = inv
chk("lilliefors_invariance", inv < 1e-12)
MN = 40000


def ad_crit_scipy(n):
    """5%-критическое значение из таблицы scipy.stats.anderson для нормального закона."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.anderson(np.linspace(-1, 1, n) ** 3, "norm").critical_values[2])


for n in [10, 20, 50, 100]:
    xz = R.normal(0, 1, (MN, n))
    un = std_norm_u(xz)
    Dl, Wl, Al = ks_stat(un), cvm_stat(un), ad_stat(un)
    c_l = float(np.quantile(Dl, 0.95))
    if n == 20:
        np.save(os.path.join(DATA, "lilliefors_D20.npy"), Dl.astype(np.float32))
    c_k = float(stats.kstwo.ppf(0.95, n))
    # независимая выборка для проверки размера
    xv = R.normal(10, 2, (4000, n))
    uv = std_norm_u(xv)
    sm_p = np.array([lilliefors(xv[i], dist="norm", pvalmethod="table")[1] for i in range(2000)])
    lil["rows"].append({"n": n, "c_lilliefors_mc": c_l, "c_kolmogorov": c_k, "ratio": c_l / c_k,
                        "naive_size": float((Dl > c_k).mean()),
                        "size_check": float((ks_stat(uv) > c_l).mean()),
                        "statsmodels_size": float((sm_p <= ALPHA).mean()),
                        "c_ad_mc": float(np.quantile(Al, 0.95)),
                        "c_ad_scipy": ad_crit_scipy(n),
                        "c_ad_stephens": 0.752 / (1 + 0.75 / n + 2.25 / n ** 2),
                        "c_cvm_mc": float(np.quantile(Wl, 0.95))})
# экспоненциальный закон с оценённым параметром
n = 20
xe = R.exponential(1.0, (MN, n))
ue = stats.expon.cdf(xe / xe.mean(1, keepdims=True))
De = ks_stat(ue)
lil["exp"] = {"n": n, "c_mc": float(np.quantile(De, 0.95)), "c_kolmogorov": float(stats.kstwo.ppf(0.95, n)),
              "naive_size": float((De > stats.kstwo.ppf(0.95, n)).mean())}
lil["by"] = {f"n{r['n']}": r for r in lil["rows"]}
chk("lilliefors_smaller", all(r["ratio"] < 0.75 for r in lil["rows"]))
out["lilliefors"] = lil

# ------------------------------------------------------------------ 5. Шапиро–Уилк
sw = {}
# n = 3: P(W ≤ w) = (6/π)(arcsin√w − π/3), w ∈ [3/4, 1]
x3 = R.normal(0, 1, (M, 3))
W3 = stats.shapiro(x3, axis=1).statistic
sw["n3"] = {"min_W": float(W3.min())}
np.save(os.path.join(DATA, "W3.npy"), W3.astype(np.float32))
for w in [0.8, 0.9, 0.97]:
    pe = 6 / math.pi * (math.asin(math.sqrt(w)) - math.pi / 3)
    sw["n3"][f"w{int(w * 100)}"] = {"w": w, "exact": pe, "mc": mc_check(int((W3 <= w).sum()), M, pe)}
pv3 = stats.shapiro(x3[:200], axis=1)
exact_p = 6 / math.pi * (np.arcsin(np.sqrt(pv3.statistic)) - math.pi / 3)
sw["n3"]["scipy_p_diff"] = float(np.abs(pv3.pvalue - exact_p).max())
chk("sw_n3_scipy", sw["n3"]["scipy_p_diff"] < 1e-6)
chk("sw_n3_min", W3.min() >= 0.75 - 1e-12)


def royston_a(n):
    """Коэффициенты Шапиро–Уилка в приближении Ройстона (1992), n ≥ 6."""
    mm = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    c = mm / np.linalg.norm(mm)
    uu = 1 / math.sqrt(n)
    an = c[-1] + 0.221157 * uu - 0.147981 * uu ** 2 - 2.071190 * uu ** 3 + 4.434685 * uu ** 4 - 2.706056 * uu ** 5
    an1 = c[-2] + 0.042981 * uu - 0.293762 * uu ** 2 - 1.752461 * uu ** 3 + 5.682633 * uu ** 4 - 3.582633 * uu ** 5
    phi = (mm @ mm - 2 * mm[-1] ** 2 - 2 * mm[-2] ** 2) / (1 - 2 * an ** 2 - 2 * an1 ** 2)
    a = mm / math.sqrt(phi)
    a[-1], a[-2], a[0], a[1] = an, an1, -an, -an1
    return a


def sw_W(x, a):
    xs = np.sort(x, -1)
    xc = x - x.mean(-1, keepdims=True)
    return (xs @ a) ** 2 / (xc ** 2).sum(-1)


rd = 0.0
for n in [10, 20, 50, 100]:
    a = royston_a(n)
    xx = R.normal(0, 1, (300, n))
    rd = max(rd, float(np.abs(sw_W(xx, a) - stats.shapiro(xx, axis=1).statistic).max()))
    if n == 20:
        sw["a20"] = a
        sw["a20_norm"] = float(np.linalg.norm(a))
        sw["a20_sum"] = float(a.sum())
sw["royston_vs_scipy"] = rd
chk("royston_vs_scipy", rd < 1e-6)
# инвариантность и W ≤ 1
xx = R.exponential(1, (1000, 30))
W1 = stats.shapiro(xx, axis=1).statistic
W2 = stats.shapiro(7 - 3 * xx, axis=1).statistic
sw["affine_diff"] = float(np.abs(W1 - W2).max())
sw["max_W"] = float(W1.max())
chk("sw_affine", sw["affine_diff"] < 1e-6)
# Шапиро–Франсиа: W' = corr²(x_(i), m_i)
n = 50
mm = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
xx = R.standard_t(5, (2000, n))
xs = np.sort(xx, 1)
Wsf = np.array([np.corrcoef(r, mm)[0, 1] ** 2 for r in xs])
Wsw = stats.shapiro(xx, axis=1).statistic
sw["sf_corr"] = float(np.corrcoef(Wsf, Wsw)[0, 1])
sw["sf_mean_gap"] = float(np.mean(Wsf - Wsw))
# фактический размер p-value scipy (аппроксимация Ройстона)
sz = []
for n in [5, 10, 20, 50, 100, 500, 2000]:
    Ms = M if n <= 500 else 4000
    pv = stats.shapiro(R.normal(0, 1, (Ms, n)), axis=1).pvalue
    sz.append({"n": n, "M": Ms, "size": float((pv <= ALPHA).mean()), "se": math.sqrt(ALPHA * (1 - ALPHA) / Ms),
               "ks_uniform_p": float(stats.kstest(pv, "uniform").pvalue)})
sw["size"] = sz
sw["size_by"] = {f"n{r['n']}": r for r in sz}
out["shapiro"] = sw

# ------------------------------------------------------------------ 6. двухвыборочный КС: точный закон


def two_sample_exact(m, n):
    """Закон D_{m,n} при H0: перебор всех C(m+n, m) расстановок меток."""
    N = m + n
    Ds = []
    for comb in itertools.combinations(range(N), m):
        lab = np.zeros(N)
        lab[list(comb)] = 1
        F1 = np.cumsum(lab) / m
        F2 = np.cumsum(1 - lab) / n
        Ds.append(np.abs(F1 - F2).max())
    Ds = np.round(np.array(Ds) * m * n).astype(int)  # D·mn — целое
    vals, cnt = np.unique(Ds, return_counts=True)
    return vals, cnt / cnt.sum()


tw = {"rows": []}
mx = 0.0
for m, n in [(8, 8), (6, 10)]:
    vals, pr = two_sample_exact(m, n)
    sf = pr[::-1].cumsum()[::-1]  # P(D ≥ v)
    # данные, дающие каждое значение D: подбираем перебором подходящих расстановок
    for v, p_ in zip(vals, sf):
        if p_ > 0.999:
            continue
        # строим выборки: первые j меток выборки 1, затем остальное — получаем разные D
        found = False
        for comb in itertools.combinations(range(m + n), m):
            lab = np.zeros(m + n)
            lab[list(comb)] = 1
            F1 = np.cumsum(lab) / m
            F2 = np.cumsum(1 - lab) / n
            if round(np.abs(F1 - F2).max() * m * n) == v:
                pos = np.arange(m + n, dtype=float)
                r = stats.ks_2samp(pos[lab == 1], pos[lab == 0], method="exact")
                mx = max(mx, abs(r.pvalue - p_))
                found = True
                break
        tw["rows"].append({"m": m, "n": n, "D": v / (m * n), "p_exact": float(p_)})
tw["scipy_max_diff"] = float(mx)
chk("two_sample_exact", mx < 1e-10)
tw["n_splits_8_8"] = math.comb(16, 8)
out["two_sample"] = tw

# ------------------------------------------------------------------ 7. состоятельность
cons = {"shift": 0.2, "rows": []}
for n in [20, 50, 100, 200, 500, 1000]:
    xs = R.normal(0.2, 1, (4000, n))
    Dv = ks_stat(stats.norm.cdf(xs))
    cons["rows"].append({"n": n, "power": float((Dv > stats.kstwo.ppf(0.95, n)).mean())})
chk("ks_consistent", cons["rows"][-1]["power"] > 0.95)
out["consistency"] = cons

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("theory", out)
