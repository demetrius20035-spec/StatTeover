"""check_15_theory.py — теоремы главы 15 (раздел 15.4).

1. t-критерии: точный закон при нормальности, совпадение с scipy.stats на тех же данных;
   робастность одновыборочного t (размер против n для пяти законов, поправка Эджворта
   для односторонних хвостов); симметрия двухвыборочного t при равных объёмах.
2. Проблема Беренса–Фишера: точный размер t-критерия с объединённой дисперсией и
   критерия Уэлча при нормальности (двумерная квадратура Гаусса–Лагерра) против
   Монте-Карло и предела Утв. 15.3; формула Саттертуэйта против scipy.
3. Парный и непарный критерии на зависимых данных: размер и мощность.
4. χ²-критерий согласия: закон X² при H0, точный размер полным перебором
   мультиномиальных исходов при малых ожидаемых частотах, G-статистика, точный
   мультиномиальный критерий.
5. Оценённые параметры: группированная ОМП (χ² с k−1−d степенями) против ОМП по
   несгруппированным данным (предел Чернова–Лемана: собственные числа и формула Имхофа).
6. Таблицы сопряжённости: закон X² и G, совпадение с scipy, X² = z² для 2×2,
   точный размер Пирсона, Йейтса и Фишера перебором всех таблиц.
7. X² − G → 0; критерий χ² для дисперсии и F-критерий не робастны (предел через
   эксцесс), критерий Брауна–Форсайта; мощность χ²-критерия (нецентральное χ²,
   точный перебор, statsmodels).
"""
import itertools
import math

import numpy as np
from scipy import integrate, optimize, special, stats
from statsmodels.stats.power import GofChisquarePower

from common import mc_check, rng, save

R = rng(1)
ALPHA = 0.05
M = 20000
Z975 = stats.norm.ppf(0.975)
out = {"alpha": ALPHA, "M": M}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


def tstat1(x, mu0=0.0):
    n = x.shape[-1]
    return (x.mean(-1) - mu0) / (x.std(-1, ddof=1) / math.sqrt(n))


def pooled_t(x, y):
    n1, n2 = x.shape[-1], y.shape[-1]
    sp2 = ((n1 - 1) * x.var(-1, ddof=1) + (n2 - 1) * y.var(-1, ddof=1)) / (n1 + n2 - 2)
    return (x.mean(-1) - y.mean(-1)) / np.sqrt(sp2 * (1 / n1 + 1 / n2)), n1 + n2 - 2


def welch_t(x, y):
    n1, n2 = x.shape[-1], y.shape[-1]
    a, b = x.var(-1, ddof=1) / n1, y.var(-1, ddof=1) / n2
    t = (x.mean(-1) - y.mean(-1)) / np.sqrt(a + b)
    df = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
    return t, df


def imhof_sf(x, lam):
    """P(sum lam_i Z_i^2 > x) по формуле Имхофа (1961)."""
    lam = np.asarray(lam, float)

    def f(u):
        th = 0.5 * np.sum(np.arctan(lam * u)) - 0.5 * x * u
        rho = np.prod((1 + lam ** 2 * u ** 2) ** 0.25)
        return np.sin(th) / (u * rho)

    val = integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-11)[0]
    return 0.5 + val / math.pi


# ------------------------------------------------------------------ 1. t-критерии
# 1a. Совпадение собственных формул с scipy на тех же данных
agree = {}
xs = R.normal(0.3, 1.0, (200, 12))
ys = R.normal(0.0, 2.0, (200, 17))
t1 = tstat1(xs)
p1 = 2 * stats.t.sf(np.abs(t1), 11)
r1 = stats.ttest_1samp(xs, 0.0, axis=1)
agree["one_sample"] = float(max(np.abs(t1 - r1.statistic).max(), np.abs(p1 - r1.pvalue).max()))
tp, dfp = pooled_t(xs, ys)
rp = stats.ttest_ind(xs, ys, axis=1)
agree["pooled"] = float(max(np.abs(tp - rp.statistic).max(), np.abs(2 * stats.t.sf(np.abs(tp), dfp) - rp.pvalue).max()))
tw, dfw = welch_t(xs, ys)
rw = stats.ttest_ind(xs, ys, axis=1, equal_var=False)
agree["welch"] = float(max(np.abs(tw - rw.statistic).max(), np.abs(2 * stats.t.sf(np.abs(tw), dfw) - rw.pvalue).max()))
agree["welch_df"] = float(np.abs(dfw - rw.df).max())
yp = xs + R.normal(0, 1, xs.shape)
tr = tstat1(xs - yp)
rr = stats.ttest_rel(xs, yp, axis=1)
agree["paired"] = float(max(np.abs(tr - rr.statistic).max(), np.abs(2 * stats.t.sf(np.abs(tr), 11) - rr.pvalue).max()))
agree["max"] = max(agree.values())
chk("scipy_t_agree", agree["max"] < 1e-10)
out["scipy_agree"] = agree

# 1b. Точный закон T при нормальности (n = 10) и равномерность p-value
n = 10
x = R.normal(0, 1, (M, n))
T = tstat1(x)
ks = stats.kstest(T, stats.t(n - 1).cdf)
pv = 2 * stats.t.sf(np.abs(T), n - 1)
exact = {"n": n, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
         "size_mc": mc_check(int((pv <= ALPHA).sum()), M, ALPHA),
         "ks_vs_normal_p": float(stats.kstest(T, "norm").pvalue)}
chk("t_exact_ks", ks.pvalue > 0.001)
out["t_exact"] = exact


# 1c. Робастность одновыборочного t
def gen_centered(name, size, g):
    if name == "normal":
        return g.normal(0, 1, size)
    if name == "uniform":
        return g.uniform(-1, 1, size)
    if name == "t5":
        return g.standard_t(5, size)
    if name == "exp":
        return g.exponential(1, size) - 1
    if name == "lognormal":
        return np.exp(g.normal(0, 1, size)) - math.exp(0.5)
    raise ValueError(name)


skew = {"normal": 0.0, "uniform": 0.0, "t5": 0.0, "exp": 2.0,
        "lognormal": (math.e + 2) * math.sqrt(math.e - 1)}
NS = [5, 10, 20, 50, 100, 500]
DISTS = ["normal", "uniform", "t5", "exp", "lognormal"]
rob = {"ns": NS, "dists": DISTS, "skew": skew, "rows": []}
for d in DISTS:
    for n in NS:
        x = gen_centered(d, (M, n), R)
        T = tstat1(x)
        c = stats.t.ppf(0.975, n - 1)
        left, right = int((T < -c).sum()), int((T > c).sum())
        g1 = skew[d]
        # Эджворт (первый порядок, Hall 1992): P(T<=x) ≈ Φ(x) + γ(2x²+1)φ(x)/(6√n)
        term = g1 * (2 * Z975 ** 2 + 1) * stats.norm.pdf(Z975) / (6 * math.sqrt(n))
        row = {"dist": d, "n": n, "size": (left + right) / M, "left": left / M, "right": right / M,
               "edge_left": 0.025 + term, "edge_right": 0.025 - term}
        if d == "normal":
            row["mc"] = mc_check(left + right, M, ALPHA)
            row["mc_left"] = mc_check(left, M, ALPHA / 2)
        rob["rows"].append(row)


def rob_get(d, n):
    return next(r for r in rob["rows"] if r["dist"] == d and r["n"] == n)


chk("exp_left_heavier", all(rob_get("exp", n)["left"] > rob_get("exp", n)["right"] for n in NS))
chk("exp_size_to_alpha", abs(rob_get("exp", 500)["size"] - 0.05) < abs(rob_get("exp", 10)["size"] - 0.05))
rob["by"] = {f"{r['dist']}_{r['n']}": r for r in rob["rows"]}
out["robust"] = rob

# 1d. Двухвыборочный t при одинаковом законе: симметрия при n1 = n2
M2 = 40000
two = {}
for n1, n2 in [(10, 10), (10, 40)]:
    x = R.exponential(1, (M2, n1))
    y = R.exponential(1, (M2, n2))
    tp_, dfp_ = pooled_t(x, y)
    tw_, dfw_ = welch_t(x, y)
    cp = stats.t.ppf(0.975, dfp_)
    cw = stats.t.ppf(0.975, dfw_)
    lp, rp_ = int((tp_ < -cp).sum()), int((tp_ > cp).sum())
    lw, rw_ = int((tw_ < -cw).sum()), int((tw_ > cw).sum())
    se = math.sqrt((lp + rp_) / M2 ** 2)  # грубая SE разности частот
    two[f"n{n1}_{n2}"] = {"n1": n1, "n2": n2,
                          "pooled": (lp + rp_) / M2, "pooled_left": lp / M2, "pooled_right": rp_ / M2,
                          "welch": (lw + rw_) / M2, "welch_left": lw / M2, "welch_right": rw_ / M2,
                          "pooled_lr_diff_in_se": (lp - rp_) / M2 / se}
chk("two_sample_symmetric_equal_n", abs(two["n10_10"]["pooled_lr_diff_in_se"]) < 3)
out["two_sample_exp"] = two

# ------------------------------------------------------------------ 2. Беренс–Фишер


def chi2_nodes(f, N=96):
    y, w = special.roots_genlaguerre(N, f / 2 - 1)
    return 2 * y, w / special.gamma(f / 2)


def exact_sizes(n1, n2, s1, s2):
    """Точные размеры (уровень 0.05, двусторонние) pooled-t и Уэлча при нормальности."""
    f1, f2 = n1 - 1, n2 - 1
    u1, w1 = chi2_nodes(f1)
    u2, w2 = chi2_nodes(f2)
    U1, U2 = np.meshgrid(u1, u2, indexing="ij")
    W = np.outer(w1, w2)
    v = s1 ** 2 / n1 + s2 ** 2 / n2
    sp2 = (s1 ** 2 * U1 + s2 ** 2 * U2) / (f1 + f2)
    cp = stats.t.ppf(0.975, f1 + f2)
    pooled = np.sum(W * 2 * stats.norm.sf(cp * np.sqrt(sp2 * (1 / n1 + 1 / n2) / v)))
    a, b = s1 ** 2 * U1 / (f1 * n1), s2 ** 2 * U2 / (f2 * n2)
    nu = (a + b) ** 2 / (a ** 2 / f1 + b ** 2 / f2)
    cw = stats.t.ppf(0.975, nu)
    welch = np.sum(W * 2 * stats.norm.sf(cw * np.sqrt((a + b) / v)))
    return float(pooled), float(welch), float(W.sum())


def tau_limit(n1, n2, s1, s2):
    l1, l2 = n1 / (n1 + n2), n2 / (n1 + n2)
    tau2 = (l2 * s1 ** 2 + l1 * s2 ** 2) / (l1 * s1 ** 2 + l2 * s2 ** 2)
    return math.sqrt(tau2), float(2 * stats.norm.sf(Z975 / math.sqrt(tau2)))


bf = {"rows": []}
CONF = [(10, 10), (10, 40), (40, 10), (5, 20), (20, 5)]
RAT = [1, 2, 4]
for n1, n2 in CONF:
    for r in RAT:
        pe, we, wsum = exact_sizes(n1, n2, float(r), 1.0)
        tau, lim = tau_limit(n1, n2, float(r), 1.0)
        bf["rows"].append({"n1": n1, "n2": n2, "ratio": r, "pooled": pe, "welch": we,
                           "tau": tau, "pooled_limit": lim, "wsum": wsum})
chk("quad_weights_one", all(abs(r["wsum"] - 1) < 1e-9 for r in bf["rows"]))
chk("pooled_exact_equal_var", all(abs(r["pooled"] - 0.05) < 1e-8 for r in bf["rows"] if r["ratio"] == 1))
bf["pooled_eqvar_maxdev"] = max(abs(r["pooled"] - 0.05) for r in bf["rows"] if r["ratio"] == 1)
# сверка квадратуры с dblquad в одном случае
n1, n2, s1 = 5, 20, 4.0


def integrand(u2, u1):
    f1, f2 = n1 - 1, n2 - 1
    v = s1 ** 2 / n1 + 1 / n2
    a, b = s1 ** 2 * u1 / (f1 * n1), u2 / (f2 * n2)
    nu = (a + b) ** 2 / (a ** 2 / f1 + b ** 2 / f2)
    return 2 * stats.norm.sf(stats.t.ppf(0.975, nu) * math.sqrt((a + b) / v)) * stats.chi2.pdf(u1, f1) * stats.chi2.pdf(u2, f2)


dq = integrate.dblquad(integrand, 0, 80, 0, 120, epsabs=1e-10)[0]
we_ref = next(r["welch"] for r in bf["rows"] if (r["n1"], r["n2"], r["ratio"]) == (5, 20, 4))
bf["dblquad_check"] = {"dblquad": dq, "gauss_laguerre": we_ref, "diff": abs(dq - we_ref)}
chk("dblquad_agree", abs(dq - we_ref) < 1e-6)
# Монте-Карло
mcbf = []
for n1, n2, r in [(10, 40, 4), (40, 10, 4), (5, 20, 4), (10, 10, 4)]:
    x = R.normal(0, r, (M, n1))
    y = R.normal(0, 1, (M, n2))
    tp_, dfp_ = pooled_t(x, y)
    tw_, dfw_ = welch_t(x, y)
    rowx = next(q for q in bf["rows"] if (q["n1"], q["n2"], q["ratio"]) == (n1, n2, r))
    mcbf.append({"n1": n1, "n2": n2, "ratio": r,
                 "pooled_mc": mc_check(int((np.abs(tp_) > stats.t.ppf(0.975, dfp_)).sum()), M, rowx["pooled"]),
                 "welch_mc": mc_check(int((np.abs(tw_) > stats.t.ppf(0.975, dfw_)).sum()), M, rowx["welch"])})
bf["mc"] = mcbf
# кривые для рисунка: размер против отношения σ1/σ2
grid = np.exp(np.linspace(np.log(0.25), np.log(4), 25))
bf["curves"] = {}
for n1, n2 in [(10, 10), (10, 40), (40, 10)]:
    pp, ww, ll = [], [], []
    for r in grid:
        pe, we, _ = exact_sizes(n1, n2, float(r), 1.0)
        pp.append(pe)
        ww.append(we)
        ll.append(tau_limit(n1, n2, float(r), 1.0)[1])
    bf["curves"][f"n{n1}_{n2}"] = {"ratio": grid, "pooled": pp, "welch": ww, "limit": ll}
bf["welch_max"] = max(max(c["welch"]) for c in bf["curves"].values())
bf["welch_min"] = min(min(c["welch"]) for c in bf["curves"].values())
chk("welch_close_to_alpha", bf["welch_max"] < 0.06 and bf["welch_min"] > 0.04)
bf["by"] = {f"n{r['n1']}_{r['n2']}_r{r['ratio']}": r for r in bf["rows"]}
bf["mc_by"] = {f"n{r['n1']}_{r['n2']}_r{r['ratio']}": r for r in bf["mc"]}
out["behrens_fisher"] = bf

# Саттертуэйт: моменты a1 U1/f1 + a2 U2/f2 и ν·χ²_ν/ν совпадают
a1, a2, f1, f2 = 0.7, 0.2, 9, 14
mean_w = a1 + a2
var_w = 2 * a1 ** 2 / f1 + 2 * a2 ** 2 / f2
nu = mean_w ** 2 / (a1 ** 2 / f1 + a2 ** 2 / f2)
out["satterthwaite"] = {"mean": mean_w, "var": var_w, "nu": nu,
                        "var_approx": 2 * mean_w ** 2 / nu, "nu_bounds": [min(f1, f2), f1 + f2]}
chk("satterthwaite_var", abs(var_w - 2 * mean_w ** 2 / nu) < 1e-12)
chk("satterthwaite_bounds", min(f1, f2) <= nu <= f1 + f2)

# ------------------------------------------------------------------ 3. парный и непарный
n = 20
RHOS = [-0.5, 0.0, 0.3, 0.6, 0.9]
pair = {"n": n, "delta": 0.5, "rows": []}
for rho in RHOS:
    z1 = R.normal(0, 1, (M, n))
    z2 = rho * z1 + math.sqrt(1 - rho ** 2) * R.normal(0, 1, (M, n))
    tw0, dfw0 = welch_t(z1, z2)
    tpair0 = tstat1(z1 - z2)
    c19 = stats.t.ppf(0.975, n - 1)
    size_unp = float((np.abs(tw0) > stats.t.ppf(0.975, dfw0)).mean())
    kpair = int((np.abs(tpair0) > c19).sum())
    # альтернатива: сдвиг 0.5σ
    tw1, dfw1 = welch_t(z1 + 0.5, z2)
    tpair1 = tstat1(z1 + 0.5 - z2)
    dpar = 0.5 * math.sqrt(n) / math.sqrt(2 * (1 - rho))
    pw_exact = float(stats.nct.sf(c19, n - 1, dpar) + stats.nct.cdf(-c19, n - 1, dpar))
    pair["rows"].append({"rho": rho, "unpaired_size": size_unp,
                         "unpaired_limit": float(2 * stats.norm.sf(Z975 / math.sqrt(1 - rho))),
                         "paired_size_mc": mc_check(kpair, M, ALPHA),
                         "paired_power_exact": pw_exact,
                         "paired_power_mc": float((np.abs(tpair1) > c19).mean()),
                         "unpaired_power_mc": float((np.abs(tw1) > stats.t.ppf(0.975, dfw1)).mean())})
chk("paired_beats_unpaired_pos_rho", all(r["paired_power_mc"] > r["unpaired_power_mc"] for r in pair["rows"] if r["rho"] > 0))
pair["by"] = {f"r{i}": r for i, r in enumerate(pair["rows"])}
out["paired"] = pair

# ------------------------------------------------------------------ 4. χ²-критерий согласия
gof = {}
k, n = 5, 100
p0 = np.array([0.1, 0.15, 0.2, 0.25, 0.3])
N = R.multinomial(n, p0, size=M)
X2 = ((N - n * p0) ** 2 / (n * p0)).sum(1)
ks = stats.kstest(X2, stats.chi2(k - 1).cdf)
gof["mc"] = {"k": k, "n": n, "p0": p0, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
             "reject": mc_check(int((X2 > stats.chi2.ppf(0.95, k - 1)).sum()), M, ALPHA),
             "mean": float(X2.mean()), "var": float(X2.var())}
# точное: E X² = k−1, Var X² = 2(k−1) + (Σ1/p − k² − 2k + 2)/n
gof["mc"]["mean_exact"] = k - 1
gof["mc"]["var_exact"] = 2 * (k - 1) + (np.sum(1 / p0) - k ** 2 - 2 * k + 2) / n
sc = stats.chisquare(N[:300], n * p0, axis=1)
gof["scipy_diff"] = float(max(np.abs(sc.statistic - X2[:300]).max(),
                              np.abs(sc.pvalue - stats.chi2.sf(X2[:300], k - 1)).max()))
chk("scipy_chisquare_agree", gof["scipy_diff"] < 1e-10)
gof["mean_mc_se"] = float(X2.std() / math.sqrt(M))
gof["mean_mc"] = gof["mc"]["mean"]
gof["mean_formula"] = k - 1
chk("gof_ks", ks.pvalue > 0.001)


def compositions(n, k):
    """Все векторы неотрицательных целых длины k с суммой n."""
    res = []
    for c in itertools.combinations(range(n + k - 1), k - 1):
        prev, row = -1, []
        for ci in c:
            row.append(ci - prev - 1)
            prev = ci
        row.append(n + k - 2 - prev)
        res.append(row)
    return np.array(res, dtype=np.int64)


def exact_gof(n, p, h1=None):
    """Точные вероятности отвержения X², G и точного мультиномиального критерия."""
    p = np.asarray(p, float)
    k = len(p)
    X = compositions(n, k)
    lp0 = special.gammaln(n + 1) - special.gammaln(X + 1).sum(1) + (X * np.log(p)).sum(1)
    e = n * p
    x2 = ((X - e) ** 2 / e).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2 * np.where(X > 0, X * np.log(X / e), 0.0).sum(1)
    c = stats.chi2.ppf(0.95, k - 1)
    rej_x2, rej_g = x2 > c, g > c
    # точный мультиномиальный критерий: p-value = P0(pmf <= pmf(obs))
    order = np.argsort(lp0)
    pr = np.exp(lp0[order])
    cum = np.cumsum(pr)
    # учёт равных вероятностей: p-value = сумма по всем исходам с lp <= lp(obs)
    lps = lp0[order]
    idx_last = np.searchsorted(lps, lps + 1e-9, side="right") - 1
    pval_sorted = cum[idx_last]
    pval = np.empty_like(pval_sorted)
    pval[order] = pval_sorted
    rej_ex = pval <= ALPHA
    lq = lp0 if h1 is None else special.gammaln(n + 1) - special.gammaln(X + 1).sum(1) + (X * np.log(h1)).sum(1)
    q = np.exp(lq)
    return {"x2": float(q[rej_x2].sum()), "g": float(q[rej_g].sum()), "exact": float(q[rej_ex].sum()),
            "n_outcomes": int(len(X))}


ex = {"rows": []}
for name, p in [("k3_unif", [1 / 3] * 3), ("k3_skew", [0.8, 0.1, 0.1]), ("k5_unif", [0.2] * 5)]:
    for n in [5, 10, 20, 30, 50]:
        r = exact_gof(n, p)
        r.update({"case": name, "n": n, "min_expected": n * min(p)})
        ex["rows"].append(r)
chk("exact_multinomial_level", all(r["exact"] <= ALPHA + 1e-12 for r in ex["rows"]))
ex["curve"] = {}
for name, p in [("k3_unif", [1 / 3] * 3), ("k3_skew", [0.8, 0.1, 0.1])]:
    ns = list(range(3, 81))
    ex["curve"][name] = {"n": ns, "x2": [], "g": []}
    for n in ns:
        r = exact_gof(n, p)
        ex["curve"][name]["x2"].append(r["x2"])
        ex["curve"][name]["g"].append(r["g"])
ex["by"] = {f"{r['case']}_{r['n']}": r for r in ex["rows"]}
gof["exact"] = ex
out["gof"] = gof

# ------------------------------------------------------------------ 5. оценённые параметры
est = {}
# 5a. Нормальный закон, ячейки на стандартной шкале, (μ, σ) по несгруппированной ОМП
edges = np.array([-np.inf, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, np.inf])
k = len(edges) - 1
p = np.diff(stats.norm.cdf(edges))
phi = np.where(np.isfinite(edges), stats.norm.pdf(edges), 0.0)
eph = np.where(np.isfinite(edges), np.nan_to_num(edges) * phi, 0.0)
dmu = phi[:-1] - phi[1:]
dsig = eph[:-1] - eph[1:]
B = np.column_stack([dmu, dsig]) / np.sqrt(p)[:, None]
IF = np.diag([1.0, 2.0])
q = np.sqrt(p)
Cov = np.eye(k) - np.outer(q, q) - B @ np.linalg.inv(IF) @ B.T
lam = np.sort(np.linalg.eigvalsh(Cov))[::-1]
mu_ratio = np.linalg.eigvalsh(np.linalg.inv(np.sqrt(IF)) @ B.T @ B @ np.linalg.inv(np.sqrt(IF)))
lam_pos = lam[lam > 1e-10]
c_km3 = stats.chi2.ppf(0.95, k - 3)
c_km1 = stats.chi2.ppf(0.95, k - 1)
imh_check = imhof_sf(c_km1, np.ones(k - 1))
chk("imhof_vs_chi2", abs(imh_check - 0.05) < 1e-7)
lim_km3 = imhof_sf(c_km3, lam_pos)
lim_km1 = imhof_sf(c_km1, lam_pos)
nN = 500
x = R.normal(0, 1, (M, nN))
mu_h = x.mean(1)
sg_h = x.std(1)
# ячейки фиксированы, ожидаемые частоты — по оценённым (μ̂, σ̂)
cells = np.stack([((x >= edges[j]) & (x < edges[j + 1])).sum(1) for j in range(k)], 1).astype(float)
pfit = np.diff(stats.norm.cdf((edges[None, :] - mu_h[:, None]) / sg_h[:, None]), axis=1)
X2n = ((cells - nN * pfit) ** 2 / (nN * pfit)).sum(1)
est["normal"] = {"k": k, "d": 2, "n": nN, "eig": lam_pos, "info_ratio": np.sort(mu_ratio),
                 "lim_size_km3": lim_km3, "lim_size_km1": lim_km1,
                 # предел асимптотический, поэтому это не точная MC-сверка
                 "size_km3": float((X2n > c_km3).mean()), "size_km1": float((X2n > c_km1).mean()),
                 "size_se": math.sqrt(lim_km3 * (1 - lim_km3) / M),
                 "mean_mc": float(X2n.mean()), "mean_mc_se": float(X2n.std() / math.sqrt(M)),
                 "mean": float(lam_pos.sum()), "imhof_check": imh_check}
chk("eig_ones", np.sum(np.abs(lam_pos - 1) < 1e-9) == k - 3)
chk("cl_between", 0.05 < lim_km3 and lim_km1 < 0.05)

# 5b. Пуассон: группированная ОМП против выборочного среднего
lam0, nP = 3.0, 200
K = 6  # ячейки 0..5 и ≥6
kP = K + 1


def pois_cells(l):
    l = np.asarray(l, float)[..., None]
    xs_ = np.arange(K)
    pm = np.exp(-l + xs_ * np.log(l) - special.gammaln(xs_ + 1))
    return np.concatenate([pm, 1 - pm.sum(-1, keepdims=True)], -1)


def pois_dcells(l):
    l = np.asarray(l, float)[..., None]
    xs_ = np.arange(K)
    pm = np.exp(-l + xs_ * np.log(l) - special.gammaln(xs_ + 1))
    d = pm * (xs_ / l - 1)
    return np.concatenate([d, -d.sum(-1, keepdims=True)], -1)


x = R.poisson(lam0, (M, nP))
cnt = np.stack([(x == j).sum(1) for j in range(K)] + [(x >= K).sum(1)], 1).astype(float)
lr = x.mean(1)  # несгруппированная ОМП
lg = lr.copy()  # группированная ОМП: Ньютон по скору Σ N_j p_j'/p_j
for _ in range(60):
    pc, dc = pois_cells(lg), pois_dcells(lg)
    h = 1e-5
    s = (cnt * dc / pc).sum(1)
    s2 = (cnt * pois_dcells(lg + h) / pois_cells(lg + h)).sum(1)
    lg = lg - s / ((s2 - s) / h)
score_end = np.abs((cnt * pois_dcells(lg) / pois_cells(lg)).sum(1)).max()
chk("grouped_mle_converged", score_end < 1e-6)
X2r = ((cnt - nP * pois_cells(lr)) ** 2 / (nP * pois_cells(lr))).sum(1)
X2g = ((cnt - nP * pois_cells(lg)) ** 2 / (nP * pois_cells(lg))).sum(1)
p_ = pois_cells(lam0)
Bp = (pois_dcells(lam0) / np.sqrt(p_))[:, None]
Covp = np.eye(kP) - np.outer(np.sqrt(p_), np.sqrt(p_)) - Bp @ Bp.T * lam0
lamp = np.sort(np.linalg.eigvalsh(Covp))[::-1]
lamp = lamp[lamp > 1e-10]
cp2 = stats.chi2.ppf(0.95, kP - 2)
limp = imhof_sf(cp2, lamp)
est["poisson"] = {"lam": lam0, "n": nP, "k": kP, "eig_last": float(lamp[-1]),
                  "min_expected": float(nP * p_.min()),
                  "grouped_km2": float((X2g > cp2).mean()),
                  "raw_km2": float((X2r > cp2).mean()),
                  "raw_km1": float((X2r > stats.chi2.ppf(0.95, kP - 1)).mean()),
                  "raw_limit_km2": limp,
                  "ks_grouped_km2": float(stats.kstest(X2g, stats.chi2(kP - 2).cdf).pvalue),
                  "max_abs_lam_diff": float(np.abs(lg - lr).max()), "score_end": float(score_end)}
est["normal_hist"] = {"x2": np.quantile(X2n, np.linspace(0.001, 0.999, 400))}
out["estimated"] = est

# ------------------------------------------------------------------ 6. таблицы сопряжённости
ct = {}
pr_, pc_ = np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.2, 0.3, 0.4])
P = np.outer(pr_, pc_).ravel()
nC = 300
Nt = R.multinomial(nC, P, size=M).reshape(M, 3, 4).astype(float)
Rm, Cm = Nt.sum(2, keepdims=True), Nt.sum(1, keepdims=True)
E = Rm * Cm / nC
X2c = ((Nt - E) ** 2 / E).sum((1, 2))
with np.errstate(divide="ignore", invalid="ignore"):
    Gc = 2 * np.where(Nt > 0, Nt * np.log(Nt / E), 0).sum((1, 2))
dfc = 6
d1 = max(abs(stats.chi2_contingency(Nt[i], correction=False)[0] - X2c[i]) for i in range(200))
d2 = max(abs(stats.chi2_contingency(Nt[i], correction=False, lambda_="log-likelihood")[0] - Gc[i]) for i in range(200))
ct["indep"] = {"r": 3, "c": 4, "n": nC, "df": dfc,
               "ks_x2": float(stats.kstest(X2c, stats.chi2(dfc).cdf).pvalue),
               "ks_g": float(stats.kstest(Gc, stats.chi2(dfc).cdf).pvalue),
               # сравнение с асимптотическим уровнем, а не с точной вероятностью: не MC-сверка
               "x2_size": float((X2c > stats.chi2.ppf(0.95, dfc)).mean()),
               "g_size": float((Gc > stats.chi2.ppf(0.95, dfc)).mean()),
               "size_se": math.sqrt(ALPHA * (1 - ALPHA) / M),
               "scipy_diff_x2": float(d1), "scipy_diff_g": float(d2)}
chk("scipy_contingency_agree", d1 < 1e-9 and d2 < 1e-9)


def table2x2(n1, n2):
    a = np.arange(n1 + 1)[:, None] * np.ones(n2 + 1)[None, :]
    c = np.ones(n1 + 1)[:, None] * np.arange(n2 + 1)[None, :]
    return a.ravel(), c.ravel()


def stats2x2(x1, x2, n1, n2):
    """Пирсон, Йейтс (как в scipy) и z двух долей для таблиц [[x1, n1−x1], [x2, n2−x2]]."""
    Nn = n1 + n2
    O = np.stack([x1, n1 - x1, x2, n2 - x2], -1).reshape(-1, 2, 2).astype(float)
    Rr = O.sum(2, keepdims=True)
    Cc = O.sum(1, keepdims=True)
    E = Rr * Cc / Nn
    ok = (E > 0).all((1, 2))
    Es = np.where(E > 0, E, 1.0)
    x2 = np.where(ok, ((O - E) ** 2 / Es).sum((1, 2)), 0.0)
    dev = np.abs(O - E)
    # scipy: |O−E| уменьшается на min(0.5, |O−E|)
    adj = dev - np.minimum(0.5, dev)
    y = np.where(ok, (adj ** 2 / Es).sum((1, 2)), 0.0)
    ph = (x1 + x2) / Nn
    with np.errstate(divide="ignore", invalid="ignore"):
        zz = (x1 / n1 - x2 / n2) / np.sqrt(ph * (1 - ph) * (1 / n1 + 1 / n2))
    return x2, y, np.where(ok, zz, 0.0), ok


two2 = {"rows": [], "curves": {}}
pg = np.round(np.arange(0.01, 1.0, 0.01), 2)
c1 = stats.chi2.ppf(0.95, 1)
idmax = 0.0
scmax = 0.0
for nn in [10, 20, 50]:
    x1, x2 = table2x2(nn, nn)
    X2t, Yt, zt, ok = stats2x2(x1, x2, nn, nn)
    idmax = max(idmax, float(np.abs(X2t[ok] - zt[ok] ** 2).max()))
    fp = np.array([stats.fisher_exact([[a, nn - a], [b, nn - b]])[1] for a, b in zip(x1.astype(int), x2.astype(int))])
    for i in np.flatnonzero(ok)[:: max(1, len(x1) // 150)]:
        tab = [[x1[i], nn - x1[i]], [x2[i], nn - x2[i]]]
        scmax = max(scmax, abs(stats.chi2_contingency(tab, correction=True)[0] - Yt[i]),
                    abs(stats.chi2_contingency(tab, correction=False)[0] - X2t[i]))
    pb1 = stats.binom.pmf(x1[None, :], nn, pg[:, None])
    pb2 = stats.binom.pmf(x2[None, :], nn, pg[:, None])
    w = pb1 * pb2
    sz = {"pearson": (w * (X2t > c1)).sum(1), "yates": (w * (Yt > c1)).sum(1), "fisher": (w * (fp <= ALPHA)).sum(1)}
    two2["curves"][f"n{nn}"] = {"p": pg, **sz}
    row = {"n": nn}
    for key, v in sz.items():
        row[f"{key}_max"] = float(v.max())
        row[f"{key}_argmax"] = float(pg[v.argmax()])
        row[f"{key}_at05"] = float(v[pg == 0.5][0])
        row[f"{key}_at01"] = float(v[pg == 0.1][0])
        row[f"{key}_mean"] = float(v.mean())
    two2["rows"].append(row)
two2["x2_eq_z2_maxdiff"] = idmax
two2["scipy_diff"] = float(scmax)
chk("x2_eq_z2", idmax < 1e-9)
chk("scipy_2x2_agree", scmax < 1e-9)
chk("fisher_level", all(r["fisher_max"] <= ALPHA + 1e-12 for r in two2["rows"]))
chk("yates_conservative", all(r["yates_max"] < ALPHA for r in two2["rows"]))
two2["by"] = {f"n{r['n']}": r for r in two2["rows"]}
ct["two2"] = two2
out["contingency"] = ct

# ------------------------------------------------------------------ 7. X² − G, дисперсия, мощность
xg = {"rows": []}
k = 5
for nn in [50, 200, 1000, 5000]:
    Nn = R.multinomial(nn, [0.2] * 5, size=M).astype(float)
    e = nn / 5
    x2 = ((Nn - e) ** 2 / e).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2 * np.where(Nn > 0, Nn * np.log(Nn / e), 0).sum(1)
    med = float(np.median(np.abs(x2 - g)))
    xg["rows"].append({"n": nn, "median_abs_diff": med, "scaled": med * math.sqrt(nn),
                       "x2_size": float((x2 > stats.chi2.ppf(0.95, 4)).mean()),
                       "g_size": float((g > stats.chi2.ppf(0.95, 4)).mean())})
chk("x2_minus_g_shrinks", xg["rows"][-1]["median_abs_diff"] < xg["rows"][0]["median_abs_diff"] / 5)
xg["by"] = {f"n{r['n']}": r for r in xg["rows"]}
out["x2_vs_g"] = xg

# Дисперсия: χ²-критерий H0: σ² = σ0²
kurt = {"normal": 0.0, "uniform": -1.2, "laplace": 3.0, "t5": 6.0, "exp": 6.0}


def gen_var1(name, size, g):
    if name == "normal":
        return g.normal(0, 1, size)
    if name == "uniform":
        return g.uniform(-math.sqrt(3), math.sqrt(3), size)
    if name == "laplace":
        return g.laplace(0, 1 / math.sqrt(2), size)
    if name == "t5":
        return g.standard_t(5, size) / math.sqrt(5 / 3)
    if name == "exp":
        return g.exponential(1, size)


var = {"rows": [], "kurt": kurt}
for d in kurt:
    for nn in [10, 30, 100, 1000]:
        Mv = M if nn <= 100 else 10000
        x = gen_var1(d, (Mv, nn), R)
        U = (nn - 1) * x.var(1, ddof=1)
        rej = int(((U < stats.chi2.ppf(0.025, nn - 1)) | (U > stats.chi2.ppf(0.975, nn - 1))).sum())
        row = {"dist": d, "n": nn, "M": Mv, "size": rej / Mv,
               "limit": float(2 * stats.norm.sf(Z975 * math.sqrt(2 / (2 + kurt[d]))))}
        if d == "normal":
            row["mc"] = mc_check(rej, Mv, ALPHA)
        var["rows"].append(row)
# F-критерий и Браун–Форсайт (n1 = n2 = 30)
nn = 30
fb = []
for d in kurt:
    x = gen_var1(d, (M, nn), R)
    y = gen_var1(d, (M, nn), R)
    F = x.var(1, ddof=1) / y.var(1, ddof=1)
    rejF = (F < stats.f.ppf(0.025, nn - 1, nn - 1)) | (F > stats.f.ppf(0.975, nn - 1, nn - 1))
    zx = np.abs(x - np.median(x, 1, keepdims=True))
    zy = np.abs(y - np.median(y, 1, keepdims=True))
    tbf, dfbf = pooled_t(zx, zy)
    pbf = 2 * stats.t.sf(np.abs(tbf), dfbf)
    fb.append({"dist": d, "f_size": float(rejF.mean()), "bf_size": float((pbf <= ALPHA).mean()),
               "f_limit": float(2 * stats.norm.sf(Z975 * math.sqrt(2 / (2 + kurt[d]))))})
    if d == "normal":
        fb[-1]["f_mc"] = mc_check(int(rejF.sum()), M, ALPHA)
lv = max(abs(stats.levene(x[i], y[i], center="median").pvalue - pbf[i]) for i in range(100))
var["f_bf"] = fb
var["levene_scipy_diff"] = float(lv)
chk("levene_agree", lv < 1e-10)
var["by"] = {f"{r['dist']}_{r['n']}": r for r in var["rows"]}
var["fb_by"] = {r["dist"]: r for r in fb}
out["variance"] = var

# Мощность χ²-критерия согласия
pw = {"rows": []}
k = 4
p0 = np.full(k, 0.25)
gp = GofChisquarePower()
for w in [0.1, 0.3, 0.5]:
    p1 = p0 + w / 4 * np.array([1, -1, 1, -1])
    w2 = float(np.sum((p1 - p0) ** 2 / p0))
    for nn in [50, 100, 200, 500]:
        c = stats.chi2.ppf(0.95, k - 1)
        nc = float(stats.ncx2.sf(c, k - 1, nn * w2))
        Nn = R.multinomial(nn, p1, size=M)
        x2 = ((Nn - nn * p0) ** 2 / (nn * p0)).sum(1)
        kk = int((x2 > c).sum())
        row = {"w": w, "n": nn, "noncentral": nc, "statsmodels": float(gp.power(w, nn, ALPHA, n_bins=k))}
        if nn <= 200:
            exv = exact_gof(nn, p0, h1=p1)["x2"]
            row["exact"] = exv
            row["mc"] = mc_check(kk, M, exv)
        else:
            row["mc_power"] = kk / M
        pw["rows"].append(row)
pw["sm_diff"] = max(abs(r["noncentral"] - r["statsmodels"]) for r in pw["rows"])
chk("statsmodels_power_agree", pw["sm_diff"] < 1e-10)
pw["by"] = {f"w{int(r['w'] * 10)}_n{r['n']}": r for r in pw["rows"]}
out["power"] = pw

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("theory", out)
