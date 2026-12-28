"""check_14_theory.py — теоремы главы 14 (раздел 14.4).

1. Распределение p-value при H0 (Th. 14.1): равномерность для непрерывных статистик
   (z, t), суперравномерность для дискретных (точный биномиальный, Уилкоксон,
   перестановочный); mid-p — не p-value; t-тест на скошенных данных; закон p-value при H1.
2. Лемма Неймана–Пирсона (Th. 14.2): полный перебор всех 2^11 нерандомизированных
   критических областей для Bin(10, p) и линейное программирование по рандомизированным
   тестам; нормальный пример — НП-тест против двустороннего, t- и знакового тестов.
3. Функция мощности, Карлин–Рубин (Th. 14.3), отсутствие РНМК для двусторонней
   альтернативы, несмещённость.
4. Двойственность критериев и доверительных множеств (Th. 14.4): t-тест ↔ t-интервал,
   односторонние точные тесты ↔ Клоппер–Пирсон.
5. Мощность и объём выборки (Th. 14.5): нецентральное t против Монте-Карло, statsmodels,
   локальные альтернативы, состоятельность.
6. Точный размер биномиальных критериев (Вальд, score, LR, точный, mid-p) на сетке p0.
7. Перестановочный критерий (Th. 14.6): точный уровень полным перебором 924 разбиений.
"""
import itertools
import math

import numpy as np
from scipy import optimize, stats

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


def ks_unif(p):
    return float(stats.kstest(p, "uniform").pvalue)


# ===================================================================== 1. p-value при H0
pv = {}
n = 10
X = R.standard_normal((M, n))
p_z = 2 * stats.norm.sf(np.abs(X.mean(1) * math.sqrt(n)))
p_t = stats.ttest_1samp(X, 0.0, axis=1).pvalue
E = R.exponential(1.0, (M, n)) - 1.0
tt = stats.ttest_1samp(E, 0.0, axis=1)
p_te = tt.pvalue
tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
pv["n"] = n
for name, p in (("z", p_z), ("t", p_t)):
    pv[name] = {
        "size_05": mc_check(int((p <= 0.05).sum()), M, 0.05),
        "size_01": mc_check(int((p <= 0.01).sum()), M, 0.01),
        "ks_pvalue": ks_unif(p),
    }
    chk(f"pnull_{name}_ks", pv[name]["ks_pvalue"] > 0.001)
pv["t_exp"] = {
    "size_05": float((p_te <= 0.05).mean()),
    "reject_left": float((tt.statistic < -tq).mean()),
    "reject_right": float((tt.statistic > tq).mean()),
    "ks_pvalue": ks_unif(p_te),
}

# точный биномиальный критерий: закон p-value вычисляется точно
def minlike_p(nn, p0):
    """Двусторонний p-value «по минимуму правдоподобия» (как scipy.binomtest)."""
    k = np.arange(nn + 1)
    f = stats.binom.pmf(k, nn, p0)
    return np.array([f[f <= fx * (1 + 1e-7)].sum() for fx in f]).clip(max=1.0), f


binom = {}
for p0 in (0.5, 0.3):
    nn = 20
    pvals, f = minlike_p(nn, p0)
    sp = np.array([stats.binomtest(int(x), nn, p0).pvalue for x in range(nn + 1)])
    excess = max(f[pvals <= u + 1e-15].sum() - u for u in np.unique(pvals))
    size05 = float(f[pvals <= 0.05].sum())
    xs = R.binomial(nn, p0, M)
    key = f"p0_{int(round(p0 * 10)):02d}"
    binom[key] = {
        "n": nn, "p0": p0, "size_05_exact": size05,
        "max_excess": float(excess),
        "scipy_max_diff": float(np.abs(sp - pvals).max()),
        "size_05_mc": mc_check(int((pvals[xs] <= 0.05).sum()), M, size05),
        "n_distinct_pvalues": int(len(np.unique(pvals.round(12)))),
    }
    chk(f"binom_superuniform_{key}", excess <= 1e-12)
    chk(f"binom_scipy_{key}", np.abs(sp - pvals).max() < 1e-12)
    if p0 == 0.5:
        rows = []
        for u in (0.01, 0.05, 0.10):
            rows.append({"u": u, "P": float(f[pvals <= u + 1e-15].sum())})
        binom[key]["cdf_points"] = rows
        np.save(f"{DATA}/binom_null_pvalues.npy", pvals[xs])
pv["binom"] = binom

# mid-p: одностороннее P(X>x)+P(X=x)/2 при H0: p=1/2, n = 10..100
mid = []
for nn in range(10, 101):
    k = np.arange(nn + 1)
    f = stats.binom.pmf(k, nn, 0.5)
    midp = stats.binom.sf(k, nn, 0.5) + 0.5 * f
    pexact = stats.binom.sf(k - 1, nn, 0.5)
    mid.append({"n": nn, "size_mid": float(f[midp <= ALPHA].sum()),
                "size_exact": float(f[pexact <= ALPHA].sum())})
sm = np.array([r["size_mid"] for r in mid])
se_ = np.array([r["size_exact"] for r in mid])
pv["midp"] = {
    "max_size_mid": float(sm.max()), "argmax_n": int(mid[int(sm.argmax())]["n"]),
    "share_mid_above": float((sm > ALPHA).mean()),
    "mean_size_mid": float(sm.mean()), "mean_size_exact": float(se_.mean()),
    "max_size_exact": float(se_.max()), "curve": mid,
}
chk("exact_onesided_le_alpha", se_.max() <= ALPHA + 1e-12)

# критерий Уилкоксона: полный перебор 2^10 знаков при рангах 1..10
signs = np.array(list(itertools.product((-1, 1), repeat=10)))
W = (signs > 0) @ np.arange(1, 11)
pw = np.array([stats.wilcoxon(s * np.arange(1, 11), method="exact").pvalue for s in signs])
uw = np.unique(pw.round(12))
pv["wilcoxon"] = {
    "n": 10, "size_05_exact": float((pw <= 0.05).mean()),
    "max_excess": float(max((pw <= u + 1e-12).mean() - u for u in uw)),
}
chk("wilcoxon_superuniform", pv["wilcoxon"]["max_excess"] <= 1e-12)

# закон p-value при H1 (двусторонний z-тест, n = 10, μ = 0.5)
mu1 = 0.5
th = mu1 * math.sqrt(n)
Xa = R.standard_normal((M, n)) + mu1
p_za = 2 * stats.norm.sf(np.abs(Xa.mean(1) * math.sqrt(n)))
def cdf_p_alt(u):
    zz = stats.norm.isf(u / 2)
    return float(stats.norm.sf(zz - th) + stats.norm.cdf(-zz - th))
pv["alt"] = {"mu": mu1, "theta": th,
             "P_le_05": mc_check(int((p_za <= 0.05).sum()), M, cdf_p_alt(0.05)),
             "P_le_01": mc_check(int((p_za <= 0.01).sum()), M, cdf_p_alt(0.01)),
             "median_p_mc": float(np.median(p_za))}
np.savez(f"{DATA}/pvalues.npz", z_null=p_z, t_exp_null=p_te, z_alt=p_za)
out["pvalue"] = pv

# ===================================================================== 2. Нейман–Пирсон
np_ = {}
nn, p0, p1 = 10, 0.5, 0.7
k = np.arange(nn + 1)
P0 = stats.binom.pmf(k, nn, p0)
P1 = stats.binom.pmf(k, nn, p1)
masks = ((np.arange(2 ** (nn + 1))[:, None] >> k) & 1).astype(float)
sz = masks @ P0
pw_ = masks @ P1
ok = sz <= ALPHA + 1e-15
best = int(np.argmax(np.where(ok, pw_, -1)))
kstar = int(min(j for j in k if P0[j:].sum() <= ALPHA))
gamma = (ALPHA - P0[kstar:].sum()) / P0[kstar - 1]
power_np = P1[kstar:].sum() + gamma * P1[kstar - 1]
lp = optimize.linprog(-P1, A_ub=[P0], b_ub=[ALPHA], bounds=[(0, 1)] * (nn + 1), method="highs")
tails = [{"c": c, "size": float(P0[c:].sum()), "power": float(P1[c:].sum())} for c in range(7, 11)]
np_["binom"] = {
    "n": nn, "p0": p0, "p1": p1, "n_regions": int(2 ** (nn + 1)),
    "n_level_regions": int(ok.sum()),
    "kstar": kstar, "k_rand": kstar - 1, "gamma": float(gamma), "size_tail_kstar": float(P0[kstar:].sum()),
    "power_tail_kstar": float(P1[kstar:].sum()),
    "power_np": float(power_np), "power_lp": float(-lp.fun),
    "best_nonrand_set": [int(j) for j in k if masks[best, j]],
    "best_nonrand_size": float(sz[best]), "best_nonrand_power": float(pw_[best]),
    "tails": tails,
    "lr_increasing": bool(np.all(np.diff(P1 / P0) > 0)),
}
chk("np_lp_equal", abs(power_np + lp.fun) < 1e-9)
chk("np_beats_all_nonrand", power_np >= pw_[ok].max() - 1e-15)
chk("np_lr_monotone", np_["binom"]["lr_increasing"])

# нормальный пример
nn, mu1 = 20, 0.5
d = mu1 * math.sqrt(nn)
z95, z975 = stats.norm.ppf(0.95), stats.norm.ppf(0.975)
t95 = stats.t.ppf(0.95, nn - 1)
q = stats.norm.cdf(mu1)
c_sign = int(min(c for c in range(nn + 1) if stats.binom.sf(c - 1, nn, 0.5) <= ALPHA))
size_sign = float(stats.binom.sf(c_sign - 1, nn, 0.5))
g_sign = (ALPHA - size_sign) / stats.binom.pmf(c_sign - 1, nn, 0.5)
formulas = {
    "z_one": float(stats.norm.sf(z95 - d)),
    "z_two": float(stats.norm.sf(z975 - d) + stats.norm.cdf(-z975 - d)),
    "t_one": float(stats.nct.sf(t95, nn - 1, d)),
    "sign": float(stats.binom.sf(c_sign - 1, nn, q)),
    "sign_rand": float(stats.binom.sf(c_sign - 1, nn, q) + g_sign * stats.binom.pmf(c_sign - 1, nn, q)),
}
Xa = R.standard_normal((M, nn)) + mu1
zs = Xa.mean(1) * math.sqrt(nn)
ts_ = Xa.mean(1) / (Xa.std(1, ddof=1) / math.sqrt(nn))
S = (Xa > 0).sum(1)
mc = {
    "z_one": mc_check(int((zs > z95).sum()), M, formulas["z_one"]),
    "z_two": mc_check(int((np.abs(zs) > z975).sum()), M, formulas["z_two"]),
    "t_one": mc_check(int((ts_ > t95).sum()), M, formulas["t_one"]),
    "sign": mc_check(int((S >= c_sign).sum()), M, formulas["sign"]),
}
X0 = R.standard_normal((M, nn))
t0 = X0.mean(1) / (X0.std(1, ddof=1) / math.sqrt(nn))
np_["normal"] = {"n": nn, "mu1": mu1, "delta": d, "power": formulas, "mc": mc,
                 "c_sign": c_sign, "size_sign": size_sign, "gamma_sign": float(g_sign),
                 "t_size_mc": mc_check(int((t0 > t95).sum()), M, ALPHA)}
chk("np_normal_best", formulas["z_one"] > max(formulas["z_two"], formulas["t_one"], formulas["sign_rand"]))
out["np"] = np_

# ===================================================================== 3. функция мощности
mus = np.round(np.linspace(-1, 1, 201), 4)
nn = 20
d = mus * math.sqrt(nn)
pf = {
    "n": nn, "mu": mus,
    "right": stats.norm.sf(z95 - d), "left": stats.norm.cdf(-z95 - d),
    "two": stats.norm.sf(z975 - d) + stats.norm.cdf(-z975 - d),
}
i05, im05 = int(np.argmin(np.abs(mus - 0.5))), int(np.argmin(np.abs(mus + 0.5)))
i0 = int(np.argmin(np.abs(mus)))
pf["at"] = {
    "right_p05": float(pf["right"][i05]), "two_p05": float(pf["two"][i05]),
    "left_p05": float(pf["left"][i05]),
    "right_m05": float(pf["right"][im05]), "two_m05": float(pf["two"][im05]),
    "left_m05": float(pf["left"][im05]),
    "two_min": float(pf["two"].min()), "two_argmin": float(mus[int(np.argmin(pf["two"]))]),
    "right_at0": float(pf["right"][i0]),
}
chk("power_right_monotone", np.all(np.diff(pf["right"]) > 0))
chk("two_sided_unbiased", pf["two"].min() >= ALPHA - 1e-12)
chk("no_ump_two_sided", pf["right"][i05] > pf["two"][i05] and pf["left"][im05] > pf["two"][im05])
out["power_function"] = pf

# ===================================================================== 4. двойственность
du = {}
nn, ns = 12, 1000
Xs = R.normal(5.0, 2.0, (ns, nn))
mism, endp = 0, 0.0
tq = stats.t.ppf(1 - ALPHA / 2, nn - 1)
for x in Xs:
    m_, se = x.mean(), x.std(ddof=1) / math.sqrt(nn)
    lo, hi = m_ - tq * se, m_ + tq * se
    endp = max(endp, abs(stats.ttest_1samp(x, lo).pvalue - ALPHA), abs(stats.ttest_1samp(x, hi).pvalue - ALPHA))
    grid = np.linspace(lo - 2 * se, hi + 2 * se, 41)
    grid = grid[(np.abs(grid - lo) > 1e-9) & (np.abs(grid - hi) > 1e-9)]
    acc = stats.ttest_1samp(np.tile(x, (len(grid), 1)) - grid[:, None], 0.0, axis=1).pvalue > ALPHA
    mism += int((acc != ((grid > lo) & (grid < hi))).sum())
du["t"] = {"n": nn, "samples": ns, "mismatches": mism, "max_endpoint_dev": float(endp)}
chk("duality_t", mism == 0 and endp < 1e-9)
nn = 20
dev = 0.0
for x in range(1, nn):
    lo = stats.beta.ppf(ALPHA / 2, x, nn - x + 1)
    hi = stats.beta.ppf(1 - ALPHA / 2, x + 1, nn - x)
    dev = max(dev, abs(stats.binom.sf(x - 1, nn, lo) - ALPHA / 2), abs(stats.binom.cdf(x, nn, hi) - ALPHA / 2))
# обращение «минимум правдоподобия» (scipy.binomtest) даёт другое множество
x0 = 7
lo = stats.beta.ppf(ALPHA / 2, x0, nn - x0 + 1)
hi = stats.beta.ppf(1 - ALPHA / 2, x0 + 1, nn - x0)
pg = np.round(np.arange(0.01, 1.0, 0.001), 3)
acc_ml = np.array([stats.binomtest(x0, nn, p).pvalue > ALPHA for p in pg])
acc_cp = (pg > lo) & (pg < hi)
du["cp"] = {"n": nn, "max_dev": float(dev), "x": x0, "cp": [float(lo), float(hi)],
            "minlike_lo": float(pg[acc_ml].min()), "minlike_hi": float(pg[acc_ml].max()),
            "minlike_connected": bool(np.all(np.diff(np.flatnonzero(acc_ml)) == 1)),
            "n_cp_not_minlike": int((acc_cp & ~acc_ml).sum()),
            "n_minlike_not_cp": int((acc_ml & ~acc_cp).sum())}
chk("duality_cp", dev < 1e-9)
out["duality"] = du

# ===================================================================== 5. мощность и объём
pw = {}
ds = (0.0, 0.2, 0.5, 0.8, 1.0)
ns_ = (10, 20, 50, 100)
from statsmodels.stats.power import TTestIndPower, TTestPower
tab, smdiff = [], 0.0
for nn in ns_:
    row = {"n": nn}
    tq = stats.t.ppf(1 - ALPHA / 2, nn - 1)
    for dd in ds:
        delta = dd * math.sqrt(nn)
        ex = float(stats.nct.sf(tq, nn - 1, delta) + stats.nct.sf(tq, nn - 1, -delta))
        za = float(stats.norm.sf(z975 - delta) + stats.norm.cdf(-z975 - delta))
        key = f"d{int(round(dd * 10)):02d}"
        row[key] = {"exact": ex, "normal": za, "beta": 1 - ex}
        if dd > 0:
            smdiff = max(smdiff, abs(TTestPower().power(effect_size=dd, nobs=nn, alpha=ALPHA) - ex))
        if nn in (20, 50):
            Xp = R.standard_normal((M, nn)) + dd
            tsv = Xp.mean(1) / (Xp.std(1, ddof=1) / math.sqrt(nn))
            row[key]["mc"] = mc_check(int((np.abs(tsv) > tq).sum()), M, ex)
    tab.append(row)
pw["table"] = tab
pw["statsmodels_max_diff"] = float(smdiff)
chk("power_statsmodels", smdiff < 1e-6)

ss = []
z80 = stats.norm.ppf(0.8)
for dd in (0.2, 0.5, 0.8):
    def pw2(m):
        df = 2 * m - 2
        tq_ = stats.t.ppf(1 - ALPHA / 2, df)
        de = dd * math.sqrt(m / 2)
        return stats.nct.sf(tq_, df, de) + stats.nct.sf(tq_, df, -de)
    m = 2
    while pw2(m) < 0.8:
        m += 1
    sm_n = TTestIndPower().solve_power(effect_size=dd, power=0.8, alpha=ALPHA)
    ss.append({"d": dd, "n_exact": m, "power_at_n": float(pw2(m)), "power_at_n_minus1": float(pw2(m - 1)),
               "n_normal": float(2 * ((z975 + z80) / dd) ** 2), "statsmodels": float(sm_n)})
    chk(f"ss_statsmodels_{dd}", math.ceil(sm_n - 1e-9) == m)
pw["sample_size"] = ss

h = 2.5
loc = []
for nn in (10, 100, 1000, 10000):
    tq = stats.t.ppf(1 - ALPHA / 2, nn - 1)
    loc.append({"n": nn, "power": float(stats.nct.sf(tq, nn - 1, h) + stats.nct.sf(tq, nn - 1, -h))})
pw["local"] = {"h": h, "rows": loc, "limit": float(stats.norm.sf(z975 - h) + stats.norm.cdf(-z975 - h))}
cons = []
for nn in (10, 100, 1000, 10000):
    tq = stats.t.ppf(1 - ALPHA / 2, nn - 1)
    de = 0.1 * math.sqrt(nn)
    cons.append({"n": nn, "power": float(stats.nct.sf(tq, nn - 1, de) + stats.nct.sf(tq, nn - 1, -de))})
pw["consistency"] = {"d": 0.1, "rows": cons}
# крошечный эффект, огромная выборка
nn, dd = 10 ** 6, 0.01
de = dd * math.sqrt(nn)
pw["tiny"] = {"n": nn, "d": dd, "power": float(stats.norm.sf(z975 - de) + stats.norm.cdf(-z975 - de)),
              "median_p": float(2 * stats.norm.sf(de))}
out["power"] = pw

# ===================================================================== 6. размер биномиальных критериев
chi = stats.chi2.ppf(1 - ALPHA, 1)
bt = {}
pg = np.round(np.arange(0.01, 1.0, 0.01), 2)
for nn in (20, 50, 100):
    k = np.arange(nn + 1)
    ph = k / nn
    sizes = {m_: [] for m_ in ("wald", "score", "lr", "exact", "midp")}
    for p0 in pg:
        f = stats.binom.pmf(k, nn, p0)
        with np.errstate(divide="ignore", invalid="ignore"):
            zw = (ph - p0) / np.sqrt(ph * (1 - ph) / nn)
            zw = np.where(np.isnan(zw) | np.isinf(zw), np.inf, zw)
            xl = np.where(k > 0, k * np.log(np.where(k > 0, ph, 1) / p0), 0.0)
            yl = np.where(k < nn, (nn - k) * np.log(np.where(k < nn, 1 - ph, 1) / (1 - p0)), 0.0)
        zs_ = (ph - p0) / math.sqrt(p0 * (1 - p0) / nn)
        lam = 2 * (xl + yl)
        pml, _ = minlike_p(nn, p0)
        lo_ = stats.binom.cdf(k, nn, p0) - 0.5 * f
        hi_ = stats.binom.sf(k, nn, p0) + 0.5 * f
        pmid = np.minimum(1, 2 * np.minimum(lo_, hi_))
        rej = {"wald": np.abs(zw) > z975, "score": np.abs(zs_) > z975, "lr": lam > chi,
               "exact": pml <= ALPHA, "midp": pmid <= ALPHA}
        for m_, r in rej.items():
            sizes[m_].append(float(f[r].sum()))
    row = {"n": nn}
    for m_, v in sizes.items():
        v = np.array(v)
        row[m_] = {"min": float(v.min()), "max": float(v.max()), "argmax": float(pg[int(v.argmax())]),
                   "mean": float(v.mean()), "share_above_06": float((v > 0.06).mean()),
                   "at05": float(v[int(np.argmin(np.abs(pg - 0.5)))])}
    row["curve"] = {m_: v for m_, v in sizes.items()}
    bt[f"n{nn}"] = row
    chk(f"exact_size_n{nn}", row["exact"]["max"] <= ALPHA + 1e-12)
bt["p0_grid"] = pg
out["binom_tests"] = bt

# ===================================================================== 7. перестановочный критерий
n1 = n2 = 6
idx = np.array(list(itertools.combinations(range(n1 + n2), n1)))
Ind = np.zeros((len(idx), n1 + n2))
Ind[np.arange(len(idx))[:, None], idx] = 1.0
Mp = 20000
Y = R.lognormal(0.0, 1.0, (Mp, n1 + n2))
tot = Y.sum(1, keepdims=True)
s1 = Y @ Ind.T  # суммы первой группы при всех разбиениях
T = np.abs(s1 / n1 - (tot - s1) / n2)
Tobs = T[:, 0]  # исходное разбиение — первая комбинация (0..5)
pperm = (T >= Tobs[:, None] - 1e-12).mean(1)
N = len(idx)
size_exact = math.floor(ALPHA * N / 2) / (N / 2)
pt = stats.ttest_ind(Y[:, :n1], Y[:, n1:], axis=1).pvalue
pe = {"n1": n1, "n2": n2, "N": N, "size_exact": size_exact,
      "size_mc": mc_check(int((pperm <= ALPHA).sum()), Mp, size_exact),
      "t_size": float((pt <= ALPHA).mean()),
      "min_p": float(2 / N)}
chk("perm_values_on_grid", np.allclose(pperm * N / 2, np.round(pperm * N / 2)))
out["perm"] = pe

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("theory", out)
