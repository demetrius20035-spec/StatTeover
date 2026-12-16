"""check_07_families.py — пять основных семейств: формулы, scipy, выборки 10^6.

Для U(2,5), Bin(20, 0.3), Pois(3.5), Exp(λ=0.5), N(10, 2²):
  * среднее, дисперсия, асимметрия, эксцесс: формула против scipy.stats (до 1e-12)
    и против выборки объёма 10^6 (z для среднего и дисперсии);
  * согласие выборки с распределением: KS (непрерывные) и χ² (дискретные);
  * точные проверки (Fraction): биномиальная pmf как распределение суммы
    Бернулли (перебор 2^n последовательностей), нормировка и моменты Bin(n, p);
    моменты U(a, b);
  * ряды Пуассона: нормировка, факториальные моменты E X(X−1)…(X−r+1) = λ^r;
  * интегралы экспоненты: E X^k = k!/λ^k;
  * параметризация scipy/numpy (loc/scale) — типичные ловушки;
  * MLE: явные формулы против численной максимизации правдоподобия и scipy .fit.
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, stats

from common import DATA, rng, save

R = rng(1)
N = 10**6
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- семейства: формулы, scipy, выборка ----------------------------------------------
a, b = 2.0, 5.0
n_b, p_b = 20, 0.3
lam_p = 3.5
lam_e = 0.5
mu, sig = 10.0, 2.0
q_b = 1 - p_b

fams = [
    {"key": "U", "name": "U(2, 5)", "dist": stats.uniform(loc=a, scale=b - a), "discrete": False,
     "formula": [(a + b) / 2, (b - a) ** 2 / 12, 0.0, -6 / 5],
     "sample": lambda r: r.uniform(a, b, N)},
    {"key": "Bin", "name": "Bin(20, 0.3)", "dist": stats.binom(n_b, p_b), "discrete": True,
     "formula": [n_b * p_b, n_b * p_b * q_b, (q_b - p_b) / math.sqrt(n_b * p_b * q_b),
                 (1 - 6 * p_b * q_b) / (n_b * p_b * q_b)],
     "sample": lambda r: r.binomial(n_b, p_b, N)},
    {"key": "Pois", "name": "Pois(3.5)", "dist": stats.poisson(lam_p), "discrete": True,
     "formula": [lam_p, lam_p, lam_p ** -0.5, 1 / lam_p],
     "sample": lambda r: r.poisson(lam_p, N)},
    {"key": "Exp", "name": "Exp(0.5)", "dist": stats.expon(scale=1 / lam_e), "discrete": False,
     "formula": [1 / lam_e, 1 / lam_e**2, 2.0, 6.0],
     "sample": lambda r: r.exponential(1 / lam_e, N)},
    {"key": "N", "name": "N(10, 4)", "dist": stats.norm(mu, sig), "discrete": False,
     "formula": [mu, sig**2, 0.0, 0.0],
     "sample": lambda r: r.normal(mu, sig, N)},
]

rows = []
hists = {}
for fam in fams:
    d = fam["dist"]
    m, v, s, k = fam["formula"]
    sc = [float(t) for t in d.stats(moments="mvsk")]
    chk("formula_vs_scipy", all(abs(x - y) <= 1e-12 * max(1, abs(x)) for x, y in zip(fam["formula"], sc)))
    x = fam["sample"](R)
    if fam["discrete"]:
        hists[fam["key"] + "_counts"] = np.bincount(x)
    else:
        c_, e_ = np.histogram(x, bins=120)
        hists[fam["key"] + "_counts"], hists[fam["key"] + "_edges"] = c_, e_
    xm = float(x.mean())
    xv = float(x.var(ddof=1))
    xs = float(stats.skew(x))
    xk = float(stats.kurtosis(x))
    se_m = math.sqrt(v / N)
    se_v = v * math.sqrt((k + 2) / N)           # Var s² ≈ (μ4 − σ⁴)/n = σ⁴(γ2 + 2)/n
    if fam["discrete"]:
        lo, hi = int(x.min()), int(x.max())
        ks = np.arange(lo, hi + 1)
        obs = np.bincount(x - lo, minlength=hi - lo + 1).astype(float)
        exp_ = d.pmf(ks) * N
        # объединяем хвосты до ожидаемой частоты ≥ 5
        o2, e2 = [], []
        acc_o = acc_e = 0.0
        for oo, ee in zip(obs, exp_):
            acc_o += oo
            acc_e += ee
            if acc_e >= 5:
                o2.append(acc_o)
                e2.append(acc_e)
                acc_o = acc_e = 0.0
        o2[-1] += acc_o
        e2[-1] += acc_e
        # хвосты за пределами наблюдённого диапазона
        e2[0] += d.cdf(lo - 1) * N
        e2[-1] += d.sf(hi) * N
        gof = stats.chisquare(o2, e2)
        gof_name, gof_stat, gof_p, gof_df = "χ²", float(gof.statistic), float(gof.pvalue), len(o2) - 1
    else:
        ks_ = stats.kstest(x, d.cdf)
        gof_name, gof_stat, gof_p, gof_df = "KS", float(ks_.statistic), float(ks_.pvalue), None
    rows.append({"key": fam["key"], "name": fam["name"], "mean": m, "var": v, "skew": s, "exkurt": k,
                 "sample_mean": xm, "sample_mean_se": se_m, "sample_var": xv, "sample_var_se": se_v,
                 "mean_z": (xm - m) / se_m, "var_z": (xv - v) / se_v,
                 "sample_skew": xs, "sample_exkurt": xk,
                 "gof": gof_name, "gof_stat": gof_stat, "gof_p": gof_p, "gof_df": gof_df})
    print(fam["name"], round(xm, 4), round(xv, 4), round(xs, 4), round(xk, 4), gof_name, round(gof_p, 3))
out["families"] = rows
np.savez_compressed(f"{DATA}/families_hist.npz", **hists)
out["n_sample"] = N
out["gof_min_p"] = min(r["gof_p"] for r in rows)

# ---------- точные проверки: биномиальное как сумма Бернулли --------------------------------
for n in range(1, 11):
    p = Fr(3, 10)
    dist = {}
    for seq in itertools.product((0, 1), repeat=n):
        w = Fr(1)
        for e in seq:
            w *= p if e else 1 - p
        dist[sum(seq)] = dist.get(sum(seq), Fr(0)) + w
    chk("binom_as_bernoulli_sum", all(dist[k] == math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)))
for n in range(1, 31):
    for p in (Fr(1, 3), Fr(3, 10), Fr(1, 2), Fr(9, 10)):
        pmf = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
        mean = sum(k * w for k, w in enumerate(pmf))
        var = sum((k - mean) ** 2 * w for k, w in enumerate(pmf))
        m3 = sum((k - mean) ** 3 * w for k, w in enumerate(pmf))
        chk("binom_exact_moments", sum(pmf) == 1 and mean == n * p and var == n * p * (1 - p)
            and m3 == n * p * (1 - p) * (1 - 2 * p))
out["binom_example"] = {"n": 4, "p": Fr(3, 10), "P2": math.comb(4, 2) * Fr(3, 10) ** 2 * Fr(7, 10) ** 2}

# моменты U(a, b) точно: E X^k = (b^{k+1} − a^{k+1}) / ((k+1)(b − a))
for (aa, bb) in [(Fr(0), Fr(1)), (Fr(2), Fr(5)), (Fr(-3), Fr(7, 2))]:
    Ek = lambda kk: (bb ** (kk + 1) - aa ** (kk + 1)) / ((kk + 1) * (bb - aa))
    m1 = Ek(1)
    var = Ek(2) - m1**2
    mu3 = Ek(3) - 3 * m1 * Ek(2) + 2 * m1**3
    mu4 = Ek(4) - 4 * m1 * Ek(3) + 6 * m1**2 * Ek(2) - 3 * m1**4
    chk("uniform_exact", m1 == (aa + bb) / 2 and var == (bb - aa) ** 2 / 12 and mu3 == 0
        and mu4 / var**2 == Fr(9, 5))

# ---------- Пуассон: ряды ---------------------------------------------------------------------
pois_rows = []
for lam in (0.1, 1.0, 3.5, 20.0, 100.0):
    K = int(lam + 40 * math.sqrt(lam) + 60)
    k = np.arange(K)
    logp = -lam + k * math.log(lam) - np.array([math.lgamma(i + 1) for i in k])
    pmf = np.exp(logp)
    tot = pmf.sum()
    fact = []
    for r in range(1, 6):
        ff = np.ones(K)
        for j in range(r):
            ff = ff * (k - j)
        fact.append(float((ff * pmf).sum()))
    ok = abs(tot - 1) < 1e-13 and all(abs(fact[r - 1] - lam**r) <= 1e-11 * lam**r for r in range(1, 6))
    chk("poisson_series", ok)
    var = float(((k - lam) ** 2 * pmf).sum())
    mu3 = float(((k - lam) ** 3 * pmf).sum())
    chk("poisson_series", abs(var - lam) < 1e-10 * lam and abs(mu3 - lam) < 1e-9 * max(lam, 1))
    pois_rows.append({"lam": lam, "sum_err": abs(tot - 1), "var": var, "mu3": mu3})
out["poisson_series"] = pois_rows

# ---------- экспонента: интегралы -------------------------------------------------------------
for lam in (0.5, 1.0, 3.0):
    for kk in range(0, 7):
        val, _ = integrate.quad(lambda t: t**kk * lam * math.exp(-lam * t), 0, np.inf, epsabs=0, epsrel=1e-12)
        chk("exp_moments", abs(val - math.factorial(kk) / lam**kk) <= 1e-9 * math.factorial(kk) / lam**kk)

# ---------- параметризация scipy / numpy --------------------------------------------------------
pit = {
    "expon_2_mean": float(stats.expon(2).mean()),               # loc = 2, а не λ = 2!
    "expon_scale_half_mean": float(stats.expon(scale=0.5).mean()),
    "norm_0_4_var": float(stats.norm(0, 4).var()),              # scale = σ, а не σ²
    "uniform_2_5_mean": float(stats.uniform(2, 5).mean()),      # U(loc, loc + scale) = U(2, 7)
    "uniform_2_5_hi": float(stats.uniform(2, 5).support()[1]),
    "numpy_exponential_2_mean": float(rng(11).exponential(2, 10**6).mean()),   # numpy: scale = 1/λ
}
chk("parametrization", pit["expon_2_mean"] == 3 and pit["expon_scale_half_mean"] == 0.5
    and pit["norm_0_4_var"] == 16 and pit["uniform_2_5_mean"] == 4.5 and pit["uniform_2_5_hi"] == 7)
chk("parametrization", abs(pit["numpy_exponential_2_mean"] - 2) < 0.01)
out["parametrization"] = pit

# ---------- MLE: явные формулы против численной оптимизации --------------------------------------
Rm = rng(12)
nm = 1000
mle = {}
# Bernoulli/Binomial(n известно): p̂ = x̄ / n
x = Rm.binomial(n_b, p_b, nm)
p_hat = x.mean() / n_b
res = optimize.minimize_scalar(lambda p: -stats.binom.logpmf(x, n_b, p).sum(), bounds=(1e-6, 1 - 1e-6),
                               method="bounded", options={"xatol": 1e-10})
chk("mle", abs(res.x - p_hat) < 1e-6)
mle["Bin"] = {"closed": p_hat, "numeric": float(res.x), "true": p_b}
# Пуассон
x = Rm.poisson(lam_p, nm)
res = optimize.minimize_scalar(lambda l: -stats.poisson.logpmf(x, l).sum(), bounds=(0.01, 50),
                               method="bounded", options={"xatol": 1e-10})
chk("mle", abs(res.x - x.mean()) < 1e-6)
mle["Pois"] = {"closed": float(x.mean()), "numeric": float(res.x), "true": lam_p}
# Экспонента: λ̂ = 1/x̄
x = Rm.exponential(1 / lam_e, nm)
res = optimize.minimize_scalar(lambda l: -(nm * math.log(l) - l * x.sum()), bounds=(1e-3, 50),
                               method="bounded", options={"xatol": 1e-10})
fit = stats.expon.fit(x, floc=0)
chk("mle", abs(res.x - 1 / x.mean()) < 1e-6 and abs(fit[1] - x.mean()) < 1e-9)
mle["Exp"] = {"closed": float(1 / x.mean()), "numeric": float(res.x), "scipy_fit_scale": float(fit[1]),
              "true": lam_e}
# Нормальное: μ̂ = x̄, σ̂² = (1/n) Σ (x − x̄)²
x = Rm.normal(mu, sig, nm)
res = optimize.minimize(lambda t: -stats.norm.logpdf(x, t[0], math.exp(t[1])).sum(), [9.0, 0.0],
                        method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 10**4})
fit = stats.norm.fit(x)
chk("mle", abs(res.x[0] - x.mean()) < 1e-6 and abs(math.exp(res.x[1]) - x.std(ddof=0)) < 1e-6
    and abs(fit[0] - x.mean()) < 1e-9 and abs(fit[1] - x.std(ddof=0)) < 1e-9)
mle["N"] = {"closed_mu": float(x.mean()), "closed_sigma": float(x.std(ddof=0)),
            "numeric_mu": float(res.x[0]), "numeric_sigma": float(math.exp(res.x[1])),
            "sigma_ddof1": float(x.std(ddof=1))}
# Равномерное: (â, b̂) = (min, max); правдоподобие (b − a)^{−n} на допустимой области
x = Rm.uniform(a, b, nm)
lo_, hi_ = x.min(), x.max()
ll = lambda aa, bb: -nm * math.log(bb - aa) if aa <= lo_ and bb >= hi_ else -math.inf
best = ll(lo_, hi_)
chk("mle", all(ll(lo_ - d1, hi_ + d2) < best for d1, d2 in [(1e-3, 0), (0, 1e-3), (0.1, 0.1)])
    and ll(lo_ + 1e-6, hi_) == -math.inf)
fit = stats.uniform.fit(x)
chk("mle", abs(fit[0] - lo_) < 1e-6 and abs(fit[0] + fit[1] - hi_) < 1e-6)
mle["U"] = {"a_hat": float(lo_), "b_hat": float(hi_), "scipy_loc": float(fit[0]),
            "scipy_hi": float(fit[0] + fit[1])}
mle["n"] = nm
out["mle"] = mle
print(mle)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
save("families", out)
