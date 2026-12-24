"""check_11_robust.py — эффективность среднего, медианы и усечённого среднего; асимптотика медианы.

  * асимптотические дисперсии (умноженные на n) для пяти симметричных законов: среднее — σ²;
    медиана — 1/(4 f(0)²) (Th. 11.11); 10%-усечённое среднее — [∫_{−q}^{q} x² dF + 2α q²]/(1 − 2α)²
    (Утв. 11.12, формула Бикела, приводится без доказательства; интеграл — квадратурой);
  * Монте-Карло: n·Var при n = 100 (M = 20 000) и n = 1000 (M = 5000);
  * асимптотическая нормальность медианы: √n·med/√(π/2) для N(0,1), n = 1001, KS против N(0,1);
  * среднее Коши не состоятельно: X̄_n ~ Cauchy(0,1) при любом n — KS при n = 10 и 1000.
"""
import math

import numpy as np
from scipy import integrate, optimize, stats

from common import DATA, mc_check, rng, save

R = rng(3)
out = {}
checked, viol = {}, {}
ALPHA = 0.1


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def mix_pdf(x):
    return 0.9 * stats.norm.pdf(x) + 0.1 * stats.norm.pdf(x, 0, 3)


def mix_cdf(x):
    return 0.9 * stats.norm.cdf(x) + 0.1 * stats.norm.cdf(x, 0, 3)


LAWS = {
    "normal": {"pdf": stats.norm.pdf, "ppf": stats.norm.ppf, "var": 1.0, "label": "N(0, 1)",
               "rvs": lambda size: R.standard_normal(size)},
    "laplace": {"pdf": stats.laplace.pdf, "ppf": stats.laplace.ppf, "var": 2.0, "label": "Лаплас(0, 1)",
                "rvs": lambda size: R.laplace(0, 1, size)},
    "t3": {"pdf": stats.t(3).pdf, "ppf": stats.t(3).ppf, "var": 3.0, "label": "t₃",
           "rvs": lambda size: R.standard_t(3, size)},
    "contam": {"pdf": mix_pdf, "ppf": lambda u: optimize.brentq(lambda x: mix_cdf(x) - u, -50, 50, xtol=1e-14),
               "var": 0.9 + 0.1 * 9, "label": "0.9·N(0,1) + 0.1·N(0,9)",
               "rvs": lambda size: np.where(R.random(size) < 0.9, 1.0, 3.0) * R.standard_normal(size)},
    "cauchy": {"pdf": stats.cauchy.pdf, "ppf": stats.cauchy.ppf, "var": math.inf, "label": "Коши(0, 1)",
               "rvs": lambda size: R.standard_cauchy(size)},
}


def trim_asym(law, a=ALPHA):
    q = law["ppf"](1 - a)
    inner = integrate.quad(lambda x: x * x * law["pdf"](x), -q, q, epsabs=1e-13, limit=200)[0]
    return (inner + 2 * a * q * q) / (1 - 2 * a) ** 2


def trim(X, a=ALPHA):
    n = X.shape[1]
    g = int(math.floor(a * n))
    Xs = np.sort(X, axis=1)
    return Xs[:, g:n - g].mean(axis=1), np.median(X, axis=1)


tab = {}
for name, law in LAWS.items():
    f0 = float(law["pdf"](0.0))
    asym = {"mean": law["var"], "median": 1 / (4 * f0 * f0), "trim": trim_asym(law)}
    row = {"label": law["label"], "f0": f0, "asym": asym}
    for n, M in ((100, 20_000), (1000, 5_000)):
        X = law["rvs"]((M, n))
        tm, md = trim(X)
        mn = X.mean(axis=1)
        mc = {}
        for key, est in (("mean", mn), ("median", md), ("trim", tm)):
            v = float(est.var(ddof=1))
            mc[key] = {"nvar": n * v, "nvar_se": n * v * math.sqrt(2 / (M - 1)),
                       "iqr_n": float(math.sqrt(n) * (np.quantile(est, 0.75) - np.quantile(est, 0.25)))}
        row[f"mc_{n}"] = mc
    if math.isfinite(law["var"]):
        row["are_median_vs_mean"] = asym["mean"] / asym["median"]
        row["are_trim_vs_mean"] = asym["mean"] / asym["trim"]
        # относительная разница MC (n = 1000) и асимптотики для конечных дисперсий
        for key in ("mean", "median", "trim"):
            rel = abs(row["mc_1000"][key]["nvar"] / asym[key] - 1)
            chk("nvar_close_asym_10pct", rel < 0.10)
    else:
        row["are_median_vs_mean"] = None
        row["are_trim_vs_mean"] = None
        for key in ("median", "trim"):
            chk("nvar_close_asym_10pct", abs(row["mc_1000"][key]["nvar"] / asym[key] - 1) < 0.10)
    tab[name] = row
out["table"] = tab
out["alpha"] = ALPHA
out["are_normal_median_exact"] = 2 / math.pi
chk("are_normal_2_over_pi", abs(tab["normal"]["are_median_vs_mean"] - 2 / math.pi) < 1e-12)
chk("are_laplace_2", abs(tab["laplace"]["are_median_vs_mean"] - 2) < 1e-12)

# ---------- асимптотическая нормальность медианы -------------------------------------------------------
n, M = 1001, 20_000
med = np.median(R.standard_normal((M, n)), axis=1)
zst = math.sqrt(n) * med / math.sqrt(math.pi / 2)
ks = stats.kstest(zst, "norm")
out["median_normality"] = {"n": n, "M": M, "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                           "z_sd": float(zst.std(ddof=1)), "z_mean": float(zst.mean()),
                           "z_skew": float(stats.skew(zst))}
np.save(f"{DATA}/median_z.npy", zst)

# ---------- среднее Коши ----------------------------------------------------------------------------------
cau = {}
for n in (10, 1000):
    xb = R.standard_cauchy((10_000, n)).mean(axis=1)
    k = stats.kstest(xb, "cauchy")
    cau[str(n)] = {"ks_pvalue": float(k.pvalue), "abs_gt1": mc_check(int((np.abs(xb) > 1).sum()), len(xb), 0.5)}
    if n == 1000:
        np.save(f"{DATA}/cauchy_means.npy", xb)
out["cauchy_mean"] = cau

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for k_, r in tab.items():
    print(k_, {kk: round(v, 3) for kk, v in r["asym"].items()},
          {kk: round(v["nvar"], 3) for kk, v in r["mc_1000"].items()}, r["are_median_vs_mean"])
print(out["median_normality"], cau, viol)
save("robust", out)
