"""check_09_gc.py — теорема Гливенко–Кантелли и неравенство DKW.

  * D_n = sup_x |F_n(x) − F(x)| для U(0,1), Exp(1), N(0,1) при n = 10 … 10⁴ (M = 2000 повторов):
    свобода от распределения — частота {D_n > q_0.9(n)} сверяется с 0.1, где q_0.9(n) — точная квантиль
    scipy.stats.kstwo; медианы √n·D_n против предела Колмогорова (kstwobign);
  * дискретный закон Poisson(3): D_n → 0 и DKW-граница выполняется (сверка по MC);
  * DKW (Массар): точная P(D_n > ε) (kstwo) ≤ 2e^{−2nε²} на сетке (n, ε); объёмы n для ε = 0.05 и 0.01, δ = 0.05.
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


def dn_cont(u):
    """D_n по строкам матрицы u = F(X) (непрерывный F)."""
    u = np.sort(u, axis=1)
    n = u.shape[1]
    i = np.arange(1, n + 1)
    return np.maximum((i / n - u).max(axis=1), (u - (i - 1) / n).max(axis=1))


LAWS = {"unif": (lambda s: R.random(s), lambda x: x),
        "exp": (lambda s: R.exponential(1.0, s), lambda x: -np.expm1(-x)),
        "norm": (lambda s: R.standard_normal(s), stats.norm.cdf)}
NS = [10, 30, 100, 300, 1000, 3000, 10_000]
M = 2000
gc = {}
med_store = {}
for name, (gen, cdf) in LAWS.items():
    rows = []
    for n in NS:
        per = max(1, 4 * 10**6 // n)
        d = np.empty(M)
        for i in range(0, M, per):
            m = min(per, M - i)
            d[i:i + m] = dn_cont(cdf(gen((m, n))))
        q90 = float(stats.kstwo.isf(0.1, n))
        mc = mc_check(int((d > q90).sum()), M, 0.1)
        rows.append({"n": n, "mean_D": float(d.mean()), "med_sqrtnD": float(np.median(d) * math.sqrt(n)),
                     "q90_exact": q90, "tail": mc})
        med_store.setdefault(name, []).append(np.quantile(d, [0.05, 0.5, 0.95]))
    gc[name] = rows
    chk("dn_decreasing", all(rows[i + 1]["mean_D"] < rows[i]["mean_D"] for i in range(len(rows) - 1)))
out["gc"] = gc
out["kolmogorov_median"] = float(stats.kstwobign.median())
out["exact_median_sqrtn"] = {str(n): float(stats.kstwo.median(n) * math.sqrt(n)) for n in NS}
chk("sqrtnD_to_kolmogorov", abs(out["exact_median_sqrtn"]["10000"] / out["kolmogorov_median"] - 1) < 0.01)
np.savez_compressed(f"{DATA}/gc_quantiles.npz", ns=np.array(NS),
                    **{k: np.array(v) for k, v in med_store.items()})

# ---------- дискретный закон ----------------------------------------------------------------------------
lam = 3.0
support = np.arange(0, 40)
F = stats.poisson.cdf(support, lam)
rows_p = []
for n in (10, 100, 1000, 10_000):
    Mp = 2000
    x = R.poisson(lam, (Mp, n))
    # F_n на носителе: доля x ≤ k; sup|F_n − F| достигается в точках носителя (F_n, F — ступенчатые с общими скачками)
    cnt = np.stack([(x <= k).mean(axis=1) for k in support], axis=1)
    d = np.abs(cnt - F).max(axis=1)
    eps = 0.05
    dkw = 2 * math.exp(-2 * n * eps**2)
    p = float((d > eps).mean())
    chk("dkw_discrete", p <= min(dkw, 1) + 3 * math.sqrt(max(p, 1e-3) / Mp))
    rows_p.append({"n": n, "mean_D": float(d.mean()), "P_gt_eps": p, "dkw": min(dkw, 1.0)})
out["poisson"] = {"lambda": lam, "eps": 0.05, "rows": rows_p}

# ---------- DKW против точного -------------------------------------------------------------------------
dkw_rows = []
worst = 0.0
for n in (10, 30, 100, 300, 1000, 3000, 10_000):
    for eps in (0.02, 0.05, 0.1, 0.2, 0.3):
        ex = float(stats.kstwo.sf(eps, n))
        b = 2 * math.exp(-2 * n * eps**2)
        chk("dkw_bound", ex <= b * (1 + 1e-9))
        if ex > 1e-12:
            worst = max(worst, ex / b)
        if eps in (0.05, 0.1):
            dkw_rows.append({"n": n, "eps": eps, "exact": ex, "dkw": min(b, 1.0)})
out["dkw"] = {"rows": dkw_rows, "max_exact_over_dkw": worst}
# при фиксированном ε показатель убывания строже 2ε²: −(1/n) ln P(D_n > ε) → min_p KL(p+ε ‖ p) (> 2ε² по Пинскеру)
from scipy import optimize, special
eps = 0.1
klf = lambda p: float(special.rel_entr(p + eps, p) + special.rel_entr(1 - p - eps, 1 - p))
res = optimize.minimize_scalar(klf, bounds=(1e-9, 1 - eps - 1e-9), method="bounded", options={"xatol": 1e-12})
rate_rows = []
for n in (1000, 3000, 10_000, 30_000):
    rate_rows.append({"n": n, "rate": -math.log(float(stats.kstwo.sf(eps, n))) / n})
chk("rate_increasing", all(rate_rows[i + 1]["rate"] > rate_rows[i]["rate"] for i in range(len(rate_rows) - 1)))
chk("rate_last_above_dkw", rate_rows[-1]["rate"] > 2 * eps**2 and res.fun > 2 * eps**2)
chk("rate_toward_kl", abs(rate_rows[-1]["rate"] - res.fun) < abs(rate_rows[0]["rate"] - res.fun))
out["dkw_rate"] = {"eps": eps, "dkw_exponent": 2 * eps**2, "kl_min": float(res.fun), "kl_argmin": float(res.x),
                   "rows": rate_rows, "ratio_pred_1e4": math.exp(-10_000 * (res.fun - 2 * eps**2)),
                   "ratio_exact_1e4": float(stats.kstwo.sf(eps, 10_000)) / (2 * math.exp(-2 * 10_000 * eps**2))}


def n_exact(eps, delta):
    lo, hi = 1, math.ceil(math.log(2 / delta) / (2 * eps**2))
    while lo < hi:                                                    # P(D_n > ε) монотонно убывает по n при фиксированном ε
        mid = (lo + hi) // 2
        if stats.kstwo.sf(eps, mid) <= delta:
            hi = mid
        else:
            lo = mid + 1
    return lo


sizes = []
for eps in (0.05, 0.02, 0.01):
    nd = math.ceil(math.log(2 / 0.05) / (2 * eps**2))
    ne = n_exact(eps, 0.05)
    # проверка монотонности в окрестности найденного n
    chk("n_exact_local", stats.kstwo.sf(eps, ne) <= 0.05 < stats.kstwo.sf(eps, ne - 1))
    sizes.append({"eps": eps, "delta": 0.05, "n_dkw": nd, "n_exact": ne, "ratio": nd / ne,
                  "n_asympt": math.ceil((stats.kstwobign.isf(0.05) / eps) ** 2)})
out["dkw_sizes"] = sizes

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for name, rows in gc.items():
    print(name, [(r["n"], round(r["mean_D"], 4), round(r["med_sqrtnD"], 3), round(r["tail"]["p_hat"], 3), r["tail"]["covered"]) for r in rows])
print(out["kolmogorov_median"], out["exact_median_sqrtn"])
print(out["poisson"], out["dkw"]["max_exact_over_dkw"], sizes, viol)
save("gc", out)
