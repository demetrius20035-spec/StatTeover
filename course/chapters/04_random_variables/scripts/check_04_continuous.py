"""check_04_continuous.py — плотность и CDF непрерывных распределений.

Для 10 распределений scipy.stats:
  * ∫ f = 1 (scipy.integrate.quad по носителю);
  * F'(x) = f(x): центральная разность (F(x+h) − F(x−h))/(2h) против pdf;
  * Q(F(x)) = x (ppf — обратная к cdf на носителе);
  * выборка X = Q(U), U ~ U(0,1), n = 10^5 (метод обратной функции, Th. 4.4):
    KS-тест против cdf.
Отдельно:
  * плотность — не вероятность: N(0, 0.1²) имеет f(0) ≈ 3.99 > 1;
    P(|X| ≤ h) ≈ 2h·f(0) при малом h (MC 10^6);
  * P(X = x) = 0: в выборке 10^6 из N(0,1) нет совпадающих значений
    (в float64 совпадения возможны лишь из-за округления).
"""
import math

import numpy as np
from scipy import integrate, stats

from common import mc_check, rng, save

R = rng(2)
out = {"checked": {}, "violations": {}, "rows": []}


def chk(name, cond):
    out["checked"][name] = out["checked"].get(name, 0) + 1
    if not cond:
        out["violations"][name] = out["violations"].get(name, 0) + 1


DISTS = [
    ("N(0,1)", stats.norm()),
    ("Exp(1)", stats.expon()),
    ("U(0,1)", stats.uniform()),
    ("Gamma(2.5)", stats.gamma(2.5)),
    ("Beta(0.5,0.5)", stats.beta(0.5, 0.5)),
    ("LogN(0,0.8)", stats.lognorm(0.8)),
    ("Cauchy", stats.cauchy()),
    ("t(3)", stats.t(3)),
    ("Weibull(1.5)", stats.weibull_min(1.5)),
    ("χ²(1)", stats.chi2(1)),
]
for name, d in DISTS:
    # ∫ f по кускам: носитель разбит квантилями 0.005, …, 0.995
    # (крайние куски — до границы носителя, в т.ч. до ±∞)
    lo, hi = d.support()
    qs = np.r_[lo, d.ppf(np.linspace(0.005, 0.995, 199)), hi]
    I = sum(integrate.quad(d.pdf, qs[i], qs[i + 1], limit=200)[0] for i in range(len(qs) - 1))
    chk("integral_one", abs(I - 1) < 1e-7)
    # F' = f на внутренних точках
    xs = d.ppf(np.linspace(0.02, 0.98, 49))
    # шаг мал относительно |x| и расстояния до границ носителя (там плотность может расти)
    scale = np.maximum(np.abs(xs), 1e-6)
    if np.isfinite(lo):
        scale = np.minimum(scale, xs - lo)
    if np.isfinite(hi):
        scale = np.minimum(scale, hi - xs)
    h = 1e-4 * scale
    deriv = (d.cdf(xs + h) - d.cdf(xs - h)) / (2 * h)
    rel = np.max(np.abs(deriv - d.pdf(xs)) / d.pdf(xs))
    chk("derivative", rel < 1e-5)
    inv = np.max(np.abs(d.ppf(d.cdf(xs)) - xs) / np.maximum(1, np.abs(xs)))
    chk("ppf_cdf", inv < 1e-8)
    U = R.random(10**5)
    X = d.ppf(U)
    ks = stats.kstest(X, d.cdf)
    out["rows"].append({"name": name, "integral": I, "max_rel_deriv_err": float(rel),
                        "max_inv_err": float(inv), "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                        "pdf_max_on_grid": float(np.max(d.pdf(xs)))})

# ---------- плотность — не вероятность ------------------------------------------
s = 0.1
d = stats.norm(0, s)
h = 0.01
M = 10**6
X = R.normal(0, s, M)
out["density_not_prob"] = {
    "sigma": s, "f0": float(d.pdf(0)), "h": h,
    "P_abs_le_h": float(d.cdf(h) - d.cdf(-h)), "approx_2hf0": 2 * h * float(d.pdf(0)),
    "check": mc_check(int((np.abs(X) <= h).sum()), M, float(d.cdf(h) - d.cdf(-h))),
}
# ---------- P(X = x) = 0 -----------------------------------------------------------
Z = R.standard_normal(M)
out["no_ties"] = {"n": M, "n_unique": int(np.unique(Z).size)}
out["total_checked"] = sum(out["checked"].values())
out["total_violations"] = sum(out["violations"].values())
out["ks_p_min"] = min(r["ks_p"] for r in out["rows"])
for r in out["rows"]:
    print(r)
print(out["density_not_prob"], out["no_ties"], out["checked"], out["violations"])
save("continuous", out)
