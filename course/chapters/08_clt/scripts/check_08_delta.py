"""check_08_delta.py — дельта-метод (Th. 8.7) и вырожденный случай g'(μ) = 0.

  * Exp(λ = 2), оценка интенсивности λ̂ = 1/X̄: точные E λ̂ = nλ/(n−1), Var λ̂ = (nλ)²/((n−1)²(n−2))
    (обратное гамма-распределение) против Монте-Карло (10⁵ повторов) и против дельта-метода λ²/n;
    точное расстояние Колмогорова √n(λ̂ − λ)/λ до N(0,1);
  * стабилизация дисперсии: n Var(arcsin √p̂) → 1/4 при любом p (точно, биномиальные суммы),
    тогда как n Var(p̂) = p(1−p);
  * g'(μ) = 0: n X̄² → σ² χ²₁ для X = Exp(1) − 1 (KS против χ²₁ по 10⁵ повторам).
"""
import math

import numpy as np
from scipy import special, stats

from common import rng, save

R = rng(6)
REPS = 10**5
LAM = 2.0
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


rate = []
for n in (10, 30, 100, 1000):
    xbar = R.gamma(n, 1 / (n * LAM), REPS)          # X̄ ~ Gamma(n, scale 1/(nλ))
    lh = 1 / xbar
    m_ex = n * LAM / (n - 1)
    v_ex = (n * LAM) ** 2 / ((n - 1) ** 2 * (n - 2))
    # точная CDF T = √n(λ̂ − λ)/λ: P(T ≤ x) = P(X̄ ≥ 1/(λ(1 + x/√n)))
    xs = np.linspace(-6, 8, 140001)
    y = LAM * (1 + xs / math.sqrt(n))
    F = np.where(y > 0, stats.gamma.sf(1 / np.where(y > 0, y, 1), n, scale=1 / (n * LAM)), 0.0)
    D = float(np.abs(F - special.ndtr(xs)).max())
    T = math.sqrt(n) * (lh - LAM) / LAM
    Fexact = lambda t: np.where(LAM * (1 + t / math.sqrt(n)) > 0,
                                stats.gamma.sf(1 / np.maximum(LAM * (1 + t / math.sqrt(n)), 1e-300), n,
                                               scale=1 / (n * LAM)), 0.0)
    ks_exact = float(stats.kstest(T, Fexact).pvalue)
    row = {"n": n, "lam_mean_mc": float(lh.mean()), "lam_mean_mc_se": float(lh.std(ddof=1) / math.sqrt(REPS)),
           "lam_mean_formula": m_ex, "var_mc": float(lh.var(ddof=1)), "var_exact": v_ex, "var_delta": LAM**2 / n,
           "nvar_ratio_exact": v_ex / (LAM**2 / n), "kolm_exact": D, "ks_p_vs_exact": ks_exact,
           "bias_exact": m_ex - LAM, "skew_mc": float(stats.skew(T))}
    rate.append(row)
    print(row)
out["rate"] = rate

# ---------- стабилизация дисперсии (точно) -----------------------------------------------------------
vst = []
for p in (0.05, 0.2, 0.5):
    for n in (20, 100, 1000):
        k = np.arange(n + 1)
        w = stats.binom.pmf(k, n, p)
        g = np.arcsin(np.sqrt(k / n))
        m = float((w * g).sum())
        v = float((w * (g - m) ** 2).sum())
        vst.append({"p": p, "n": n, "n_var_arcsin": n * v, "n_var_phat": p * (1 - p)})
out["vst"] = vst
for r in vst:
    if r["n"] == 1000:
        chk("vst_limit", abs(r["n_var_arcsin"] - 0.25) < 0.01)

# ---------- g'(μ) = 0: n X̄² → σ² χ²₁ ---------------------------------------------------------------------
deg = []
for n in (10, 100, 1000):
    xb = R.gamma(n, 1.0, REPS) / n - 1.0       # среднее Exp(1) − 1, σ² = 1
    q = n * xb**2
    deg.append({"n": n, "ks_p_chi2": float(stats.kstest(q, stats.chi2(1).cdf).pvalue),
                "kolm": float(stats.kstest(q, stats.chi2(1).cdf).statistic),
                "mean_mc": float(q.mean()), "mean_mc_se": float(q.std(ddof=1) / math.sqrt(REPS)), "mean_formula": 1.0})
out["degenerate"] = deg
print(deg)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
save("delta", out)
