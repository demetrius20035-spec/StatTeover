"""check_05_sample.py — выборочные моменты.

1) Точный перебор всех выборок (Fraction): кость, n = 2, 3, 4 (до 6⁴ = 1296 выборок);
   Бернулли(1/3), n = 2 … 10. Проверяется:
   E X̄ = m, Var X̄ = σ²/n;  E s² = σ² (s² с делителем n − 1);  E s²_n = (n−1)σ²/n;
   Var s² = μ₄/n − σ⁴(n − 3)/(n(n − 1))  (Th. 5.10);
   тождество Σ_{i<j}(X_i − X_j)² = n Σ (X_i − X̄)².
2) Монте-Карло (10^5 выборок, n = 10): Var s² для N(0,1), Exp(1), t(5) против
   формулы; доля случаев, когда s отличается от σ больше чем на 30%.
3) Выборочные асимметрия и эксцесс (смещённые оценки scipy.stats.skew/kurtosis):
   среднее и стандартное отклонение при n = 20, 100, 1000 для N(0,1) и Exp(1);
   сравнение СКО с асимптотическими √(6/n) и √(24/n) для нормальных данных.
4) Потеря точности: Var по формуле E X² − (E X)² против двухпроходной при сдвиге 10⁹.
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import rng, save

R = rng(4)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def exact_sample_moments(pmf, n):
    vals = list(pmf)
    m = sum(x * p for x, p in pmf.items())
    s2_pop = sum((x - m) ** 2 * p for x, p in pmf.items())
    mu4 = sum((x - m) ** 4 * p for x, p in pmf.items())
    E = {"xbar": Fr(0), "xbar2": Fr(0), "s2": Fr(0), "s2sq": Fr(0), "s2n": Fr(0)}
    for sample in itertools.product(vals, repeat=n):
        pr = Fr(1)
        for x in sample:
            pr *= pmf[x]
        xb = Fr(sum(sample), n)
        ss = sum((x - xb) ** 2 for x in sample)
        pair = sum((a - b) ** 2 for a, b in itertools.combinations(sample, 2))
        chk("pair_identity", pair == n * ss)
        s2 = ss / (n - 1)
        E["xbar"] += pr * xb
        E["xbar2"] += pr * xb * xb
        E["s2"] += pr * s2
        E["s2sq"] += pr * s2 * s2
        E["s2n"] += pr * ss / n
    var_xbar = E["xbar2"] - E["xbar"] ** 2
    var_s2 = E["s2sq"] - E["s2"] ** 2
    formula = mu4 / n - s2_pop**2 * (n - 3) / (n * (n - 1))
    chk("mean_xbar", E["xbar"] == m)
    chk("var_xbar", var_xbar == s2_pop / n)
    chk("bessel", E["s2"] == s2_pop)
    chk("biased_s2n", E["s2n"] == s2_pop * (n - 1) / n)
    chk("var_s2_formula", var_s2 == formula)
    return {"n": n, "sigma2": s2_pop, "mu4": mu4, "E_s2": E["s2"], "E_s2n": E["s2n"],
            "var_xbar": var_xbar, "var_s2": var_s2, "var_s2_formula": formula}


die = {k: Fr(1, 6) for k in range(1, 7)}
out["die"] = [exact_sample_moments(die, n) for n in (2, 3, 4)]
bern = {0: Fr(2, 3), 1: Fr(1, 3)}
out["bernoulli"] = [exact_sample_moments(bern, n) for n in range(2, 11)]
out["n_samples_enumerated"] = sum(6**n for n in (2, 3, 4)) + sum(2**n for n in range(2, 11))

# ---------- 2) Монте-Карло ---------------------------------------------------------------
n, reps = 10, 10**5
mc = {}
for name, d, mu4_over_s4 in (("N(0,1)", stats.norm(), 3.0), ("Exp(1)", stats.expon(), 9.0),
                             ("t(5)", stats.t(5), 9.0)):
    X = d.rvs(size=(reps, n), random_state=R)
    s2 = X.var(axis=1, ddof=1)
    sig2 = float(d.var())
    mu4 = mu4_over_s4 * sig2**2
    f = mu4 / n - sig2**2 * (n - 3) / (n * (n - 1))
    mc[name] = {"sigma2": sig2, "mean_s2": float(s2.mean()), "mean_s2_se": float(s2.std() / math.sqrt(reps)),
                "var_s2_mc": float(s2.var()), "var_s2_formula": f,
                "rel_sd_s2": math.sqrt(f) / sig2,
                "share_s_off_30pct": float((np.abs(np.sqrt(s2) / math.sqrt(sig2) - 1) > 0.3).mean())}
out["mc_var_s2"] = {"n": n, "reps": reps, "rows": mc}

# ---------- 3) выборочные асимметрия и эксцесс ---------------------------------------
hs = {}
for name, d, g1, g2 in (("N(0,1)", stats.norm(), 0.0, 0.0), ("Exp(1)", stats.expon(), 2.0, 6.0)):
    hs[name] = {"true_skew": g1, "true_excess": g2}
    for m in (20, 100, 1000):
        reps_m = 20000 if m < 1000 else 4000
        X = d.rvs(size=(reps_m, m), random_state=R)
        sk = stats.skew(X, axis=1)
        ku = stats.kurtosis(X, axis=1)
        hs[name][str(m)] = {"mean_skew": float(sk.mean()), "sd_skew": float(sk.std()),
                            "mean_excess": float(ku.mean()), "sd_excess": float(ku.std()),
                            "asym_sd_skew": math.sqrt(6 / m), "asym_sd_excess": math.sqrt(24 / m)}
out["higher_sample"] = hs

# ---------- 4) вычислительная ловушка: Var = E X² − (E X)² в float64 ---------------------
# детерминированные данные x_i = 10⁹ + i/n, i = 0 … n−1: точная дисперсия (n² − 1)/(12 n²)
n_c = 10**5
xc = 1e9 + np.arange(n_c) / n_c
exact_c = (n_c**2 - 1) / (12 * n_c**2)
naive = float(np.mean(xc**2) - np.mean(xc) ** 2)
two_pass = float(np.mean((xc - xc.mean()) ** 2))
out["cancellation"] = {"n": n_c, "shift": 1e9, "exact": exact_c, "naive": naive, "two_pass": two_pass,
                       "naive_rel_err": abs(naive - exact_c) / exact_c,
                       "two_pass_rel_err": abs(two_pass - exact_c) / exact_c}
chk("two_pass_accurate", abs(two_pass - exact_c) / exact_c < 1e-6)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out["die"], mc, hs)
save("sample", out)
