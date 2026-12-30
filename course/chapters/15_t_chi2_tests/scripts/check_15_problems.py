"""check_15_problems.py — ответы к вычислительным задачам З1–З6 главы 15.

Случайность не используется: ответы считаются точно и сверяются со scipy / statsmodels.
"""
import math

import numpy as np
from scipy import optimize, stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.power import GofChisquarePower

from common import save

ALPHA = 0.05
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


# З1: одновыборочный t (сопротивление, номинал 100 Ом)
x = np.array([101.2, 99.8, 100.9, 101.5, 100.3, 101.1, 100.7, 99.9])
n = len(x)
t = (x.mean() - 100) / (x.std(ddof=1) / math.sqrt(n))
r = stats.ttest_1samp(x, 100)
tq = stats.t.ppf(0.975, n - 1)
se = x.std(ddof=1) / math.sqrt(n)
out["z1"] = {"mean": x.mean(), "sd": x.std(ddof=1), "t": t, "p": float(r.pvalue),
             "ci": [x.mean() - tq * se, x.mean() + tq * se], "tq": tq}
chk("z1_scipy", abs(r.statistic - t) < 1e-12)

# З2: Уэлч по сводным статистикам
n1, m1, s1, n2, m2, s2 = 12, 24.3, 2.1, 30, 22.8, 4.8
rw = stats.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=False)
rp = stats.ttest_ind_from_stats(m1, s1, n1, m2, s2, n2, equal_var=True)
a, b = s1 ** 2 / n1, s2 ** 2 / n2
df = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
tw = (m1 - m2) / math.sqrt(a + b)
out["z2"] = {"t_welch": tw, "df": df, "p_welch": float(rw.pvalue), "t_pooled": float(rp.statistic),
             "p_pooled": float(rp.pvalue)}
chk("z2_scipy", abs(rw.statistic - tw) < 1e-12)

# З3: кубик, 120 бросков
obs = np.array([15, 22, 18, 30, 14, 21])
e = obs.sum() / 6
x2 = float(((obs - e) ** 2 / e).sum())
g = float(2 * (obs * np.log(obs / e)).sum())
sc = stats.chisquare(obs)
out["z3"] = {"x2": x2, "p": float(sc.pvalue), "g": g, "p_g": float(stats.chi2.sf(g, 5)),
             "crit": float(stats.chi2.ppf(0.95, 5))}
chk("z3_scipy", abs(sc.statistic - x2) < 1e-12)

# З4: таблица 2×3
tab = np.array([[30, 45, 25], [20, 25, 55]])
st, p, dof, exp = stats.chi2_contingency(tab, correction=False)
V = math.sqrt(st / (tab.sum() * (min(tab.shape) - 1)))
out["z4"] = {"x2": float(st), "p": float(p), "df": int(dof), "expected": exp, "cramer_v": V,
             "resid": (tab - exp) / np.sqrt(exp)}

# З5: Макнемар, b = 15, c = 5
b, c = 15, 5
r1 = mcnemar([[60, b], [c, 20]], exact=False, correction=False)
r2 = mcnemar([[60, b], [c, 20]], exact=True)
out["z5"] = {"stat": (b - c) ** 2 / (b + c), "p_chi2": float(r1.pvalue), "p_exact": float(r2.pvalue),
             "p_exact_binom": float(stats.binomtest(b, b + c, 0.5).pvalue)}
chk("z5_statsmodels", abs(r1.statistic - (b - c) ** 2 / (b + c)) < 1e-12 and abs(r2.pvalue - out["z5"]["p_exact_binom"]) < 1e-12)

# З6: объём для χ²-критерия согласия (k = 4, w = 0.3, мощность 0.8) и предел Беренса–Фишера
k, w = 4, 0.3
c = stats.chi2.ppf(0.95, k - 1)
pw = lambda nn: stats.ncx2.sf(c, k - 1, nn * w ** 2)
n_real = optimize.brentq(lambda nn: pw(nn) - 0.8, 2, 10000)
n_sm = GofChisquarePower().solve_power(effect_size=w, nobs=None, alpha=ALPHA, power=0.8, n_bins=k)
n1, n2, ratio = 10, 40, 3.0
l1, l2 = n1 / (n1 + n2), n2 / (n1 + n2)
tau2 = (l2 * ratio ** 2 + l1) / (l1 * ratio ** 2 + l2)
out["z6"] = {"n_real": n_real, "n": math.ceil(n_real), "n_statsmodels": float(n_sm),
             "power_n": float(pw(math.ceil(n_real))), "lambda": math.ceil(n_real) * w ** 2,
             "tau": math.sqrt(tau2), "size_limit": float(2 * stats.norm.sf(stats.norm.ppf(0.975) / math.sqrt(tau2)))}
chk("z6_statsmodels", abs(n_real - n_sm) < 1e-4)

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("problems", out)
