"""check_14_problems.py — ответы к вычислительным задачам З1–З6 главы 14.

Случайность не используется: все ответы — точные вычисления (scipy, statsmodels).
"""
import itertools
import math

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import save

ALPHA = 0.05
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


z975, z90 = stats.norm.ppf(0.975), stats.norm.ppf(0.9)

# З1: объём выборки для z-теста
sigma, delta = 10.0, 5.0
n_real = ((z975 + z90) * sigma / delta) ** 2
n1 = math.ceil(n_real)
pw = lambda n: stats.norm.sf(z975 - delta * math.sqrt(n) / sigma) + stats.norm.cdf(-z975 - delta * math.sqrt(n) / sigma)
out["z1"] = {"n_real": n_real, "n": n1, "power_n": float(pw(n1)), "power_n_minus1": float(pw(n1 - 1))}

# З2: 16 гербов из 20
out["z2"] = {"two": float(stats.binomtest(16, 20, 0.5).pvalue),
             "one": float(stats.binomtest(16, 20, 0.5, alternative="greater").pvalue),
             "z_approx": float(2 * stats.norm.sf((16 - 10) / math.sqrt(5)))}
chk("z2_two_eq_2one", abs(out["z2"]["two"] - 2 * out["z2"]["one"]) < 1e-12)

# З3: НП-критерий для экспоненциального закона
c = stats.gamma.ppf(ALPHA, 5)
out["z3"] = {"c": float(c), "power": float(stats.gamma.cdf(2 * c, 5)),
             "power_check": float(stats.gamma.cdf(c, 5, scale=0.5))}
chk("z3_power", abs(out["z3"]["power"] - out["z3"]["power_check"]) < 1e-12)

# З4: десять p-value
p = np.array([0.001, 0.004, 0.012, 0.018, 0.024, 0.048, 0.074, 0.205, 0.212, 0.216])
out["z4"] = {"p": p, "naive": int((p <= ALPHA).sum())}
for k, mm in (("bonferroni", "bonferroni"), ("holm", "holm"), ("hochberg", "simes-hochberg"), ("bh", "fdr_bh")):
    rej, padj, _, _ = multipletests(p, alpha=ALPHA, method=mm)
    out["z4"][k] = int(rej.sum())
    if k == "bh":
        out["z4"]["bh_adj"] = padj
out["z4"]["bh_thresholds"] = ALPHA * np.arange(1, 11) / 10

# З5: доля ложных среди значимых; граница Селке
pi0, power = 0.9, 0.35
pv = 0.03
B = -math.e * pv * math.log(pv)
out["z5"] = {"ppv_h0": pi0 * ALPHA / (pi0 * ALPHA + (1 - pi0) * power), "B": B, "P_H0_min": 1 / (1 + 1 / B),
             "P_H0_min_pi09": 1 / (1 + (1 - pi0) / (pi0 * B))}

# З6: точный перестановочный критерий
A = np.array([12, 15, 9, 14])
Bv = np.array([7, 10, 8, 6])
allv = np.concatenate([A, Bv])
obs = A.mean() - Bv.mean()
diffs = []
for idx in itertools.combinations(range(8), 4):
    mask = np.zeros(8, bool)
    mask[list(idx)] = True
    diffs.append(allv[mask].mean() - allv[~mask].mean())
diffs = np.array(diffs)
k = int((diffs >= obs - 1e-12).sum())
out["z6"] = {"obs": float(obs), "N": len(diffs), "k": k, "p_one": k / len(diffs),
             "p_two": float((np.abs(diffs) >= abs(obs) - 1e-12).mean()),
             "t_one": float(stats.ttest_ind(A, Bv, alternative="greater").pvalue),
             "scipy_perm": float(stats.permutation_test((A, Bv), lambda x, y: x.mean() - y.mean(),
                                                        permutation_type="independent", alternative="greater",
                                                        n_resamples=np.inf).pvalue)}
chk("z6_scipy", abs(out["z6"]["scipy_perm"] - out["z6"]["p_one"]) < 1e-12)

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("problems", out)
