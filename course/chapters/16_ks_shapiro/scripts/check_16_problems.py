"""check_16_problems.py — ответы к вычислительным задачам главы 16 (раздел 16.8).

Каждый ответ считается двумя способами: «вручную» по формулам главы и функцией scipy/statsmodels.
"""
import itertools
import math

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


# З1. D_5 для выборки против U(0, 1)
u = np.array([0.12, 0.35, 0.47, 0.81, 0.93])
n = len(u)
i = np.arange(1, n + 1)
dplus = float((i / n - u).max())
dminus = float((u - (i - 1) / n).max())
D = max(dplus, dminus)
r = stats.kstest(u, "uniform", method="exact")
out["z1"] = {"data": u, "d_plus": dplus, "d_minus": dminus, "D": D, "p_exact": float(r.pvalue),
             "p_asym": float(stats.kstwobign.sf(D * math.sqrt(n))), "crit": float(stats.kstwo.ppf(0.95, n))}
chk("z1", abs(D - r.statistic) < 1e-12)

# З2. Двухвыборочный КС, точное p-value перебором
A = np.array([1.2, 2.3, 3.1, 4.8, 5.0])
B = np.array([2.9, 4.1, 5.6, 6.2, 7.3, 8.0])
grid = np.sort(np.concatenate([A, B]))
Dab = float(np.abs(np.searchsorted(np.sort(A), grid, "right") / len(A)
                   - np.searchsorted(np.sort(B), grid, "right") / len(B)).max())
N = len(A) + len(B)
cnt = 0
tot = 0
for comb in itertools.combinations(range(N), len(A)):
    lab = np.zeros(N)
    lab[list(comb)] = 1
    d = np.abs(np.cumsum(lab) / len(A) - np.cumsum(1 - lab) / len(B)).max()
    cnt += d >= Dab - 1e-12
    tot += 1
p_enum = cnt / tot
r2 = stats.ks_2samp(A, B, method="exact")
out["z2"] = {"A": A, "B": B, "D": Dab, "p_enum": p_enum, "n_splits": tot, "p_scipy": float(r2.pvalue)}
chk("z2", abs(Dab - r2.statistic) < 1e-12 and abs(p_enum - r2.pvalue) < 1e-10)

# З3. Объём для полосы ДКВ ширины ε = 0.05 при α = 0.05 и точный объём по закону D_n
eps, alpha = 0.05, 0.05
n_dkw = math.ceil(math.log(2 / alpha) / (2 * eps ** 2))
n_ex = next(m for m in range(100, 2000) if stats.kstwo.ppf(1 - alpha, m) <= eps)
out["z3"] = {"eps": eps, "n_dkw": n_dkw, "n_dkw_real": math.log(2 / alpha) / (2 * eps ** 2), "n_exact": n_ex,
             "cover_dkw": float(stats.kstwo.cdf(eps, n_dkw))}
chk("z3", n_ex <= n_dkw)

# З4. Шапиро–Уилк при n = 3: W и точное p-value
x = np.array([1.0, 2.0, 4.0])
a = np.array([-1, 0, 1]) / math.sqrt(2)
W = float((np.sort(x) @ a) ** 2 / ((x - x.mean()) ** 2).sum())
p4 = 6 / math.pi * (math.asin(math.sqrt(W)) - math.pi / 3)
r4 = stats.shapiro(x)
out["z4"] = {"x": x, "W": W, "p_exact": p4, "W_scipy": float(r4.statistic), "p_scipy": float(r4.pvalue)}
chk("z4", abs(W - r4.statistic) < 1e-12 and abs(p4 - r4.pvalue) < 1e-6)

# З5. Лиллиефорс: интервалы между запросами (с)
t = np.array([2.1, 0.4, 0.9, 3.8, 1.2, 0.3, 0.7, 5.6, 1.5, 0.2, 1.1, 2.7, 0.6, 0.8, 4.3, 1.0, 0.5, 1.9, 0.35, 2.4])
zt = (t - t.mean()) / t.std(ddof=1)
D5 = float(stats.kstest(zt, "norm").statistic)
lil = lilliefors(t, dist="norm", pvalmethod="table")
out["z5"] = {"n": len(t), "mean": float(t.mean()), "sd": float(t.std(ddof=1)), "D": D5,
             "c_kolm": float(stats.kstwo.ppf(0.95, len(t))),
             "p_naive": float(stats.kstwo.sf(D5, len(t))),
             "p_lilliefors": float(lil[1]), "D_sm": float(lil[0]),
             "p_shapiro": float(stats.shapiro(t).pvalue)}
chk("z5", abs(D5 - lil[0]) < 1e-12)

# З6. A² и W² для данных З1 против U(0, 1)
A2 = float(-n - ((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1]))).sum() / n)
W2 = float(1 / (12 * n) + ((u - (2 * i - 1) / (2 * n)) ** 2).sum())
cv = stats.cramervonmises(u, "uniform")
out["z6"] = {"A2": A2, "W2": W2, "W2_scipy": float(cv.statistic), "p_cvm": float(cv.pvalue)}
chk("z6", abs(W2 - cv.statistic) < 1e-12)

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("problems", out)
