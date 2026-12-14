"""check_06_problems.py — ответы и численные утверждения к задачам раздела 6.8.

З1  Exp со средним 2: медиана, квартили, IQR, P(X < E X) (формула + scipy).
З2  сумма двух костей: множество медиан, мода, квартили (Fraction, перебор).
З3  логнормальные доходы: медиана 40 000, среднее 60 000 → σ, мода, доля ниже среднего.
З4  свободный от распределения 95% ДИ для медианы при n = 25 (точное покрытие + MC).
З5  SE выборочной медианы и среднего для N(100, 15²), n = 100 (асимптотика + MC).
К1  медиана не аддитивна: X, Y ~ Exp(1) независимы, med(X + Y) против 2 ln 2.
К2  множество минимумов Σ|x_i − c| для данных {1, 2, 3, 10}.
К5  P(ни одного наблюдения за квантилем 0.999 среди 500).
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(9)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# З1
d = stats.expon(scale=2)
z1 = {"median": 2 * math.log(2), "q25": -2 * math.log(0.75), "q75": 2 * math.log(4),
      "iqr": 2 * math.log(3), "P_below_mean": 1 - math.exp(-1)}
chk("z1", abs(z1["median"] - d.median()) < 1e-12 and abs(z1["q25"] - d.ppf(0.25)) < 1e-12
    and abs(z1["q75"] - d.ppf(0.75)) < 1e-12 and abs(z1["iqr"] - (d.ppf(0.75) - d.ppf(0.25))) < 1e-12
    and abs(z1["P_below_mean"] - d.cdf(2)) < 1e-12)
out["z1"] = z1

# З2
pmf = {}
for a, b in itertools.product(range(1, 7), repeat=2):
    pmf[a + b] = pmf.get(a + b, Fr(0)) + Fr(1, 36)
Fv = lambda x: sum(p for v, p in pmf.items() if v <= x)
qlo = lambda u: min(v for v in pmf if Fv(v) >= u)
qhi = lambda u: min(v for v in pmf if Fv(v) > u)
out["z2"] = {"median_set": [qlo(Fr(1, 2)), qhi(Fr(1, 2))], "mode": max(pmf, key=lambda v: pmf[v]),
             "q25": qlo(Fr(1, 4)), "q75": qlo(Fr(3, 4)), "F6": Fv(6), "F7": Fv(7), "F8": Fv(8)}
chk("z2", out["z2"]["median_set"] == [7, 7] and out["z2"]["mode"] == 7)

# З3
med, mean = 40000.0, 60000.0
sigma = math.sqrt(2 * math.log(mean / med))
dist = stats.lognorm(sigma, scale=med)
z3 = {"sigma": sigma, "mode": med * math.exp(-sigma**2), "P_below_mean": float(stats.norm.cdf(sigma / 2))}
chk("z3", abs(dist.mean() - mean) < 1e-6 and abs(dist.cdf(mean) - z3["P_below_mean"]) < 1e-12)
out["z3"] = z3

# З4
n = 25
B = stats.binom(n, 0.5)
j = max(jj for jj in range(1, n // 2 + 1) if B.cdf(n - jj) - B.cdf(jj - 1) >= 0.95)
cov = float(B.cdf(n - j) - B.cdf(j - 1))
S = np.sort(stats.gamma(3).rvs(size=(20000, n), random_state=R), axis=1)
m = float(stats.gamma(3).median())
hit = (S[:, j - 1] <= m) & (m <= S[:, n - j])
out["z4"] = {"n": n, "j": j, "k": n + 1 - j, "coverage": cov, "check": mc_check(int(hit.sum()), 20000, cov)}

# З5
sd, n = 15.0, 100
se_med = sd * math.sqrt(math.pi / 2) / math.sqrt(n)
X = R.normal(100, sd, size=(20000, n))
out["z5"] = {"se_median_asym": se_med, "se_mean": sd / math.sqrt(n),
             "se_median_mc": float(np.median(X, axis=1).std()), "se_mean_mc": float(X.mean(axis=1).std()),
             "efficiency": 2 / math.pi}

# К1
med_sum = float(stats.gamma(2).median())
xy = R.exponential(size=(10**6, 2)).sum(axis=1)
out["k1"] = {"median_sum": med_sum, "sum_of_medians": 2 * math.log(2), "median_sum_mc": float(np.median(xy))}

# К2
data = [1, 2, 3, 10]
cs = [Fr(k, 4) for k in range(0, 49)]
vals = {c: sum(abs(x - c) for x in data) for c in cs}
mn = min(vals.values())
arg = [c for c, v in vals.items() if v == mn]
out["k2"] = {"min": mn, "argmin_lo": min(arg), "argmin_hi": max(arg), "mean": Fr(sum(data), 4),
             "sum_at_mean": sum(abs(x - Fr(sum(data), 4)) for x in data)}
chk("k2", min(arg) == 2 and max(arg) == 3)

# К5
out["k5"] = {"P_none_beyond": 0.999**500, "expected_beyond": 500 * 0.001}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out)
save("problems", out)
