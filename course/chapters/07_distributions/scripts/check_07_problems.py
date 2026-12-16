"""check_07_problems.py — ответы к задачам раздела 7.8.

З1  угадывание на тесте: 20 вопросов по 4 варианта; P(≥ 10 верных), E, Var (точно, Fraction).
З2  колл-центр, Пуассон 3 звонка/мин: P(0 за минуту), P(≥ 5), P(ожидание > 30 с), P(ровно 6 за 2 мин).
З3  рост N(170, 7²): доля выше 185 см, центральный 95% интервал, порог верхнего 1%.
З4  лампы Exp со средним 1000 ч: P(> 1500 ч), P(ещё 1000 ч | уже 2000 ч), E(первый отказ из трёх).
З5  10 000 бросков монеты: P(4900 ≤ X ≤ 5100) точно и нормальным приближением.
П1  граница Барбура–Холла d_TV ≤ (1 − e^{−λ})/λ · Σ p_i² — численная проверка (без доказательства).
"""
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
p = Fr(1, 4)
tail = sum(math.comb(20, k) * p**k * (1 - p) ** (20 - k) for k in range(10, 21))
out["z1"] = {"P_ge_10": tail, "mean": 20 * p, "var": 20 * p * (1 - p),
             "P_ge_10_scipy": float(stats.binom.sf(9, 20, 0.25)),
             "P_ge_5": float(stats.binom.sf(4, 20, 0.25))}
chk("z1", abs(float(tail) - out["z1"]["P_ge_10_scipy"]) < 1e-14)

# З2
lam = 3.0
out["z2"] = {"P0": math.exp(-lam), "P_ge_5": float(stats.poisson.sf(4, lam)),
             "P_wait_gt_half": math.exp(-lam * 0.5), "mean_wait_sec": 60 / lam,
             "P6_in_2": float(stats.poisson.pmf(6, 2 * lam))}
chk("z2", abs(out["z2"]["P6_in_2"] - math.exp(-6) * 6**6 / 720) < 1e-15)
w = R.exponential(1 / lam, 10**6)
out["z2"]["wait_mc"] = mc_check(int((w > 0.5).sum()), len(w), out["z2"]["P_wait_gt_half"])

# З3
d = stats.norm(170, 7)
out["z3"] = {"P_gt_185": float(d.sf(185)), "lo95": float(d.ppf(0.025)), "hi95": float(d.ppf(0.975)),
             "q99": float(d.ppf(0.99)), "z185": (185 - 170) / 7}
chk("z3", abs(out["z3"]["lo95"] - (170 - 7 * stats.norm.ppf(0.975))) < 1e-12)

# З4
m = 1000.0
out["z4"] = {"P_gt_1500": math.exp(-1.5), "P_more_1000_given_2000": math.exp(-1.0),
             "E_first_of_3": m / 3, "P_all_three_gt_500": math.exp(-1.5)}
x = R.exponential(m, (10**6, 3))
first = x.min(axis=1)
out["z4"]["first_mc_mean"] = float(first.mean())
out["z4"]["first_mc_mean_se"] = float(first.std(ddof=1) / math.sqrt(len(first)))
out["z4"]["first_formula"] = m / 3
# z-сверка через тройку first_mc / first_mc_se / first_formula
out["z4"]["first_mc"] = out["z4"].pop("first_mc_mean")
out["z4"]["first_mc_se"] = out["z4"].pop("first_mc_mean_se")

# З5
n = 10000
exact = float(stats.binom.cdf(5100, n, 0.5) - stats.binom.cdf(4899, n, 0.5))
s = math.sqrt(n) / 2
cc = float(stats.norm.cdf((5100.5 - 5000) / s) - stats.norm.cdf((4899.5 - 5000) / s))
nocc = float(stats.norm.cdf((5100 - 5000) / s) - stats.norm.cdf((4900 - 5000) / s))
out["z5"] = {"exact": exact, "normal_cc": cc, "normal_nocc": nocc, "sd": s}
chk("z5", abs(exact - cc) < 1e-4)

# П1: граница Барбура–Холла (Стейн–Чен) на тех же случайных наборах p_i
ratios = []
for trial in range(200):
    nn = int(R.integers(5, 200))
    p_ = R.uniform(0, R.uniform(0.01, 0.3), nn)
    pmf = np.array([1.0])
    for pi in p_:
        pmf = np.convolve(pmf, [1 - pi, pi])
    lam_ = p_.sum()
    k = np.arange(len(pmf))
    tv = 0.5 * (np.abs(pmf - stats.poisson.pmf(k, lam_)).sum() + stats.poisson.sf(len(pmf) - 1, lam_))
    bh = (1 - math.exp(-lam_)) / lam_ * (p_**2).sum()
    chk("barbour_hall", tv <= bh)
    ratios.append(tv / bh)
out["p1"] = {"trials": 200, "max_ratio": max(ratios)}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out)
save("problems", out)
