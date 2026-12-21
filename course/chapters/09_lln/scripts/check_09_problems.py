"""check_09_problems.py — ответы к вычислительным задачам 9.8 и проверки к концептуальным.

Z1  Монте-Карло: n для точности ±0.005 с вероятностью 0.99 (Чебышёв, Хёффдинг, ЦПТ при p = 1/2).
Z2  Опрос n = 1067, δ = 0.05: гарантированная ε по Хёффдингу, по ЦПТ и точная (худший случай p = 1/2).
Z3  Exp(1), P(X̄_100 ≥ 1.2): точно (гамма), ЦПТ, Чернов, Бахадур–Рао, Кантелли, Чебышёв.
Z4  DKW: n для ε = 0.02, δ = 0.05 и точное n (kstwo).
Z5  AR(1), φ = 0.95: наименьшее n, при котором sd(X̄_n) ≤ 0.1·sd(X_t) (точно) против n ≈ 100(1+φ)/(1−φ).
K2  Коши: P(|X̄_n| > 1) = 1/2 при любом n (MC-сверка для n = 1000).
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import special, stats

from common import mc_check, rng, save

R = rng(9)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# Z1
eps, delta = 0.005, 0.01
out["Z1"] = {"eps": eps, "delta": delta,
             "n_chebyshev": math.ceil(0.25 / (eps**2 * delta)),
             "n_hoeffding": math.ceil(math.log(2 / delta) / (2 * eps**2)),
             "n_clt": math.ceil((stats.norm.isf(delta / 2) * 0.5 / eps) ** 2)}

# Z2
n = 1067
eh = math.sqrt(math.log(2 / 0.05) / (2 * n))
ec = stats.norm.isf(0.025) * 0.5 / math.sqrt(n)
# точная: наименьшее ε = j/n (порог по числу k), при котором P(|K − n/2| ≥ j) ≤ 0.05; p = 1/2, K ~ Bin(n, 1/2)
k = np.arange(n + 1)
pmf = stats.binom.pmf(k, n, 0.5)
dev2 = np.abs(2 * k - n)                                             # |K − n/2| = dev2/2
e_exact = None
for d2 in range(1, n + 1):
    if pmf[dev2 >= d2].sum() <= 0.05:
        e_exact = d2 / (2 * n)
        p_at = float(pmf[dev2 >= d2].sum())
        break
chk("Z2_order", ec - 1 / n <= e_exact <= eh)
out["Z2"] = {"n": n, "eps_hoeffding": eh, "eps_clt": ec, "eps_exact": e_exact, "P_at_exact": p_at}

# Z3
n, x = 100, 1.2
kk = np.arange(n)
lp = float(special.logsumexp(kk * math.log(x * n) - x * n - special.gammaln(kk + 1)))
exact = math.exp(lp)
chk("Z3_vs_scipy", abs(exact / float(stats.gamma.sf(x * n, n)) - 1) < 1e-9)
I = x - 1 - math.log(x)
out["Z3"] = {"exact": exact, "clt": float(stats.norm.sf((x - 1) * math.sqrt(n))), "chernoff": math.exp(-n * I),
             "br": math.exp(-n * I) / ((x - 1) * math.sqrt(2 * math.pi * n)), "I": I,
             "cantelli": (1 / n) / (1 / n + (x - 1) ** 2), "chebyshev": (1 / n) / (x - 1) ** 2}
for b in ("chernoff", "cantelli", "chebyshev"):
    chk("Z3_bounds", out["Z3"][b] >= exact)

# Z4
eps = 0.02
nd = math.ceil(math.log(2 / 0.05) / (2 * eps**2))
lo, hi = 1, nd
while lo < hi:
    mid = (lo + hi) // 2
    if stats.kstwo.sf(eps, mid) <= 0.05:
        hi = mid
    else:
        lo = mid + 1
out["Z4"] = {"eps": eps, "n_dkw": nd, "n_exact": lo}

# Z5
phi = 0.95
g0 = 1 / (1 - phi**2)


def vm(n):
    h = np.arange(1, n)
    return g0 / n**2 * (n + 2 * np.sum((n - h) * phi**h))


n_need = next(n for n in range(1, 20_000) if vm(n) <= 0.01 * g0)
chk("Z5_monotone_tail", all(vm(m) <= 0.01 * g0 for m in range(n_need, n_need + 500)))
out["Z5"] = {"phi": phi, "n_exact": n_need, "n_approx": 100 * (1 + phi) / (1 - phi),
             "n_iid": 100, "ratio": n_need / 100}

# K2: Коши
M, n = 20_000, 1000
xb = np.empty(M)
for i in range(0, M, 2000):
    xb[i:i + 2000] = R.standard_cauchy((2000, n)).mean(axis=1)
out["K2"] = {"n": n, "M": M, "check": mc_check(int((np.abs(xb) > 1).sum()), M, 0.5)}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for kx in ("Z1", "Z2", "Z3", "Z4", "Z5", "K2"):
    print(kx, out[kx])
print(viol)
save("problems", out)
