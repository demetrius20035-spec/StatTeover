"""check_04_cdf.py — функция распределения: дискретные примеры и обобщённая обратная.

1) Сумма двух костей: PMF перебором 36 исходов (Fraction); CDF; формулы
   P(a<X≤b) = F(b)−F(a), P(X=x) = F(x)−F(x−), P(X<x) = F(x−) (Th. 4.2);
   Монте-Карло 10^6 бросков.
2) Геометрическое число бросков до первой «шестёрки»: P(N=k) = (5/6)^{k−1}/6,
   F(k) = 1 − (5/6)^k; счётное число скачков; MC для P(N > 10).
3) Смешанная CDF с атомом и «полкой» (точно, Fraction):
       F(x) = x/4 на [0,1),  F(1) = 1/2 (атом 1/4 в точке 1),
       F = 1/2 на [1,2),     F(x) = 1/2 + (x−2)/2 на [2,3),  F = 1 при x ≥ 3.
   Проверка леммы Q(u) ≤ x ⇔ u ≤ F(x) (Лемма 4.2) на сетке рациональных
   точек; F(Q(u)) ≥ u; Q(F(x)) ≤ x; выборка X = Q(U) и сверка P(X=1),
   P(X ≤ 1/2), P(1 < X < 2) = 0 (Th. 4.4).
4) scipy.stats (binom, poisson, geom, hypergeom): cdf(k) − cdf(k−1) = pmf(k),
   монотонность, ppf(cdf(k)) = k.
"""
import itertools as it
from fractions import Fraction as F

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(1)
out = {"checked": {}, "violations": {}}


def chk(name, cond):
    out["checked"][name] = out["checked"].get(name, 0) + 1
    if not cond:
        out["violations"][name] = out["violations"].get(name, 0) + 1


# ---------- 1) две кости -----------------------------------------------------
pmf = {}
for a, b in it.product(range(1, 7), repeat=2):
    pmf[a + b] = pmf.get(a + b, 0) + F(1, 36)


def Fd(x):            # CDF суммы двух костей в любой точке x
    return sum((p for s, p in pmf.items() if s <= x), F(0))


def Fd_left(x):       # F(x−) = P(X < x)
    return sum((p for s, p in pmf.items() if s < x), F(0))


chk("dice_sum_to_one", sum(pmf.values()) == 1)
grid = [F(k, 4) for k in range(0, 60)]          # точки 0, 0.25, …, 14.75
for x in grid:
    chk("dice_jump", Fd(x) - Fd_left(x) == pmf.get(x, 0) if x.denominator == 1 else Fd(x) == Fd_left(x))
    for y in grid:
        if x < y:
            direct = sum((p for s, p in pmf.items() if x < s <= y), F(0))
            chk("dice_interval", direct == Fd(y) - Fd(x))
            chk("dice_monotone", Fd(x) <= Fd(y))
out["dice"] = {
    "pmf": {str(s): p for s, p in sorted(pmf.items())},
    "F7": Fd(7), "F7_left": Fd_left(7), "P7": pmf[7], "F4": Fd(4),
    "P_4_lt_S_le_7": Fd(7) - Fd(4), "F_6_5": Fd(F(13, 2)), "F_7_5": Fd(F(15, 2)),
}
M = 10**6
S = R.integers(1, 7, M) + R.integers(1, 7, M)
out["dice"]["mc_P7"] = mc_check(int((S == 7).sum()), M, float(pmf[7]))
out["dice"]["mc_4_7"] = mc_check(int(((S > 4) & (S <= 7)).sum()), M, float(Fd(7) - Fd(4)))
np.savez(f"{DATA}/dice.npz", s=np.arange(2, 13), p=np.array([float(pmf[s]) for s in range(2, 13)]))

# ---------- 2) геометрическое -------------------------------------------------
q = F(5, 6)
geo = {"P1": F(1, 6), "P2": q / 6, "F3": 1 - q ** 3, "P_gt_10": q ** 10}
acc = F(0)
for k in range(1, 61):
    acc += q ** (k - 1) / 6
    chk("geom_cdf_formula", acc == 1 - q ** k)
N = R.geometric(1 / 6, size=M)          # numpy: число испытаний до первого успеха
geo["mc_gt_10"] = mc_check(int((N > 10).sum()), M, float(q ** 10))
# собственная симуляция бросками кости (без готового geometric): 2·10^5 серий
cnt = 0
for _ in range(2):
    rolls = R.integers(1, 7, size=(10**5, 10))
    cnt += int((rolls != 6).all(axis=1).sum())
geo["mc_gt_10_rolls"] = mc_check(cnt, 2 * 10**5, float(q ** 10))
out["geometric"] = geo


# ---------- 3) смешанная CDF и обобщённая обратная ----------------------------
def Fm(x):
    x = F(x)
    if x < 0:
        return F(0)
    if x < 1:
        return x / 4
    if x < 2:
        return F(1, 2)
    if x < 3:
        return F(1, 2) + (x - 2) / 2
    return F(1)


def Qm(u):
    """Q(u) = inf{x : F(x) ≥ u}, u ∈ (0, 1]."""
    u = F(u)
    if u <= F(1, 4):
        return 4 * u
    if u <= F(1, 2):
        return F(1)
    return 2 + 2 * (u - F(1, 2))


us = [F(k, 240) for k in range(1, 241)]
xs = [F(j, 60) for j in range(-60, 241)]
for u in us:
    chk("Q_F_ge_u", Fm(Qm(u)) >= u)
    # Q(u) — действительно инфимум: чуть левее F < u
    chk("Q_is_inf", Fm(Qm(u) - F(1, 10**6)) < u)
    for x in xs:
        chk("galois_lemma", (Qm(u) <= x) == (u <= Fm(x)))
for x in xs:
    if 0 < Fm(x) <= 1:
        chk("Q_of_F_le_x", Qm(Fm(x)) <= x)
U = R.random(M)
Xs = np.where(U <= 0.25, 4 * U, np.where(U <= 0.5, 1.0, 2 + 2 * (U - 0.5)))
out["mixed"] = {
    "Q_half": Qm(F(1, 2)), "Q_quarter": Qm(F(1, 4)), "Q_0_3": Qm(F(3, 10)), "Q_0_75": Qm(F(3, 4)),
    "F_1": Fm(1), "F_1_left": F(1, 4), "atom": F(1, 4),
    "mc_atom": mc_check(int((Xs == 1.0).sum()), M, 0.25),
    "mc_le_half": mc_check(int((Xs <= 0.5).sum()), M, 0.125),
    "count_in_gap": int(((Xs > 1) & (Xs < 2)).sum()),
}
np.savez(f"{DATA}/mixed_cdf_sample.npz", x=Xs[:200000])

# ---------- 4) scipy: дискретные распределения ---------------------------------
for dist in (stats.binom(20, 0.3), stats.poisson(3.5), stats.geom(1 / 6), stats.hypergeom(49, 6, 6)):
    ks = np.arange(0, 40)
    c = dist.cdf(ks)
    p = dist.pmf(ks)
    chk("scipy_monotone", bool(np.all(np.diff(c) >= -1e-15)))
    for k in ks:
        chk("scipy_jump_equals_pmf", abs((dist.cdf(k) - dist.cdf(k - 1)) - dist.pmf(k)) < 1e-12)
        if 1e-12 < dist.cdf(k) < 1 - 1e-12 and dist.pmf(k) > 1e-12:
            chk("scipy_ppf_cdf", dist.ppf(dist.cdf(k)) == k)

out["total_checked"] = sum(out["checked"].values())
out["total_violations"] = sum(out["violations"].values())
print(out["checked"], out["violations"])
print(out["dice"]["mc_P7"], out["geometric"]["mc_gt_10"], out["mixed"]["mc_atom"], out["mixed"]["count_in_gap"])
save("cdf", out)
