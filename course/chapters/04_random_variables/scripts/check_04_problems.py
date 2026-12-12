"""check_04_problems.py — ответы и численные утверждения к задачам раздела 4.8.

З1  три броска монеты: значения CDF числа гербов (полный перебор, Fraction).
З2  плотность c·x² на [0,2]: c, P(X > 1), медиана (Fraction + quad).
З3  Exp со средним 2: P(X > 3), Q(0.9), отсутствие памяти (формула + MC).
З4  Y = X², X ~ U(−1,2): F_Y и f_Y (формула + численная производная + MC).
З5  франшиза: Y = max(L − 500, 0), L ~ Exp(среднее 1000) (формула + MC).
К1  какие функции являются CDF (проверка монотонности, пределов, непрерывности справа на сетке).
К5  обобщённая обратная для Бернулли(p) и X = Q(U) (MC).
П1  P(F(X) ≤ u) ≤ u для дискретных X — точная проверка на сетке (без ответа в тексте).
П2  сэмплер Кантора: F_C(Q_C(u)) = u на двоично-рациональных u (точно).
"""
import itertools
import math
from fractions import Fraction

import numpy as np
from scipy import integrate, stats

from common import mc_check, rng, save

R = rng(8)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


n_mc = 10**6

# ---------- З1 --------------------------------------------------------------------------
heads = [sum(w) for w in itertools.product((0, 1), repeat=3)]


def F1(x):
    return Fraction(sum(h <= x for h in heads), 8)


def F1_left(x):
    return Fraction(sum(h < x for h in heads), 8)


z1 = {"F_1.5": F1(1.5), "P_1_le_X_lt_3": F1_left(3) - F1_left(1), "P_X_gt_1": 1 - F1(1),
      "F_minus1": F1(-1), "F_3": F1(3)}
chk("z1", z1["F_1.5"] == Fraction(1, 2) and z1["P_1_le_X_lt_3"] == Fraction(3, 4)
    and z1["P_X_gt_1"] == Fraction(1, 2))
chk("z1_direct", z1["P_1_le_X_lt_3"] == Fraction(sum(1 <= h < 3 for h in heads), 8))
out["z1"] = z1

# ---------- З2 --------------------------------------------------------------------------
c = 1 / Fraction(2**3, 3)                          # ∫_0^2 x² dx = 8/3
I, _ = integrate.quad(lambda x: float(c) * x * x, 0, 2)
med = 4 ** (1 / 3)
out["z2"] = {"c": c, "integral": I, "P_gt_1": 1 - c * Fraction(1, 3), "median": med,
             "F_median": float(c) * med**3 / 3}
chk("z2_c", c == Fraction(3, 8) and abs(I - 1) < 1e-12)
chk("z2_P", out["z2"]["P_gt_1"] == Fraction(7, 8))
chk("z2_med", abs(out["z2"]["F_median"] - 0.5) < 1e-12)

# ---------- З3 --------------------------------------------------------------------------
X = R.exponential(2.0, n_mc)
out["z3"] = {"P_gt_3": math.exp(-1.5), "q90": 2 * math.log(10),
             "check_gt_3": mc_check(int((X > 3).sum()), n_mc, math.exp(-1.5)),
             "check_q90": mc_check(int((X <= 2 * math.log(10)).sum()), n_mc, 0.9),
             "check_memoryless": mc_check(int((X > 5).sum()), int((X > 2).sum()), math.exp(-1.5))}
chk("z3_q", abs(stats.expon(scale=2).ppf(0.9) - 2 * math.log(10)) < 1e-12)

# ---------- З4 --------------------------------------------------------------------------


def FY(y):
    if y <= 0:
        return 0.0
    if y <= 1:
        return 2 * math.sqrt(y) / 3
    if y <= 4:
        return (math.sqrt(y) + 1) / 3
    return 1.0


def fY(y):
    if 0 < y < 1:
        return 1 / (3 * math.sqrt(y))
    if 1 < y < 4:
        return 1 / (6 * math.sqrt(y))
    return 0.0


Xu = R.uniform(-1, 2, n_mc)
Y = Xu**2
for y in np.linspace(0.05, 3.95, 79):
    if abs(y - 1) < 1e-9:
        continue
    h = 1e-6
    chk("z4_deriv", abs((FY(y + h) - FY(y - h)) / (2 * h) - fY(y)) < 1e-6 * max(1, fY(y)))
I4 = integrate.quad(fY, 0, 1)[0] + integrate.quad(fY, 1, 4)[0]
chk("z4_integral", abs(I4 - 1) < 1e-9)
out["z4"] = {"P_le_quarter": FY(0.25), "P_le_2": FY(2.0), "f_quarter": fY(0.25), "f_2": fY(2.0),
             "integral": I4,
             "check_le_quarter": mc_check(int((Y <= 0.25).sum()), n_mc, FY(0.25)),
             "check_le_2": mc_check(int((Y <= 2).sum()), n_mc, FY(2.0))}

# ---------- З5 --------------------------------------------------------------------------
L = R.exponential(1000.0, n_mc)
Yd = np.maximum(L - 500, 0)
med5 = 1000 * math.log(2) - 500
out["z5"] = {"P_zero": 1 - math.exp(-0.5), "P_gt_1000": math.exp(-1.5), "median": med5,
             "check_zero": mc_check(int((Yd == 0).sum()), n_mc, 1 - math.exp(-0.5)),
             "check_gt_1000": mc_check(int((Yd > 1000).sum()), n_mc, math.exp(-1.5)),
             "check_le_median": mc_check(int((Yd <= med5).sum()), n_mc, 0.5),
             "sample_median": float(np.median(Yd))}

# ---------- К1 --------------------------------------------------------------------------
cands = {
    "a": lambda x: np.where(x < 0, 0.0, 1 - np.exp(-np.maximum(x, 0))),
    "b": lambda x: np.exp(-np.exp(np.minimum(-x, 700))),   # min — без переполнения exp
    "c": lambda x: x**2 / (1 + x**2),
    "d": lambda x: np.full_like(x, 0.5),
    "e": lambda x: np.where(x < 0, 0.0, np.where(x < 1, (x + 1) / 2, 1.0)),
}
grid = np.linspace(-50, 50, 200001)
k1 = {}
for k, f in cands.items():
    v = f(grid)
    mono = bool(np.all(np.diff(v) >= -1e-15))
    lim_lo = float(f(np.array([-1e6]))[0])
    lim_hi = float(f(np.array([1e6]))[0])
    # непрерывность справа в точках возможных разрывов 0 и 1
    rc = all(abs(float(f(np.array([p + 1e-12]))[0]) - float(f(np.array([p]))[0])) < 1e-9 for p in (0.0, 1.0))
    k1[k] = {"monotone": mono, "lim_minus_inf": lim_lo, "lim_plus_inf": lim_hi, "right_cont": rc,
             "is_cdf": mono and abs(lim_lo) < 1e-6 and abs(lim_hi - 1) < 1e-6 and rc}
out["k1"] = k1
chk("k1", [k1[k]["is_cdf"] for k in "abcde"] == [True, True, False, False, True])
out["k1"]["e_atom_at_0"] = float(cands["e"](np.array([0.0]))[0])

# ---------- К5 --------------------------------------------------------------------------
p = 0.3
Ub = R.random(n_mc)
Xb = (Ub > 1 - p).astype(int)            # Q(u) = 0 при u ≤ 1−p, 1 при u > 1−p
out["k5"] = {"p": p, "threshold": 1 - p, "check": mc_check(int(Xb.sum()), n_mc, p)}

# ---------- П1 --------------------------------------------------------------------------
worst = -1.0
for d in (stats.poisson(3), stats.binom(10, 0.3), stats.geom(1 / 6), stats.poisson(0.5)):
    ks = np.arange(0, 200)
    Fk = d.cdf(ks)
    pk = d.pmf(ks)
    for u in np.linspace(0.001, 0.999, 999):
        prob = pk[Fk <= u].sum()          # P(F(X) ≤ u)
        chk("p1_le_u", prob <= u + 1e-12)
        worst = max(worst, prob - u)
out["p1"] = {"max_P_minus_u": worst}

# ---------- П2 --------------------------------------------------------------------------


def cantor_exact(x: Fraction) -> Fraction:
    if x == 1:
        return Fraction(1)
    seen, bits = {}, []
    state = x
    while state not in seen:
        seen[state] = len(bits)
        t = state * 3
        d = t.numerator // t.denominator
        state = t - d
        if d == 1:
            return sum(Fraction(b, 2 ** (j + 1)) for j, b in enumerate(bits)) + Fraction(1, 2 ** (len(bits) + 1))
        bits.append(d // 2)
    i0 = seen[state]
    pp = len(bits) - i0
    pre = sum(Fraction(b, 2 ** (j + 1)) for j, b in enumerate(bits[:i0]))
    per = sum(Fraction(b, 2 ** (j + 1)) for j, b in enumerate(bits[i0:]))
    return pre + Fraction(1, 2 ** i0) * per / (1 - Fraction(1, 2 ** pp))


for m in range(1, 9):
    for a in range(0, 2**m + 1):
        u = Fraction(a, 2**m)
        # Q_C(u): двоичные цифры u (конечное разложение) → троичные цифры 0/2
        q = sum(Fraction(2 * ((a >> (m - 1 - j)) & 1), 3 ** (j + 1)) for j in range(m)) if a < 2**m else Fraction(1)
        chk("p2_F_of_Q", cantor_exact(q) == u)
out["p2"] = {"n_dyadic": checked["p2_F_of_Q"]}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out["z5"], out["z4"]["P_le_2"], out["k1"])
save("problems", out)
