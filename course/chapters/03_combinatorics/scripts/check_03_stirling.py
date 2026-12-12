"""check_03_stirling.py — рост факториалов и биномиальных коэффициентов.

Все сравнения — в точной целочисленной арифметике или в Decimal с 60 знаками
(погрешность float здесь сравнима с проверяемыми зазорами).
1) d_n = ln n! − (n+½) ln n + n (n = 1..1000):
   d_n убывает, d_n − 1/(12n) возрастает, 0 < d_n − ln√(2π) < 1/(12n)
   и d_n − ln√(2π) > 1/(12n+1) (Th. 3.10: √(2πn)(n/e)^n e^{1/(12n+1)} < n! < √(2πn)(n/e)^n e^{1/(12n)}).
2) Элементарные границы e(n/e)^n ≤ n! ≤ e·n·(n/e)^n (Лемма 3.2).
3) Произведение Уоллиса W_m = ∏_{k≤m} (2k)²/((2k−1)(2k+1)) → π/2.
4) Центральный биномиальный коэффициент:
   4^n/(2√n) ≤ C(2n,n) ≤ 4^n/√(3n+1) (Утв. 3.11), точно для n = 1..2000;
   C(2n,n)·√(πn)/4^n → 1.
5) Энтропийные границы 2^{nH(k/n)}/(n+1) ≤ C(n,k) ≤ 2^{nH(k/n)}
   (Утв. 3.12), точно для всех 0 ≤ k ≤ n ≤ 300; там же — проверка, что
   член k — наибольший в разложении (k/n + (n−k)/n)^n.
6) Переполнение float и lgamma.
"""
import math
from decimal import Decimal, getcontext

import numpy as np

from common import DATA, save

getcontext().prec = 60
out = {"checked": {}, "violations": {}}


def chk(name, cond):
    out["checked"][name] = out["checked"].get(name, 0) + 1
    if not cond:
        out["violations"][name] = out["violations"].get(name, 0) + 1


def dec_pi():
    """π по рецепту из документации модуля decimal (ряд для arcsin)."""
    getcontext().prec += 2
    three = Decimal(3)
    lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    getcontext().prec -= 2
    return +s


PI = dec_pi()
assert abs(float(PI) - math.pi) < 1e-15
LN_SQRT_2PI = (2 * PI).ln() / 2
E = Decimal(1).exp()

# ---------- 1) Стирлинг ----------------------------------------------------
NMAX = 1000
fact = 1
d_prev = None
dm_prev = None
dr_prev = None
rows = []
rel_err = []
for n in range(1, NMAX + 1):
    fact *= n
    lnf = Decimal(fact).ln()
    dn = lnf - (Decimal(n) + Decimal("0.5")) * Decimal(n).ln() + n
    gap = dn - LN_SQRT_2PI
    inv12 = Decimal(1) / (12 * n)
    chk("stirling_gap_positive", gap > 0)
    chk("stirling_gap_below_1_12n", gap < inv12)
    chk("stirling_gap_above_robbins", gap > Decimal(1) / (12 * n + 1))
    if d_prev is not None:
        chk("d_n_decreasing", dn < d_prev)
        chk("d_n_minus_1_12n_increasing", dn - inv12 > dm_prev)
        chk("d_n_minus_1_12n1_decreasing", dn - Decimal(1) / (12 * n + 1) < dr_prev)
    d_prev, dm_prev, dr_prev = dn, dn - inv12, dn - Decimal(1) / (12 * n + 1)
    # элементарные границы: e(n/e)^n <= n! <= e n (n/e)^n  (в логарифмах)
    base = n * Decimal(n).ln() - n
    chk("elementary_lower", lnf >= base + 1)
    chk("elementary_upper", lnf <= base + 1 + Decimal(n).ln())
    stirling_ln = LN_SQRT_2PI + (Decimal(n) + Decimal("0.5")) * Decimal(n).ln() - n
    rel = float((lnf - stirling_ln).exp() - 1)     # n!/Stirling − 1 > 0
    if n <= 100:
        rel_err.append(rel)
    if n in (1, 2, 5, 10, 20, 50, 100, 1000):
        st = stirling_ln.exp()
        rows.append({
            "n": n,
            "fact_sci": f"{Decimal(fact):.6E}" if n > 20 else str(fact),
            "stirling_sci": f"{st:.6E}" if n > 20 else f"{float(st):.4f}",
            "ratio_minus_1": rel,
            "bound_e_1_12n_minus_1": float(inv12.exp() - 1),
            "one_over_12n": float(inv12),
            "gap": float(gap),
        })
out["stirling_rows"] = rows
np.savez(f"{DATA}/stirling.npz", n=np.arange(1, 101), rel_err=np.array(rel_err))

# ---------- 3) Уоллис -------------------------------------------------------------
w = 1.0
wallis = {}
for k in range(1, 10**5 + 1):
    w *= (2 * k) ** 2 / ((2 * k - 1) * (2 * k + 1))
    if k in (1, 10, 100, 1000, 10**4, 10**5):
        wallis[str(k)] = {"W": w, "two_W": 2 * w, "rel_err_vs_pi": 2 * w / math.pi - 1}
out["wallis"] = wallis

# ---------- 4) центральный биномиальный коэффициент ------------------------
cb_rows = []
for n in range(1, 2001):
    c = math.comb(2 * n, n)
    # 4^n/(2√n) <= c  <=>  4 n c^2 >= 16^n ;  c <= 4^n/√(3n+1)  <=>  (3n+1) c^2 <= 16^n
    chk("central_lower", 4 * n * c * c >= 16 ** n)
    chk("central_upper", (3 * n + 1) * c * c <= 16 ** n)
    if n in (1, 2, 5, 10, 50, 100, 1000):
        ratio = Decimal(c) * (PI * n).sqrt() / Decimal(4) ** n
        cb_rows.append({"n": n, "C": c if n <= 10 else None, "P_return": float(Decimal(c) / Decimal(4) ** n),
                        "asym": float(1 / (PI * n).sqrt()), "ratio_to_asym": float(ratio),
                        "lower": 1 / (2 * math.sqrt(n)), "upper": 1 / math.sqrt(3 * n + 1)})
out["central_binomial"] = cb_rows


# ---------- 5) энтропийные границы ------------------------------------------
def pw(a, b):          # a^b с соглашением 0^0 = 1
    return 1 if b == 0 else a ** b


for n in range(1, 301):
    nn = n ** n
    for k in range(0, n + 1):
        c = math.comb(n, k)
        t = pw(k, k) * pw(n - k, n - k)     # 2^{nH(k/n)} = n^n / (k^k (n−k)^{n−k})
        chk("entropy_upper", c * t <= nn)
        chk("entropy_lower", (n + 1) * c * t >= nn)
        if n <= 60:
            # член j разложения (k/n + (n−k)/n)^n пропорционален C(n,j) k^j (n−k)^{n−j}
            terms = [math.comb(n, j) * pw(k, j) * pw(n - k, n - j) for j in range(n + 1)]
            chk("mode_is_k", terms[k] == max(terms))


def H2(p):
    return 0.0 if p in (0, 1) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


ent = {}
for n in (10, 100, 1000):
    ks = np.arange(n + 1)
    ent[str(n)] = np.array([math.log2(math.comb(n, int(k))) / n for k in ks])
np.savez(f"{DATA}/entropy_bound.npz", **{f"n{k}": v for k, v in ent.items()})
out["entropy_examples"] = [
    {"n": n, "k": n // 4, "log2C_over_n": math.log2(math.comb(n, n // 4)) / n, "H": H2(0.25),
     "lower": H2(0.25) - math.log2(n + 1) / n}
    for n in (20, 100, 1000, 10000)
]

# ---------- 6) float и lgamma ----------------------------------------------------
max_rel = 0.0
for n in range(1, 171):
    a = math.lgamma(n + 1)
    b = math.log(math.factorial(n))
    max_rel = max(max_rel, abs(a - b) / max(1.0, b))
out["lgamma_max_rel_err_n_le_170"] = max_rel
out["total_checked"] = sum(out["checked"].values())
out["total_violations"] = sum(out["violations"].values())
print({k: v for k, v in out.items()})
save("stirling", out)
