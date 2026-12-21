"""check_08_rates.py — скорость сходимости в ЦПТ (раздел «Насколько быстро»).

  * Берри–Эссеен для Бернулли(p): точное D_n = sup|F_n − Φ| (биномиальная CDF в атомах, слева и справа)
    на сетке p ∈ [0.005, 0.5], n ≤ 300 и n ∈ {500, 1000, 2000, 5000}; отношение D_n √n σ³/ρ сравнивается
    с константами C = 0.4748 (верхняя, Шевцова 2011) и C_E = (√10 + 3)/(6√(2π)) (нижняя, Эссеен 1956);
  * Exp(1): точное D_n по CDF Gamma(n); поправки Эджворта 1-го и 2-го порядка; √n D_n, n D¹_n, n^{3/2} D²_n;
  * U(0,1): D_n точно (Fraction, формула Ирвина–Холла) при n ≤ 20 и по формуле обращения
    Гиль-Пелаэса при n ≥ 20 (сверка двух методов при n = 20); n D_n → |γ2|/24 · sup|(x³−3x)φ(x)|;
  * сводная таблица Берри–Эссеена для пяти распределений.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, special, stats

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


C_SHEV = 0.4748
C_ESS = (math.sqrt(10) + 3) / (6 * math.sqrt(2 * math.pi))
out["C_upper"] = C_SHEV
out["C_esseen"] = C_ESS
phi = stats.norm.pdf
Phi = special.ndtr


# ---------- Бернулли: точное D_n --------------------------------------------------------------------
def D_binom(n, p):
    q = 1 - p
    k = np.arange(n + 1)
    x = (k - n * p) / math.sqrt(n * p * q)
    F = stats.binom.cdf(k, n, p)
    Fm = F - stats.binom.pmf(k, n, p)
    G = Phi(x)
    return float(max(np.abs(F - G).max(), np.abs(Fm - G).max()))


def rho_over_s3(p):
    q = 1 - p
    return (p * p + q * q) / math.sqrt(p * q)


ps = np.round(np.arange(0.005, 0.5001, 0.005), 3)
ns = list(range(1, 301)) + [500, 1000, 2000, 5000]
best = (0, None, None)
best_large = (0, None, None)
for p in ps:
    r = rho_over_s3(p)
    for n in ns:
        ratio = D_binom(n, p) * math.sqrt(n) / r
        chk("berry_esseen_bern", ratio <= C_SHEV)
        if ratio > best[0]:
            best = (ratio, float(p), n)
        if n >= 1000 and ratio > best_large[0]:
            best_large = (ratio, float(p), n)
out["bern_grid"] = {"n_p": len(ps), "n_n": len(ns), "max_ratio": best[0], "argmax_p": best[1], "argmax_n": best[2],
                    "max_ratio_n_ge_1000": best_large[0], "argmax_p_large": best_large[1],
                    "argmax_n_large": best_large[2], "n_pairs": len(ps) * len(ns)}
# точка Эссеена p* = (4 − √10)/2 (≈ 0.4189), отношение при больших n
p_star = (4 - math.sqrt(10)) / 2
out["esseen_point"] = {"p": p_star, "rows": [{"n": n, "ratio": D_binom(n, p_star) * math.sqrt(n) / rho_over_s3(p_star)}
                                             for n in (10, 100, 1000, 10**4, 10**5)]}
print(out["bern_grid"], out["esseen_point"])

# ---------- Exp(1): точное D_n и поправки Эджворта ------------------------------------------------------
G1, G2 = 2.0, 6.0


def edge1(x, n):
    return Phi(x) - G1 / (6 * math.sqrt(n)) * (x * x - 1) * phi(x)


def edge2(x, n):
    he3 = x**3 - 3 * x
    he5 = x**5 - 10 * x**3 + 15 * x
    return edge1(x, n) - (G2 / (24 * n) * he3 + G1**2 / (72 * n) * he5) * phi(x)


def Fexp(x, n):
    return stats.gamma.cdf(n + x * math.sqrt(n), n)


def sup_abs(fun, lo=-8, hi=12):
    xs = np.linspace(lo, hi, 40001)
    v = np.abs(fun(xs))
    i = int(v.argmax())
    a, b = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    r = optimize.minimize_scalar(lambda x: -abs(fun(np.array([x]))[0]), bounds=(a, b), method="bounded",
                                 options={"xatol": 1e-12})
    return float(max(v[i], -r.fun)), float(r.x)


exp_rows = []
for n in (1, 2, 5, 10, 30, 100, 300, 1000, 10**4, 10**5):
    lo = -math.sqrt(n)            # носитель: S ≥ 0 ⇔ x ≥ −√n
    D0, x0 = sup_abs(lambda x: Fexp(x, n) - Phi(x), lo=max(lo, -8))
    D0b, _ = sup_abs(lambda x: Fexp(x, n) - Phi(x), lo=-8)     # на x < −√n F_n = 0
    D0 = max(D0, D0b)
    D1, _ = sup_abs(lambda x: Fexp(x, n) - edge1(x, n), lo=-8)
    D2, _ = sup_abs(lambda x: Fexp(x, n) - edge2(x, n), lo=-8)
    exp_rows.append({"n": n, "D": D0, "sqrt_n_D": D0 * math.sqrt(n), "D1": D1, "n_D1": D1 * n,
                     "D2": D2, "n32_D2": D2 * n**1.5, "x_at_max": x0})
    chk("berry_esseen_exp", D0 * math.sqrt(n) <= C_SHEV * (12 / math.e - 2))
out["exp"] = exp_rows
out["exp_limit_sqrtnD"] = G1 / (6 * math.sqrt(2 * math.pi))     # sup|(x²−1)φ| = φ(0)
out["exp_rho"] = 12 / math.e - 2
chk("exp_rate", abs(exp_rows[-1]["sqrt_n_D"] - out["exp_limit_sqrtnD"]) < 0.002)
for r in exp_rows:
    print(r)

# ---------- U(0,1): точно (Fraction) и Гиль-Пелаэс --------------------------------------------------------
def ih_cdf(s, k):
    """CDF суммы k равномерных в рациональной точке s (Ирвин–Холл), точно."""
    if s <= 0:
        return Fr(0)
    if s >= k:
        return Fr(1)
    tot = Fr(0)
    for j in range(int(s) + 1):
        tot += (-1) ** j * math.comb(k, j) * (s - j) ** k
    return tot / math.factorial(k)


def unif_char(t, n):
    a = math.sqrt(3) * t / math.sqrt(n)
    return np.where(np.abs(a) < 1e-12, 1.0, np.sin(a) / np.where(a == 0, 1, a)) ** n


def F_gp(x, n):
    """Гиль-Пелаэс: F(x) = 1/2 + (1/π) ∫_0^∞ sin(tx) φ_n(t)/t dt (φ_n чётная, вещественная)."""
    T = 12 * math.sqrt(max(1.0, 30.0 / n)) + 40
    val, _ = integrate.quad(lambda t: math.sin(t * x) * float(unif_char(t, n)) / t if t > 0 else x, 0, T,
                            limit=4000, epsabs=1e-14, epsrel=1e-12)
    return 0.5 + val / math.pi


def Edge_u(x, n):
    return Phi(x) - (-1.2) / (24 * n) * (x**3 - 3 * x) * phi(x)


unif_rows = []
for n in (1, 2, 3, 5, 10, 20):
    sd = math.sqrt(Fr(n, 12)) if False else math.sqrt(n / 12)
    grid = [Fr(i, 100) for i in range(0, 100 * n + 1)]
    best0 = best1 = (0.0, None)
    for s in grid:
        Fv = float(ih_cdf(s, n))
        x = (float(s) - n / 2) / sd
        d0, d1 = abs(Fv - Phi(x)), abs(Fv - Edge_u(x, n))
        if d0 > best0[0]:
            best0 = (d0, s)
        if d1 > best1[0]:
            best1 = (d1, s)
    # уточнение около максимума на сетке 1/10000
    def refine(best, fn):
        s0 = best[1]
        b = best[0]
        for i in range(-100, 101):
            s = s0 + Fr(i, 10000)
            if 0 <= s <= n:
                x = (float(s) - n / 2) / sd
                b = max(b, abs(float(ih_cdf(s, n)) - fn(x)))
        return b
    D0 = refine(best0, Phi)
    D1 = refine(best1, lambda x: Edge_u(x, n))
    unif_rows.append({"n": n, "D": D0, "n_D": D0 * n, "sqrt_n_D": D0 * math.sqrt(n), "D_edge": D1,
                      "n2_D_edge": D1 * n * n, "method": "exact"})
    chk("berry_esseen_unif", D0 * math.sqrt(n) <= C_SHEV * 3 * math.sqrt(3) / 4)
# сверка методов при n = 20 в нескольких точках
n = 20
sd = math.sqrt(n / 12)
gp_err = 0.0
for s in (Fr(7), Fr(19, 2), Fr(10), Fr(23, 2), Fr(27, 2)):
    x = (float(s) - n / 2) / sd
    gp_err = max(gp_err, abs(F_gp(x, n) - float(ih_cdf(s, n))))
chk("gil_pelaez_vs_exact", gp_err < 1e-9)
out["gp_vs_exact_max_err"] = gp_err
for n in (50, 100, 1000):
    xs = np.linspace(-4, 4, 801)
    d0 = np.array([abs(F_gp(x, n) - Phi(x)) for x in xs])
    i = int(d0.argmax())
    r = optimize.minimize_scalar(lambda x: -abs(F_gp(x, n) - Phi(x)), bounds=(xs[max(i - 1, 0)], xs[min(i + 1, 800)]),
                                 method="bounded", options={"xatol": 1e-10})
    D0 = max(float(d0[i]), -r.fun)
    d1 = np.array([abs(F_gp(x, n) - Edge_u(x, n)) for x in xs])
    unif_rows.append({"n": n, "D": D0, "n_D": D0 * n, "sqrt_n_D": D0 * math.sqrt(n), "D_edge": float(d1.max()),
                      "n2_D_edge": float(d1.max()) * n * n, "method": "gil-pelaez"})
    chk("berry_esseen_unif", D0 * math.sqrt(n) <= C_SHEV * 3 * math.sqrt(3) / 4)
out["unif"] = unif_rows
xs = np.linspace(0, 5, 500001)
he3max = float(np.abs((xs**3 - 3 * xs) * phi(xs)).max())
out["unif_limit_nD"] = 1.2 / 24 * he3max
out["he3_phi_max"] = he3max
for r in unif_rows:
    print(r)

# ---------- сводка Берри–Эссеена --------------------------------------------------------------------------
summ = []
for name, p in (("Bern(0.5)", 0.5), ("Bern(0.1)", 0.1), ("Bern(0.01)", 0.01)):
    r = rho_over_s3(p)
    row = {"name": name, "gamma1": (1 - 2 * p) / math.sqrt(p * (1 - p)), "rho": r, "bound": C_SHEV * r}
    for n in (10, 100, 1000):
        row[f"sqrtnD_{n}"] = D_binom(n, p) * math.sqrt(n)
    summ.append(row)
e = {r["n"]: r for r in exp_rows}
summ.append({"name": "Exp(1)", "gamma1": 2.0, "rho": 12 / math.e - 2, "bound": C_SHEV * (12 / math.e - 2),
             **{f"sqrtnD_{n}": e[n]["sqrt_n_D"] for n in (10, 100, 1000)}})
u = {r["n"]: r for r in unif_rows}
summ.append({"name": "U(0,1)", "gamma1": 0.0, "rho": 3 * math.sqrt(3) / 4, "bound": C_SHEV * 3 * math.sqrt(3) / 4,
             **{f"sqrtnD_{n}": u[n]["sqrt_n_D"] for n in (10, 100, 1000)}})
out["be_summary"] = summ
out["bern_half_limit"] = 1 / math.sqrt(2 * math.pi)     # √n D_n → половина центрального скачка·√n
for r in summ:
    print(r)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
save("rates", out)
