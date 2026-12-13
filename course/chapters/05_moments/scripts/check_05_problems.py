"""check_05_problems.py — ответы и численные утверждения к задачам раздела 5.8.

З1  равномерное на {1,…,10}: E и Var (перебор, Fraction).
З2  плотность 2x на [0,1]: E X, Var X, E(1/X) против 1/E X (Fraction + quad).
З3  осадки: E, Var за день и за неделю (Fraction).
З4  франшиза Y = max(L − 500, 0), L ~ Exp(среднее 1000): E Y, Var Y (формула + quad + MC).
З5  сборщик купонов для кости: E и Var числа бросков до появления всех граней
    (Fraction + MC).
К3  трёхточечное распределение P(±1) = 1/6, P(0) = 2/3: γ₁ = γ₂ = 0 (Fraction).
К5  треугольное распределение — «островершинное», но эксцесс −0.6 (scipy + quad).
П3  пример Хейди: ∫ x^k f(x) sin(2π ln x) dx = 0 при k = 0 … 6 для логнормальной f.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, stats

from common import rng, save

R = rng(9)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


n_mc = 10**6

# З1
xs = range(1, 11)
E1 = Fr(sum(xs), 10)
V1 = Fr(sum(x * x for x in xs), 10) - E1**2
chk("z1", E1 == Fr(11, 2) and V1 == Fr(99, 12))
out["z1"] = {"E": E1, "Var": V1}

# З2: моменты x^k с плотностью 2x: E X^k = 2/(k + 2)
EX = Fr(2, 3)
EX2 = Fr(2, 4)
Einv = integrate.quad(lambda x: 2.0, 0, 1)[0]            # ∫ (1/x)·2x dx = 2
out["z2"] = {"E": EX, "Var": EX2 - EX**2, "E_inv": Einv, "inv_E": 1 / EX}
chk("z2", EX2 - EX**2 == Fr(1, 18) and abs(Einv - 2) < 1e-14)

# З3
mean_day, var_day = Fr(8, 5), Fr(256, 25)
out["z3"] = {"E_day": mean_day, "Var_day": var_day, "sd_day": math.sqrt(var_day),
             "E_week": 7 * mean_day, "Var_week": 7 * var_day, "sd_week": math.sqrt(7 * var_day)}

# З4
EY = 1000 * math.exp(-0.5)
EY2 = 2 * 10**6 * math.exp(-0.5)
VY = EY2 - EY**2
q1 = integrate.quad(lambda l: (l - 500) * math.exp(-l / 1000) / 1000, 500, np.inf)[0]
q2 = integrate.quad(lambda l: (l - 500) ** 2 * math.exp(-l / 1000) / 1000, 500, np.inf)[0]
chk("z4_quad", abs(q1 - EY) < 1e-6 and abs(q2 - EY2) < 1e-2)
L = R.exponential(1000.0, n_mc)
Yd = np.maximum(L - 500, 0)
out["z4"] = {"E": EY, "Var": VY, "sd": math.sqrt(VY), "mc_mean": float(Yd.mean()),
             "mc_mean_se": float(Yd.std() / 1000), "mc_sd": float(Yd.std())}

# З5: T = Σ_{i=1}^{6} G_i, G_i ~ Geom((7 − i)/6) независимы
E5 = sum(Fr(6, 6 - j) for j in range(6))
V5 = sum((1 - Fr(6 - j, 6)) / Fr(6 - j, 6) ** 2 for j in range(6))
chk("z5", E5 == Fr(147, 10) and V5 == Fr(3899, 100))
counts = np.empty(200000)
for t in range(counts.size):
    seen, k = 0, 0
    while seen != 63:
        seen |= 1 << int(R.integers(0, 6))
        k += 1
    counts[t] = k
out["z5"] = {"E": E5, "Var": V5, "sd": math.sqrt(V5), "mc_mean": float(counts.mean()),
             "mc_mean_se": float(counts.std() / math.sqrt(counts.size)), "mc_var": float(counts.var())}

# К3
pmf = {-1: Fr(1, 6), 0: Fr(2, 3), 1: Fr(1, 6)}   # β₂ = 1/P(X ≠ 0) = 3
m2 = sum(x * x * p for x, p in pmf.items())
m3 = sum(x**3 * p for x, p in pmf.items())
m4 = sum(x**4 * p for x, p in pmf.items())
out["k3"] = {"var": m2, "mu3": m3, "excess": m4 / m2**2 - 3}
chk("k3", m3 == 0 and m4 / m2**2 - 3 == 0)

# К5
tri = stats.triang(0.5)
ex_tri = float(tri.stats(moments="k"))
m = 0.5
v = integrate.quad(lambda x: (x - m) ** 2 * tri.pdf(x), 0, 1, points=[0.5])[0]
k4 = integrate.quad(lambda x: (x - m) ** 4 * tri.pdf(x), 0, 1, points=[0.5])[0]
out["k5"] = {"excess_scipy": ex_tri, "excess_quad": k4 / v**2 - 3, "pdf_peak": float(tri.pdf(0.5))}
chk("k5", abs(ex_tri + 0.6) < 1e-12 and abs(k4 / v**2 - 3 + 0.6) < 1e-10)

# П3
heyde = []
for k in range(0, 7):
    # x = e^u: ∫ x^k f(x) sin(2π ln x) dx = ∫ e^{ku} φ(u) sin(2πu) du = e^{k²/2} ∫ φ(u − k) sin(2πu) du;
    # последний интеграл (по [k − 12, k + 12]) считается без потери точности
    rel = integrate.quad(lambda u: stats.norm.pdf(u - k) * math.sin(2 * math.pi * u), k - 12, k + 12,
                         limit=400)[0]
    heyde.append(rel)
    chk("heyde", abs(rel) < 1e-10)
out["p3"] = {"relative_integrals": heyde}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out)
save("problems", out)
