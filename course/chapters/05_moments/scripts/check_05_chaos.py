"""check_05_chaos.py — моменты инвариантной меры и показатель Ляпунова как ожидание.

Логистическое отображение f(x) = 4x(1 − x), инвариантная плотность
ρ(x) = 1/(π√(x(1−x))) (гл. 4, Утв. 4.12).
1) E X^k = C(2k, k)/4^k (Утв. 5.11) — точно (Fraction) против квадратуры
   (в переменной θ, где интеграл гладкий) и scipy.stats.arcsine.moment, k = 1 … 8.
   Центральные моменты: μ₂ = 1/8, μ₃ = 0, μ₄ = 3/128; эксцесс −3/2.
2) Орбита длины 10^7 (x₀ = 0.1234, прогрев 1000): средние по времени x^k.
   Стандартная ошибка — по 100 батчам (точки орбиты зависимы).
3) Показатель Ляпунова λ = E ln|f′(X)| = E ln|4 − 8X| = ln 2:
   квадратура, ансамбль 10^6 независимых точек X = sin²(πΘ/2) (честный CI)
   и среднее по орбите (бегущее среднее сохраняется для рисунка).
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, stats

from common import DATA, rng, save

R = rng(6)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) точные моменты ---------------------------------------------------------
mom = {}
for k in range(1, 9):
    exact = Fr(math.comb(2 * k, k), 4**k)
    quad = integrate.quad(lambda t: math.sin(math.pi * t / 2) ** (2 * k), 0, 1)[0]
    sc = float(stats.arcsine.moment(k))
    mom[str(k)] = {"exact": exact, "quad": quad, "scipy": sc}
    chk("arcsine_moment", abs(quad - float(exact)) < 1e-13 and abs(sc - float(exact)) < 1e-12)
mu = lambda j: integrate.quad(lambda t: (math.sin(math.pi * t / 2) ** 2 - 0.5) ** j, 0, 1)[0]
central = {"mu2": mu(2), "mu3": mu(3), "mu4": mu(4)}
chk("central", abs(central["mu2"] - 1 / 8) < 1e-14 and abs(central["mu3"]) < 1e-14
    and abs(central["mu4"] - 3 / 128) < 1e-14)
# μ₄ из сырых моментов точно
m1, m2, m3, m4 = (Fr(math.comb(2 * k, k), 4**k) for k in (1, 2, 3, 4))
mu4_exact = m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4
chk("mu4_exact", mu4_exact == Fr(3, 128))
out["moments"] = mom
out["central"] = {**central, "mu4_exact": mu4_exact, "excess": mu4_exact / Fr(1, 64) - 3}
# x_n и x_{n+1} = 4x_n(1 − x_n) некоррелированы: E[X·f(X)] = 4(m₂ − m₃), E f(X) = 4(m₁ − m₂)
Ef = 4 * (m1 - m2)
cov_x_fx = 4 * (m2 - m3) - m1 * Ef
chk("cov_x_fx", Ef == m1 and cov_x_fx == 0)
out["cov_x_fx"] = {"E_fX": Ef, "E_X_fX": 4 * (m2 - m3), "cov": cov_x_fx}

# ---------- 2) орбита ---------------------------------------------------------------------
N = 10**7
x = 0.1234
for _ in range(1000):
    x = 4 * x * (1 - x)
orb = np.empty(N)
for i in range(N):
    x = 4 * x * (1 - x)
    orb[i] = x
time_avg = {}
for k in range(1, 7):
    v = orb**k
    bm = v.reshape(100, -1).mean(axis=1)
    se = float(bm.std(ddof=1) / 10)
    ex = float(mom[str(k)]["exact"])
    time_avg[str(k)] = {"avg": float(v.mean()), "exact": ex, "se_batch": se, "z": (float(v.mean()) - ex) / se}
out["orbit"] = {"N": N, "x0": 0.1234, "time_avg": time_avg,
                "var": float(orb.var()), "mu3": float(((orb - orb.mean()) ** 3).mean()),
                "excess": float(stats.kurtosis(orb))}

# ---------- 3) Ляпунов ----------------------------------------------------------------
lam_quad = integrate.quad(lambda t: math.log(abs(4 * math.cos(math.pi * t))), 0, 1, points=[0.5], limit=200)[0]
chk("lyap_quad", abs(lam_quad - math.log(2)) < 1e-10)
th = R.random(10**6)
xe = np.sin(np.pi * th / 2) ** 2
le = np.log(np.abs(4 - 8 * xe))
lo = np.log(np.abs(4 - 8 * orb))
bm = lo.reshape(100, -1).mean(axis=1)
idx = np.unique(np.logspace(0, 7, 300).astype(int)) - 1
run = (np.cumsum(lo) / np.arange(1, N + 1))[idx]
np.savez_compressed(f"{DATA}/lyapunov_running.npz", n=idx + 1, run=run)
out["lyapunov"] = {"ln2": math.log(2), "quad": lam_quad,
                   "ensemble_mean": float(le.mean()), "ensemble_se": float(le.std() / 1000),
                   "ensemble_z": float((le.mean() - math.log(2)) / (le.std() / 1000)),
                   "orbit_mean": float(lo.mean()), "orbit_se_batch": float(bm.std(ddof=1) / 10),
                   "orbit_z": float((lo.mean() - math.log(2)) / (bm.std(ddof=1) / 10)),
                   "var_ln_deriv": float(le.var()), "var_ln_deriv_exact": math.pi**2 / 12}
# Телескопирование: |f′(x_n)| = 2 sin(πθ_{n+1}) / sin(πθ_n), sin(πθ) = 2√(x(1−x)), поэтому
# Σ_{n<N} ln|f′(x_n)| = N ln 2 + g(x_N) − g(x_0), g(x) = ½ ln(x(1 − x)): ошибка среднего ~ 1/N.
g = lambda z: 0.5 * math.log(z * (1 - z))
xN = 4 * orb[-1] * (1 - orb[-1])
pred_dev = (g(xN) - g(orb[0])) / N
act_dev = float(lo.mean()) - math.log(2)
out["lyapunov"]["telescoping"] = {"predicted_dev": pred_dev, "actual_dev": act_dev,
                                  "abs_diff": abs(pred_dev - act_dev)}
# допуск относительный: округления в каждом из 10^7 слагаемых и в самой орбите
# (x_{n+1} — округлённое 4x_n(1 − x_n)) накапливаются в сумме
out["lyapunov"]["telescoping"]["rel_diff"] = abs(pred_dev - act_dev) / abs(pred_dev)
chk("telescoping_orbit", abs(pred_dev - act_dev) < 1e-2 * abs(pred_dev))
for xi in R.random(1000):
    xi1 = 4 * xi * (1 - xi)
    chk("telescoping_point", abs(math.log(abs(4 - 8 * xi)) - (math.log(2) + g(xi1) - g(xi))) < 1e-9)
# Var ln|4cos πθ| = Var ln|cos πθ| = π²/12 (классический интеграл) — проверка квадратурой
v_quad = integrate.quad(lambda t: (math.log(abs(math.cos(math.pi * t))) + math.log(2)) ** 2, 0, 1,
                        points=[0.5], limit=200)[0]
out["lyapunov"]["var_quad"] = v_quad
chk("lyap_var", abs(v_quad - math.pi**2 / 12) < 1e-8)
out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out["orbit"], out["lyapunov"], out["central"])
save("chaos", out)
