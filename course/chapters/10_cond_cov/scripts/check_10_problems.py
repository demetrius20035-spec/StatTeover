"""check_10_problems.py — ответы к вычислительным задачам 10.8.

З1  (X, Y) равномерно в треугольнике 0 < y < x < 1: E[Y|X], Var(Y|X), Cov, ρ, η² — точно (Fraction).
З2  Составная пуассоновская сумма: N ~ Pois(10) клиентов, чек ~ Exp(среднее 50): E T, Var T (полная
    дисперсия) — точно и MC.
З3  Рост отца и сына: двумерная нормаль (175, 175, 7, 7, ρ = 0.5): E[сын | отец = 190], P(сын > 190 | отец = 190).
З4  Частная корреляция при ρ_XY = 0.5, ρ_XZ = ρ_YZ = 0.7.
З5  P(|r| > 0.3) при n = 50: независимые шумы (точно, t-распределение) против независимых блужданий (MC).
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import rng, save

R = rng(6)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# З1: E[X^a Y^b] = 2/((b+1)(a+b+2)) при плотности 2 на треугольнике
def m(a, b):
    return Fr(2, (b + 1) * (a + b + 2))


EX, EY, EX2, EY2, EXY = m(1, 0), m(0, 1), m(2, 0), m(0, 2), m(1, 1)
VX, VY, C = EX2 - EX**2, EY2 - EY**2, EXY - EX * EY
EVar = EX2 / 12                                                     # Var(Y|X) = X²/12
VarE = VX / 4                                                       # Var(X/2)
chk("Z1_total_variance", EVar + VarE == VY)
out["Z1"] = {"EX": EX, "EY": EY, "VarX": VX, "VarY": VY, "Cov": C, "rho": C / VX,                                                 # VX = VY (проверено ниже)
             "rho2": C * C / (VX * VY), "eta2": VarE / VY, "E_cond_var": EVar}
chk("Z1_rho_half", out["Z1"]["rho2"] == Fr(1, 4) and VX == VY)

# З2
lam, mean = 10, 50
ET, VT = lam * mean, lam * 2 * mean**2
M = 100_000
Ns = R.poisson(lam, M)
T = np.array([R.exponential(mean, k).sum() for k in Ns])
out["Z2"] = {"ET": ET, "VarT": VT, "sdT": math.sqrt(VT), "E_part": lam * mean**2, "V_part": lam * mean**2,
             "mc_mean": float(T.mean()), "mc_mean_se": float(T.std(ddof=1) / math.sqrt(M)), "mean": ET,
             "var_mc": float(T.var(ddof=1)), "P_zero": math.exp(-lam)}

# З3
mu, sd, rho = 175.0, 7.0, 0.5
cm = mu + rho * (190 - mu)
csd = sd * math.sqrt(1 - rho**2)
out["Z3"] = {"cond_mean": cm, "cond_sd": csd, "P_above": float(stats.norm.sf((190 - cm) / csd)),
             "P_above_uncond": float(stats.norm.sf((190 - mu) / sd))}

# З4
r12, r13, r23 = 0.5, 0.7, 0.7
out["Z4"] = {"partial": (r12 - r13 * r23) / math.sqrt((1 - r13**2) * (1 - r23**2))}

# З5
n, a = 50, 0.3
p_iid = float(2 * stats.t.sf(a * math.sqrt(n - 2) / math.sqrt(1 - a**2), n - 2))
Mw = 20_000
u = np.cumsum(R.standard_normal((Mw, n)), axis=1)
v = np.cumsum(R.standard_normal((Mw, n)), axis=1)
u -= u.mean(axis=1, keepdims=True)
v -= v.mean(axis=1, keepdims=True)
r = (u * v).sum(axis=1) / np.sqrt((u * u).sum(axis=1) * (v * v).sum(axis=1))
p_rw = float((np.abs(r) > a).mean())
out["Z5"] = {"n": n, "P_iid": p_iid, "P_rw": p_rw, "se_rw": math.sqrt(p_rw * (1 - p_rw) / Mw)}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for k in ("Z1", "Z2", "Z3", "Z4", "Z5"):
    print(k, out[k])
print(viol)
save("problems", out)
