"""check_10_examples.py — примеры 10.1–10.3: кости, камни в почках (точно) и регрессия к среднему.

Пример 10.1: две кости. X₁, S = X₁ + X₂; максимум M и минимум m: совместные таблицы, условные средние,
  ковариации, корреляции, корреляционные отношения — всё в Fraction.
Пример 10.2: камни в почках (Charig et al., 1986) — парадокс Симпсона в Fraction, стандартизованные доли.
Пример 10.3: регрессия к среднему: тест–ретест с ρ = 0.7, лучшие и худшие 10% (точно через нормальные формулы и
  scipy.multivariate_normal; MC 10⁶).
"""
import math
from fractions import Fraction as Fr
from itertools import product

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(5)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- кости --------------------------------------------------------------------------------------
pairs = list(product(range(1, 7), repeat=2))
w = Fr(1, 36)


def E(f):
    return sum(w * f(a, b) for a, b in pairs)


def moments(f, g):
    ef, eg = E(f), E(g)
    vf = E(lambda a, b: (f(a, b) - ef) ** 2)
    vg = E(lambda a, b: (g(a, b) - eg) ** 2)
    c = E(lambda a, b: (f(a, b) - ef) * (g(a, b) - eg))
    return ef, eg, vf, vg, c


def cond_mean(given, target):
    num, den = {}, {}
    for a, b in pairs:
        k = given(a, b)
        num[k] = num.get(k, 0) + w * target(a, b)
        den[k] = den.get(k, 0) + w
    return {k: num[k] / den[k] for k in sorted(num)}


X1 = lambda a, b: Fr(a)
S = lambda a, b: Fr(a + b)
Mx = lambda a, b: Fr(max(a, b))
Mn = lambda a, b: Fr(min(a, b))
e1, es, v1, vs, c1s = moments(X1, S)
mS = cond_mean(X1, S)
mX = cond_mean(S, X1)
chk("ES_given_X1", all(mS[k] == k + Fr(7, 2) for k in mS))
chk("EX1_given_S", all(mX[k] == Fr(k, 2) for k in mX))
eta_S = E(lambda a, b: (mS[a] - es) ** 2) / vs
dice = {"EX1": e1, "ES": es, "VarX1": v1, "VarS": vs, "Cov": c1s, "rho2": c1s**2 / (v1 * vs), "eta2_S_on_X1": eta_S}
chk("dice_rho2_half", dice["rho2"] == Fr(1, 2))
eM, em, vM, vm, cMm = moments(Mx, Mn)
mM = cond_mean(Mn, Mx)
eta_M = E(lambda a, b: (mM[min(a, b)] - eM) ** 2) / vM
dice.update({"EM": eM, "Em": em, "VarM": vM, "Varm": vm, "CovMm": cMm, "rhoMm": float(cMm / vM),
             "rhoMm_frac": cMm / vM, "eta2_M_on_m": eta_M, "rho2_Mm": cMm**2 / (vM * vm),
             "EM_given_m": {str(k): v for k, v in mM.items()}})
chk("var_M_eq_var_m", vM == vm)
chk("eta_ge_rho", eta_M >= cMm**2 / (vM * vm))
out["dice"] = dice

# ---------- камни в почках ---------------------------------------------------------------------------
kid = {"A": {"small": (81, 87), "large": (192, 263)}, "B": {"small": (234, 270), "large": (55, 80)}}
res = {}
tot_small = kid["A"]["small"][1] + kid["B"]["small"][1]
tot_large = kid["A"]["large"][1] + kid["B"]["large"][1]
N = tot_small + tot_large
for t, d in kid.items():
    s, l = Fr(*d["small"]), Fr(*d["large"])
    tot = Fr(d["small"][0] + d["large"][0], d["small"][1] + d["large"][1])
    std = Fr(tot_small, N) * s + Fr(tot_large, N) * l
    res[t] = {"small": s, "large": l, "total": tot, "standardized": std,
              "share_large": Fr(d["large"][1], d["small"][1] + d["large"][1])}
chk("simpson_reversal", res["A"]["small"] > res["B"]["small"] and res["A"]["large"] > res["B"]["large"]
    and res["A"]["total"] < res["B"]["total"] and res["A"]["standardized"] > res["B"]["standardized"])
out["kidney"] = res
out["kidney_counts"] = {t: {g: {"success": s_, "total": n_} for g, (s_, n_) in d_.items()} for t, d_ in kid.items()}
for t, d_ in kid.items():
    out["kidney_counts"][t]["all"] = {"success": sum(v[0] for v in d_.values()), "total": sum(v[1] for v in d_.values())}

# ---------- регрессия к среднему ------------------------------------------------------------------------
RHO = 0.7
q = float(stats.norm.isf(0.1))
EX_top = float(stats.norm.pdf(q) / 0.1)
EY_top = RHO * EX_top
mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, RHO], [RHO, 1]])
p_both = float(1 - 2 * stats.norm.cdf(q) + mvn.cdf([q, q]))        # P(X > q, Y > q)
p_stay = p_both / 0.1
n = 10**6
X = R.standard_normal(n)
Y = RHO * X + math.sqrt(1 - RHO**2) * R.standard_normal(n)
top = X > q
bot = X < -q
rm = {"rho": RHO, "q": q, "EX_top": EX_top, "EY_top": EY_top, "P_stay_top": p_stay,
      "top_Y": {"mc_mean": float(Y[top].mean()), "mc_mean_se": float(Y[top].std(ddof=1) / math.sqrt(top.sum())), "mean": EY_top},
      "bot_Y": {"mc_mean": float(Y[bot].mean()), "mc_mean_se": float(Y[bot].std(ddof=1) / math.sqrt(bot.sum())), "mean": -EY_top},
      "stay": mc_check(int((Y[top] > q).sum()), int(top.sum()), p_stay),
      "improve_bottom": float((Y[bot] - X[bot]).mean()), "improve_bottom_exact": (1 - RHO) * EX_top,
      "cond_var": 1 - RHO**2}
out["regression_to_mean"] = rm

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print({k: (str(v) if isinstance(v, Fr) else v) for k, v in dice.items()})
print({t: {k: str(v) for k, v in d.items()} for t, d in res.items()})
print(rm, viol)
save("examples", out)
