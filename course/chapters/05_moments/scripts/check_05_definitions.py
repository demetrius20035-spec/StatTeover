"""check_05_definitions.py — определение ожидания и его основные свойства.

1) Игральная кость: E X, E X², Var, μ₃, μ₄, асимметрия, эксцесс — точно (Fraction).
2) Формула через хвосты (Th. 5.1):
   E X = Σ_{k≥1} P(X ≥ k) для целых X ≥ 0 (кость, геометрическое — точно);
   E X = ∫₀^∞ (1 − F) − ∫_{−∞}^0 F для N(1, 2²), Exp(1), Gamma(2.5), Лапласа,
   смешанной модели осадков (гл. 4) — сравнение с прямым ∫ x f(x) dx;
   E X^k = ∫₀^∞ k x^{k−1} P(X > x) dx для X ≥ 0.
3) LOTUS (Th. 5.3): E g(X) через ∫ g f и через хвост распределения g(X).
4) Линейность и аддитивность дисперсии (Th. 5.2, 5.6): 1000 случайных совместных
   распределений на сетке 3×3 (Fraction); независимые (произведение маргиналов) —
   E XY = E X · E Y и Var(X + Y) = Var X + Var Y точно.
5) Наилучшая константа (Th. 5.4(d)): E(X − c)² = Var X + (E X − c)² — точно.
6) Осадки R (гл. 4, пример 4.4): E R^k = (1 − p₀) k! μ^k; центральные моменты,
   асимметрия, эксцесс — точно и Монте-Карло.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, stats

from common import DATA, rng, save

R = rng(1)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def moments_exact(pmf):
    """pmf: dict значение -> Fraction. Возвращает точные моменты."""
    m = sum(x * p for x, p in pmf.items())
    m2 = sum(x * x * p for x, p in pmf.items())
    mu = {k: sum((x - m) ** k * p for x, p in pmf.items()) for k in (2, 3, 4)}
    var = mu[2]
    return {"mean": m, "m2": m2, "var": var, "mu3": mu[3], "mu4": mu[4],
            "beta2": mu[4] / var**2, "excess": mu[4] / var**2 - 3,
            "skew_float": float(mu[3]) / float(var) ** 1.5}


# ---------- 1) кость ------------------------------------------------------------------
die = {k: Fr(1, 6) for k in range(1, 7)}
dm = moments_exact(die)
chk("die_mean", dm["mean"] == Fr(7, 2))
chk("die_var", dm["var"] == Fr(35, 12) and dm["var"] == dm["m2"] - dm["mean"] ** 2)
out["die"] = dm

# ---------- 2) формула через хвосты --------------------------------------------------
tail_die = sum(sum(p for x, p in die.items() if x >= k) for k in range(1, 7))
chk("tail_die", tail_die == dm["mean"])
q = Fr(5, 6)
# геометрическое (число бросков до шестёрки): P(N ≥ k) = q^{k−1}; Σ = 1/(1−q) = 6
geo_partial = sum(q ** (k - 1) for k in range(1, 201))
geo_tail = q**200 / (1 - q)                      # точный остаток ряда
chk("tail_geom", geo_partial + geo_tail == 6)
# прямое Σ k p(k) с точным остатком Σ_{k>200} k q^{k−1}/6
direct = sum(k * q ** (k - 1) / 6 for k in range(1, 201))
rest = q**200 * (201 - 200 * q) / (1 - q) ** 2 / 6
chk("direct_geom", direct + rest == 6)
out["tail_discrete"] = {"die": tail_die, "geom": Fr(6)}

rain_p0, rain_mu = 0.6, 4.0


def rain_F(x):
    return 0.0 if x < 0 else rain_p0 + (1 - rain_p0) * (1 - math.exp(-x / rain_mu))


cont = {"N(1, 2²)": stats.norm(1, 2), "Exp(1)": stats.expon(), "Gamma(2.5)": stats.gamma(2.5),
        "Laplace(0.5, 1)": stats.laplace(0.5, 1), "t(5)": stats.t(5)}
rows = []
for name, d in cont.items():
    pos = integrate.quad(lambda x: d.sf(x), 0, np.inf, limit=200)[0]
    neg = integrate.quad(lambda x: d.cdf(x), -np.inf, 0, limit=200)[0]
    direct = integrate.quad(lambda x: x * d.pdf(x), -np.inf, np.inf, limit=200)[0]
    rows.append({"name": name, "tail": pos - neg, "direct": direct, "scipy": float(d.mean())})
    chk("tail_cont", abs(pos - neg - d.mean()) < 1e-7 and abs(direct - d.mean()) < 1e-7)
# смесь: прямого ∫ x f нет (атом), только хвосты
rain_tail = integrate.quad(lambda x: 1 - rain_F(x), 0, np.inf)[0]
rows.append({"name": "осадки (атом + Exp)", "tail": rain_tail, "direct": None, "scipy": None})
chk("tail_rain", abs(rain_tail - (1 - rain_p0) * rain_mu) < 1e-9)
# ступенчатая F кости: ∫(1 − F) по кусочно-постоянной функции — точно
step = sum((1 - sum(p for x, p in die.items() if x <= k)) for k in range(0, 6))  # длина каждого куска 1
chk("tail_die_integral", step == dm["mean"])
out["tail_rows"] = rows

# ---------- 3) LOTUS -----------------------------------------------------------------
Z = stats.norm()
lotus = {
    "E X² (N(0,1))": (integrate.quad(lambda x: x * x * Z.pdf(x), -np.inf, np.inf)[0],
                      integrate.quad(stats.chi2(1).sf, 0, np.inf)[0], 1.0),
    "E abs X (N(0,1))": (2 * integrate.quad(lambda x: x * Z.pdf(x), 0, np.inf)[0],
                      integrate.quad(stats.halfnorm.sf, 0, np.inf)[0], math.sqrt(2 / math.pi)),
    "E e^X (N(0,1))": (integrate.quad(lambda x: math.exp(x - x * x / 2) / math.sqrt(2 * math.pi), -np.inf, np.inf)[0],
                       integrate.quad(stats.lognorm(1).sf, 0, np.inf)[0], math.exp(0.5)),
    "E X² (Exp(1))": (integrate.quad(lambda x: x * x * math.exp(-x), 0, np.inf)[0],
                      integrate.quad(lambda y: math.exp(-math.sqrt(y)), 0, np.inf)[0], 2.0),
}
out["lotus"] = {}
for k, (a, b, exact) in lotus.items():
    out["lotus"][k] = {"via_density": a, "via_tail_of_g": b, "exact": exact}
    chk("lotus", abs(a - exact) < 1e-7 and abs(b - exact) < 1e-7)

# ---------- 4) линейность на случайных совместных распределениях --------------------------
vals = [-1, 0, 2]
max_dep = Fr(0)
for t in range(1000):
    w = R.integers(1, 20, size=(3, 3))
    if t % 2 == 1:                                     # независимые: w = u vᵀ
        u, v = R.integers(1, 20, 3), R.integers(1, 20, 3)
        w = np.outer(u, v)
    tot = int(w.sum())
    P = {(x, y): Fr(int(w[i, j]), tot) for i, x in enumerate(vals) for j, y in enumerate(vals)}
    EX = sum(x * p for (x, y), p in P.items())
    EY = sum(y * p for (x, y), p in P.items())
    a, b, c = Fr(int(R.integers(-5, 6))), Fr(int(R.integers(-5, 6))), Fr(int(R.integers(-5, 6)))
    chk("linearity", sum((a * x + b * y + c) * p for (x, y), p in P.items()) == a * EX + b * EY + c)
    VX = sum((x - EX) ** 2 * p for (x, y), p in P.items())
    VY = sum((y - EY) ** 2 * p for (x, y), p in P.items())
    cov = sum((x - EX) * (y - EY) * p for (x, y), p in P.items())
    VS = sum((x + y - EX - EY) ** 2 * p for (x, y), p in P.items())
    chk("var_sum_general", VS == VX + VY + 2 * cov)
    EXY = sum(x * y * p for (x, y), p in P.items())
    chk("cov_formula", cov == EXY - EX * EY)
    if t % 2 == 1:
        chk("indep_product", EXY == EX * EY)
        chk("indep_var_add", VS == VX + VY)
    else:
        max_dep = max(max_dep, abs(cov))
out["random_joint"] = {"n": 1000, "max_abs_cov_dependent": max_dep}
# две кости
two = {(i, j): Fr(1, 36) for i in range(1, 7) for j in range(1, 7)}
E_sum = sum((i + j) * p for (i, j), p in two.items())
E_prod = sum(i * j * p for (i, j), p in two.items())
V_sum = sum((i + j - E_sum) ** 2 * p for (i, j), p in two.items())
out["two_dice"] = {"E_sum": E_sum, "E_prod": E_prod, "V_sum": V_sum, "V_2X": 4 * dm["var"],
                   "E_X_squared": dm["m2"]}
chk("two_dice", E_sum == 7 and E_prod == Fr(49, 4) and V_sum == Fr(35, 6))

# ---------- 5) наилучшая константа -------------------------------------------------------
for cn in range(0, 71):
    c = Fr(cn, 10)
    lhs = sum((x - c) ** 2 * p for x, p in die.items())
    chk("best_const", lhs == dm["var"] + (dm["mean"] - c) ** 2)

# ---------- 6) осадки ---------------------------------------------------------------------
p_wet, mu_ = Fr(2, 5), Fr(4)
raw = {k: p_wet * math.factorial(k) * mu_**k for k in range(1, 5)}
m = raw[1]
mu2 = raw[2] - m**2
mu3 = raw[3] - 3 * m * raw[2] + 2 * m**3
mu4 = raw[4] - 4 * m * raw[3] + 6 * m**2 * raw[2] - 3 * m**4
for k in range(1, 5):
    num = integrate.quad(lambda x: k * x ** (k - 1) * (1 - rain_F(x)), 0, np.inf)[0]
    chk("rain_raw_tail", abs(num - float(raw[k])) < 1e-6 * float(raw[k]))
S = np.where(R.random(10**6) < 0.6, 0.0, R.exponential(4.0, 10**6))
out["rain"] = {"raw": raw, "mean": m, "var": mu2, "sd": math.sqrt(mu2), "mu3": mu3, "mu4": mu4,
               "skew": float(mu3) / float(mu2) ** 1.5, "excess": float(mu4) / float(mu2) ** 2 - 3,
               "wet_mean": mu_, "wet_sd": mu_, "wet_skew": 2.0, "wet_excess": 6.0,
               "mc_mean": float(S.mean()), "mc_var": float(S.var()),
               "mc_skew": float(stats.skew(S)), "mc_excess": float(stats.kurtosis(S)),
               "mc_mean_se": float(S.std() / 1000)}
# ---------- 7) квадратичная и абсолютная потери для осадков (пример 5.7) ---------------------
# E(R − c)² = Var R + (E R − c)²;  E|R − c| = p₀ c + (1 − p₀) E|E − c|, E ~ Exp(μ):
# E|E − c| = c − μ + 2μ e^{−c/μ} при c ≥ 0.
cs = np.linspace(0, 6, 601)
l2 = float(mu2) + (float(m) - cs) ** 2
l1 = 0.6 * cs + 0.4 * (cs - 4 + 8 * np.exp(-cs / 4))
for c in (0.0, 1.0, 1.6, 3.0):
    g = lambda x: abs(x - c) * 0.4 * math.exp(-x / 4) / 4
    num = 0.6 * c + integrate.quad(g, 0, c)[0] + integrate.quad(g, c, np.inf)[0]
    chk("rain_l1_formula", abs(num - float(0.6 * c + 0.4 * (c - 4 + 8 * math.exp(-c / 4)))) < 1e-9)
np.savez_compressed(f"{DATA}/rain_loss.npz", c=cs, l2=l2, l1=l1)
out["rain_loss"] = {"argmin_l2": float(cs[np.argmin(l2)]), "min_l2": float(l2.min()),
                    "argmin_l1": float(cs[np.argmin(l1)]), "min_l1": float(l1.min()),
                    "l1_at_mean": float(0.6 * 1.6 + 0.4 * (1.6 - 4 + 8 * math.exp(-0.4))),
                    "l2_at_median": float(mu2) + float(m) ** 2}
chk("rain_l1_argmin_zero", out["rain_loss"]["argmin_l1"] == 0.0)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out["die"], out["rain"])
save("definitions", out)
