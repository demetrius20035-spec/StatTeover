"""check_06_definitions.py — квантили, медиана, мода: определения и основные теоремы.

1) Кость (точно, Fraction): множество u-квантилей [Q(u), Q⁺(u)] для u = k/12;
   характеризация F(x−) ≤ u ≤ F(x) (Th. 6.1) на сетке x с шагом 1/4.
2) Th. 6.3 для кости точно: h_u(c) − h_u(c₀) = ∫_{c₀}^{c} (F(s) − u) ds, где
   h_u(c) = E ρ_u(X − c) — средняя «пинбол»-потеря; множество минимумов = множество
   u-квантилей.
3) Th. 6.3 численно: argmin_c E ρ_u(X − c) = Q(u) для Exp(1), N(0,1), LogN(0,1),
   Gamma(2) и смешанного распределения осадков (интеграл quad + minimize_scalar).
4) Th. 6.2 (эквивариантность): Q_{g(X)}(u) = g(Q_X(u)) для возрастающих g и
   Q_{−X}(u) = −Q_X(1 − u) для непрерывных; сверка с scipy.
5) Th. 6.4: |E X − m| ≤ σ — точно на 2000 случайных распределениях на 5 точках
   (для обоих концов множества медиан) и на всех распределениях табл. 6.1.
6) Табл. 6.1: среднее, медиана, мода, квартили, P(X < E X) для 11 распределений:
   формула, scipy, Монте-Карло (n = 10⁵) с z-статистикой для медианы.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, stats

from common import mc_check, rng, save

R = rng(1)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) кость: множества квантилей ------------------------------------------------
die = {k: Fr(1, 6) for k in range(1, 7)}


def F_disc(pmf, x):
    return sum(p for v, p in pmf.items() if v <= x)


def F_left(pmf, x):
    return sum(p for v, p in pmf.items() if v < x)


def q_lower(pmf, u):          # Q(u) = inf{x: F(x) ≥ u}: минимальный атом с F ≥ u
    return min(v for v in pmf if F_disc(pmf, v) >= u)


def q_upper(pmf, u):          # Q⁺(u) = inf{x: F(x) > u}
    return min(v for v in pmf if F_disc(pmf, v) > u) if u < 1 else max(pmf)


grid = [Fr(k, 4) for k in range(-4, 33)]          # x от −1 до 8 с шагом 1/4
die_q = {}
for k in range(1, 12):
    u = Fr(k, 12)
    lo, hi = q_lower(die, u), q_upper(die, u)
    die_q[str(u)] = {"lo": lo, "hi": hi}
    for x in grid:
        is_q = F_left(die, x) <= u <= F_disc(die, x)
        chk("th61_characterization", is_q == (lo <= x <= hi))
out["die_quantile_sets"] = die_q
out["die_median_set"] = [q_lower(die, Fr(1, 2)), q_upper(die, Fr(1, 2))]


# ---------- 2) Th. 6.3 для кости точно ----------------------------------------------------
def pinball(t, u):
    return t * (u - (1 if t < 0 else 0))


def h_exact(pmf, u, c):
    return sum(p * pinball(v - c, u) for v, p in pmf.items())


def int_F_minus_u(pmf, u, a, b):
    """∫_a^b (F(s) − u) ds точно: F кусочно-постоянна с разрывами в атомах."""
    pts = sorted({a, b} | {v for v in pmf if a < v < b})
    return sum((F_disc(pmf, pts[i]) - u) * (pts[i + 1] - pts[i]) for i in range(len(pts) - 1))


c0 = Fr(0)
for u in (Fr(1, 6), Fr(1, 4), Fr(1, 2), Fr(2, 3), Fr(5, 6)):
    vals = {}
    for c in grid:
        lhs = h_exact(die, u, c) - h_exact(die, u, c0)
        rhs = int_F_minus_u(die, u, c0, c) if c >= c0 else -int_F_minus_u(die, u, c, c0)
        chk("th63_die_identity", lhs == rhs)
        vals[c] = h_exact(die, u, c)
    m = min(vals.values())
    argmins = [c for c, v in vals.items() if v == m]
    chk("th63_die_argmin", min(argmins) == q_lower(die, u) and max(argmins) == q_upper(die, u))
mad_die = {str(c): 2 * h_exact(die, Fr(1, 2), c) for c in (Fr(2), Fr(3), Fr(7, 2), Fr(4), Fr(5))}
out["die_E_abs"] = mad_die      # E|X − c| = 2 h_{1/2}(c)


# ---------- 3) Th. 6.3 численно -------------------------------------------------------------
def h_num(dist, u, c):
    f = lambda x: pinball(x - c, u) * dist.pdf(x)
    lo, hi = dist.support()
    a = integrate.quad(f, lo, c, limit=200)[0] if c > lo else 0.0
    b = integrate.quad(f, max(c, lo), hi, limit=200)[0]
    return a + b


def h_rain(u, c):
    # атом 0.6 в нуле + 0.4·Exp(среднее 4)
    e = stats.expon(scale=4)
    return 0.6 * pinball(0 - c, u) + 0.4 * h_num(e, u, c)


def q_rain(u):
    return 0.0 if u <= 0.6 else -4 * math.log((1 - u) / 0.4)


pin = []
dists = {"Exp(1)": stats.expon(), "N(0,1)": stats.norm(), "LogN(0,1)": stats.lognorm(1.0),
         "Gamma(2)": stats.gamma(2.0)}
for name, d in dists.items():
    for u in (0.1, 0.25, 0.5, 0.75, 0.9):
        q = float(d.ppf(u))
        res = optimize.minimize_scalar(lambda c: h_num(d, u, c), bracket=(q - 1, q, q + 1),
                                       options={"xtol": 1e-12})
        pin.append({"dist": name, "u": u, "argmin": float(res.x), "Q": q})
        chk("th63_numeric", abs(res.x - q) < 1e-5)
for u in (0.5, 0.75, 0.9):
    q = q_rain(u)
    cs = np.linspace(-1, 15, 161)                 # грубая сетка, затем уточнение
    hs = np.array([h_rain(u, c) for c in cs])
    c0_ = float(cs[hs.argmin()])
    c_best = float(optimize.minimize_scalar(lambda c: h_rain(u, c), bounds=(c0_ - 0.1, c0_ + 0.1),
                                            method="bounded", options={"xatol": 1e-9}).x)
    pin.append({"dist": "осадки", "u": u, "argmin": c_best, "Q": q})
    chk("th63_rain", abs(c_best - q) < 1e-5)
out["pinball_argmin"] = pin
out["rain"] = {"q50": q_rain(0.5), "q75": q_rain(0.75), "q90": q_rain(0.9), "q99": q_rain(0.99),
               "mean": 1.6, "P_below_mean": 0.6 + 0.4 * (1 - math.exp(-0.4))}

# ---------- 4) эквивариантность ------------------------------------------------------------
us = np.linspace(0.01, 0.99, 99)
eq = {}
e1 = np.max(np.abs(stats.lognorm(1.0).ppf(us) - np.exp(stats.norm.ppf(us))))
e2 = np.max(np.abs(stats.chi2(1).ppf(us) - stats.norm.ppf((1 + us) / 2) ** 2))  # |Z|² : Q_{|Z|}(u)=Φ⁻¹((1+u)/2)
e3 = np.max(np.abs(stats.weibull_min(2.0).ppf(us) - np.sqrt(stats.expon.ppf(us))))  # Exp^{1/2} ~ Weibull(2)
e4 = np.max(np.abs(-stats.gumbel_r.ppf(1 - us) - stats.gumbel_l.ppf(us)))  # −X, X ~ Gumbel_r
for nm, e in (("exp_of_normal", e1), ("square_of_abs_normal", e2), ("sqrt_of_exp", e3), ("minus_gumbel", e4)):
    eq[nm] = float(e)
    chk("th62_equivariance", e < 1e-9)
# среднее не эквивариантно: E e^Z = e^{1/2} ≠ e^{E Z} = 1; медиана: e^0 = 1
eq["lognormal_mean"] = math.exp(0.5)
eq["lognormal_median"] = float(stats.lognorm(1.0).median())
out["equivariance"] = eq

# ---------- 5) |E X − m| ≤ σ ----------------------------------------------------------------
worst = Fr(0)
for _ in range(2000):
    vals = sorted(set(int(v) for v in R.integers(-20, 21, 5)))
    w = R.integers(1, 10, len(vals))
    pmf = {v: Fr(int(wi), int(w.sum())) for v, wi in zip(vals, w)}
    mu = sum(v * p for v, p in pmf.items())
    var = sum((v - mu) ** 2 * p for v, p in pmf.items())
    for m in (q_lower(pmf, Fr(1, 2)), q_upper(pmf, Fr(1, 2))):
        chk("th64_random", (mu - m) ** 2 <= var)
        if var > 0:
            worst = max(worst, (mu - m) ** 2 / var)
out["th64_max_ratio_sq"] = worst            # max (μ − m)²/σ² по случайным распределениям


# ---------- 6) табл. 6.1 ------------------------------------------------------------------
def mode_numeric(d, lo, hi):
    r = optimize.minimize_scalar(lambda x: -d.pdf(x), bounds=(lo, hi), method="bounded",
                                 options={"xatol": 1e-10})
    return float(r.x)


rows = []
spec = [
    # имя, распределение, формула медианы, формула моды, интервал поиска моды, P(X < E X) формула
    ("N(0, 1)", stats.norm(), 0.0, 0.0, (-3, 3)),
    ("Exp(1)", stats.expon(), math.log(2), 0.0, None),
    ("LogN(0, 1)", stats.lognorm(1.0), 1.0, math.exp(-1), (0.01, 3)),
    ("Gamma(2)", stats.gamma(2.0), None, 1.0, (0.01, 5)),
    ("Weibull(1.5)", stats.weibull_min(1.5), math.log(2) ** (1 / 1.5), (1 / 3) ** (2 / 3), (0.01, 3)),
    ("Beta(2, 5)", stats.beta(2, 5), None, 0.2, (0.001, 0.999)),
    ("t(3)", stats.t(3), 0.0, 0.0, (-3, 3)),
    ("Коши", stats.cauchy(), 0.0, 0.0, (-3, 3)),
    ("Парето(α = 2)", stats.pareto(2.0), math.sqrt(2), 1.0, None),
    ("арксинус", stats.arcsine(), 0.5, None, None),
]
for name, d, med_f, mode_f, mbox in spec:
    n = 10**5
    x = d.rvs(size=n, random_state=R)
    med_s = float(d.median())
    emp_med = float(np.median(x))
    f_m = float(d.pdf(med_s))
    se = 0.5 / (f_m * math.sqrt(n))
    mean = float(d.mean()) if name != "Коши" else None
    row = {"name": name, "mean": mean, "median_formula": med_f, "median_scipy": med_s,
           "median_mc": emp_med, "median_z": (emp_med - med_s) / se,
           "q25": float(d.ppf(0.25)), "q75": float(d.ppf(0.75)),
           "iqr": float(d.ppf(0.75) - d.ppf(0.25)), "mode_formula": mode_f,
           "P_below_mean": float(d.cdf(mean)) if mean is not None else None,
           "P_below_mean_mc": float((x < mean).mean()) if mean is not None else None}
    if mean is not None:
        row["below_mean_check"] = mc_check(int((x < mean).sum()), n, float(d.cdf(mean)))
    if med_f is not None:
        chk("median_formula", abs(med_f - med_s) < 1e-10)
    if mode_f is not None and mbox is not None:
        mn = mode_numeric(d, *mbox)
        row["mode_numeric"] = mn
        chk("mode_formula", abs(mn - mode_f) < 1e-5)
    if mean is not None:
        sd = float(d.std())
        chk("th64_table", abs(mean - med_s) <= sd if math.isfinite(sd) else True)
        row["sd"] = sd
    rows.append(row)
# дискретная: Пуассон(3.5)
po = stats.poisson(3.5)
xs = po.rvs(size=10**5, random_state=R)
k = np.arange(0, 40)
F = po.cdf(k)
med_set = [int(k[np.argmax(F >= 0.5)]), int(k[np.argmax(F > 0.5)])]
rows.append({"name": "Пуассон(3.5)", "mean": 3.5, "median_formula": None, "median_scipy": float(po.median()),
             "median_mc": float(np.median(xs)), "median_z": None, "median_set": med_set,
             "q25": float(po.ppf(0.25)), "q75": float(po.ppf(0.75)), "iqr": float(po.ppf(0.75) - po.ppf(0.25)),
             "mode_formula": 3.0, "mode_numeric": float(k[np.argmax(po.pmf(k))]),
             "P_below_mean": float(po.cdf(3)), "P_below_mean_mc": float((xs < 3.5).mean()), "sd": math.sqrt(3.5)})
chk("poisson_mode", rows[-1]["mode_numeric"] == 3.0)
out["table"] = rows
out["max_abs_median_z"] = max(abs(r["median_z"]) for r in rows if r["median_z"] is not None)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
for r in rows:
    print(r["name"], r["mean"], r["median_scipy"], r["median_mc"], r["median_z"], r.get("mode_numeric"), r["P_below_mean"])
print(out["rain"], out["th64_max_ratio_sq"], out["die_median_set"], out["die_E_abs"])
save("definitions", out)
