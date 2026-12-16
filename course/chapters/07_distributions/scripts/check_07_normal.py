"""check_07_normal.py — нормальное распределение отдельно.

Th. 7.1  ∫ e^{−x²/2} dx = √(2π): одномерный интеграл и двойной в полярных координатах.
Th. 7.2  лемма Стейна E[Z g(Z)] = E[g'(Z)] для шести функций g; моменты E Z^k = (k−1)!!.
Th. 7.4  неравенства Миллса φ(x)(1/x − 1/x³) < 1 − Φ(x) < φ(x)/x на сетке x ∈ [0.1, 37].
         Правило 68–95–99.7 и хвосты P(|Z| > k), k = 1..6.
Th. 7.10 Гершель–Максвелл: нормальный вектор инвариантен к поворотам (KS);
         контрпримеры: равномерный круг (инвариантен, зависим), квадрат (независим, не инвариантен).
Th. 7.11 Бокс–Мюллер: 10^6 пар — KS по координатам, корреляции, совместные вероятности.
Утв.     максимум энтропии: дифференциальная энтропия распределений с дисперсией 1.
"""
import math

import numpy as np
from scipy import integrate, special, stats

from common import mc_check, rng, save

R = rng(4)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

# ---------- Th. 7.1 --------------------------------------------------------------------------------
I1, _ = integrate.quad(lambda x: math.exp(-x * x / 2), -np.inf, np.inf, epsabs=0, epsrel=1e-13)
I2, _ = integrate.dblquad(lambda r, th: r * math.exp(-r * r / 2), 0, 2 * math.pi, 0, np.inf, epsabs=0, epsrel=1e-12)
chk("gauss_integral", abs(I1 - math.sqrt(2 * math.pi)) < 1e-12 and abs(I2 - 2 * math.pi) < 1e-10)
out["gauss_integral"] = {"I1": I1, "sqrt2pi": math.sqrt(2 * math.pi), "I2": I2, "two_pi": 2 * math.pi}

# ---------- Th. 7.2: Стейн и моменты -------------------------------------------------------------
E = lambda h: integrate.quad(lambda x: h(x) * phi(x), -40, 40, points=[0.0], epsabs=1e-14, epsrel=1e-12, limit=200)[0]
stein = []
for name, g, dg in [("sin x", math.sin, math.cos), ("x^3", lambda x: x**3, lambda x: 3 * x * x),
                    ("tanh x", math.tanh, lambda x: 1 - math.tanh(x) ** 2),
                    ("|x|", abs, lambda x: math.copysign(1.0, x)),
                    ("e^{x/2}", lambda x: math.exp(x / 2), lambda x: 0.5 * math.exp(x / 2)),
                    ("x^2", lambda x: x * x, lambda x: 2 * x)]:
    lhs = E(lambda x: x * g(x))
    rhs = E(dg)
    chk("stein", abs(lhs - rhs) < 1e-9)
    stein.append({"g": name, "lhs": lhs, "rhs": rhs})
out["stein"] = stein
dfact = lambda k: math.prod(range(k - 1, 0, -2)) if k % 2 == 0 else 0
moms = []
for k in range(0, 13):
    v = E(lambda x: x**k)
    chk("normal_moments", abs(v - dfact(k)) < 1e-9 * max(1, dfact(k)))
    moms.append({"k": k, "numeric": v, "formula": dfact(k)})
out["moments"] = moms

# ---------- Th. 7.4: хвосты и Миллс ----------------------------------------------------------------
xs = np.concatenate([np.linspace(0.1, 10, 2000), np.geomspace(10, 37, 500)])
sf = special.ndtr(-xs)
pdf = stats.norm.pdf(xs)
lower = pdf * (1 / xs - 1 / xs**3)
upper = pdf / xs
for lo_, s_, up_ in zip(lower, sf, upper):
    chk("mills", lo_ < s_ < up_)
tails = []
for k in range(1, 7):
    p2 = float(2 * special.ndtr(-k))
    tails.append({"k": k, "P_within": 1 - p2, "P_out": p2, "one_sided": float(special.ndtr(-k)),
                  "one_in": 1 / p2, "mills_upper": float(stats.norm.pdf(k) / k),
                  "mills_lower": float(stats.norm.pdf(k) * (1 / k - 1 / k**3)),
                  "ratio_upper": float(stats.norm.pdf(k) / k / special.ndtr(-k))})
out["tails"] = tails
out["six_sigma_shift"] = {"P_gt_4_5": float(special.ndtr(-4.5)), "per_million": float(special.ndtr(-4.5) * 1e6),
                          "P_gt_6": float(special.ndtr(-6)), "per_billion": float(special.ndtr(-6) * 1e9)}
# проверка правила 68–95–99.7 по выборке
z = R.standard_normal(10**6)
out["rule_mc"] = {str(k): mc_check(int((np.abs(z) <= k).sum()), len(z), 1 - 2 * float(special.ndtr(-k)))
                  for k in (1, 2, 3)}

# ---------- Th. 7.10: инвариантность к поворотам --------------------------------------------------
n = 10**6
X, Y = R.standard_normal(n), R.standard_normal(n)
th = 0.7
U_ = X * math.cos(th) - Y * math.sin(th)
V_ = X * math.sin(th) + Y * math.cos(th)
out["rotation"] = {"theta": th, "ks_U": float(stats.kstest(U_, stats.norm.cdf).pvalue),
                   "ks_V": float(stats.kstest(V_, stats.norm.cdf).pvalue),
                   "corr_UV": float(np.corrcoef(U_, V_)[0, 1])}
out["rotation"]["corr_UV_z"] = out["rotation"]["corr_UV"] * math.sqrt(n)
# равномерный круг: инвариантен к поворотам, но координаты зависимы
r = np.sqrt(R.uniform(size=n))
a_ = R.uniform(0, 2 * math.pi, n)
Xd, Yd = r * np.cos(a_), r * np.sin(a_)
# P(|X| > 0.75) для равномерного круга: доля площади двух сегментов
seg = 2 * (math.acos(0.75) - 0.75 * math.sqrt(1 - 0.75**2)) / math.pi
out["disk"] = {"corr": float(np.corrcoef(Xd, Yd)[0, 1]),
               "P_both": float(((np.abs(Xd) > 0.75) & (np.abs(Yd) > 0.75)).mean()),
               "P_one": seg, "P_one_mc": mc_check(int((np.abs(Xd) > 0.75).sum()), n, seg),
               "product": seg**2}
chk("disk_dependent", out["disk"]["P_both"] == 0.0 and seg**2 > 0)
# квадрат: координаты независимы, но распределение не инвариантно к повороту
Xs, Ys = R.uniform(-1, 1, n), R.uniform(-1, 1, n)
Us = (Xs + Ys) / math.sqrt(2)
out["square"] = {"max_X": 1.0, "max_rotated": float(np.abs(Us).max()), "theory_max_rotated": math.sqrt(2),
                 "ks_vs_uniform_p": float(stats.kstest(Us, stats.uniform(-1, 2).cdf).pvalue)}

# ---------- Th. 7.11: Бокс–Мюллер -------------------------------------------------------------------
U1, U2 = R.uniform(size=n), R.uniform(size=n)
Rr = np.sqrt(-2 * np.log1p(-U1))         # 1 − U1 ~ U(0,1), исключаем log(0)
Z1, Z2 = Rr * np.cos(2 * math.pi * U2), Rr * np.sin(2 * math.pi * U2)
p_q = float(special.ndtr(-1.0)) ** 2
bm = {"ks_Z1": float(stats.kstest(Z1, stats.norm.cdf).pvalue),
      "ks_Z2": float(stats.kstest(Z2, stats.norm.cdf).pvalue),
      "corr": float(np.corrcoef(Z1, Z2)[0, 1]),
      "corr_sq": float(np.corrcoef(Z1**2, Z2**2)[0, 1]),
      "both_gt_1": mc_check(int(((Z1 > 1) & (Z2 > 1)).sum()), n, p_q),
      "R2_ks_exp": float(stats.kstest(Rr**2, stats.expon(scale=2).cdf).pvalue)}
bm["corr_z"] = bm["corr"] * math.sqrt(n)
bm["corr_sq_z"] = bm["corr_sq"] * math.sqrt(n) / math.sqrt(1.0)   # при независимости SE ≈ 1/√n
out["box_muller"] = bm
print(bm)

# ---------- максимум энтропии ----------------------------------------------------------------------------
ents = []
for name, d in [("N(0,1)", stats.norm()), ("U(−√3, √3)", stats.uniform(-math.sqrt(3), 2 * math.sqrt(3))),
                ("Лаплас", stats.laplace(scale=1 / math.sqrt(2))), ("логистическое", stats.logistic(scale=math.sqrt(3) / math.pi)),
                ("t(5)·√(3/5)", stats.t(5, scale=math.sqrt(3 / 5))), ("смесь ½N(±0.8, 0.36)", None)]:
    if d is None:
        f = lambda x: 0.5 * stats.norm.pdf(x, -0.8, 0.6) + 0.5 * stats.norm.pdf(x, 0.8, 0.6)
        var = 0.36 + 0.64
        h, _ = integrate.quad(lambda x: -f(x) * math.log(f(x)) if f(x) > 0 else 0.0, -12, 12, limit=200)
        ents.append({"name": name, "var": var, "H": h, "H_scipy": None})
        continue
    lo_, hi_ = d.support()
    h, _ = integrate.quad(lambda x: -d.pdf(x) * d.logpdf(x) if d.pdf(x) > 0 else 0.0, lo_, hi_, limit=400)
    ents.append({"name": name, "var": float(d.var()), "H": h, "H_scipy": float(d.entropy())})
    chk("entropy_vs_scipy", abs(h - float(d.entropy())) < 1e-7)
H_norm = 0.5 * math.log(2 * math.pi * math.e)
chk("entropy_max", all(e["H"] <= H_norm + 1e-12 for e in ents) and all(abs(e["var"] - 1) < 1e-12 for e in ents))
out["entropy"] = {"rows": ents, "H_normal_formula": H_norm}
print(ents)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
save("normal", out)
